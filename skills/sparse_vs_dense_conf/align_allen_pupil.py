"""Bin-align Allen's own eye tracking (pupil + eye ellipse) to the neural rows and write it INTO the neural h5.

Source: the session NWB, ``/acquisition/EyeTracking``: ``pupil_tracking`` (centre x, y in eye-camera pixels, width / height =
half axes, area), ``eye_tracking`` (same fields for the eye outline), ``likely_blink`` (bool).  ~60 Hz, one timestamp per sample
on the session clock (the same clock as the spikes).  Allen sets ``area`` and the eye ellipse to NaN while ``likely_blink`` is
true; ``area_raw`` is NOT used (it is ~7x too large on those frames).  A flagged frame means the tracker lost the pupil, not
always a closed eyelid.

Cleaning (same idea as the Mighty Mouse ``interp`` arm): a frame is BAD if ``likely_blink`` or any used field is non-finite.
Every field is linearly interpolated in time across bad frames (edges hold the nearest good value); speeds are taken from the
interpolated traces at frame rate, BEFORE binning.  Bins take the nearest frame to the bin centre (as the keypoint aligner does).

Datasets written to ``<data_root>/neural/processed/{split}_<id>.h5`` (rows, n_bins, d), float32, RAW units (``input_norm`` z-scores
them with train-split statistics; ``pupil-flag`` is pinned to the identity there):

    pupil-pos    3  centre x, centre y, log(area)
    pupil-speed  2  centre speed (px/s), |d log(area) / dt| (1/s)
    eye-pos      4  eye-ellipse centre x, centre y, width, height
    eye-speed    3  centre speed (px/s), |d width / dt|, |d height / dt| (px/s)
    pupil-flag   1  1 on an interpolated frame, else 0

    python -I align_allen_pupil.py --eid 1062755779 --allen_root /projects/beez/laharon/allen_vbn --data_root <RAW> [--overwrite]
    python -I align_allen_pupil.py --self_test
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np

SPLITS = ("train", "val", "test")
STREAMS = {"pupil-pos": 3, "pupil-speed": 2, "eye-pos": 4, "eye-speed": 3, "pupil-flag": 1}   # = constants.ALLEN_EYE_DIMS
LONG_GAP_S = 0.25


def interp_bad(t: np.ndarray, x: np.ndarray, bad: np.ndarray) -> np.ndarray:
    """Linear interpolation in time over ``bad`` frames (``x`` is ``(N, C)``); edges hold the nearest good value."""
    out = x.copy()
    ok = ~bad
    if not ok.any():
        raise ValueError("no good frame to interpolate from")
    for c in range(x.shape[1]):
        out[bad, c] = np.interp(t[bad], t[ok], x[ok, c])
    return out


def build_streams(t, area, xy, eye_xy, eye_w, eye_h, blink):
    """Frame-rate streams from the raw NWB arrays.  Returns ``(dict name -> (N, d) float32, info)``."""
    t = np.asarray(t, np.float64)
    cols = np.column_stack([xy[:, 0], xy[:, 1], np.log(np.where(area > 0, area, np.nan)),
                            eye_xy[:, 0], eye_xy[:, 1], eye_w, eye_h]).astype(np.float64)
    bad = np.asarray(blink, bool) | ~np.isfinite(cols).all(1)
    if not np.all(np.diff(t) > 0):
        raise ValueError("frame times are not strictly increasing")
    z = interp_bad(t, cols, bad)
    edges = np.diff(np.concatenate([[0], bad.astype(np.int8), [0]]))
    n_long = 0
    for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):               # bad frames a .. b-1
        lo, hi = t[a - 1] if a > 0 else -np.inf, t[b] if b < len(t) else np.inf
        if hi - lo > LONG_GAP_S:
            n_long += b - a
    g = np.gradient(z, t, axis=0)
    out = {
        "pupil-pos": z[:, 0:3],
        "pupil-speed": np.column_stack([np.hypot(g[:, 0], g[:, 1]), np.abs(g[:, 2])]),
        "eye-pos": z[:, 3:7],
        "eye-speed": np.column_stack([np.hypot(g[:, 3], g[:, 4]), np.abs(g[:, 5]), np.abs(g[:, 6])]),
        "pupil-flag": bad.astype(np.float32)[:, None],
    }
    info = dict(frac_bad=float(bad.mean()), frac_in_long_gaps=n_long / len(t), n_episodes=int((edges == 1).sum()))
    return {k: v.astype(np.float32) for k, v in out.items()}, info


def load_nwb(path: Path):
    with h5py.File(path, "r") as f:
        g = f["/acquisition/EyeTracking"]
        p, e = g["pupil_tracking"], g["eye_tracking"]
        t = p["timestamps"][:]
        if not np.allclose(e["timestamps"][:], t, equal_nan=True) or not np.allclose(g["likely_blink/timestamps"][:], t):
            raise ValueError(f"{path}: pupil / eye / blink timestamps differ")
        return t, p["area"][:], p["data"][:], e["data"][:], e["width"][:], e["height"][:], g["likely_blink/data"][:]


def nearest_frame(frame_times: np.ndarray, centers: np.ndarray):
    flat = centers.ravel()
    right = np.searchsorted(frame_times, flat, side="left")
    left = np.clip(right - 1, 0, len(frame_times) - 1)
    right = np.clip(right, 0, len(frame_times) - 1)
    dl, dr = np.abs(frame_times[left] - flat), np.abs(frame_times[right] - flat)
    return np.where(dl <= dr, left, right).reshape(centers.shape), float(np.max(np.minimum(dl, dr)))


def bin_centers(start, end, n_bins):
    return start[:, None] + ((np.arange(n_bins) + 0.5) / n_bins)[None, :] * (end - start)[:, None]


def write_split(neural: Path, t, streams, overwrite: bool) -> None:
    with h5py.File(neural, "r+") as f:
        have = [k for k in STREAMS if k in f]
        if have and not overwrite:
            print(f"  {neural.name}: already has {have} (--overwrite to redo)")
            return
        start, end = f["start"][:], f["end"][:]
        n_bins = int(f["spikes"].shape[1]) if "spikes" in f else 60
        centers = bin_centers(start, end, n_bins)
        if centers.min() < t[0] or centers.max() > t[-1]:
            raise ValueError(f"{neural.name}: bin centres [{centers.min():.3f}, {centers.max():.3f}] outside the eye-tracking "
                             f"times [{t[0]:.3f}, {t[-1]:.3f}]")
        idx, max_dt = nearest_frame(t, centers)
        for k, v in streams.items():
            if k in f:
                del f[k]
            f.create_dataset(k, data=v[idx].astype(np.float32))
        f.attrs["allen_eye_source"] = "NWB /acquisition/EyeTracking; bad frames interpolated; speeds before binning"
        print(f"  {neural.name}: {len(start)} rows x {n_bins} bins; max |dt| {max_dt * 1000:.2f} ms; wrote {list(streams)}")


def self_test() -> None:
    n = 1200
    t = np.arange(n) / 60.0 + 1.0
    xy = np.column_stack([300 + 40 * t, np.full(n, 250.0)])
    area = np.full(n, 3000.0)
    ex = np.column_stack([np.full(n, 330.0), np.full(n, 245.0)])
    ew, eh = np.full(n, 150.0), np.full(n, 125.0)
    blink = np.zeros(n, bool)
    blink[400:430] = True                                     # 0.5 s tracker failure
    area[blink] = np.nan
    xy[blink] = np.nan
    ex[blink] = np.nan
    ew[blink] = np.nan
    eh[blink] = np.nan
    s, info = build_streams(t, area, xy, ex, ew, eh, blink)
    assert set(s) == set(STREAMS) and all(s[k].shape == (n, d) for k, d in STREAMS.items())
    assert s["pupil-flag"][:, 0].sum() == 30 and info["n_episodes"] == 1 and info["frac_in_long_gaps"] > 0.02
    assert np.isfinite(np.concatenate([v for v in s.values()], 1)).all()
    assert np.allclose(s["pupil-pos"][400:430, 0], 300 + 40 * t[400:430], atol=1e-3)      # straight line stays straight
    assert np.allclose(s["pupil-speed"][:, 0], 40.0, atol=1e-2) and np.allclose(s["pupil-speed"][:, 1], 0.0, atol=1e-6)
    assert np.allclose(s["eye-pos"][:, 2:], [150, 125]) and np.allclose(s["eye-speed"][:, 1:], 0.0)
    assert np.allclose(s["pupil-pos"][:, 2], np.log(3000.0))
    # binning into a neural h5
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "train_x.h5"
        with h5py.File(p, "w") as f:
            f["start"] = np.array([3.0, 8.0])
            f["end"] = np.array([4.0, 9.0])
            f["spikes"] = np.zeros((2, 60, 5), np.float32)
        write_split(p, t, s, overwrite=False)
        with h5py.File(p, "r") as f:
            assert f["pupil-pos"].shape == (2, 60, 3) and f["pupil-flag"].shape == (2, 60, 1) and f["eye-speed"].shape == (2, 60, 3)
            assert f["pupil-flag"][0].sum() == 0 and f["pupil-flag"][1].sum() > 0 and abs(f["pupil-pos"][0, 0, 0] - (300 + 40 * (3 + 0.5 / 60))) < 1.0
        write_split(p, t, s, overwrite=False)                  # second call: skipped
    print("self test ok")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eid")
    ap.add_argument("--allen_root", type=Path, help="/projects/beez/laharon/allen_vbn (sessions/<id>/ecephys_session_<id>.nwb)")
    ap.add_argument("--data_root", type=Path, help="data root with neural/processed/{split}_<id>.h5 (modified in place: datasets ADDED)")
    ap.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS))
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--self_test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        self_test()
        return
    if not (a.eid and a.allen_root and a.data_root):
        ap.error("--eid, --allen_root and --data_root are required")
    t, area, xy, eye_xy, ew, eh, blink = load_nwb(a.allen_root / "sessions" / a.eid / f"ecephys_session_{a.eid}.nwb")
    streams, info = build_streams(t, area, xy, eye_xy, ew, eh, blink)
    print(f"[{a.eid}] {len(t)} frames, times [{t[0]:.2f}, {t[-1]:.2f}] s; {info['n_episodes']} bad episodes, "
          f"{info['frac_bad']:.2%} of frames interpolated, {info['frac_in_long_gaps']:.2%} inside gaps > {LONG_GAP_S} s")
    for split in a.splits:
        neural = a.data_root / "neural" / "processed" / f"{split}_{a.eid}.h5"
        if not neural.exists():
            raise FileNotFoundError(f"{neural} not found: run make_allen_neural.py first")
        write_split(neural, t, streams, a.overwrite)


if __name__ == "__main__":
    sys.exit(main())
