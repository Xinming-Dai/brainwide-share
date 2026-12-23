"""Bin-align Mighty Mouse (``mm``) / Lightning Pose (``lp``) keypoints to the neural rows, raw or INTERPOLATED.

Input, per session (one row per video frame, ~60 Hz):

    <mm_root>/{left,right}Camera.poses_mm/_ibl_<view>Camera.mightyMouse.<eid>.pqt      (source mm, dense)
    <mm_root>/{left,right}Camera.poses_lp/_ibl_<view>Camera.lightningPose.<eid>.pqt    (source lp, sparse)
    <mm_root>/timestamps/_ibl_leftCamera.times.<eid>.npy                              (frame times, seconds)

Each keypoint ``<kp>`` is a ``<kp>_x`` / ``<kp>_y`` / ``<kp>_likelihood`` column triple (``*_ens_*`` extras are ignored).
Frame times come from the LEFT camera file for BOTH cameras (the right pqt has the same number of rows).

For every split h5 under ``<data_root>/neural/processed`` (datasets ``start``, ``end`` = the row's time window in seconds,
``spikes`` = (rows, bins, neurons)) the bin centres ``start + (k + 0.5) / n_bins * (end - start)`` are matched to the nearest
frame and the script writes, row-for-row with that neural h5, ``<out_root>/video/{mm,lp}_keypoints/processed/<view>/{split}_<eid>.h5``:

    positions   (n_rows, n_bins, 2K)  x, y interleaved per keypoint (px)
    likelihood  (n_rows, n_bins, K)   RAW, [0, 1]  (the `conf` stream)
    speeds      (n_rows, n_bins, K)   px/s, hypot(gradient(x, t), gradient(y, t)) at frame rate BEFORE binning
    attrs       keypoints (json list, order of the K axis), source, view, clock, xy_order,
                pos_mean/pos_std (2K) and speed_mean/speed_std (K) from the TRAIN split (stored, NOT applied;
                the models z-score every input per session themselves)

RAW vs INTERP.  Without ``--likelihood_threshold`` the coordinates are written as tracked.  With ``--likelihood_threshold 0.7``
a coordinate whose likelihood is below 0.7 (NaN counts as low) is treated as MISSING and linearly interpolated in time, per
keypoint, over the whole session, BEFORE speed is taken and before binning (see ``clean_keypoints``): ``positions`` and ``speeds``
come from the cleaned trajectory (so does the train-stats attrs), leading / trailing gaps hold the nearest good value, a keypoint
that is never >= the threshold is left raw, and ``likelihood`` stays raw.  Write the cleaned files to a SECOND data root with
``--out_root`` so raw and interp runs can be compared; the neural h5 is always read from ``--data_root``.

    python -I align_keypoints_interp.py --eid <eid> --mm_root <raw keypoints dir> --data_root <RAW> --source mm lp   # raw
    python -I align_keypoints_interp.py --eid <eid> --mm_root <raw keypoints dir> --data_root <RAW> --source mm lp \\
        --likelihood_threshold 0.7 --out_root <CLEAN>                                                              # interp
    python -I align_keypoints_interp.py --self_test
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

SPLITS = ("train", "val", "test")
VIEWS = ("left", "right")
SOURCES = {"mm": ("poses_mm", "mightyMouse"), "lp": ("poses_lp", "lightningPose")}   # source -> (folder suffix, pqt stem)
N_BINS = 60   # fallback only; the real bin count is the neural h5's spikes.shape[1]


def keypoint_names(columns: list[str]) -> list[str]:
    """Keypoints that have the full ``_x`` / ``_y`` / ``_likelihood`` triple, in pqt column order."""
    cols = set(columns)
    names = []
    for c in columns:
        if c.endswith("_x") and "_ens_" not in c:
            kp = c[:-2]
            if f"{kp}_y" in cols and f"{kp}_likelihood" in cols:
                names.append(kp)
    return names


def speed_from_positions(x: np.ndarray, y: np.ndarray, times: np.ndarray) -> np.ndarray:
    """px/s, ``(N, K)`` in -> ``(N, K)`` out."""
    return np.hypot(np.gradient(x, times, axis=0), np.gradient(y, times, axis=0))


def clean_keypoints(xs: np.ndarray, ys: np.ndarray, lik: np.ndarray, times: np.ndarray, thr: float,
                    long_gap_s: float = 0.25):
    """Replace coordinates with ``lik < thr`` (NaN counts as low) by linear interpolation in time.

    Args:
        xs, ys: ``(N, K)`` frame-rate coordinates.  lik: ``(N, K)`` raw likelihood.  times: ``(N,)`` seconds.
    Returns:
        ``(xs, ys, info)``: cleaned copies (edges hold the nearest good value) and ``info`` with per-keypoint
        ``frac_interp`` (fraction of frames replaced), ``frac_long`` (fraction of frames inside gaps longer than
        ``long_gap_s``, i.e. mostly invented path) and ``never_good`` (keypoints with no frame at or above ``thr``;
        left raw, nothing to interpolate from).
    """
    bad = ~(lik >= thr)
    xo, yo = xs.copy(), ys.copy()
    frac_long = np.zeros(xs.shape[1])
    never_good = []
    for k in np.flatnonzero(bad.any(0)):
        ok = ~bad[:, k]
        if not ok.any():
            never_good.append(int(k))
            continue
        xo[bad[:, k], k] = np.interp(times[bad[:, k]], times[ok], xs[ok, k])
        yo[bad[:, k], k] = np.interp(times[bad[:, k]], times[ok], ys[ok, k])
        # gap = a run of bad frames, measured between its good neighbours (open ends count as long)
        edges = np.diff(np.concatenate([[0], bad[:, k].astype(np.int8), [0]]))
        for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):   # bad frames a .. b-1
            lo, hi = times[a - 1] if a > 0 else -np.inf, times[b] if b < len(times) else np.inf
            if hi - lo > long_gap_s:
                frac_long[k] += b - a
    info = dict(frac_interp=bad.mean(0), frac_long=frac_long / len(times), never_good=never_good)
    return xo, yo, info


def nearest_frame(frame_times: np.ndarray, centers: np.ndarray) -> tuple[np.ndarray, float]:
    """Index of the nearest frame for each centre (any shape) and the max |dt| in seconds."""
    flat = centers.ravel()
    right = np.searchsorted(frame_times, flat, side="left")
    left = np.clip(right - 1, 0, len(frame_times) - 1)
    right = np.clip(right, 0, len(frame_times) - 1)
    d_left, d_right = np.abs(frame_times[left] - flat), np.abs(frame_times[right] - flat)
    idx = np.where(d_left <= d_right, left, right)
    return idx.reshape(centers.shape), float(np.max(np.minimum(d_left, d_right)))


def bin_centers(start: np.ndarray, end: np.ndarray, n_bins: int) -> np.ndarray:
    offsets = (np.arange(n_bins) + 0.5) / n_bins
    return start[:, None] + offsets[None, :] * (end - start)[:, None]


def pqt_path(mm_root: Path, source: str, view: str, eid: str) -> Path:
    folder, stem = SOURCES[source]
    return mm_root / f"{view}Camera.{folder}" / f"_ibl_{view}Camera.{stem}.{eid}.pqt"


def load_view(mm_root: Path, source: str, view: str, eid: str, thr: float | None = None):
    """``(names, positions (N, 2K) x/y interleaved, likelihood (N, K), speeds (N, K), times, info)`` per frame;
    ``thr`` not None cleans low-likelihood frames first (``clean_keypoints``), ``info`` is then its report, else None."""
    pqt = pqt_path(mm_root, source, view, eid)
    names = keypoint_names(pq.ParquetFile(pqt).schema_arrow.names)   # schema only, no data read
    if not names:
        raise ValueError(f"{pqt.name}: no <kp>_x/_y/_likelihood triples found")
    want = [f"{kp}_{s}" for kp in names for s in ("x", "y", "likelihood")]
    df = pd.read_parquet(pqt, columns=want)
    xs = df[[f"{kp}_x" for kp in names]].to_numpy(np.float64)
    ys = df[[f"{kp}_y" for kp in names]].to_numpy(np.float64)
    lik = df[[f"{kp}_likelihood" for kp in names]].to_numpy(np.float32)
    ts = mm_root / "timestamps" / f"_ibl_leftCamera.times.{eid}.npy"
    times = np.load(ts)
    if len(times) != len(df):
        raise ValueError(f"[{source}/{view}] {len(df)} pqt rows vs {len(times)} frame times in {ts.name}")
    if not np.all(np.diff(times) > 0):
        raise ValueError(f"{ts.name}: frame times are not strictly increasing")
    if not (np.isfinite(xs).all() and np.isfinite(ys).all()):
        raise ValueError(f"[{source}/{view}] non-finite positions in {pqt.name}")
    info = None
    if thr is not None:
        xs, ys, info = clean_keypoints(xs, ys, lik, times, thr)
    speeds = speed_from_positions(xs, ys, times).astype(np.float32)
    pos = np.empty((len(df), 2 * len(names)), np.float32)
    pos[:, 0::2], pos[:, 1::2] = xs, ys
    return names, pos, lik, speeds, times, info


def out_path(root: Path, source: str, view: str, split: str, eid: str) -> Path:
    return root / "video" / f"{source}_keypoints" / "processed" / view / f"{split}_{eid}.h5"


def align_view(args, source: str, view: str) -> None:
    eid = args.eid
    out_root = args.out_root or args.data_root
    outs = [out_path(out_root, source, view, s, eid) for s in args.splits]
    if all(p.exists() for p in outs) and not args.overwrite:
        print(f"[{source}/{view}] already aligned under {outs[0].parent} (--overwrite to redo)")
        return
    names, pos, lik, speeds, times, info = load_view(args.mm_root, source, view, eid, args.likelihood_threshold)
    tmin, tmax = float(times[0]), float(times[-1])
    print(f"[{source}/{view}] {len(names)} keypoints, {len(times)} frames, times [{tmin:.3f}, {tmax:.3f}] s")

    if info is not None:
        fi, fl = info["frac_interp"], info["frac_long"]
        print(f"[{source}/{view}] likelihood < {args.likelihood_threshold}: {fi.mean():.2%} of keypoint-frames interpolated "
              f"(worst {names[int(fi.argmax())]} {fi.max():.2%}); {fl.mean():.2%} inside gaps > 0.25 s"
              + (f"; NEVER >= threshold, left raw: {[names[k] for k in info['never_good']]}" if info["never_good"] else ""))

    stats = None
    if "train" not in args.splits:      # train-split stats attrs (stored, not applied) come from the existing train file
        tr = out_path(out_root, source, view, "train", eid)
        if tr.exists():
            with h5py.File(tr, "r") as f:
                stats = {k: f.attrs[k] for k in ("pos_mean", "pos_std", "speed_mean", "speed_std") if k in f.attrs}
    for split in args.splits:
        neural = args.data_root / "neural" / "processed" / f"{split}_{eid}.h5"
        if not neural.exists():
            raise FileNotFoundError(f"{neural} not found: extract the neural data first")
        with h5py.File(neural, "r") as f:
            start, end = f["start"][:], f["end"][:]
            n_bins = int(f["spikes"].shape[1]) if "spikes" in f else N_BINS
        centers = bin_centers(start, end, n_bins)
        if centers.min() < tmin or centers.max() > tmax:
            raise ValueError(f"[{source}/{view}/{split}] bin centres [{centers.min():.3f}, {centers.max():.3f}] fall "
                             f"outside the frame times [{tmin:.3f}, {tmax:.3f}]: the neural rows must lie inside the video")
        idx, max_dt = nearest_frame(times, centers)
        p, l, v = pos[idx], lik[idx], speeds[idx]           # (n, n_bins, 2K), (n, n_bins, K), (n, n_bins, K)
        if split == "train":
            stats = dict(pos_mean=p.mean((0, 1)), pos_std=np.maximum(p.std((0, 1)), 1e-6),
                         speed_mean=v.mean((0, 1)), speed_std=np.maximum(v.std((0, 1)), 1e-6))
        zp = np.abs((p - stats["pos_mean"]) / stats["pos_std"]).max() if stats and "pos_mean" in stats else float("nan")
        zv = np.abs((v - stats["speed_mean"]) / stats["speed_std"]).max() if stats and "speed_mean" in stats else float("nan")
        out = out_path(out_root, source, view, split, eid)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".h5.tmp")
        with h5py.File(tmp, "w") as f:
            f.create_dataset("positions", data=p)
            f.create_dataset("likelihood", data=l)
            f.create_dataset("speeds", data=v)
            f.attrs["keypoints"] = json.dumps(names)
            f.attrs["source"], f.attrs["view"] = source, view
            f.attrs["clock"] = "leftCamera.times"
            f.attrs["xy_order"] = "interleaved: x_kp0, y_kp0, x_kp1, y_kp1, ..."
            if info is not None:
                f.attrs["likelihood_threshold"] = args.likelihood_threshold
                f.attrs["frac_interpolated"] = info["frac_interp"]
            for k, a in (stats or {}).items():
                f.attrs[k] = a
        tmp.replace(out)
        print(f"  [{split}] {len(start)} rows x {n_bins} bins -> positions {p.shape}, likelihood {l.shape}, "
              f"speeds {v.shape}; max |dt| = {max_dt * 1000:.2f} ms; max |z| pos {zp:.1f}, speed {zv:.1f}; wrote {out}")


def self_test() -> None:
    t = np.arange(0, 10, 1 / 60) + 0.003
    x = np.stack([2.0 * t, -3.0 * t], 1)                      # slopes 2 and -3 px/s
    y = np.stack([np.zeros_like(t), 4.0 * t], 1)              # slopes 0 and 4 px/s
    sp = speed_from_positions(x, y, t)
    assert np.allclose(sp[:, 0], 2.0) and np.allclose(sp[:, 1], 5.0), sp[:3]
    start, end = np.array([1.0, 5.0]), np.array([2.0, 6.0])
    c = bin_centers(start, end, 60)
    assert c.shape == (2, 60) and np.isclose(c[0, 0], 1.0 + 0.5 / 60) and np.isclose(c[1, -1], 6.0 - 0.5 / 60)
    idx, max_dt = nearest_frame(t, c)
    assert max_dt <= 0.5 / 60 + 1e-9, max_dt
    assert np.all(np.abs(t[idx] - c) <= 0.5 / 60 + 1e-9)
    names = keypoint_names(["a_x", "a_y", "a_likelihood", "a_x_ens_median", "b_x", "b_y", "c_x", "c_y", "c_likelihood"])
    assert names == ["a", "c"], names
    # clean_keypoints: a lik-0.05 teleport is replaced by the straight line, a short and a long gap are told apart
    t = np.arange(600) / 60.0
    x0 = (2.0 * t)[:, None]; y0 = np.zeros_like(x0); lk = np.ones_like(x0)
    xg = x0.copy(); xg[100:103] = 500.0; lk[100:103] = 0.05            # 3 frames, 50 ms
    xg[300:360] = -300.0; lk[300:360] = 0.1                            # 60 frames, 1 s
    xc, yc, info = clean_keypoints(xg, y0, lk, t, 0.7)
    assert np.allclose(xc, x0, atol=1e-9), np.abs(xc - x0).max()
    assert np.abs(speed_from_positions(xc, yc, t) - 2.0).max() < 1e-6      # speed spike gone
    assert np.isclose(info["frac_interp"][0], 63 / 600) and np.isclose(info["frac_long"][0], 60 / 600), info
    lk2 = np.ones_like(x0); lk2[:5] = 0.0; lk2[-5:] = 0.0                  # open ends hold the nearest good value
    xe, _, _ = clean_keypoints(x0, y0, lk2, t, 0.7)
    assert np.allclose(xe[:5], x0[5]) and np.allclose(xe[-5:], x0[-6])
    _, _, inf2 = clean_keypoints(x0, y0, np.zeros_like(lk), t, 0.7)       # never good -> left raw, reported
    assert inf2["never_good"] == [0]
    assert pqt_path(Path("/m"), "mm", "right", "e") == Path("/m/rightCamera.poses_mm/_ibl_rightCamera.mightyMouse.e.pqt")
    assert pqt_path(Path("/m"), "lp", "left", "e") == Path("/m/leftCamera.poses_lp/_ibl_leftCamera.lightningPose.e.pqt")
    print("self test ok")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eid")
    ap.add_argument("--source", choices=list(SOURCES), nargs="+", default=list(SOURCES))
    ap.add_argument("--views", nargs="+", default=list(VIEWS), help="camera slot names (default left right; any name works if your loader handles it)")
    ap.add_argument("--mm_root", type=Path, help="directory with {left,right}Camera.poses_{mm,lp}/ and timestamps/")
    ap.add_argument("--data_root", type=Path, help="data root with neural/processed/{split}_<eid>.h5 (read-only here)")
    ap.add_argument("--splits", nargs="+", choices=list(SPLITS), default=list(SPLITS))
    ap.add_argument("--likelihood_threshold", type=float, default=None,
                    help="treat likelihood < this as missing and linearly interpolate (0.7) before speed is computed; "
                         "default None = raw coordinates")
    ap.add_argument("--out_root", type=Path, default=None,
                    help="write video/{src}_keypoints/processed under THIS root instead of --data_root "
                         "(use it for the interpolated files; train with BRAINWIDE_DATA=<out_root>)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--self_test", action="store_true", help="run the synthetic checks and exit")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    if not (args.eid and args.mm_root and args.data_root):
        ap.error("--eid, --mm_root and --data_root are required")
    args.eid = args.eid.lower()
    for source in args.source:
        for view in args.views:
            align_view(args, source, view)


if __name__ == "__main__":
    sys.exit(main())
