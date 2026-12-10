"""Bin-align Lightning Pose keypoint SPEEDS (pose2visual brainwide pipeline) to the neural grid.

Input is the IBL-format per-camera ``.pqt`` that pose2visual's step 4 writes:

    <pqt_dir>/_ibl_<view>Camera.merged.<eid>.pqt   raw EKS ``<keypoint>_x`` / ``_y`` / ``_likelihood``
    <pqt_dir>/_ibl_<view>Camera.pca.<eid>.pqt      the same positions, interpolated + PCA-reprojected

``--xy_source`` picks where the keypoint positions come from: ``pca`` (default; the ``pca``
stage reprojects every body-part group back to pixel space, so these are denoised
positions, not component scores) or ``merged`` (the raw EKS posterior mean).  The tongue
flag always comes from ``merged``'s likelihoods.  Each keypoint is turned into a SPEED (px/s,
pose2visual's ``hypot(gradient(x, t), gradient(y, t))``) on its camera's own frame grid
BEFORE binning, then aligned on that camera's OWN IBL frame times
(``_ibl_<view>Camera.times.npy``), exactly like ``video_latents_<view>``.  These replace
the IBL-lightningPose ``left-paw`` / ``left-nose`` speeds (see ``constants.py``).

Two modes:

``--resolve``  (once, over the TRAIN sessions)  decide which keypoints each camera keeps
    and write ``litpose_keypoints.json`` (next to this file, read by ``src/constants.py``):
      1. pose2visual's confidence filter, reused as-is: its step-A json
         ``<names_dir>/<view>_<eid>.json`` lists the ``usable`` keypoints (masked fraction
         <= max_masked_frac).  Its thresholds MUST equal constants.LITPOSE_* or this raises.
      2. the side rule (``constants.litpose_side_ok``): wrist / digits keep only the
         camera's own side.
      3. intersection over the given sessions -> one fixed width per stream.

align (default)  one ``--eid``: bin-align every split of every active view and write
    ``<output_dir>/<view>/{split}_<eid>.h5`` (dataset ``keypoints``, shape
    ``(n_trials, n_bins, K + 1)``: the kept keypoints' speeds group-major, then ONE
    tongue-visibility column).  Speed columns are z-scored with TRAIN-split stats (same
    stats applied to val/test, stored in ``feat_mean`` / ``feat_std``); the tongue column is
    the raw 0/1 flag (any tongue keypoint with likelihood > threshold) and is left unscaled.
    Like ``align_keypoints.py`` this does NOT re-filter the neural h5: it is already trimmed
    to the video range, so trials outside a camera's times only trigger a warning.

--extras  (after a normal align, one ``--eid``)  APPEND two datasets to each existing
    ``<output_dir>/<view>/{split}_<eid>.h5``; ``keypoints`` is never touched:
      ``positions``   ``(n_trials, n_bins, 2K)``  x, y per kept keypoint (interleaved, the
                      ``LITPOSE_KEYPOINT_ORDER`` order), z-scored with TRAIN-split stats
                      (``pos_mean`` / ``pos_std`` attrs).  Same ``--xy_source`` as the speeds
                      (read back from the h5's ``xy_source`` attr; a mismatch raises).
      ``likelihood``  ``(n_trials, n_bins, K)``  each keypoint's ``_likelihood`` from the
                      ``merged`` pqt at the nearest frame, left raw in [0, 1].
    These feed the ``<group>-pos`` / ``<group>-conf`` streams (``train.sh --kp_pos / --kp_conf``).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from src.constants import (
    LITPOSE_GROUPS,
    LITPOSE_KEYPOINT_ORDER,
    LITPOSE_KEYPOINTS,
    LITPOSE_KEYPOINTS_JSON,
    LITPOSE_LAYOUT,
    LITPOSE_LIKELIHOOD_THRESHOLD,
    LITPOSE_MAX_MASKED_FRAC,
    LITPOSE_TONGUE,
    LITPOSE_TONGUE_KEYPOINTS,
    LITPOSE_VIEWS,
    litpose_group_of,
    litpose_side_ok,
)
from src.datasets.video.align_latents import (
    N_BINS,
    SPLITS,
    align_to_bins,
    local_camera_times,
    resolve_camera_times,
)
from src.datasets.video.camera_lag import camera_time_lag, describe as describe_lag


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Resolve / bin-align Lightning Pose keypoints.")
    p.add_argument("--resolve", action="store_true",
                   help="write litpose_keypoints.json from the step-A usable lists of --eids "
                        "(no alignment).  Pass the TRAIN sessions.")
    p.add_argument("--extras", action="store_true",
                   help="append the `positions` / `likelihood` datasets to the h5s a normal align "
                        "already wrote (needs --eid and the align-mode paths)")
    p.add_argument("--eid", type=str, help="align / --extras mode: IBL session id")
    p.add_argument("--eids", nargs="+", help="--resolve mode: session ids to intersect over")
    p.add_argument("--views", nargs="+", default=list(LITPOSE_VIEWS), choices=LITPOSE_VIEWS)
    p.add_argument("--names_dir", type=Path,
                   help="pose2visual <video_preds_dir>/encoding/keypoint_names "
                        "(files <view>_<eid>.json); --resolve only")
    p.add_argument("--pqt_dir", type=Path,
                   help="dir with _ibl_<view>Camera.{pca,merged}.<eid>.pqt; align only")
    p.add_argument("--raw_dir", type=Path, help="ONE alyx cache root for times.npy; align only")
    p.add_argument("--neural_dir", type=Path,
                   help="directory with <split>_<eid>.h5 (start/end); read-only here")
    p.add_argument("--output_dir", type=Path,
                   help="root for aligned keypoints; writes <view>/{split}_<eid>.h5")
    p.add_argument("--n_bins", type=int, default=None,
                   help="bins per trial; default = the neural spike-grid bin count")
    p.add_argument("--xy_source", choices=("pca", "merged"), default="pca",
                   help="pqt stage the keypoint x/y come from: 'pca' (interpolated + PCA-reprojected, "
                        "default) or 'merged' (raw EKS); align only.  Recorded in each h5's attrs.")
    p.add_argument("--times_lag", nargs="+", type=float, default=None,
                   help="override camera_time_lag.json: one value per view (or one for all)")
    return p.parse_args()


# ---------------------------------------------------------------------------
# --resolve
# ---------------------------------------------------------------------------

def resolve(eids: list[str], views: list[str], names_dir: Path) -> dict[str, dict[str, list[str]]]:
    """``{view: {group: [kp, ...], "tongue": [...]}}`` from pose2visual's step-A jsons."""
    out: dict[str, dict[str, list[str]]] = {}
    for view in views:
        usable: set[str] | None = None
        for eid in eids:
            path = names_dir / f"{view}_{eid}.json"
            with open(path) as f:
                info = json.load(f)
            for key, want in (("likelihood_threshold", LITPOSE_LIKELIHOOD_THRESHOLD),
                              ("max_masked_frac", LITPOSE_MAX_MASKED_FRAC)):
                if abs(float(info[key]) - want) > 1e-9:
                    raise ValueError(f"{path.name}: {key}={info[key]} but constants has {want}; "
                                     f"rerun pose2visual step 3 or change the constant.")
            missing = [k for k in LITPOSE_TONGUE_KEYPOINTS if k not in info["keypoints"]]
            if missing:
                raise KeyError(f"{path.name}: tongue keypoints missing: {missing}")
            s = set(info["usable"])
            usable = s if usable is None else usable & s
            print(f"  [{view}] {eid}: {len(s)} usable")
        assert usable is not None
        kept = [k for k in LITPOSE_KEYPOINTS
                if k in usable and litpose_group_of(k) is not None and litpose_side_ok(view, k)]
        groups: dict[str, list[str]] = {}
        for g in LITPOSE_GROUPS:
            members = [k for k in kept if litpose_group_of(k) == g]
            if members:
                groups[g] = members
        groups[LITPOSE_TONGUE] = list(LITPOSE_TONGUE_KEYPOINTS)
        out[view] = groups
        dropped = [k for k in LITPOSE_KEYPOINTS if k not in kept]
        print(f"[{view}] kept {len(kept)}: " + ", ".join(f"{g}={len(m)}" for g, m in groups.items()
                                                         if g != LITPOSE_TONGUE))
        print(f"[{view}] dropped {len(dropped)}: {dropped}")
    return out


# ---------------------------------------------------------------------------
# align
# ---------------------------------------------------------------------------

def speed_from_positions(x: np.ndarray, y: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Keypoint speed in px/s; same definition as pose2visual's ``speed_from_positions``."""
    return np.hypot(np.gradient(x, times), np.gradient(y, times))


def read_positions(pqt_dir: Path, view: str, eid: str, n_frames: int,
                   xy_source: str = "pca") -> tuple[np.ndarray, pd.DataFrame]:
    """``((N_frames, 2K) x/y interleaved per kept keypoint, merged pqt)``.

    Positions come from the ``xy_source`` pqt (``pca`` or ``merged``); the ``merged`` frame is
    returned too because the tongue flag and the likelihoods always come from it."""
    merged = pd.read_parquet(pqt_dir / f"_ibl_{view}Camera.merged.{eid}.pqt")
    src = merged if xy_source == "merged" else pd.read_parquet(
        pqt_dir / f"_ibl_{view}Camera.{xy_source}.{eid}.pqt")
    cols = [f"{kp}_{axis}" for kp in LITPOSE_KEYPOINT_ORDER[view] for axis in ("x", "y")]
    missing = [c for c in cols if c not in src.columns]
    if missing:
        raise KeyError(f"[{view}] {xy_source} pqt for {eid} lacks {len(missing)} expected columns "
                       f"(first: {missing[:3]}) -- re-run --resolve with this session set?")
    xy = src[cols].to_numpy(dtype=np.float64)
    if np.isnan(xy).any():   # pca interpolates masked frames and raw EKS has no NaN; belt and braces
        xy = pd.DataFrame(xy).ffill().bfill().fillna(0.0).to_numpy(dtype=np.float64)
    if len(xy) != n_frames:
        raise ValueError(f"[{view}] {xy_source} pqt has {len(xy)} frames, camera times {n_frames}")
    return xy, merged


def read_frames(pqt_dir: Path, view: str, eid: str, frame_times: np.ndarray,
                xy_source: str = "pca") -> np.ndarray:
    """``(N_frames, K + 1)``: kept keypoints' speeds group-major, then tongue visibility.

    Positions come from the ``xy_source`` pqt (``pca`` or ``merged``); the tongue flag always
    from ``merged``.  ``frame_times`` are the camera's raw frame times (a constant lag does not
    change a gradient, so the lag-corrected times work too)."""
    xy, merged = read_positions(pqt_dir, view, eid, len(frame_times), xy_source)
    if np.any(np.diff(frame_times) <= 0):
        raise ValueError(f"[{view}] camera frame times are not strictly increasing; "
                         f"a speed (a gradient over time) is undefined there")
    spd = np.stack([speed_from_positions(xy[:, 2 * i], xy[:, 2 * i + 1], frame_times)
                    for i in range(xy.shape[1] // 2)], axis=1).astype(np.float32)

    lik = np.stack([merged[f"{kp}_likelihood"].to_numpy(dtype=np.float64)
                    for kp in LITPOSE_TONGUE_KEYPOINTS])
    # same rule as pose2visual's visibility_from_likelihood: any keypoint strictly above the
    # threshold; NaN never counts as visible.
    vis = np.any(lik > LITPOSE_LIKELIHOOD_THRESHOLD, axis=0).astype(np.float32)
    if len(vis) != len(xy):
        raise ValueError(f"[{view}] {xy_source} pqt has {len(xy)} frames, merged pqt {len(vis)}")
    return np.concatenate([spd, vis[:, None]], axis=1)


def view_frame_times(args: argparse.Namespace, views: list[str]) -> dict[str, np.ndarray]:
    """``{view: lag-corrected camera frame times}``; a view without camera times is skipped."""
    from one.api import ONE

    _one: list = []

    def one_lazy():
        if not _one:   # alyx is unreachable on compute nodes; only built if times.npy is not cached
            _one.append(ONE(base_url="https://openalyx.internationalbrainlab.org",
                            username="intbrainlab", password="international",
                            silent=True, cache_dir=str(args.raw_dir)))
        return _one[0]

    print(f"[lag] {describe_lag(args.eid)}")
    if args.times_lag is None:
        lags = {v: camera_time_lag(args.eid, v) for v in views}
    elif len(args.times_lag) == 1:
        lags = {v: float(args.times_lag[0]) for v in views}
    elif len(args.times_lag) == len(views):
        lags = dict(zip(views, map(float, args.times_lag)))
    else:
        raise ValueError(f"--times_lag needs 1 value or one per view ({len(views)})")

    out: dict[str, np.ndarray] = {}
    for view in views:
        times_path = local_camera_times(args.eid, args.raw_dir, view, args.neural_dir)
        if times_path is None:
            times_path = resolve_camera_times(args.eid, args.raw_dir, view, one_lazy())
        if times_path is None:
            print(f"[{view}] SKIP: no camera times")
            continue
        out[view] = np.load(times_path) - lags[view]
    return out


def active_views(args: argparse.Namespace) -> list[str]:
    views = [v for v in args.views if v in LITPOSE_LAYOUT]
    skipped = [v for v in args.views if v not in LITPOSE_LAYOUT]
    if skipped:
        print(f"[skip] views without a resolved layout: {skipped}")
    if not views:
        raise SystemExit(f"nothing to align: no layout in {LITPOSE_KEYPOINTS_JSON} "
                         f"-- run with --resolve first.")
    return views


def align(args: argparse.Namespace) -> None:
    views = active_views(args)
    all_times = view_frame_times(args, views)

    for view in views:
        if view not in all_times:
            continue
        frame_times = all_times[view]
        frames = read_frames(args.pqt_dir, view, args.eid, frame_times, args.xy_source)
        n_pos = frames.shape[1] - 1
        print(f"[{view}] xy_source={args.xy_source}  K={n_pos} kp speeds + tongue  frames={len(frames)}  "
              f"times=[{frame_times.min():.3f}, {frame_times.max():.3f}]")

        aligned: dict[str, np.ndarray] = {}
        for split in SPLITS:
            neural_h5 = args.neural_dir / f"{split}_{args.eid}.h5"
            if not neural_h5.exists():
                print(f"[{view}/{split}] skip: {neural_h5} not found")
                continue
            with h5py.File(neural_h5, "r") as f:
                start, end = f["start"][:], f["end"][:]
                n_bins = args.n_bins if args.n_bins is not None else (
                    f["spikes"].shape[1] if "spikes" in f else N_BINS)
            outside = int(((start < frame_times.min()) | (end > frame_times.max())).sum())
            if outside:
                print(f"[{view}/{split}] WARNING: {outside}/{len(start)} trials extend past the "
                      f"camera's frame times (nearest-frame clamps to the edge)")
            z, max_dt = align_to_bins(start, end, frame_times, frames, n_bins)
            aligned[split] = z
            print(f"[{view}/{split}] {len(start)} trials -> {z.shape}  max dt = {max_dt * 1000:.2f} ms")
        if "train" not in aligned:
            raise FileNotFoundError(f"[{view}] no train split to fit normalization stats.")

        flat = aligned["train"].reshape(-1, aligned["train"].shape[-1])
        mean = np.zeros(flat.shape[1], dtype=np.float32)
        std = np.ones(flat.shape[1], dtype=np.float32)
        mean[:n_pos] = flat[:, :n_pos].mean(axis=0)
        std[:n_pos] = flat[:, :n_pos].std(axis=0)
        std[:n_pos][std[:n_pos] < 1e-6] = 1.0     # tongue column keeps mean 0 / std 1
        for split, z in aligned.items():
            zc = ((z - mean) / std).astype(np.float32)
            h5_path = args.output_dir / view / f"{split}_{args.eid}.h5"
            h5_path.parent.mkdir(parents=True, exist_ok=True)
            with h5py.File(h5_path, "w") as f:
                f.create_dataset("keypoints", data=zc)
                f.attrs["feat_mean"] = mean
                f.attrs["feat_std"] = std
                f.attrs["xy_source"] = args.xy_source
                f.attrs["keypoints"] = np.asarray(LITPOSE_KEYPOINT_ORDER[view] + [LITPOSE_TONGUE],
                                                  dtype="S")
            print(f"[{view}/{split}] wrote {zc.shape} -> {h5_path}")


def align_extras(args: argparse.Namespace) -> None:
    """Append ``positions`` and ``likelihood`` to the per-view h5s ``align`` wrote."""
    views = active_views(args)
    all_times = view_frame_times(args, views)

    for view in views:
        if view not in all_times:
            continue
        frame_times = all_times[view]
        xy, merged = read_positions(args.pqt_dir, view, args.eid, len(frame_times), args.xy_source)
        kps = LITPOSE_KEYPOINT_ORDER[view]
        lik_cols = [f"{kp}_likelihood" for kp in kps]
        missing = [c for c in lik_cols if c not in merged.columns]
        if missing:
            raise KeyError(f"[{view}] merged pqt for {args.eid} lacks {len(missing)} likelihood "
                           f"columns (first: {missing[:3]})")
        lik = merged[lik_cols].to_numpy(dtype=np.float32)
        if np.isnan(lik).any():   # NaN likelihood = no confidence
            lik = np.nan_to_num(lik, nan=0.0)
        frames = np.concatenate([xy.astype(np.float32), lik], axis=1)     # (N, 2K + K)
        n_xy = xy.shape[1]
        print(f"[{view}] xy_source={args.xy_source}  K={len(kps)} keypoints  frames={len(frames)}")

        aligned: dict[str, np.ndarray] = {}
        for split in SPLITS:
            h5_path = args.output_dir / view / f"{split}_{args.eid}.h5"
            neural_h5 = args.neural_dir / f"{split}_{args.eid}.h5"
            if not (h5_path.exists() and neural_h5.exists()):
                print(f"[{view}/{split}] skip: {h5_path if not h5_path.exists() else neural_h5} not found")
                continue
            with h5py.File(h5_path, "r") as f:
                src = f.attrs.get("xy_source", None)
                src = src.decode() if isinstance(src, bytes) else src
                n_rows, n_bins, n_cols = f["keypoints"].shape
            if src != args.xy_source:
                raise ValueError(f"{h5_path} holds speeds from xy_source={src!r} but --xy_source is "
                                 f"{args.xy_source!r}; positions must match the speeds.")
            if n_cols != len(kps) + 1:
                raise ValueError(f"{h5_path} has {n_cols} columns but the resolved layout expects "
                                 f"{len(kps) + 1} -- layout changed since align?")
            with h5py.File(neural_h5, "r") as f:
                start, end = f["start"][:], f["end"][:]
            if len(start) != n_rows:
                raise ValueError(f"{h5_path} has {n_rows} rows but {neural_h5} has {len(start)}; "
                                 f"re-run the normal align first.")
            z, max_dt = align_to_bins(start, end, frame_times, frames, n_bins)
            aligned[split] = z
            print(f"[{view}/{split}] {len(start)} trials -> {z.shape}  max dt = {max_dt * 1000:.2f} ms")
        if "train" not in aligned:
            raise FileNotFoundError(f"[{view}] no train split to fit normalization stats.")

        flat = aligned["train"][..., :n_xy].reshape(-1, n_xy)
        mean = flat.mean(axis=0).astype(np.float32)
        std = flat.std(axis=0).astype(np.float32)
        std[std < 1e-6] = 1.0
        for split, z in aligned.items():
            pos = ((z[..., :n_xy] - mean) / std).astype(np.float32)
            conf = z[..., n_xy:].astype(np.float32)
            h5_path = args.output_dir / view / f"{split}_{args.eid}.h5"
            with h5py.File(h5_path, "a") as f:
                for name, data in (("positions", pos), ("likelihood", conf)):
                    if name in f:
                        del f[name]
                    f.create_dataset(name, data=data)
                f.attrs["pos_mean"] = mean
                f.attrs["pos_std"] = std
            print(f"[{view}/{split}] appended positions {pos.shape}, likelihood {conf.shape} -> {h5_path}")


def main() -> None:
    args = parse_args()
    if args.resolve:
        if not (args.eids and args.names_dir):
            raise SystemExit("--resolve needs --eids and --names_dir")
        layout = resolve(args.eids, args.views, args.names_dir)
        LITPOSE_KEYPOINTS_JSON.write_text(json.dumps(layout, indent=1) + "\n")
        print(f"wrote {LITPOSE_KEYPOINTS_JSON} -- commit it, then align each session.")
        return
    missing = [n for n in ("eid", "pqt_dir", "raw_dir", "neural_dir", "output_dir")
               if getattr(args, n) is None]
    if missing:
        raise SystemExit(f"align mode needs --{', --'.join(missing)}")
    (align_extras if args.extras else align)(args)


if __name__ == "__main__":
    main()
