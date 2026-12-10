"""Bin-align Cheese3D facial keypoints to the neural time grid (per eid, view).

Cheese3D keypoints are per-video-frame (x, y) pixel coordinates from an Ensemble
Kalman Smoother, stored as DeepLabCut-style multi-index CSVs:
``<keypoints_dir>/<view>/_iblrig_<view>Camera.<eid>_eks.csv``.  They are treated
exactly like ``video_latents`` — one token per time step — but loaded from their
own h5 (``video/cheese3d_keypoints/processed/<view>/{split}_<eid>.h5``, dataset
``keypoints``) instead of an AE.

``--coords`` selects which CSV columns are the keypoint position: ``ens_median``
(default) uses the per-frame **ensemble** estimate (``x_/y_ens_median`` — the
ensemble's central value, the median over the ensemble of trackers) rather than
``posterior`` (the EKS-smoothed ``x``/``y`` posterior).  Both views default to the
ensemble estimate.

BOTH ``left`` and ``right`` views are aligned by default.  The right-camera
keypoints live in the RIGHT image's pixel space but on the LEFT camera's 60 Hz
time grid (same frame count as left), so they are aligned against
``leftCamera.times`` — see ``_TIMES_VIEW_FOR_KP``.

For each requested view and split (train/val/test):
  1. Read the kept keypoints' (x, y) for every frame -> ``(N_frames, 2*K)``.
  2. Resolve that camera's IBL frame-times npy via ONE and bin-align the frames
     to each surviving trial's spike grid (nearest-frame at bin centers), reusing
     ``align_latents.align_to_bins``.
  3. Z-score every column with **train-split** statistics (pixel coords are large
     and would otherwise dominate the embedder); the same stats are applied to
     val/test and stored in the h5 attrs (``feat_mean`` / ``feat_std``).

Unlike ``align_latents.py`` this does NOT re-filter the neural h5: the neural h5
is assumed already trimmed to the common video range (left video was part of that
filter), so every surviving trial lies inside the left camera's frame-times.

ONLY the LEFT camera is wired up by default.  The right-camera Cheese3D CSVs live
on the LEFT camera's 60 Hz grid (not the native 150 Hz right grid the video
latents use), so they cannot reuse the right camera's times and are excluded until
that mapping is verified.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np

from src.datasets.video.camera_lag import camera_time_lag, describe as describe_lag
import pandas as pd
from one.api import ONE

from src.constants import CHEESE3D_KEYPOINTS
from src.datasets.video.align_latents import (
    SPLITS,
    N_BINS,
    _TIMES_DATASET_FOR_VIEW,
    align_to_bins,
)


# Kept keypoints per view come from constants.CHEESE3D_KEYPOINTS — the single
# source of truth shared with the dataset loader, so the column order written here
# matches the (view, column) slicing in KEYPOINT_MOD_SOURCE.  The order fixes the
# (x, y) column layout in the emitted (n_trials, n_bins, 2*K) "keypoints" array.
KEPT_KEYPOINTS_FOR_VIEW = CHEESE3D_KEYPOINTS

# IBL camera name per view (matches the CSV filename _iblrig_<cam>.<eid>_eks.csv).
_CAMERA_FOR_VIEW = {"left": "leftCamera", "right": "rightCamera"}

# Which camera's frame-times each view's keypoints are sampled on.  Right-camera
# keypoints share the LEFT camera's 60 Hz grid (same frame count as left), so both
# views resolve leftCamera.times.
_TIMES_VIEW_FOR_KP = {"left": "left", "right": "left"}

# CSV (x, y) column pair per --coords choice.  ``ens_median`` = the ensemble's
# central estimate; ``posterior`` = the EKS-smoothed posterior.
_COORD_FIELDS = {
    "ens_median": ("x_ens_median", "y_ens_median"),
    "posterior":  ("x", "y"),
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Bin-align Cheese3D keypoints per (eid, view).")
    p.add_argument("--eid", type=str, required=True)
    p.add_argument("--keypoints_dir", type=Path, required=True,
                   help="root containing per-view CSVs: <view>/_iblrig_<cam>.<eid>_eks.csv")
    p.add_argument("--raw_dir", type=Path, required=True,
                   help="ONE alyx cache root for the raw times.npy (e.g. <data_path>/video/raw)")
    p.add_argument("--neural_dir", type=Path, required=True,
                   help="directory containing <split>_<eid>.h5 (with start/end keys); "
                        "read-only here (not re-filtered)")
    p.add_argument("--output_dir", type=Path, required=True,
                   help="root for aligned keypoints; writes <view>/{split}_<eid>.h5")
    p.add_argument("--views", nargs="+", default=["left", "right"], choices=list(KEPT_KEYPOINTS_FOR_VIEW),
                   help="views to align (default: left right)")
    p.add_argument("--coords", type=str, default="ens_median", choices=list(_COORD_FIELDS),
                   help="CSV columns to use as the keypoint position: 'ens_median' (default, the "
                        "ensemble central estimate) or 'posterior' (the EKS-smoothed x/y).")
    p.add_argument("--n_bins", type=int, default=None,
                   help="bins per trial; default = the neural spike-grid bin count "
                        "(spikes.shape[1]) so keypoints align bin-for-bin with spikes.")
    p.add_argument("--times_lag", nargs="+", type=float, default=None,
                   help="OVERRIDE the per-session lag from camera_time_lag.json: one value "
                        "per view in --views order (or a single value for all), in seconds. "
                        "Applied as frame_times -= lag.  Omit to use the registry (0 for any "
                        "session not listed there).")
    return p.parse_args()


def _apply_camera_lag(eid: str, view: str, frame_times: np.ndarray,
                      override: dict[str, float] | None) -> np.ndarray:
    """Correct ``frame_times`` for a known camera-clock offset.

    Keyed on the camera whose times these actually are (``_TIMES_VIEW_FOR_KP[view]``)
    -- right-camera keypoints are sampled on leftCamera.times, so they take the LEFT
    lag, not the right one."""
    tview = _TIMES_VIEW_FOR_KP[view]
    lag = (override or {}).get(view)
    if lag is None:
        lag = camera_time_lag(eid, tview)
    if lag:
        print(f"  [{view}] times are {tview}Camera's; applying lag {lag:+.3f}s "
              f"(frame_times -= {lag:.3f})")
    return frame_times - float(lag)


def resolve_camera_times(eid: str, view: str, one: ONE) -> Path | None:
    """Return the cached times.npy path for ``(eid, view)`` via ONE, or None.

    Resolves the camera whose frame-times the view's keypoints are sampled on
    (``_TIMES_VIEW_FOR_KP``): both left and right keypoints use leftCamera.times."""
    dataset = _TIMES_DATASET_FOR_VIEW[_TIMES_VIEW_FOR_KP[view]]
    try:
        return Path(one.load_dataset(eid, dataset, download_only=True))
    except Exception as e:  # noqa: BLE001
        print(f"  [{view}] {dataset} unavailable for {eid}: {e}")
        return None


def read_keypoints_csv(csv_path: Path, keypoints: list[str],
                       coord_fields: tuple[str, str] = ("x_ens_median", "y_ens_median")) -> np.ndarray:
    """Return ``(N_frames, 2*K)`` of (x, y) for ``keypoints`` in order.

    ``coord_fields`` is the (x, y) CSV column pair (default the ensemble estimate
    ``x_/y_ens_median``).  The CSV has a DLC multi-index header (rows: scorer,
    bodyparts, coords) with a frame-index column 0.  NaNs (rare; low-confidence
    frames) are forward/back filled per column then zero-filled, so every frame has
    a usable coordinate.
    """
    df = pd.read_csv(csv_path, header=[1, 2], index_col=0)
    df.columns = pd.MultiIndex.from_tuples([(bp, co) for bp, co in df.columns])
    present = {c[0] for c in df.columns}
    missing = [k for k in keypoints if k not in present]
    if missing:
        raise KeyError(f"{csv_path.name} missing keypoints: {missing}")
    cols = [(kp, axis) for kp in keypoints for axis in coord_fields]
    arr = df.loc[:, cols].to_numpy(dtype=np.float32)
    if np.isnan(arr).any():
        filled = pd.DataFrame(arr).ffill().bfill().fillna(0.0).to_numpy(dtype=np.float32)
        arr = filled
    return arr


def main() -> None:
    args = parse_args()

    one = ONE(
        base_url="https://openalyx.internationalbrainlab.org",
        username="intbrainlab",
        password="international",
        silent=True,
        cache_dir=str(args.raw_dir),
    )

    print(f"[lag] {describe_lag(args.eid)}")
    if args.times_lag is None:
        lag_override = None
    elif len(args.times_lag) == 1:
        lag_override = {v: float(args.times_lag[0]) for v in args.views}
    elif len(args.times_lag) == len(args.views):
        lag_override = dict(zip(args.views, map(float, args.times_lag)))
    else:
        raise ValueError(f"--times_lag needs 1 value or one per view ({len(args.views)}), "
                         f"got {len(args.times_lag)}")

    # Load per-view (raw frame keypoints, frame_times); skip views missing either.
    available: list[tuple[str, np.ndarray, np.ndarray]] = []
    for view in args.views:
        cam = _CAMERA_FOR_VIEW[view]
        csv_path = args.keypoints_dir / view / f"_iblrig_{cam}.{args.eid}_eks.csv"
        if not csv_path.exists():
            print(f"[{view}] SKIP: no keypoints CSV at {csv_path}", flush=True)
            continue
        times_path = resolve_camera_times(args.eid, view, one)
        if times_path is None:
            continue
        frame_kp = read_keypoints_csv(csv_path, KEPT_KEYPOINTS_FOR_VIEW[view],
                                      coord_fields=_COORD_FIELDS[args.coords])
        frame_times = np.load(times_path)
        frame_times = _apply_camera_lag(args.eid, view, frame_times, lag_override)
        if frame_kp.shape[0] != frame_times.shape[0]:
            raise ValueError(
                f"[{view}] frame-count mismatch: keypoints {frame_kp.shape[0]} vs "
                f"times {frame_times.shape[0]}"
            )
        print(f"[{view}] csv={csv_path.name}  coords={args.coords}  "
              f"times={_TIMES_VIEW_FOR_KP[view]}Camera  K={frame_kp.shape[1] // 2} kp  "
              f"frames={frame_kp.shape[0]}  times range=[{frame_times.min():.3f}, "
              f"{frame_times.max():.3f}]")
        available.append((view, frame_kp, frame_times))

    if not available:
        raise FileNotFoundError("no view had both a keypoints CSV and a camera-times file.")

    for view, frame_kp, frame_times in available:
        # Pass 1: bin-align every split (no normalization yet).
        aligned: dict[str, np.ndarray] = {}
        for split in SPLITS:
            neural_h5 = args.neural_dir / f"{split}_{args.eid}.h5"
            if not neural_h5.exists():
                print(f"[{view}/{split}] skip: {neural_h5} not found")
                continue
            with h5py.File(neural_h5, "r") as f:
                start = f["start"][:]
                end = f["end"][:]
                n_bins = args.n_bins if args.n_bins is not None else (
                    f["spikes"].shape[1] if "spikes" in f else N_BINS)
            z, max_dt = align_to_bins(start, end, frame_times, frame_kp, n_bins)
            aligned[split] = z
            print(f"[{view}/{split}] {len(start)} trials -> {z.shape}  "
                  f"max Δt = {max_dt * 1000:.2f} ms")

        if "train" not in aligned:
            raise FileNotFoundError(f"[{view}] no train split to fit normalization stats.")

        # Pass 2: z-score with train stats; apply to every split; write h5.
        flat = aligned["train"].reshape(-1, aligned["train"].shape[-1])
        feat_mean = flat.mean(axis=0).astype(np.float32)
        feat_std = flat.std(axis=0).astype(np.float32)
        feat_std[feat_std < 1e-6] = 1.0
        for split, z in aligned.items():
            zc = ((z - feat_mean) / feat_std).astype(np.float32)
            h5_path = args.output_dir / view / f"{split}_{args.eid}.h5"
            h5_path.parent.mkdir(parents=True, exist_ok=True)
            with h5py.File(h5_path, "w") as f:
                f.create_dataset("keypoints", data=zc)
                f.attrs["feat_mean"] = feat_mean
                f.attrs["feat_std"] = feat_std
                f.attrs["keypoints"] = np.asarray(KEPT_KEYPOINTS_FOR_VIEW[view], dtype="S")
            print(f"[{view}/{split}] z-scored {zc.shape} -> wrote {h5_path}")


if __name__ == "__main__":
    main()
