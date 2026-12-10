"""Align per-frame ResNet-AE latents to the per-trial time grid.

For each requested view, resolves the IBL frame-times npy for ``--eid`` via
ONE (the alyx cache lives under ``--raw_dir``; populated by
``extract_frames.py``).  For each view that has both a per-frame npy under
``--latents_dir`` and a resolvable times.npy, and for each split (train/val/test):
  1. Read ``[start, end]`` per trial from ``<neural_dir>/{split}_{eid}.h5``.
  2. Drop trials whose ``[start, end]`` falls outside the common time range
     of every available view's frame-times (``[max view_mins, min view_maxs]``).
     The neural h5 is rewritten in place (atomic temp + rename) so per-trial
     datasets stay index-aligned with the latents emitted below.
  3. Split each surviving trial into ``n_bins`` bins (default: the neural
     spike-grid bin count read from ``spikes.shape[1]`` so video lines up
     bin-for-bin with spikes; override with ``--n_bins``) and look up the
     nearest-time frame from the camera-times array, grabbing the matching
     row from the per-frame npy. Yields ``(n_trials, n_bins, D)`` of raw
     per-bin AE latents.
  4. Write ``latents`` of shape ``(n_trials, n_bins, D)`` into
     ``<output_dir>/<view>/{split}_{eid}.h5`` — the same key/path
     ``src.data.dataset.BaseDataset`` reads. Existing ``latents`` is overwritten.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np
from one.api import ONE

from src.datasets.video.crop_high_variance import DERIVED_VIEW_SOURCE, source_view
from src.datasets.video.camera_lag import camera_time_lag, describe as describe_lag


SPLITS = ("train", "val", "test")
# Fallback only. The real per-split bin count is derived from the neural h5's spike
# grid (spikes.shape[1]) so video latents stay bin-for-bin aligned with spikes; this
# constant is used solely when that h5 has no "spikes" dataset.
N_BINS = 60

# IBL ONE times.npy dataset name per brainwide view (kept in sync with extract_frames.py).
_TIMES_DATASET_FOR_VIEW = {
    "left":  "alf/_ibl_leftCamera.times.npy",
    "right": "alf/_ibl_rightCamera.times.npy",
    "back":  "alf/_ibl_bodyCamera.times.npy",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Bin-align raw AE latents per (eid, view).")
    p.add_argument("--eid", type=str, required=True)
    p.add_argument("--latents_dir", type=Path, required=True,
                   help="root containing per-view npy: <view>/<eid>.npy")
    p.add_argument("--raw_dir", type=Path, required=True,
                   help="ONE alyx cache root for the raw times.npy (e.g. <data_path>/video/raw)")
    p.add_argument("--neural_dir", type=Path, required=True,
                   help="directory containing <split>_<eid>.h5 (with start/end keys)")
    p.add_argument("--output_dir", type=Path, required=True,
                   help="root for aligned latents; writes <view>/{split}_<eid>.h5")
    p.add_argument("--times_lag", nargs="+", type=float, default=None,
                   help="OVERRIDE the per-session lag from camera_time_lag.json: one value "
                        "per view in --views order (or a single value for every view), in "
                        "seconds.  A positive lag means the frame stamped t in times.npy "
                        "actually shows session time t - lag, so the correction applied is "
                        "frame_times -= lag.  Omit this and the registry is used, which is "
                        "0 for every session not listed there.")
    p.add_argument("--views", nargs="+", default=["left", "right"],
                   choices=["left", "right", "back", *DERIVED_VIEW_SOURCE],
                   help="views to align (default: left right); derived views like 'back-cropp' "
                        "align against their source camera's frame-times")
    p.add_argument("--n_bins", type=int, default=None,
                   help="bins per trial; default = the neural spike-grid bin count read "
                        "from <neural_dir>/<split>_<eid>.h5 (spikes.shape[1]), so latents "
                        "align bin-for-bin with spikes. Pass an int only to override.")
    return p.parse_args()


def local_camera_times(eid: str, cache_dir: Path, view: str, neural_dir: Path) -> Path | None:
    """Find an already-downloaded times.npy without touching alyx.

    The ONE cache lays sessions out as <lab>/Subjects/<subject>/<date>/<number>/, and
    the neural h5 records lab + subject in its metadata attrs, so the session dir can
    be resolved offline.  Returns None if it is not on disk, in which case the caller
    falls back to ONE."""
    dataset = _TIMES_DATASET_FOR_VIEW[source_view(view)]
    for split in SPLITS:
        h5 = neural_dir / f"{split}_{eid}.h5"
        if not h5.exists():
            continue
        with h5py.File(h5, "r") as f:
            attrs = dict(f["metadata"].attrs)
        lab, subject = attrs.get("lab"), attrs.get("subject")
        if not lab or not subject:
            return None
        for sess in sorted((cache_dir / str(lab) / "Subjects" / str(subject)).glob("*/*")):
            if (sess / dataset).exists():
                return sess / dataset
        return None
    return None


def resolve_camera_times(eid: str, cache_dir: Path, view: str, one: ONE) -> Path | None:
    """Return the cached times.npy path for ``(eid, view)`` via ONE, or None
    if the dataset is unavailable on alyx.  ``download_only=True`` skips
    re-download when the file is already in ``cache_dir`` (placed there by
    ``extract_frames.py``)."""
    # Derived views (e.g. back-cropp) share the source camera's frame-times.
    dataset = _TIMES_DATASET_FOR_VIEW[source_view(view)]
    try:
        path = one.load_dataset(eid, dataset, download_only=True)
    except Exception as e:
        print(f"  [{view}] {dataset} unavailable for {eid}: {e}")
        return None
    return Path(path)


def align_to_bins(
    start: np.ndarray,          # (n_trials,)
    end: np.ndarray,            # (n_trials,)
    frame_times: np.ndarray,    # (N_frames,)
    frame_latents: np.ndarray,  # (N_frames, D)
    n_bins: int,
) -> tuple[np.ndarray, float]:
    """Return ``(n_trials, n_bins, D)`` of nearest-frame latents at bin centers."""
    bin_offsets = (np.arange(n_bins) + 0.5) / n_bins                  # (n_bins,)
    durations = (end - start)[:, None]                                # (n_trials, 1)
    bin_centers = start[:, None] + bin_offsets[None, :] * durations   # (n_trials, n_bins)
    flat = bin_centers.ravel()

    idx_right = np.searchsorted(frame_times, flat, side="left")
    idx_left = np.clip(idx_right - 1, 0, len(frame_times) - 1)
    idx_right = np.clip(idx_right, 0, len(frame_times) - 1)
    d_left = np.abs(frame_times[idx_left] - flat)
    d_right = np.abs(frame_times[idx_right] - flat)
    nearest = np.where(d_left <= d_right, idx_left, idx_right)

    z = frame_latents[nearest].reshape(len(start), n_bins, -1).astype(np.float32)
    max_dt = float(np.max(np.minimum(d_left, d_right)))
    return z, max_dt


def write_latents(h5_path: Path, latents: np.ndarray) -> None:
    h5_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(h5_path, "a") as f:
        if "latents" in f:
            del f["latents"]
        f.create_dataset("latents", data=latents)


def filter_neural_h5(h5_path: Path, mask: np.ndarray) -> None:
    """Rewrite ``h5_path`` keeping only trials where ``mask`` is True.

    Every top-level dataset in the schema (spikes, behaviors, start, end,
    is_trial, gap_id, trial_index) is per-row along axis 0 and is filtered
    generically; the ``metadata`` group is per-neuron and is copied untouched --
    both its attrs AND its datasets (cluster_xyz / cluster_merfish /
    cluster_ephys / cluster_waveform, written by the enrichment passes).  Writes
    to a temp file and renames atomically so a crash mid-write doesn't leave a
    half-filtered h5 in place.
    """
    tmp = h5_path.with_suffix(".h5.tmp")
    with h5py.File(h5_path, "r") as src, h5py.File(tmp, "w") as dst:
        for name, obj in src.items():
            if isinstance(obj, h5py.Group):
                grp = dst.create_group(name)
                for k, v in obj.attrs.items():
                    grp.attrs[k] = v
                # Copy the group's datasets verbatim.  Dropping them here used to
                # silently wipe the precomputed per-neuron atlas features whenever
                # any row was filtered out.
                for k, v in obj.items():
                    grp.create_dataset(k, data=v[:])
            else:
                dst.create_dataset(name, data=obj[:][mask])
    tmp.replace(h5_path)


def process_view_split(
    view: str,
    eid: str,
    split: str,
    frame_latents: np.ndarray,
    frame_times: np.ndarray,
    start: np.ndarray,
    end: np.ndarray,
    output_dir: Path,
    n_bins: int,
) -> None:
    z, max_dt = align_to_bins(start, end, frame_times, frame_latents, n_bins)
    h5_path = output_dir / view / f"{split}_{eid}.h5"
    write_latents(h5_path, z)
    print(
        f"  [{view}/{split}] {len(start)} trials -> {z.shape}  "
        f"max Δt = {max_dt*1000:.2f} ms  wrote {h5_path}"
    )


def main() -> None:
    args = parse_args()

    # ONE is only constructed if a times.npy is NOT already in the local cache --
    # alyx auth is unavailable on compute nodes, and every preprocessed session
    # already has its times.npy on disk from extract_frames.py.
    _one: list = []
    def one_lazy():
        if not _one:
            _one.append(ONE(
                base_url="https://openalyx.internationalbrainlab.org",
                username="intbrainlab",
                password="international",
                silent=True,
                cache_dir=str(args.raw_dir),
            ))
        return _one[0]

    print(f"[lag] {describe_lag(args.eid)}")
    if args.times_lag is None:
        lags = {v: camera_time_lag(args.eid, source_view(v)) for v in args.views}
    elif len(args.times_lag) == 1:
        lags = {v: float(args.times_lag[0]) for v in args.views}
    elif len(args.times_lag) == len(args.views):
        lags = dict(zip(args.views, map(float, args.times_lag)))
    else:
        raise ValueError(
            f"--times_lag needs 1 value or one per view ({len(args.views)}), "
            f"got {len(args.times_lag)}")
    def lag_for_view(v):
        return lags.get(v, 0.0)

    # Discover available (view, latents_npy, times_npy) and load both arrays
    # once per view.  Skips views missing either file.
    available: list[tuple[str, np.ndarray, np.ndarray]] = []
    for view in args.views:
        latents_path = args.latents_dir / view / f"{args.eid}.npy"
        if not latents_path.exists():
            print(f"[{view}] SKIP: no per-frame npy at {latents_path}", flush=True)
            continue
        times_path = local_camera_times(args.eid, args.raw_dir, view, args.neural_dir)
        if times_path is None:
            times_path = resolve_camera_times(args.eid, args.raw_dir, view, one_lazy())
        if times_path is None:
            continue
        frame_latents = np.load(latents_path)
        frame_times = np.load(times_path)
        lag = lag_for_view(view)
        if lag:
            print(f"[{view}] applying lag {lag:+.3f}s: frame_times -= {lag:.3f} "
                  f"(range {frame_times.min():.3f}..{frame_times.max():.3f} -> "
                  f"{frame_times.min()-lag:.3f}..{frame_times.max()-lag:.3f})")
            frame_times = frame_times - lag
        if frame_latents.shape[0] != frame_times.shape[0]:
            raise ValueError(
                f"[{view}] frame-count mismatch: latents {frame_latents.shape[0]} vs "
                f"times {frame_times.shape[0]}"
            )
        print(f"[{view}] latents={latents_path.name}  times={times_path.name}  "
              f"video range=[{frame_times.min():.3f}, {frame_times.max():.3f}]")
        available.append((view, frame_latents, frame_times))

    if not available:
        raise FileNotFoundError(
            "no view had both a per-frame npy and a camera-times file; nothing to align"
        )

    # Common time range across every loaded view's frame_times.  Trials whose
    # [start, end] lies inside this range are kept; the rest are dropped from
    # the neural h5 below so per-trial indexing stays aligned across modalities.
    common_min = max(ft.min() for _, _, ft in available)
    common_max = min(ft.max() for _, _, ft in available)
    print(f"common video time range across {len(available)} view(s): "
          f"[{common_min:.3f}, {common_max:.3f}]")

    for split in SPLITS:
        neural_h5 = args.neural_dir / f"{split}_{args.eid}.h5"
        if not neural_h5.exists():
            print(f"[{split}] skip: {neural_h5} not found")
            continue
        with h5py.File(neural_h5, "r") as f:
            start = f["start"][:]
            end = f["end"][:]
            # Match the neural spike grid exactly (spikes are (n_trials, n_bins, n_units)),
            # unless the caller forced --n_bins. Keeps each video bin center co-located in
            # wall-clock time with the spike bin the model pairs it with.
            n_bins = args.n_bins if args.n_bins is not None else (
                f["spikes"].shape[1] if "spikes" in f else N_BINS)
        valid = (start >= common_min) & (end <= common_max)
        n_total = len(start)
        n_drop = int((~valid).sum())
        if n_drop:
            print(f"[{split}] dropping {n_drop}/{n_total} trials outside video range; "
                  f"rewriting {neural_h5.name}")
            filter_neural_h5(neural_h5, valid)
            start = start[valid]
            end = end[valid]
        else:
            print(f"[{split}] all {n_total} trials within video range")

        for view, frame_latents, frame_times in available:
            process_view_split(
                view=view,
                eid=args.eid,
                split=split,
                frame_latents=frame_latents,
                frame_times=frame_times,
                start=start,
                end=end,
                output_dir=args.output_dir,
                n_bins=n_bins,
            )


if __name__ == "__main__":
    main()
