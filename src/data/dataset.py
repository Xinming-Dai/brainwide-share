"""Lazy HDF5 dataset for per-trial multi-modality loading.

The class is structured as **SessionManifest** (paths + lengths + per-modality
metadata — cheap to pickle/share) plus **BaseDataset** (lazily opens HDF5
handles in each worker on first access).  The split makes future multi-session
extension a matter of stitching many manifests together rather than rewriting
the loader.
"""

import bisect
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Union, cast

import h5py
import numpy as np
from torch.utils.data import Dataset

from src.constants import (
    CONTINUOUS_BEHAVIOR,
    DISCRETE_BEHAVIOR,
    KEYPOINT_MOD_SOURCE,
    KEYPOINT_MODS,
    KEYPOINT_VIEWS,
    LFP_MODS,
    LITPOSE_GATE_MODS,
    LITPOSE_MOD_DATASET,
    LITPOSE_MOD_SOURCE,
    LITPOSE_MODS,
    LITPOSE_VIEWS_ACTIVE,
    MM_MOD_SOURCE,
    MM_MODS,
    MM_TONGUE_THRESHOLD,
    METADATA_KEYS,
    MODALITY_INFO,
    PIXEL_FRAMES_DIR,
    PIXEL_INDEX_MOD,
    PIXEL_MODS,
    PIXEL_VIEWS,
    STIM_MOD_DATASET,
    STIM_MODS,
    VIDEO_VIEWS,
)
from src.data.kp_gating import gate_keypoints


#: Row subsets ``BaseDataset`` can expose.  Rows are windows: "trial" = the
#: stimulus-locked window of a kept trial, "non_trial" = an inter-trial (ITI)
#: window (added 2026-08-17; 71-89% of every split).
ROW_FILTERS = ("all", "trial", "non_trial")


@dataclass
class SessionManifest:
    """Filesystem layout + cached metadata for a single session.

    Constructed once at process start; cheap to pickle (so dataloader workers
    receive a copy without re-doing the small H5 reads needed at init).
    """
    spikes_path: Path | None
    behavior_path: Path | None
    video_latent_paths: dict[str, Path]    # view -> path (only active views)
    keypoint_paths: dict[str, Path]        # view -> path (cheese3d, only active views)
    litpose_paths: dict[str, Path]         # view -> path (Lightning Pose, only active views)
    lfp_path: Path | None                  # lfp/processed/{split}_<eid>.h5 (only if requested)
    mm_paths: dict[tuple[str, str], Path]  # (source, view) -> path (Mighty Mouse paper keypoints, lp / mm)
    stim_path: Path | None                 # stim/processed/{split}_<eid>.h5 (only if requested)
    pixel_paths: dict[str, Path]           # view -> video/frames/processed/<view>/{split}_<eid>.h5 (raw frames, --arch cnn)
    pixel_rows: dict[str, np.ndarray]      # view -> neural-row index of each stored frame clip (sorted)
    num_trials: int
    discrete_vocab: dict[str, int]         # discrete-behavior key -> n_classes
    # Per-row trial/ITI flag in h5 row order.  H5s written before the ITI windows
    # landed have no ``is_trial`` dataset and are treated as all-trial, so this is
    # never None and every consumer can read it unconditionally.
    is_trial: np.ndarray

    @property
    def has_spikes(self) -> bool:
        return self.spikes_path is not None

    @property
    def has_behavior(self) -> bool:
        return self.behavior_path is not None

    @property
    def has_video(self) -> bool:
        return len(self.video_latent_paths) > 0

    @property
    def has_keypoints(self) -> bool:
        return len(self.keypoint_paths) > 0

    @property
    def has_litpose(self) -> bool:
        return len(self.litpose_paths) > 0


def build_manifest(
    dataset_dir: Path,
    partition: str,
    selected_cols: list[str],
) -> SessionManifest:
    """Resolve paths + run the tiny one-time reads (num_trials, discrete vocab)."""
    behavior_keys = [k for k in selected_cols if k in DISCRETE_BEHAVIOR + CONTINUOUS_BEHAVIOR]

    spikes_path: Path | None = None
    behavior_path: Path | None = None
    video_latent_paths: dict[str, Path] = {}
    keypoint_paths: dict[str, Path] = {}
    litpose_paths: dict[str, Path] = {}
    lfp_path: Path | None = None
    mm_paths: dict[tuple[str, str], Path] = {}
    stim_path: Path | None = None
    pixel_paths: dict[str, Path] = {}
    pixel_rows: dict[str, np.ndarray] = {}
    num_trials = 0
    discrete_vocab: dict[str, int] = {}
    is_trial: np.ndarray | None = None

    if "spikes" in selected_cols:
        spikes_path = dataset_dir / "neural" / "processed" / f"{partition}.h5"
    if behavior_keys:
        behavior_path = dataset_dir / "neural" / "processed" / f"{partition}.h5"
    for view in VIDEO_VIEWS:
        mod_key = f"video_latents_{view}"
        if mod_key not in selected_cols:
            continue
        path = dataset_dir / "video" / os.environ.get("BRAINWIDE_LATENTS_DIR", "latents") / "processed" / view / f"{partition}.h5"
        if path.exists():
            video_latent_paths[view] = path
        else:
            # Session may not have this camera (e.g. no body cam) — silently
            # skip; downstream the model filters extras by `m in mod_dict`.
            print(f"[BaseDataset] {mod_key} requested but {path} not found; skipping this view.")
    for view in KEYPOINT_VIEWS:
        # Each keypoint is its own stream; resolve the view's h5 if ANY of its
        # keypoint streams was requested (they all slice from the same file).
        view_mods = [m for m in KEYPOINT_MODS if KEYPOINT_MOD_SOURCE[m][0] == view]
        if not any(m in selected_cols for m in view_mods):
            continue
        path = dataset_dir / "video" / "cheese3d_keypoints" / "processed" / view / f"{partition}.h5"
        if path.exists():
            keypoint_paths[view] = path
        else:
            # Session may lack this camera's keypoints — skip; the model filters
            # extras by `m in mod_dict`, same as the missing-video-view path.
            print(f"[BaseDataset] cheese3d {view} requested but {path} not found; skipping this view.")
    for view in LITPOSE_VIEWS_ACTIVE:
        # Same contract as the cheese3d views: one h5 per camera, every group stream of
        # that camera slices its columns out of it.
        view_mods = [m for m in LITPOSE_MODS if LITPOSE_MOD_SOURCE[m][0] == view]
        if not any(m in selected_cols for m in view_mods):
            continue
        path = dataset_dir / "video" / "litpose" / "processed" / view / f"{partition}.h5"
        if path.exists():
            litpose_paths[view] = path
        else:
            print(f"[BaseDataset] litpose {view} requested but {path} not found; skipping this view.")
    for src, view in sorted({MM_MOD_SOURCE[m][:2] for m in MM_MODS if m in selected_cols}):
        path = dataset_dir / "video" / f"{src}_keypoints" / "processed" / view / f"{partition}.h5"
        if path.exists():
            mm_paths[(src, view)] = path
        else:
            print(f"[BaseDataset] {src} keypoints {view} requested but {path} not found; skipping this view.")
    for view in PIXEL_VIEWS:
        if f"pixels_{view}" not in selected_cols:
            continue
        path = dataset_dir / "video" / PIXEL_FRAMES_DIR / "processed" / view / f"{partition}.h5"
        if path.exists():
            pixel_paths[view] = path
        else:
            print(f"[BaseDataset] pixels_{view} requested but {path} not found; skipping this view "
                  f"(run keypoints/align_frames.sh).")
    if any(m in selected_cols for m in LFP_MODS):
        path = dataset_dir / "lfp" / "processed" / f"{partition}.h5"
        if path.exists():
            lfp_path = path
        else:
            # Same contract as a missing video view: skip, the model filters extras
            # by `m in mod_dict`.  A session with ONE probe is handled per stream in
            # BaseDataset._lfp (its file simply has no lfp_voltage_probe1).
            print(f"[BaseDataset] LFP requested but {path} not found; skipping LFP for this session.")

    if any(m in selected_cols for m in STIM_MODS):
        path = dataset_dir / "stim" / "processed" / f"{partition}.h5"
        if path.exists():
            stim_path = path
        else:
            print(f"[BaseDataset] stim requested but {path} not found; skipping stim for this session "
                  f"(run scripts/data/align_stim.sh).")

    # One H5 open to grab num_trials + discrete vocab sizes; everything else is lazy.
    if spikes_path is not None or behavior_path is not None:
        path = spikes_path or behavior_path
        with h5py.File(path, "r") as f:
            num_trials = len(f["spikes"]) if "spikes" in f else len(f[behavior_keys[0]])
            if "is_trial" in f:
                is_trial = np.asarray(f["is_trial"][:], dtype=bool)
            for k in behavior_keys:
                if k in DISCRETE_BEHAVIOR and k in f:      # eval asks for every known behavior; Allen has no block / choice
                    discrete_vocab[k] = int(np.max(f[k][:]) + 1)
    elif video_latent_paths:
        first_view = next(iter(video_latent_paths))
        with h5py.File(video_latent_paths[first_view], "r") as f:
            num_trials = len(f["latents"])
    elif keypoint_paths:
        first_view = next(iter(keypoint_paths))
        with h5py.File(keypoint_paths[first_view], "r") as f:
            num_trials = len(f["keypoints"])
    elif litpose_paths:
        first_view = next(iter(litpose_paths))
        with h5py.File(litpose_paths[first_view], "r") as f:
            num_trials = len(f["keypoints"])
    elif mm_paths:
        with h5py.File(next(iter(mm_paths.values())), "r") as f:
            num_trials = len(f["speeds"])
    elif pixel_paths:
        with h5py.File(next(iter(pixel_paths.values())), "r") as f:
            num_trials = int(f.attrs["n_neural_rows"])

    for (src, view), path in mm_paths.items():
        # Written row-for-row against the neural h5 (trial AND ITI rows); a count mismatch
        # would silently read the wrong window for every row.
        with h5py.File(path, "r") as f:
            n_mm = len(f["speeds"])
        if num_trials and n_mm != num_trials:
            raise ValueError(
                f"{partition}: {src} keypoints {view} h5 has {n_mm} rows but the neural h5 has "
                f"{num_trials}. Re-run align_mm_keypoints.py for this session (after any re-trim)."
            )

    for view, path in pixel_paths.items():
        # Only the rows listed in ``row_index`` are stored (trial rows by default), so the length differs from the
        # neural h5 by design; what must match is the neural row count the file was built against.
        with h5py.File(path, "r") as f:
            n_neural = int(f.attrs["n_neural_rows"])
            pixel_rows[view] = np.asarray(f["row_index"][:], dtype=np.int64)
        if num_trials and n_neural != num_trials:
            raise ValueError(
                f"{partition}: pixel frames {view} h5 was built against {n_neural} neural rows but the neural h5 has "
                f"{num_trials}. Re-run keypoints/align_frames.py for this session (after any re-trim)."
            )

    if lfp_path is not None:
        # The LFP file is written row-for-row against the neural h5 (trial AND ITI
        # rows, same order), so a count mismatch means it was extracted from a
        # different version of the neural file — every row would read the wrong
        # window.  Fail loudly rather than silently misalign.
        with h5py.File(lfp_path, "r") as f:
            keys = [m for m in LFP_MODS if m in f]
            n_lfp = len(f[keys[0]]) if keys else 0
        if num_trials and n_lfp != num_trials:
            raise ValueError(
                f"{partition}: LFP file has {n_lfp} rows but the neural h5 has {num_trials}. "
                f"Re-run datasets/lfp/extract_lfp.py for this session."
            )

    if stim_path is not None:
        # Written row-for-row against the neural h5 (trial AND ITI rows, same order); a count
        # mismatch would silently read the wrong window for every row.
        with h5py.File(stim_path, "r") as f:
            keys = [STIM_MOD_DATASET[m] for m in STIM_MODS if STIM_MOD_DATASET[m] in f]
            n_stim = len(f[keys[0]]) if keys else 0
        if num_trials and n_stim != num_trials:
            raise ValueError(
                f"{partition}: stim file has {n_stim} rows but the neural h5 has {num_trials}. "
                f"Re-run scripts/data/align_stim.sh for this session."
            )

    return SessionManifest(
        spikes_path=spikes_path,
        behavior_path=behavior_path,
        video_latent_paths=video_latent_paths,
        keypoint_paths=keypoint_paths,
        litpose_paths=litpose_paths,
        lfp_path=lfp_path,
        mm_paths=mm_paths,
        stim_path=stim_path,
        pixel_paths=pixel_paths,
        pixel_rows=pixel_rows,
        num_trials=num_trials,
        discrete_vocab=discrete_vocab,
        is_trial=_resolve_is_trial(is_trial, num_trials, partition),
    )


def stratified_row_indices(
    row_is_trial: np.ndarray,
    max_rows: int | None,
    non_trial_ratio: float | None,
    seed: int = 0,
) -> np.ndarray:
    """Row indices drawn at a fixed trial / non-trial (ITI) mix.

    Used by the two consumers that read raw rows instead of going through the
    batch sampler — the per-session input-normalization stats and the GLM
    baseline fit — so both see the same composition the model trains on.  Taking
    a prefix instead (what they did before) is not equivalent: preprocessing
    writes all trial rows FIRST, so the first N rows are trial-heavy by a factor
    that varies per session (51-78% at N=512 across the 6 sessions).

    ``non_trial_ratio`` None = the split's own proportion, matching a sampler
    left at its default.  Sampling is without replacement, so the count shrinks
    when a stratum cannot cover its share at the requested ratio.  Deterministic
    in ``seed``: train and eval must draw the SAME rows, since input stats are
    non-persistent buffers that eval recomputes rather than loads."""
    flags = np.asarray(row_is_trial, dtype=bool)
    trial = np.flatnonzero(flags)
    non_trial = np.flatnonzero(~flags)
    ratio = (len(non_trial) / len(flags)) if non_trial_ratio is None else float(non_trial_ratio)
    if not 0.0 <= ratio <= 1.0:
        raise ValueError(f"non_trial_ratio must be in [0, 1], got {ratio}.")

    cap = len(flags) if max_rows is None else min(int(max_rows), len(flags))
    # Largest total that both strata can cover at this ratio.
    if ratio <= 0.0 or not len(non_trial):
        n, k = min(cap, len(trial)), 0
    elif ratio >= 1.0 or not len(trial):
        n = k = min(cap, len(non_trial))
    else:
        # +eps: at the split's own ratio the exact answer is the whole split, and
        # float division lands a hair under it (1832.99... for 1833 rows).
        n = min(cap,
                int(len(trial) / (1.0 - ratio) + 1e-6),
                int(len(non_trial) / ratio + 1e-6))
        k = min(int(round(n * ratio)), len(non_trial))
    n_trial = min(n - k, len(trial))
    rng = np.random.default_rng(seed)
    picked = np.concatenate([
        rng.choice(trial, size=n_trial, replace=False),
        rng.choice(non_trial, size=k, replace=False),
    ])
    return np.sort(picked)          # sorted = sequential-ish h5 reads, stable order


def _resolve_is_trial(is_trial: np.ndarray | None, num_trials: int, partition: str) -> np.ndarray:
    """Per-row trial flag, defaulting to all-trial for pre-ITI h5s.  A length
    mismatch means the flag and the data rows disagree, which would mis-label
    every row downstream — fail loudly rather than pad or truncate."""
    if is_trial is None:
        return np.ones(num_trials, dtype=bool)
    if len(is_trial) != num_trials:
        raise ValueError(
            f"{partition}: is_trial has {len(is_trial)} rows but the split has "
            f"{num_trials}. The h5 is inconsistent — re-run preprocessing."
        )
    return is_trial


def check_requested_streams(manifests, partitions, selected_cols) -> None:
    """Fail loudly when a requested optional stream exists for NO session.

    ``build_manifest`` skips a missing file with a print, which is right for ONE session of a multi-session run (the model
    filters streams by ``m in mod_dict``) but silently trains without the stream when nothing was found anywhere (2026-12-04:
    the keypoint alignment wrote no h5 and two arms trained on behaviors only).  So per group: all sessions have it -> silent;
    some do -> one summary line; none do -> ``FileNotFoundError``.  ``BRAINWIDE_ALLOW_MISSING_STREAMS=1`` skips the raise.
    """
    groups = (
        ("video latents", [f"video_latents_{v}" for v in VIDEO_VIEWS], lambda m: m.has_video),
        ("cheese3d keypoints", KEYPOINT_MODS, lambda m: m.has_keypoints),
        ("Lightning Pose keypoints", LITPOSE_MODS, lambda m: m.has_litpose),
        # one group PER source: a missing nk h5 must not hide behind the mm h5s that do exist (the run would train as plain dense)
        *((f"{src} keypoints (Mighty Mouse paper)", [m for m in MM_MODS if MM_MOD_SOURCE[m][0] == src],
           lambda m, src=src: any(k[0] == src for k in m.mm_paths)) for src in dict.fromkeys(MM_MOD_SOURCE[m][0] for m in MM_MODS)),
        ("raw video frames (pixels)", PIXEL_MODS, lambda m: len(m.pixel_paths) > 0),
        ("LFP", LFP_MODS, lambda m: m.lfp_path is not None),
        ("stim", STIM_MODS, lambda m: m.stim_path is not None),
    )
    n = len(manifests)
    for label, mods, present in groups:
        wanted = [m for m in mods if m in selected_cols]
        if not wanted:
            continue
        have = [p for p, m in zip(partitions, manifests) if present(m)]
        if len(have) == n:
            continue
        if have:
            print(f"[BaseDataset] {label}: {len(have)}/{n} sessions have it; the rest train without it.")
        elif os.environ.get("BRAINWIDE_ALLOW_MISSING_STREAMS") == "1":
            print(f"[BaseDataset] {label}: no session has {wanted[:3]}...; continuing (BRAINWIDE_ALLOW_MISSING_STREAMS=1).")
        else:
            raise FileNotFoundError(
                f"{label} were requested ({wanted[:3]}{'...' if len(wanted) > 3 else ''}) but no h5 was found for any of the "
                f"{n} session(s) {list(partitions)[:3]}{'...' if n > 3 else ''} (see the 'not found; skipping' lines above). "
                f"Run that stream's alignment first, or set BRAINWIDE_ALLOW_MISSING_STREAMS=1 to train without it on purpose."
            )


class BaseDataset(Dataset[dict[str, Any]]):
    """Lazy IBL loader over one or more sessions.

    Each entry of ``partition`` (e.g. ``"train_<eid>"``) is one session; their
    trials are concatenated into a single global index space.  ``session_ranges``
    exposes the per-session ``(start, end)`` global slices so a session-homogeneous
    batch sampler can keep every batch within one session — ``BrainWide.forward``
    needs a single neuron ordering / region map / calibration set per batch.
    HDF5 handles open lazily, per session, in each worker on first access.

    ``row_filter`` restricts which rows a session exposes — ``"all"`` (default),
    ``"trial"``, or ``"non_trial"``.  It is applied by index, not by rewriting
    files, and each session still occupies ONE contiguous global range, which is
    what ``SessionBatchSampler`` needs to keep batches session-homogeneous.
    """

    def __init__(
        self,
        dataset_dir: Union[str, Path],
        partition: Union[str, list[str]],
        selected_cols: list[str],
        config: Mapping[str, Any] | None = None,
        row_filter: str | None = None,
    ) -> None:
        super().__init__()
        cfg: Mapping[str, Any] = config or {}
        if dataset_dir is None:
            raise ValueError("dataset_dir must be provided.")
        if isinstance(partition, str):
            partition = [partition]
        partition = list(partition)
        if not partition:
            raise ValueError("partition must be a non-empty session string or list of sessions.")

        self.dataset_dir = Path(cast(str, dataset_dir))
        self.pad_value = cfg.pad_value
        self.max_time_len = cfg.max_time_len
        self.max_space_len = cfg.max_space_len
        self.load_meta = cfg.load_meta
        self.selected_cols = selected_cols
        self.partitions = partition

        self.manifests = [build_manifest(self.dataset_dir, p, selected_cols) for p in partition]
        check_requested_streams(self.manifests, partition, selected_cols)
        self._behavior_keys = [k for k in selected_cols if k in DISCRETE_BEHAVIOR + CONTINUOUS_BEHAVIOR]
        self._keypoint_mods = [m for m in selected_cols if m in KEYPOINT_MODS]
        self._litpose_mods = [m for m in selected_cols if m in LITPOSE_MODS]
        self._lfp_mods = [m for m in selected_cols if m in LFP_MODS]
        self._mm_mods = [m for m in selected_cols if m in MM_MODS]
        self._stim_mods = [m for m in selected_cols if m in STIM_MODS]
        self._pixel_mods = [m for m in selected_cols if m in PIXEL_MODS]

        # Row subset.  The explicit argument wins; otherwise the loader config's
        # ``row_filter`` (absent -> "all", i.e. byte-identical to the pre-ITI
        # behavior).  Stored as per-session LOCAL h5 row indices.
        rf = row_filter if row_filter is not None else cfg.get("row_filter", "all")
        rf = str(rf or "all")
        if rf not in ROW_FILTERS:
            raise ValueError(f"row_filter must be one of {ROW_FILTERS}, got {rf!r}.")
        self.row_filter = rf
        self._rows: list[np.ndarray] = []
        for part, m in zip(partition, self.manifests):
            if rf == "trial":
                sel = np.flatnonzero(m.is_trial)
            elif rf == "non_trial":
                sel = np.flatnonzero(~m.is_trial)
            else:
                sel = np.arange(m.num_trials)
            if sel.size == 0:
                raise ValueError(
                    f"{part}: row_filter={rf!r} selects 0 of {m.num_trials} rows."
                )
            self._rows.append(sel.astype(np.int64))
            if self._pixel_mods:
                for view, stored in m.pixel_rows.items():
                    missing = np.setdiff1d(sel, stored)
                    if missing.size:
                        raise ValueError(
                            f"{part}: the pixel frames h5 ({view}) stores {len(stored)} of {m.num_trials} rows and lacks "
                            f"{missing.size} of the {rf!r} rows this run reads (e.g. row {int(missing[0])}). It was written "
                            f"for trial rows only: use trainer.data.row_filter=trial (and eval_rows=trial), or re-run "
                            f"keypoints/align_frames.py --rows all."
                        )

        # Global index space = concatenation of each session's SELECTED rows.
        # ``_cum[s]`` is session s's global offset; ``session_ranges[s]`` its
        # (start, end) slice.
        lengths = [len(r) for r in self._rows]
        self._cum = [int(x) for x in np.cumsum([0] + lengths)]
        self.session_ranges = [(self._cum[s], self._cum[s + 1]) for s in range(len(self.manifests))]

        # Trial flags in GLOBAL index order — what SessionBatchSampler mixes on and
        # what the val metric splits trial vs ITI on.
        self.row_is_trial = (
            np.concatenate([m.is_trial[sel] for m, sel in zip(self.manifests, self._rows)])
            if self.manifests else np.zeros(0, dtype=bool)
        )

        # Behavioural-movement label, in the same GLOBAL order.  Only needed for a
        # three-way batch mix (trial / ITI-active / ITI-static); computing it reads
        # the continuous behaviour channels once per session at init, so it is gated
        # on the config asking for it.
        self.row_is_static = (
            self._compute_row_is_static(float(cfg.get("static_percentile", 25.0)))
            if cfg.get("batch_mix", None) else None
        )

        # Lazy per-session H5 handles, opened per-worker on first access.
        self._h5_spikes: dict[int, h5py.File] = {}
        self._h5_behavior: dict[int, h5py.File] = {}
        self._h5_video: dict[int, dict[str, h5py.File]] = {}
        self._h5_keypoint: dict[int, dict[str, h5py.File]] = {}
        self._h5_litpose: dict[int, dict[str, h5py.File]] = {}
        self._h5_lfp: dict[int, h5py.File] = {}
        self._h5_mm: dict[int, dict[tuple[str, str], h5py.File]] = {}
        self._h5_stim: dict[int, h5py.File] = {}
        self._h5_pixels: dict[int, dict[str, h5py.File]] = {}
        self._meta_cache: dict[int, dict[str, Any]] = {}

    def _compute_row_is_static(self, percentile: float) -> np.ndarray:
        """Per-row "the animal is barely moving" flag, in global index order.

        The movement index is the mean over available continuous-behaviour channels
        of that row's mean |diff| along time, z-scored WITHIN a session (channels and
        units differ per rig).  A row is static when its index falls below the given
        percentile of the SAME session's TRIAL rows — an absolute, interpretable
        threshold ("quieter than p% of trial windows") rather than a median split,
        which would make static exactly half of the ITI rows by construction.

        Uses trial rows of the session as the reference even when ``row_filter``
        hides them, so the threshold does not move with the filter.
        """
        from src.constants import CONTINUOUS_BEHAVIOR
        out: list[np.ndarray] = []
        for m, sel in zip(self.manifests, self._rows):
            if m.behavior_path is None:
                out.append(np.zeros(len(sel), dtype=bool))
                continue
            with h5py.File(m.behavior_path, "r") as f:
                n = m.num_trials
                z = []
                for c in CONTINUOUS_BEHAVIOR:
                    if c not in f:
                        continue
                    a = np.asarray(f[c][:], dtype=np.float64).reshape(n, -1, 1) \
                        if np.asarray(f[c]).ndim == 2 else np.asarray(f[c][:], dtype=np.float64)
                    a = a.reshape(n, a.shape[1], -1)
                    d = np.abs(np.diff(a, axis=1)).mean((1, 2))
                    if d.std() > 0:
                        z.append((d - d.mean()) / d.std())
            if not z:
                out.append(np.zeros(len(sel), dtype=bool))
                continue
            idx = np.mean(z, 0)                                  # (num_trials,)
            ref = idx[m.is_trial]
            thr = np.percentile(ref, percentile) if ref.size else np.percentile(idx, percentile)
            out.append((idx[sel] < thr) & (~m.is_trial[sel]))     # trial rows are never static
        return np.concatenate(out) if out else np.zeros(0, dtype=bool)

    def __len__(self) -> int:
        return self._cum[-1]

    def _locate(self, idx: int) -> tuple[int, int]:
        """Global row index -> ``(session index, h5 row index)``.  The second term
        goes through ``_rows``, so it is the row's position IN THE FILE (which
        equals the global offset only when ``row_filter="all"``)."""
        if idx < 0:
            idx += len(self)
        s = bisect.bisect_right(self._cum, idx) - 1
        return s, int(self._rows[s][idx - self._cum[s]])

    # ------------------------------------------------------------------
    # lazy loaders (each opens its own handle the first time it's called
    # in a worker; survives pickling for num_workers > 0)
    # ------------------------------------------------------------------

    def _spikes(self, s: int, idx: int) -> tuple[np.ndarray, Mapping[str, Any]]:
        if s not in self._h5_spikes:
            self._h5_spikes[s] = h5py.File(self.manifests[s].spikes_path, "r")
            self._meta_cache[s] = dict(self._h5_spikes[s]["metadata"].attrs)
        return self._h5_spikes[s]["spikes"][idx], self._meta_cache[s]

    def _behaviors(self, s: int, idx: int) -> dict[str, np.ndarray]:
        if s not in self._h5_behavior:
            self._h5_behavior[s] = h5py.File(self.manifests[s].behavior_path, "r")
        h = self._h5_behavior[s]
        out: dict[str, np.ndarray] = {}
        for key in self._behavior_keys:
            if key not in h:
                # Session may lack this behavior (e.g. no body camera, so no
                # body_motion_energy / tail_speed); skip — the model filters
                # extras by `m in mod_dict`, mirroring the missing-video-view path.
                continue
            if key in CONTINUOUS_BEHAVIOR:
                arr = h[key][idx]
                if arr.ndim == 1:
                    arr = arr[:, np.newaxis]
                out[key] = arr
            else:  # discrete -> fixed-width one-hot.  Width comes from MODALITY_INFO
                   # (not the per-session vocab) so it is identical across sessions
                   # and matches the embedder's Conv1d in-dim; codes are canonical
                   # (preprocessing's encode_discrete), so they align across sessions.
                n_classes = MODALITY_INFO[key]["dim"]
                one_hot = np.zeros(n_classes, dtype=np.float32)
                code = int(h[key][idx])
                # -1 = the variable is undefined for this window (a non-trial /
                # inter-trial row: there is no choice, reward or block outside a
                # trial).  Leave the vector all-zero -- "no class active" -- rather
                # than one-hotting a real category.  NB int(-1) would otherwise
                # index the LAST class and silently fabricate a label.
                if code >= 0:
                    one_hot[code] = 1.0
                # broadcast_to returns a view (no copy); collate stacks via torch.as_tensor.
                out[key] = np.broadcast_to(one_hot, (self.max_time_len, n_classes))
        return out

    def _video_latents(self, s: int, idx: int, views: list[str]) -> dict[str, np.ndarray]:
        handles = self._h5_video.setdefault(s, {})
        out: dict[str, np.ndarray] = {}
        for view in views:
            if view not in handles:
                handles[view] = h5py.File(self.manifests[s].video_latent_paths[view], "r")
            out[f"video_latents_{view}"] = handles[view]["latents"][idx]
        return out

    def _keypoints(self, s: int, idx: int, mods: list[str]) -> dict[str, np.ndarray]:
        """Slice each requested ``cheese3d_<keypoint>`` stream (its 2 columns) out
        of its view's ``(n_bins, 2*K)`` keypoints array."""
        handles = self._h5_keypoint.setdefault(s, {})
        paths = self.manifests[s].keypoint_paths
        out: dict[str, np.ndarray] = {}
        for mod in mods:
            view, col = KEYPOINT_MOD_SOURCE[mod]
            if view not in paths:
                continue
            if view not in handles:
                handles[view] = h5py.File(paths[view], "r")
            out[mod] = handles[view]["keypoints"][idx][:, col:col + 2]
        return out

    def _litpose(self, s: int, idx: int, mods: list[str]) -> dict[str, np.ndarray]:
        """Slice each requested ``<view>-<group>[-pos|-conf|-gate]`` stream (its ``width``
        columns) out of its camera's ``(n_bins, n_cols)`` array.  Speeds live in
        ``keypoints``, positions / likelihoods in their own datasets (see
        ``LITPOSE_MOD_DATASET``); a ``-gate`` stream is built from all three
        (``kp_gating.gate_keypoints``)."""
        handles = self._h5_litpose.setdefault(s, {})
        paths = self.manifests[s].litpose_paths
        out: dict[str, np.ndarray] = {}

        def read(view: str, mod: str, name: str, lo: int, hi: int) -> np.ndarray:
            if name not in handles[view]:
                raise KeyError(
                    f"{paths[view]} has no {name!r} dataset, needed by stream {mod!r}; "
                    f"run `sbatch scripts/data/align_litpose.sh <eid> extras=1` first."
                )
            return handles[view][name][idx][:, lo:hi]

        for mod in mods:
            view, col, width = LITPOSE_MOD_SOURCE[mod]
            if view not in paths:
                continue
            if view not in handles:
                handles[view] = h5py.File(paths[view], "r")
            if mod in LITPOSE_GATE_MODS:
                out[mod] = gate_keypoints(
                    read(view, mod, "keypoints", col, col + width),
                    read(view, mod, "positions", 2 * col, 2 * (col + width)),
                    read(view, mod, "likelihood", col, col + width),
                )
            else:
                out[mod] = read(view, mod, LITPOSE_MOD_DATASET[mod], col, col + width)
        return out

    def _mm(self, s: int, idx: int, mods: list[str]) -> dict[str, np.ndarray]:
        """Slice each requested ``<src>-<view>-<speed|pos|conf|tongue>`` stream (its kept columns,
        ``MM_MOD_SOURCE``) out of that camera's raw ``speeds`` / ``positions`` / ``likelihood``
        array; the row is read once per (source, view, dataset) even when several streams share it."""
        handles = self._h5_mm.setdefault(s, {})
        paths = self.manifests[s].mm_paths
        rows: dict[tuple[str, str, str], np.ndarray] = {}
        out: dict[str, np.ndarray] = {}
        for mod in mods:
            src, view, name, cols = MM_MOD_SOURCE[mod]
            if (src, view) not in paths:
                continue
            if (src, view) not in handles:
                handles[(src, view)] = h5py.File(paths[(src, view)], "r")
            key = (src, view, name)
            if key not in rows:
                rows[key] = handles[(src, view)][name][idx]
            vals = rows[key][:, list(cols)]
            if mod.endswith("-tongue"):
                # visible / invisible: ANY tongue keypoint above the threshold (NaN never counts), 1 column
                vals = np.any(vals > MM_TONGUE_THRESHOLD, axis=1, keepdims=True)
            out[mod] = vals.astype(np.float32, copy=False)
        return out

    def _pixels(self, s: int, idx: int, mods: list[str]) -> dict[str, np.ndarray]:
        """Raw frames of one row: per requested camera the uint8 ``(PIXEL_CLIP_LEN, H, W)`` clip, plus ONE integer
        ``pixels_index`` = ``frame_pos`` (T,), the clip position of each bin's nearest frame (left and right share the
        left-camera clock, so the first camera's copy is used).  Not passed through ``_truncate_and_stamp`` (it would
        cast to float32 and expects 2-D arrays); the model normalizes on the GPU."""
        handles = self._h5_pixels.setdefault(s, {})
        paths = self.manifests[s].pixel_paths
        out: dict[str, np.ndarray] = {}
        for mod in mods:
            view = mod.removeprefix("pixels_")
            if view not in paths:
                continue
            if view not in handles:
                handles[view] = h5py.File(paths[view], "r")
            j = int(np.searchsorted(self.manifests[s].pixel_rows[view], idx))     # stored position of neural row ``idx``
            out[mod] = handles[view]["frames"][j]
            if PIXEL_INDEX_MOD not in out:
                out[PIXEL_INDEX_MOD] = handles[view]["frame_pos"][j][: self.max_time_len].astype(np.int64)
        return out

    def _lfp(self, s: int, idx: int) -> dict[str, np.ndarray]:
        """Requested per-probe LFP streams for one row; a probe the session does
        not have is skipped (the model filters extras by `m in mod_dict`)."""
        if s not in self._h5_lfp:
            self._h5_lfp[s] = h5py.File(self.manifests[s].lfp_path, "r")
        h = self._h5_lfp[s]
        return {m: h[m][idx] for m in self._lfp_mods if m in h}

    def _stim(self, s: int, idx: int) -> dict[str, np.ndarray]:
        """Requested stimulus streams (``stim-pos`` / ``stim-contrast``) for one row."""
        if s not in self._h5_stim:
            self._h5_stim[s] = h5py.File(self.manifests[s].stim_path, "r")
        h = self._h5_stim[s]
        return {m: h[STIM_MOD_DATASET[m]][idx] for m in self._stim_mods if STIM_MOD_DATASET[m] in h}

    # ------------------------------------------------------------------
    # public Dataset API
    # ------------------------------------------------------------------

    def __getitem__(self, idx: int) -> dict[str, Any]:
        s, local = self._locate(idx)
        manifest = self.manifests[s]
        stream: dict[str, np.ndarray] = {}
        meta = None
        if manifest.has_spikes:
            stream["spikes"], meta = self._spikes(s, local)
        if self._behavior_keys:
            stream.update(self._behaviors(s, local))
        views = list(manifest.video_latent_paths)
        if views:
            stream.update(self._video_latents(s, local, views))
        if self._keypoint_mods and manifest.keypoint_paths:
            stream.update(self._keypoints(s, local, self._keypoint_mods))
        if self._litpose_mods and manifest.litpose_paths:
            stream.update(self._litpose(s, local, self._litpose_mods))
        if self._mm_mods and manifest.mm_paths:
            stream.update(self._mm(s, local, self._mm_mods))
        if self._lfp_mods and manifest.lfp_path is not None:
            stream.update(self._lfp(s, local))
        if self._stim_mods and manifest.stim_path is not None:
            stream.update(self._stim(s, local))

        pixels = (self._pixels(s, local, self._pixel_mods)
                  if self._pixel_mods and manifest.pixel_paths else {})
        data = self._truncate_and_stamp(stream)
        data.update(pixels)         # raw frames keep their dtype / 3-D shape
        # Row-level trial flag: read by SessionBatchSampler (per-batch trial/ITI
        # mix) and by InferenceFactory (trial vs non-trial metric split).
        data["is_trial"] = int(self.manifests[s].is_trial[local])
        if self.load_meta and meta is not None:
            for key in METADATA_KEYS:
                data[key] = meta.get(key)
        return data

    def _truncate_and_stamp(self, stream: dict[str, np.ndarray]) -> dict[str, Any]:
        """Truncate each modality to (T, ...) and emit shared time stamps."""
        data: dict[str, Any] = {}
        time_len = self.max_time_len
        for modality, array in stream.items():
            T, S = array.shape
            T = min(T, self.max_time_len)
            S = min(S, self.max_space_len) if modality == "spikes" else S
            data[modality] = np.ascontiguousarray(array[:T, :S], dtype=np.float32)
            time_len = T
        if stream:
            data["timestamps"] = np.arange(time_len, dtype=np.int64)
            data["time_attn_mask"] = np.ones(time_len, dtype=np.int64)
        return data
