import os
import argparse
import fcntl
import json
import h5py
from math import ceil
from pathlib import Path
import numpy as np
import logging
from typing import Union, Any

import pynapple as nap
from one.api import ONE

from scipy.ndimage import gaussian_filter1d

from src.constants import SEED
from src.datasets.neural.data_utils import *

from src.constants import DISCRETE_BEHAVIOR, CONTINUOUS_BEHAVIOR, MODALITY_INFO

logging.basicConfig(level=logging.INFO)

logger = logging.getLogger(__name__)

# Non-anatomical Beryl catch-all acronyms that should never be treated as a
# brain region: "root" (unassigned / top of the hierarchy) and "void" (outside
# the brain).  Excluded from region filtering so they never enter the processed
# h5 or get unioned into regions.txt, regardless of active-neuron count.
EXCLUDE_REGIONS = {"root", "void"}

def parse_args():
    parser = argparse.ArgumentParser(description="Preprocess and save binned spike data.")
    parser.add_argument("--data_dir", type=Path, required=True, help="Path to base data directory")
    parser.add_argument("--cache_dir", type=Path, default=None,
                        help="ONE alyx download cache (default: <data_dir>/neural/raw). Point this at a "
                             "per-job dir to run sessions in parallel without racing the shared cache.")
    parser.add_argument("--vocab_dir", type=Path, default=None,
                        help="Where regions/subjects/sessions.txt are merged (default: next to this script, i.e. "
                             "the repo's shared vocab). Point this elsewhere for a separate dataset so it never "
                             "touches the main corpus vocab.")
    parser.add_argument("--eid", type=str, required=True, help="Experiment ID")
    parser.add_argument("--params", type=str, default=None,
                        help="Optional JSON string or path to a JSON file with parameter settings")
    parser.add_argument("--custom_windows", type=Path, default=None,
                        help="stretch.json from skills/mighty_mouse_data_preparation/eval_report/make_stretch.py: bin ONLY these gap-free windows "
                             "(one of them is an ordinary trial window) with the session's own neuron set and behavior scaling, and write only "
                             "test_<eid>.h5 into --out_dir. Default off: the normal train / val / test build is unchanged.")
    parser.add_argument("--out_dir", type=Path, default=None,
                        help="with --custom_windows: root that receives neural/processed/test_<eid>.h5 (must differ from --data_dir)")
    parser.add_argument(
        "--streams", nargs="+",
        default=["spikes"] + DISCRETE_BEHAVIOR + CONTINUOUS_BEHAVIOR,
        help="list of data streams (e.g., spikes, behavior, lfp)"
    )
    return parser.parse_args()

def load_params(params_arg: str | None) -> dict:
    default_params = {
        "interval_len": 1,
        "binsize": 0.0167,  # 60 Hz
        "single_region": False,
        "align_time": "stimOn_times",
        "time_window": (-0.2, 0.8),
        "behavior_keys": DISCRETE_BEHAVIOR + CONTINUOUS_BEHAVIOR,
        "fr_threshold": 1.0,  # 1 Hz
        "smoothing_sigma": 0.0,
        "min_neurons_per_region": 50,  # drop any region with <= this many active neurons
        # --- non-trial (inter-trial-interval) windows ---
        # Tile the gaps between kept trial windows with same-length windows, so
        # the model also sees the ~3-8x more recording time that the trial-locked
        # windows skip (which includes the trials dropped by trials_mask).
        "include_non_trial": True,
        "non_trial_guard": 0.2,        # s left untiled either side of a trial window
        "non_trial_max_windows": None, # optional cap on ITI windows per session
        "split_guard": 1.0,            # s: drop an ITI window this close to a
                                       # trial assigned to a DIFFERENT split
    }
    if params_arg is None:
        return default_params
    try:
        # try loading as JSON string
        return json.loads(params_arg)
    except json.JSONDecodeError:
        # try loading as path to JSON file
        with open(params_arg, "r") as f:
            return json.load(f)

# Headers re-written atop the auto-maintained subject / session vocab files.
# regions.txt is kept header-less (it predates this and is read positionally).
_SUBJECTS_HEADER = (
    "# One subject (animal) ID per line, sorted.  Maps to nn.Embedding indices\n"
    "# in BrainWide via read_subjects().  Auto-maintained by preprocess.py; every\n"
    "# subject present in the training corpus must appear here (the model raises\n"
    "# on missing IDs).\n"
    "#\n"
    "# Lines starting with '#' and blank lines are ignored.\n"
)
_SESSIONS_HEADER = (
    "# One session (eid) ID per line, sorted.  Maps to nn.Embedding indices in\n"
    "# BrainWide via read_sessions().  Auto-maintained by preprocess.py; every\n"
    "# eid present in the training corpus must appear here (the model raises on\n"
    "# missing IDs).\n"
    "#\n"
    "# Lines starting with '#' and blank lines are ignored.\n"
)


def union_into_vocab(path: Path, new_entries, header: str = "") -> list[str]:
    """Idempotently merge ``new_entries`` into a sorted, one-per-line vocab file.

    Concurrency-safe: holds an exclusive ``flock`` across the whole
    read-modify-write so parallel preprocessing jobs (e.g. a per-EID submission
    loop / SLURM array) can't lose each other's updates to the shared
    regions / subjects / sessions files.  Comment (``#``) and blank lines are
    ignored when reading; ``header`` (if given) is re-written on top.  Returns
    the entries that were newly added.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch(exist_ok=True)                       # create before "r+" open
    new_entries = [str(e) for e in new_entries]
    # "r+" (not "a+") so the seek/truncate rewrite isn't forced to append.
    with open(path, "r+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)               # serialize concurrent writers
        try:
            existing = {s for line in f
                        if (s := line.strip()) and not s.startswith("#")}
            added = sorted(set(new_entries) - existing)
            merged = sorted(existing | set(new_entries))
            f.seek(0)
            f.truncate()
            if header:
                f.write(header if header.endswith("\n") else header + "\n")
            f.write("\n".join(merged) + "\n")
            f.flush()
            os.fsync(f.fileno())
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)
    return added


def filter_neurons_by_region(
    binned_spikes: np.ndarray,
    meta_dict: dict[str, Any],
    regions_of_interest: list[str],
) -> np.ndarray:
    
    cluster_regions = meta_dict["cluster_regions"]
    neurons_of_interest = np.isin(cluster_regions, regions_of_interest)

    # filter spike data
    binned_spikes = binned_spikes[..., neurons_of_interest]

    # filter metadata
    meta_dict["cluster_regions"] = list(
        np.array(cluster_regions, dtype=object)[neurons_of_interest]
    )
    meta_dict["cluster_channels"] = list(
        np.array(meta_dict["cluster_channels"], dtype=object)[neurons_of_interest]
    )
    meta_dict["uuids"] = list(
        np.array(meta_dict["uuids"], dtype=object)[neurons_of_interest]
    )
    return binned_spikes


def filter_active_neurons(
    binned_spikes: np.ndarray,
    meta_dict: dict[str, Any],
    params: dict[str, Any],
    row_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Drop neurons below ``fr_threshold``.

    ``row_mask`` restricts the rate estimate to a subset of rows (the trial
    windows).  Firing rates differ between trial and inter-trial periods, so
    estimating on trials only keeps the surviving neuron set — and therefore the
    surviving regions and ``regions.txt`` — identical whether or not non-trial
    windows are included.
    """
    rate_rows = binned_spikes if row_mask is None else binned_spikes[row_mask]
    firing_rates = rate_rows.mean(axis=(0,1)) / params["binsize"]  # (N,)
    neurons_of_interest = np.argwhere(firing_rates > params["fr_threshold"]).flatten()

    # filter spike data
    binned_spikes = binned_spikes[..., neurons_of_interest]

    # filter metadata
    meta_dict["cluster_regions"] = list(
        np.array(meta_dict["cluster_regions"], dtype=object)[neurons_of_interest]
    )
    meta_dict["cluster_channels"] = list(
        np.array(meta_dict["cluster_channels"], dtype=object)[neurons_of_interest]
    )
    meta_dict["uuids"] = list(
        np.array(meta_dict["uuids"], dtype=object)[neurons_of_interest]
    )
    return binned_spikes


def _bin_behavior_raw(behavior_key, behavior_data, intervals, params):
    """Continuous / lick behavior binned onto `intervals` -> (rows, T, dim), NOT yet NaN-cleaned or scaled (shared by the normal build and --custom_windows)."""
    beh_dim = MODALITY_INFO[behavior_key]["dim"]
    if behavior_key == "licks":
        lick_times = nap.Ts(behavior_data[behavior_key]["times"])
        behavior = nap.build_tensor(
            lick_times, intervals, bin_size=params["binsize"]
        )
    else:
        num_bins = ceil(params["interval_len"] / params["binsize"])

        if beh_dim == 1:
            raw_behavior = nap.Tsd(
                t=behavior_data[behavior_key]["times"],
                d=behavior_data[behavior_key]["values"],
            )
            behavior = nap.warp_tensor(
                raw_behavior, intervals, num_bins=num_bins
            )
        else:
            behavior = []
            for i in range(beh_dim):
                raw_behavior = nap.Tsd(
                    t=behavior_data[behavior_key]["times"],
                    d=behavior_data[behavior_key]["values"][:, i],
                )
                behavior.append(
                    nap.warp_tensor(
                        raw_behavior, intervals, num_bins=num_bins
                    )
                )
            behavior = np.stack(behavior, axis=0)

    if beh_dim > 1:
        behavior = behavior.transpose(1, 2, 0)
    else:
        behavior = behavior[..., np.newaxis]  # (B, T, 1)
    return behavior


def _write_custom_windows(args, params, streams, eid, spikes, uuids_all, meta_dict, binned_spikes, behavior_dict,
                          behavior_data, scale_stats, intervals, is_trial, trial_index):
    """--custom_windows: bin only the windows of a make_stretch.py json with the neuron set and the behavior scaling this session's normal build
    just derived (so the existing checkpoints see the same inputs), and write test_<eid>.h5 into --out_dir. One window is an ordinary trial
    window (same start / end as a row of the normal build); its spikes / behavior must reproduce that row. Nothing in the normal outputs or the
    shared vocab files is touched."""
    out_root = (args.out_dir or args.data_dir)
    if args.out_dir is None or Path(args.out_dir).resolve() == Path(args.data_dir).resolve():
        raise SystemExit("--custom_windows needs --out_dir different from --data_dir (it must never overwrite the real test h5)")
    js = json.load(open(args.custom_windows))
    if js["eid"] != eid:
        raise SystemExit(f"{args.custom_windows} is for {js['eid']}, not {eid}")
    w = np.asarray(js["windows"], dtype=np.float64)
    tw = int(js["trial_window"])
    n = len(w)
    ivs = nap.IntervalSet(start=w[:, 0], end=w[:, 1])
    if len(ivs) != n or not np.allclose(ivs.start, w[:, 0]):
        raise RuntimeError("custom windows were altered by nap.IntervalSet (overlapping windows?)")
    trow = int(np.argmin(np.abs(np.asarray(intervals.start) - w[tw, 0])))
    if abs(float(intervals.start[trow]) - w[tw, 0]) > 1e-6 or abs(float(intervals.end[trow]) - w[tw, 1]) > 1e-6 or is_trial[trow] != 1:
        raise SystemExit("trial_window does not match a trial window of this session's normal build")
    ordinal = int(trial_index[trow])

    pos = {u: i for i, u in enumerate(uuids_all)}
    keep_idx = np.asarray([pos[u] for u in meta_dict["uuids"]])
    sp = nap.build_tensor(spikes, ivs, bin_size=params["binsize"]).transpose(1, 2, 0)[..., keep_idx]
    smoothing_sigma = params.get("smoothing_sigma", 0)
    if smoothing_sigma > 0:
        sp = gaussian_filter1d(sp, sigma=smoothing_sigma, axis=1)
    if not np.array_equal(sp[tw], binned_spikes[trow]):
        raise SystemExit("the stretch's trial window does not reproduce the spikes of the normal build's trial row")

    beh = {}
    for key, ref in behavior_dict.items():
        if key in DISCRETE_BEHAVIOR:
            v = np.full(n, -1, dtype=np.int64)
            v[tw] = ref[trow]
        else:
            v = _bin_behavior_raw(key, behavior_data, ivs, params)
            np.nan_to_num(v, copy=False, nan=0.0)
            lo, hi = scale_stats[key]
            v = (v - lo) / (hi - lo + 1e-8) * 10.0
            if not np.allclose(v[tw], ref[trow]):
                raise SystemExit(f"behavior '{key}': the stretch's trial window does not reproduce the normal build's trial row")
        beh[key] = v

    c_is_trial = np.zeros(n, np.uint8)
    c_is_trial[tw] = 1
    c_trial_index = np.where(np.arange(n) < tw, ordinal - 1, ordinal).astype(np.int64)   # ITI rows: the trial preceding them
    c_gap = np.full(n, -1, np.int64)

    # same neurons, in the same order, as the existing test h5 (when it is there)
    old = Path(args.data_dir) / "neural" / "processed" / f"test_{eid}.h5"
    if old.exists():
        with h5py.File(old, "r") as f:
            for k in ("uuids", "cluster_regions"):
                if not np.array_equal(np.asarray(f["metadata"].attrs[k]).astype(str), np.asarray(meta_dict[k]).astype(str)):
                    raise SystemExit(f"metadata '{k}' differs from {old}: the neuron set is not the one the checkpoints were trained on")
        logger.info(f"neuron set equals {old.name}")
    else:
        logger.warning(f"{old} not found: neuron set not cross-checked")

    if np.array_equal(sp, np.round(sp)) and sp.max() < 256:
        sp = sp.astype(np.uint8)
    else:
        sp = sp.astype(np.float32)
    odir = Path(out_root) / "neural" / "processed"
    odir.mkdir(parents=True, exist_ok=True)
    path = odir / f"test_{eid}.h5"
    with h5py.File(path, "w") as f:
        for stream in streams:
            if stream == "spikes":
                f.create_dataset("spikes", data=sp)
            elif stream in params["behavior_keys"]:
                if stream in beh:
                    f.create_dataset(stream, data=beh[stream])
            else:
                raise NotImplementedError(f"Stream '{stream}' is not implemented.")
        f.create_dataset("start", data=w[:, 0])
        f.create_dataset("end", data=w[:, 1])
        f.create_dataset("is_trial", data=c_is_trial)
        f.create_dataset("gap_id", data=c_gap)
        f.create_dataset("trial_index", data=c_trial_index)
        meta_grp = f.create_group("metadata")
        for k, v in meta_dict.items():
            meta_grp.attrs[k] = v
        f.attrs["custom_windows"] = str(args.custom_windows)
    logger.info(f"Custom stretch ({n} windows, trial window #{tw} = trial_index {ordinal}) saved to {path}")


def main(args):
    data_dir: Path = args.data_dir
    eid: str = args.eid
    params: dict[str, Union[int, float, bool, str, tuple]] = load_params(args.params)
    streams: list[str] = args.streams

    cache_dir: Path = args.cache_dir or (data_dir / "neural" / "raw")
    one = ONE(
        base_url="https://openalyx.internationalbrainlab.org",
        username="intbrainlab",
        password="international",
        silent=True,
        cache_dir=str(cache_dir),
    )#.setup()

    # load data
    neural_dict, meta_dict, trials_data, behavior_data = prepare_data(one, eid, params)
    regions, _ = list_brain_regions(meta_dict)
    logger.info(f"Available brain regions: {list(regions)}.")
    uuids_all = [str(u) for u in meta_dict["uuids"]]       # cluster axis before any neuron filtering (--custom_windows maps back to it)

    # ------------------------------------------------------------------
    # Windows.  Every row of the output h5 is one window; `is_trial` says which
    # kind.  Trial windows are built exactly as before, so the trial subset of
    # the h5 is bit-identical whether or not non-trial windows are included.
    # ------------------------------------------------------------------
    trials_mask = trials_data["trials_mask"]
    trial_times = np.asarray(
        trials_data["trials_df"][params["align_time"]][trials_mask], dtype=np.float64
    )
    start: np.ndarray = trial_times + params["time_window"][0]
    end: np.ndarray = trial_times + params["time_window"][1]
    trial_intervals = nap.IntervalSet(start=start, end=end)
    # nap.IntervalSet sorts and JOINS overlapping windows.  The per-trial behavior
    # arrays are indexed by trial ordinal, so a join would silently desync them
    # from the spike rows -- fail loudly instead.
    if len(trial_intervals) != len(start) or not np.allclose(trial_intervals.start, start):
        raise RuntimeError(
            f"{len(start)} trial windows collapsed to {len(trial_intervals)}: the "
            f"{params['time_window']} windows overlap or are unsorted for {eid}."
        )

    if params.get("include_non_trial", True):
        iti = build_iti_intervals(
            np.asarray(trial_intervals.start), np.asarray(trial_intervals.end),
            interval_len=float(params["interval_len"]),
            guard=float(params.get("non_trial_guard", 0.2)),
            max_windows=params.get("non_trial_max_windows"),
            rng=np.random.default_rng(SEED),
        )
    else:
        iti = build_iti_intervals(np.zeros(0), np.zeros(0), 1.0)   # empty
    n_trial, n_iti = len(start), len(iti["start"])

    # One combined, time-sorted window set; labels carried through the sort so
    # every row keeps its provenance.
    all_start = np.concatenate([np.asarray(trial_intervals.start), iti["start"]])
    all_end = np.concatenate([np.asarray(trial_intervals.end), iti["end"]])
    is_trial = np.concatenate([np.ones(n_trial, np.uint8), np.zeros(n_iti, np.uint8)])
    gap_id = np.concatenate([np.full(n_trial, -1, np.int64), iti["gap_id"]])
    # trial row -> its own ordinal; ITI row -> the trial ordinal preceding the gap.
    trial_index = np.concatenate([np.arange(n_trial, dtype=np.int64), iti["prev_trial"]])
    order = np.argsort(all_start, kind="stable")
    all_start, all_end = all_start[order], all_end[order]
    is_trial, gap_id, trial_index = is_trial[order], gap_id[order], trial_index[order]

    intervals = nap.IntervalSet(start=all_start, end=all_end)
    if len(intervals) != len(all_start) or not np.allclose(intervals.start, all_start):
        raise RuntimeError("combined window set was altered by nap.IntervalSet.")
    logger.info(
        f"Windows: {n_trial} trial + {n_iti} non-trial = {len(intervals)} "
        f"({n_iti / max(n_trial, 1):.1f}x); task span "
        f"{all_start.min():.1f}-{all_end.max():.1f}s, "
        f"covered {float((all_end - all_start).sum()):.0f}s."
    )

    # construct spike timeseries
    cluster_ids: np.ndarray = np.unique(neural_dict["spike_clusters"])
    spikes = nap.TsGroup({
        cluster_id: nap.Ts(
            t=neural_dict["spike_times"][neural_dict["spike_clusters"] == cluster_id]
        ) for cluster_id in cluster_ids
    })

    # bin and transpose
    binned_spikes = nap.build_tensor(
        spikes, intervals, bin_size=params["binsize"]
    ).transpose(1, 2, 0)
    logger.info(
        f"""Before region filtering:
            # trials = {binned_spikes.shape[0]}
            # time Bins = {binned_spikes.shape[1]}
            # units = {binned_spikes.shape[2]}"""
    )

    # filter by firing rate first, then keep regions with enough active neurons
    binned_spikes = filter_active_neurons(
        binned_spikes, meta_dict, params, row_mask=(is_trial == 1)
    )

    min_n = int(params.get("min_neurons_per_region", 50))
    cluster_regions_arr = np.asarray(meta_dict["cluster_regions"], dtype=object)
    unique, counts = np.unique(cluster_regions_arr, return_counts=True)
    keep_regions = [
        r for r, c in zip(unique.tolist(), counts.tolist())
        if c > min_n and r not in EXCLUDE_REGIONS
    ]
    drop_regions = [
        (r, c) for r, c in zip(unique.tolist(), counts.tolist())
        if c <= min_n or r in EXCLUDE_REGIONS
    ]
    logger.info(
        f"Per-region active-neuron counts: "
        f"{dict(zip(unique.tolist(), counts.tolist()))}"
    )
    logger.info(
        f"Keeping {len(keep_regions)} region(s) with > {min_n} active neurons: {keep_regions}. "
        f"Dropping {len(drop_regions)}: {drop_regions}."
    )
    if not keep_regions:
        raise RuntimeError(
            f"No regions in session {eid} have > {min_n} active neurons. "
            f"Lower 'min_neurons_per_region' or 'fr_threshold'."
        )
    binned_spikes = filter_neurons_by_region(binned_spikes, meta_dict, regions_of_interest=keep_regions)
    logger.info(
        f"""After region filtering:
            # trials = {binned_spikes.shape[0]}
            # time Bins = {binned_spikes.shape[1]}
            # units = {binned_spikes.shape[2]}"""
    )

    # smooth time bins using a Gaussian kernel
    smoothing_sigma = params.get("smoothing_sigma", 0)
    if smoothing_sigma > 0:
        logger.info(f"Smoothing spikes along time dimension with sigma={smoothing_sigma} bins.")
        binned_spikes = gaussian_filter1d(binned_spikes, sigma=smoothing_sigma, axis=1)

    # bin behavior data
    behavior_dict = {}
    scale_stats = {}
    for behavior_key in params["behavior_keys"]:
        if behavior_key not in behavior_data:
            # Loader skipped it (e.g. session has no body camera); omit the stream.
            logger.warning(f"Behavior '{behavior_key}' unavailable for {eid}; omitting from output.")
            continue
        if behavior_key in DISCRETE_BEHAVIOR:
            raw = behavior_data[behavior_key][trials_mask]
            unique_values = np.unique(raw).tolist()
            logger.info(
                f"""Binning {behavior_key}:
                    # trials = {raw.shape[0]}
                    # category = {len(unique_values)} with raw values {unique_values}"""
            )
            # Encode to canonical codes AFTER masking: the trial mask has already
            # dropped no-go (choice == 0) / unbiased trials, so only canonical
            # values remain and encode_discrete won't raise.
            codes = encode_discrete(behavior_key, raw)
            # block / choice / reward are trial-scoped and simply undefined between
            # trials.  Non-trial rows get the sentinel -1, which BaseDataset turns
            # into an all-zero one-hot ("no class active") rather than a category.
            behavior = np.full(len(intervals), -1, dtype=np.int64)
            behavior[is_trial == 1] = codes[trial_index[is_trial == 1]]
        else:
            behavior = _bin_behavior_raw(behavior_key, behavior_data, intervals, params)

            perc_nans = np.mean(np.isnan(behavior))
            if perc_nans > 0:
                np.nan_to_num(behavior, copy=False, nan=0.0)

            # Scale from the TRIAL rows only, so the trial subset stays
            # bit-identical to a trials-only run.  Non-trial rows may land outside
            # [0, 10]; harmless, since model.input_norm z-scores with train stats.
            trial_vals = behavior[is_trial == 1]
            min_val = trial_vals.min(axis=(0, 1), keepdims=True)
            max_val = trial_vals.max(axis=(0, 1), keepdims=True)
            scale_stats[behavior_key] = (min_val, max_val)
            behavior = (behavior - min_val) / (max_val - min_val + 1e-8) * 10.0
            
            logger.info(
                f"""Binning {behavior_key}:
                    # trials = {behavior.shape[0]}
                    # time Bins = {behavior.shape[1]}
                    # dimensions = {behavior.shape[2]}
                    # % NaNs = {perc_nans*100:.4f}%
                    # max/Min = {behavior.max():.4f}/{behavior.min():.4f}"""
            )
        behavior_dict[behavior_key] = behavior

    if args.custom_windows is not None:
        _write_custom_windows(args, params, streams, eid, spikes, uuids_all, meta_dict, binned_spikes, behavior_dict,
                              behavior_data, scale_stats, intervals, is_trial, trial_index)
        return

    # ------------------------------------------------------------------
    # Split.  Trials keep the historical permutation exactly (same SEED, same
    # first draw off the same generator), so the trial split is unchanged.
    # Non-trial windows are split by GAP rather than by window, so temporally
    # adjacent windows never straddle two splits; windows sitting within
    # `split_guard` of a trial in a DIFFERENT split are then dropped, which
    # closes the remaining leakage path.  Within each split, trial rows are
    # written FIRST, so `is_trial` is a contiguous prefix and the first N rows
    # (what the calibration buffer reads) are always trials.
    # ------------------------------------------------------------------
    trial_rows = np.flatnonzero(is_trial == 1)
    iti_rows = np.flatnonzero(is_trial == 0)

    rng = np.random.default_rng(SEED)
    perm_ids: np.ndarray = rng.permutation(n_trial)
    # 80% train / 10% val / 10% test
    train_boundary = int(n_trial * 0.8)
    val_boundary = train_boundary + int(n_trial * 0.1)
    partition_ids: dict[str, np.ndarray] = {
        "train": trial_rows[perm_ids[:train_boundary]],
        "val": trial_rows[perm_ids[train_boundary:val_boundary]],
        "test": trial_rows[perm_ids[val_boundary:]],
    }
    n_trial_per_split = {k: len(v) for k, v in partition_ids.items()}

    n_leak = 0
    if n_iti:
        split_of_row = np.empty(len(intervals), dtype="<U5")
        for name, ids in partition_ids.items():
            split_of_row[ids] = name

        # Assign whole gaps, balancing by window count rather than gap count.
        iti_gaps = gap_id[iti_rows]
        gaps, counts = np.unique(iti_gaps, return_counts=True)
        gperm = np.random.default_rng(SEED + 1).permutation(len(gaps))
        frac = np.cumsum(counts[gperm]) / counts.sum()
        gap_split = {
            int(gaps[gi]): ("train" if f <= 0.8 else "val" if f <= 0.9 else "test")
            for f, gi in zip(frac, gperm)
        }
        row_split = np.array([gap_split[int(g)] for g in iti_gaps])

        # Guard band: a window's temporal neighbours are the trial closing its gap
        # and the one opening the next.  Drop it if either is in another split and
        # sits closer than `split_guard`.
        prev_ord = trial_index[iti_rows]
        next_ord = np.minimum(prev_ord + 1, n_trial - 1)
        prev_row, next_row = trial_rows[prev_ord], trial_rows[next_ord]
        d_prev = all_start[iti_rows] - all_end[prev_row]
        d_next = all_start[next_row] - all_end[iti_rows]
        guard_s = float(params.get("split_guard", 1.0))
        leak = (
            ((split_of_row[prev_row] != row_split) & (d_prev < guard_s))
            | ((split_of_row[next_row] != row_split) & (d_next < guard_s))
        )
        n_leak = int(leak.sum())
        for name in partition_ids:
            sel = iti_rows[(~leak) & (row_split == name)]
            partition_ids[name] = np.concatenate([partition_ids[name], sel])

    logger.info(
        f"Split (trial + non-trial):\n"
        f"Train: {len(partition_ids['train'])} "
        f"({n_trial_per_split['train']} + {len(partition_ids['train']) - n_trial_per_split['train']})\n"
        f"Val: {len(partition_ids['val'])} "
        f"({n_trial_per_split['val']} + {len(partition_ids['val']) - n_trial_per_split['val']})\n"
        f"Test: {len(partition_ids['test'])} "
        f"({n_trial_per_split['test']} + {len(partition_ids['test']) - n_trial_per_split['test']})\n"
        f"Dropped {n_leak}/{n_iti} non-trial windows within {params.get('split_guard', 1.0)}s "
        f"of a trial in another split."
    )

    # Merge this session's regions / subject / eid into the shared vocab files.
    # The model maps subject + eid through nn.Embedding tables built from
    # subjects.txt / sessions.txt and raises on any missing ID, so all three must
    # stay in sync with the processed corpus as sessions are added.  The union is
    # concurrency-safe (flock), so per-EID jobs can run in parallel.
    neural_dir = args.vocab_dir or Path(__file__).resolve().parent
    new_regions = union_into_vocab(
        neural_dir / "regions.txt", np.unique(meta_dict["cluster_regions"]).tolist()
    )
    logger.info(f"regions.txt: added {new_regions}" if new_regions else "regions.txt: no new regions")
    new_subjects = union_into_vocab(
        neural_dir / "subjects.txt", [meta_dict["subject"]], header=_SUBJECTS_HEADER
    )
    logger.info(f"subjects.txt: added {new_subjects}" if new_subjects else "subjects.txt: no new subjects")
    new_sessions = union_into_vocab(
        neural_dir / "sessions.txt", [eid], header=_SESSIONS_HEADER
    )
    logger.info(f"sessions.txt: added {new_sessions}" if new_sessions else "sessions.txt: no new sessions")

    # Counts are small integers at 16.7 ms bins; float64 costs 8x the disk for no
    # information (BaseDataset casts to float32 on read), and the row count is now
    # several times larger.  Smoothed spikes are not integral, so they stay float32.
    if np.array_equal(binned_spikes, np.round(binned_spikes)) and binned_spikes.max() < 256:
        binned_spikes = binned_spikes.astype(np.uint8)
    else:
        binned_spikes = binned_spikes.astype(np.float32)
    logger.info(f"Storing spikes as {binned_spikes.dtype} (max count {binned_spikes.max()}).")

    output_root = data_dir / "neural" / "processed"
    output_root.mkdir(parents=True, exist_ok=True)
    for partition, ids in partition_ids.items():
        output_path = output_root / f"{partition}_{eid}.h5"
        with h5py.File(output_path, "w") as f:
            for stream in streams:
                if stream == "spikes":
                    f.create_dataset("spikes", data=binned_spikes[ids])
                elif stream in params["behavior_keys"]:
                    if stream in behavior_dict:
                        f.create_dataset(stream, data=behavior_dict[stream][ids])
                    # else: loader skipped it (e.g. no body camera) — omit from h5;
                    # BaseDataset tolerates a per-session-absent behavior stream.
                else:
                    raise NotImplementedError(f"Stream '{stream}' is not implemented.")
            f.create_dataset("start", data=intervals.start[ids])
            f.create_dataset("end", data=intervals.end[ids])
            # Per-row provenance.  `is_trial` is what BaseDataset / eval read to
            # separate trial from non-trial scoring; `gap_id` (-1 on trial rows) is
            # the split unit; `trial_index` is the row's own trial ordinal, or the
            # ordinal of the trial preceding its gap.
            f.create_dataset("is_trial", data=is_trial[ids])
            f.create_dataset("gap_id", data=gap_id[ids])
            f.create_dataset("trial_index", data=trial_index[ids])
            meta_grp = f.create_group("metadata")
            for k, v in meta_dict.items():
                meta_grp.attrs[k] = v
        logger.info(f"Precached data saved to {output_path}")

    final_regions = np.unique(meta_dict["cluster_regions"]).tolist()
    final_counts = {
        r: int((np.asarray(meta_dict["cluster_regions"], dtype=object) == r).sum())
        for r in final_regions
    }
    logger.info(
        f"Final brain regions kept for {eid} ({len(final_regions)}): {final_regions}. "
        f"Active neurons per region: {final_counts}."
    )


if __name__ == "__main__":
    args = parse_args()
    main(args)