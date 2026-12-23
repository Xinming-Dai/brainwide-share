from typing import Any, Union


import numpy as np
import pandas as pd
import logging

from iblutil.numerical import ismember
from iblatlas.regions import BrainRegions
from one.alf.exceptions import ALFObjectNotFound
from brainbox.io.one import (
    SpikeSortingLoader, 
    SessionLoader
)
from brainbox.behavior.dlc import get_speed, likelihood_threshold

from src.constants import ALLEN_EYE_MODS, DISCRETE_BEHAVIOR, CONTINUOUS_BEHAVIOR, DISCRETE_CODES

logger = logging.getLogger(__name__)


def load_spiking_data(
    one: Any,
    pid: str,
    compute_metrics: bool = False,
    qc: int | None = None,
    *,
    eid: str = "",
    pname: str = "",
) -> tuple[dict[str, np.ndarray] | None, pd.DataFrame | None]:
        
    spike_loader = SpikeSortingLoader(pid=pid, one=one, eid=eid, pname=pname)

    spikes, clusters, channels = spike_loader.load_spike_sorting()
    clusters_labeled = SpikeSortingLoader.merge_clusters(
        spikes, clusters, channels, compute_metrics=compute_metrics
    )

    if clusters_labeled is None:
        return None, None
    clusters_labeled_df = clusters_labeled.to_df()

    if qc is None:
        return spikes, clusters_labeled_df

    iok = clusters_labeled_df["label"] >= qc
    selected_clusters = clusters_labeled_df[iok]
    spike_idx, ib = ismember(spikes["clusters"], selected_clusters.index.to_numpy())
    selected_clusters.reset_index(drop=True, inplace=True)
    selected_spikes = {k: v[spike_idx] for k, v in spikes.items()}
    selected_spikes["clusters"] = selected_clusters.index.to_numpy()[ib].astype(np.int32)
    return selected_spikes, selected_clusters


def merge_probes(
    spikes_list: list[dict[str, np.ndarray]],
    clusters_list: list[pd.DataFrame],
) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    assert len(clusters_list) == len(spikes_list), "Mismatched list lengths"
    assert all(isinstance(s, dict) for s in spikes_list)
    assert all(isinstance(c, pd.DataFrame) for c in clusters_list)

    merged_spikes: list[dict[str, np.ndarray]] = []
    merged_clusters: list[pd.DataFrame] = []
    cluster_max: int = 0

    for clusters, spikes in zip(clusters_list, spikes_list):
        spikes["clusters"] += cluster_max
        cluster_max = clusters.index.max() + 1
        merged_spikes.append(spikes)
        merged_clusters.append(clusters)

    merged_clusters_df = pd.concat(merged_clusters, ignore_index=True)
    merged_spikes_dict = {
        k: np.concatenate([s[k] for s in merged_spikes]) for k in merged_spikes[0].keys()
    }
    sort_idx = np.argsort(merged_spikes_dict["times"], kind="stable")
    merged_spikes_sorted = {k: v[sort_idx] for k, v in merged_spikes_dict.items()}
    return merged_spikes_sorted, merged_clusters_df


def load_trials_and_mask(
    one: Any,
    eid: str,
    min_rt: float = 0.0,
    max_rt: float = 10.0,
    nan_exclude: Union[str, list[str]] = "default",
    min_trial_len: float | None = None,
    max_trial_len: float | None = 10.0,
    exclude_unbiased: bool = False,
    exclude_nochoice: bool = True,
    sess_loader: SessionLoader | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    if nan_exclude == "default":
        nan_exclude = [
            "stimOn_times",
            "choice",
            "feedback_times",
            "probabilityLeft",
            "firstMovement_times",
            "feedbackType",
        ]

    if sess_loader is None:
        sess_loader = SessionLoader(one=one, eid=eid)

    if sess_loader.trials.empty:
        sess_loader.load_trials()

    query = ""
    if min_rt is not None:
        query += f"(firstMovement_times - stimOn_times < {min_rt})"
    if max_rt is not None:
        query += f" | (firstMovement_times - stimOn_times > {max_rt})"
    if min_trial_len is not None:
        query += f" | (feedback_times - goCue_times < {min_trial_len})"
    if max_trial_len is not None:
        query += f" | (feedback_times - goCue_times > {max_trial_len})"
    for event in nan_exclude:
        query += f" | {event}.isnull()"
    if exclude_unbiased:
        query += " | (probabilityLeft == 0.5)"
    if exclude_nochoice:
        query += " | (choice == 0)"
    if min_rt is None and query.startswith(" | "):
        query = query[3:]

    mask = ~sess_loader.trials.eval(query)
    return sess_loader.trials, mask


def list_brain_regions(
    neural_dict: dict[str, Any], *, single_region: bool = False
) -> tuple[list[np.ndarray], np.ndarray]:
    brainreg = BrainRegions()
    beryl_reg = brainreg.acronym2acronym(neural_dict["cluster_regions"], mapping="Beryl")
    unique_regions = np.unique(beryl_reg)

    if single_region:
        regions = [np.array([region]) for region in unique_regions]
    else:
        regions = [unique_regions]

    return regions[0], beryl_reg


def create_intervals(
    start_time: float, end_time: float, interval_len: float
) -> np.ndarray:
    interval_begs = np.arange(start_time, end_time - interval_len, interval_len)
    interval_ends = np.arange(start_time + interval_len, end_time, interval_len)
    return interval_begs, interval_ends


def load_behavior_data(
    one: Any,
    eid: str,
    trials_df: pd.DataFrame,
    behavior_keys: list[str] | None = None,
) -> dict[str, np.ndarray]:

    if behavior_keys is None:
        behavior_keys = DISCRETE_BEHAVIOR + CONTINUOUS_BEHAVIOR

    sess_loader = SessionLoader(one=one, eid=eid)

    behavior_data: dict[str, np.ndarray] = {}
    for key in behavior_keys:
        if key in ALLEN_EYE_MODS:
            continue                       # Allen VBN only (skills/mighty_mouse_encoding/scripts/align_allen_pupil.py), not an IBL stream
        if key in trials_df.columns:
            behavior_data[key] = trials_df[key].to_numpy()
        elif key == "block":
            behavior_data[key] = trials_df["probabilityLeft"].to_numpy()
        elif key == "reward":
            behavior_data[key] = (trials_df["rewardVolume"] > 1).astype(int).to_numpy()
        elif key == "wheel":
            sess_loader.load_wheel()
            behavior_data[key] = {
                "times": sess_loader.wheel["times"].to_numpy(),
                "values": np.abs(sess_loader.wheel["velocity"].to_numpy()),
            }
        elif key == "licks":
            licks = one.load_object(eid, "licks", collection="alf")
            lick_times = licks["times"]
            behavior_data[key] = {
                "times": lick_times, "values": None,
            }
        elif key == "body_motion_energy":
            # Body camera is not recorded in every IBL session; skip (don't add the
            # key) when it's missing so body-cam-less sessions still preprocess.
            try:
                sess_loader.load_motion_energy(views=["body"])
                behavior_data[key] = {
                    "times": sess_loader.motion_energy["bodyCamera"]["times"].to_numpy(),
                    "values": sess_loader.motion_energy["bodyCamera"]["bodyMotionEnergy"].to_numpy(),
                }
            except ALFObjectNotFound:
                logger.warning(f"Session {eid} has no body camera motion energy; skipping '{key}'.")
        elif key == "tail_speed":
            # Tail tracking lives on the body camera.  Prefer lightningPose if the
            # session has it; older sessions only ship the traditional DLC table.
            # Skip (don't add the key) when the body camera / tail keypoint is absent.
            try:
                video_features = one.load_object(eid, "bodyCamera", collection="alf")
                pose = video_features["lightningPose"] if "lightningPose" in video_features else video_features["dlc"]
                lp = likelihood_threshold(pose, threshold=0.9)
                lp_times = video_features["times"]
                behavior_data[key] = {
                    "times": lp_times,
                    "values": get_speed(lp, lp_times, "body", feature="tail_start"),
                }
            except (ALFObjectNotFound, KeyError) as e:
                logger.warning(f"Session {eid} has no body-camera tail tracking ({e!r}); skipping '{key}'.")
        elif "-" in key:
            side, part = key.split("-")
            assert side in ["left", "right"], f"Invalid camera side: {side}"
            assert part in ["whisker", "pupil", "paw", "nose"], f"Invalid behavior part: {part}"
            camera = f"{side}Camera"
            if part == "whisker":
                sess_loader.load_motion_energy(views=[side])
                behavior_data[key] = {
                    "times": sess_loader.motion_energy[camera]["times"].to_numpy(),
                    "values": sess_loader.motion_energy[camera]["whiskerMotionEnergy"].to_numpy(),
                }
            elif part in ["paw", "nose"]:
                video_features = one.load_object(eid, camera, collection="alf")
                lp = likelihood_threshold(video_features["lightningPose"], threshold=0.9)
                lp_times = video_features["times"]
                if part == "paw":
                    paw_speed_l = get_speed(lp, lp_times, side, feature="paw_l")
                    paw_speed_r = get_speed(lp, lp_times, side, feature="paw_r")
                    values = np.stack([paw_speed_l, paw_speed_r], axis=1)
                elif part == "nose":
                    nose_speed = get_speed(lp, lp_times, side, feature="nose_tip")
                    values = nose_speed
                behavior_data[key] = {"times": lp_times, "values": values}
            elif part == "pupil":
                lp = one.load_object(eid, camera, attribute=["lightningPose", "times"])
                times = lp["times"]
                lp = lp["lightningPose"]
                values = np.fabs(lp["pupil_right_r_x"] - lp["pupil_left_r_x"])
                behavior_data[key] = {"times": times, "values": values}
        else:
            raise ValueError(f"Unknown behavior key: {key}")

    # Discrete behaviors are returned RAW here and encoded to canonical codes in
    # preprocess.py *after* the trial mask is applied.  The mask drops no-go
    # (choice == 0), unbiased blocks, etc.; encoding before it would raise on those
    # out-of-canonical values (e.g. choice 0.0 has no code in {-1, 1}).
    return behavior_data


def encode_discrete(key: str, values: np.ndarray) -> np.ndarray:
    """Map a discrete behavior to canonical, session-independent integer codes.

    Uses ``src.constants.DISCRETE_CODES`` so code k denotes the same raw value in
    every session (a per-session ``np.unique`` would make multi-session one-hots
    inconsistent and could overflow the fixed one-hot width).  Raises on any value
    outside the canonical set so a surprise (e.g. a no-go choice) surfaces loudly
    instead of silently shifting codes.
    """
    codes = DISCRETE_CODES[key]
    values = np.asarray(values)
    if key == "block":
        # probabilityLeft is a float; snap to the nearest canonical value.
        canon = np.array(sorted(codes), dtype=float)                 # [0.2, 0.5, 0.8]
        code_of = np.array([codes[k] for k in sorted(codes)], dtype=np.int64)
        nearest = np.argmin(np.abs(values[:, None] - canon[None, :]), axis=1)
        ok = np.isclose(values, canon[nearest], atol=0.05)
        if not ok.all():
            bad = sorted({float(v) for v, good in zip(values, ok) if not good})
            raise ValueError(f"block values {bad} not within tolerance of {list(canon)}")
        return code_of[nearest]
    out = np.empty(len(values), dtype=np.int64)
    for i, v in enumerate(values):
        iv = int(round(float(v)))
        if iv not in codes:
            raise ValueError(f"{key} value {v!r} not in canonical codes {sorted(codes)}")
        out[i] = codes[iv]
    return out


def prepare_data(
    one: Any, eid: str, params: dict[str, Any]
) -> tuple[
    dict[str, Any] | None,
    dict[str, Any] | None,
    dict[str, Any] | None,
]:
    pids, probe_names = one.eid2pid(eid)
    details = one.get_details(eid)
    logger.info(f"Merge {len(probe_names)} probes for session EID: {eid}")

    clusters_list: list[pd.DataFrame] = []
    spikes_list: list[dict[str, np.ndarray]] = []

    for pid, probe_name in zip(pids, probe_names):
        tmp_spikes, tmp_clusters = load_spiking_data(
            one, pid, eid=eid, pname=probe_name
        )
        if tmp_spikes is None or tmp_clusters is None:
            return None, None, None, None, None
        tmp_clusters["pid"] = pid
        spikes_list.append(tmp_spikes)
        clusters_list.append(tmp_clusters)

    spikes, clusters = merge_probes(spikes_list, clusters_list)

    trials_df, trials_mask = load_trials_and_mask(one=one, eid=eid)

    # define brain parcellation
    brainreg = BrainRegions()
    cluster_regions = brainreg.acronym2acronym(
        clusters["acronym"].to_numpy(), mapping="Beryl"
    )

    neural_dict: dict[str, Any] = {
        "spike_times": spikes["times"],
        "spike_clusters": spikes["clusters"],
    }

    trials_data: dict[str, Any] = {
        "trials_df": trials_df,
        "trials_mask": trials_mask,
    }

    meta_data: dict[str, Any] = {
        "eid": eid,
        "subject": details["subject"],
        "lab": details["lab"],
        "cluster_channels": list(clusters["channels"]),
        "cluster_regions": list(cluster_regions),
        "uuids": list(clusters["uuids"]),
    }

    behavior_data = load_behavior_data(
        one, eid, trials_df,
        behavior_keys=params.get("behavior_keys", None),
    )

    return neural_dict, meta_data, trials_data, behavior_data



def merge_windows(
    start: np.ndarray, end: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Merge overlapping / touching ``[start, end]`` windows.

    Inputs must be sorted by ``start``.  Returns ``(block_start, block_end,
    block_last_idx)`` where ``block_last_idx[b]`` is the input index of the last
    window absorbed into block ``b`` — used to attribute each inter-block gap to
    the trial that precedes it.  Trial windows on IBL sessions never actually
    overlap (the smallest inter-trial gap is well above zero), but merging makes
    the gap construction below correct by definition rather than by luck.
    """
    b_start = [float(start[0])]
    b_end = [float(end[0])]
    b_last = [0]
    for i in range(1, len(start)):
        if start[i] <= b_end[-1]:
            b_end[-1] = max(b_end[-1], float(end[i]))
            b_last[-1] = i
        else:
            b_start.append(float(start[i]))
            b_end.append(float(end[i]))
            b_last.append(i)
    return np.array(b_start), np.array(b_end), np.array(b_last, dtype=np.int64)


def build_iti_intervals(
    trial_start: np.ndarray,
    trial_end: np.ndarray,
    interval_len: float,
    guard: float = 0.2,
    window_gap: float = 1e-3,
    max_windows: int | None = None,
    rng: np.random.Generator | None = None,
) -> dict[str, np.ndarray]:
    """Tile the inter-trial gaps with fixed-length non-trial windows.

    The task period ``[trial_start.min(), trial_end.max()]`` minus the (guard-
    dilated) kept-trial windows is tiled left-to-right with windows of exactly
    ``interval_len`` seconds, so every non-trial row bins to the same number of
    time bins as a trial row and needs no special handling downstream.  The gaps
    also absorb the trials dropped by ``load_trials_and_mask`` — those are real
    task time, just without usable trial-level labels.

    Args:
        trial_start / trial_end: kept-trial window bounds, sorted by start.
        interval_len: window length in seconds (match the trial window length).
        guard: seconds left untiled on each side of a trial window, so a
            non-trial window never abuts trial-locked activity.
        window_gap: seconds left between consecutive windows.  Non-zero because
            ``nap.IntervalSet`` silently shaves a microsecond off any interval
            whose end equals the next interval's start.
        max_windows: optional cap; windows are subsampled uniformly at random
            (``rng``) when the tiling yields more than this.

    Returns:
        Dict of ``start``, ``end``, ``gap_id`` (which inter-trial gap the window
        came from — the unit the train/val/test split is taken over, so that
        temporally adjacent windows never straddle splits) and ``prev_trial``
        (index into the kept-trial arrays of the trial closing that gap).
    """
    empty = {k: np.zeros(0, dtype=np.float64 if k in ("start", "end") else np.int64)
             for k in ("start", "end", "gap_id", "prev_trial")}
    if len(trial_start) < 2 or interval_len <= 0:
        return empty

    b_start, b_end, b_last = merge_windows(np.asarray(trial_start), np.asarray(trial_end))
    if len(b_start) < 2:
        return empty

    step = interval_len + window_gap
    starts, ends, gap_ids, prev_trials = [], [], [], []
    for g in range(len(b_start) - 1):
        lo = b_end[g] + guard
        hi = b_start[g + 1] - guard
        n = int(np.floor((hi - lo + window_gap) / step))
        if n <= 0:
            continue
        w = lo + np.arange(n) * step
        starts.append(w)
        ends.append(w + interval_len)
        gap_ids.append(np.full(n, g, dtype=np.int64))
        prev_trials.append(np.full(n, b_last[g], dtype=np.int64))

    if not starts:
        return empty
    out = {
        "start": np.concatenate(starts),
        "end": np.concatenate(ends),
        "gap_id": np.concatenate(gap_ids),
        "prev_trial": np.concatenate(prev_trials),
    }
    if max_windows is not None and len(out["start"]) > int(max_windows):
        rng = rng or np.random.default_rng(0)
        keep = np.sort(rng.choice(len(out["start"]), int(max_windows), replace=False))
        out = {k: v[keep] for k, v in out.items()}
    return out
