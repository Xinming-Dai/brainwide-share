"""Allen VBN prep/<id>.npz -> the neural h5 files the loader reads (trial rows only).  The Allen twin of
src/datasets/neural/preprocess.py (same window length, 60 bins, rate and region filters, behavior scaling, 80/10/10 split with
SEED 42), without ONE / pynapple.  Input: ``<allen_root>/prep/<id>.npz`` written by Lenny's scripts/prep_allen.py.

Windows.  One per image change of the ACTIVE block (``flash_stimulus_block == 0``), catch trials included: -0.2 s to +0.8 s of
``flash_start_time`` of the change flash (the time on the screen; ``trial_change_time_no_display_delay`` is ~45 ms earlier).  Each
trial is matched to the active-block flash nearest to its planned time (must be within 0.2 s).  Go trials land on the change flash,
catch trials (no image change) on an ordinary flash at the scheduled time.  Windows must not overlap and must lie
inside the time range of BOTH cameras (otherwise the keypoints cannot be aligned): offenders are dropped and counted.
60 equal bins of 1/60 s across [start, end].

Written, per split (80 % / 10 % / 10 % of the trials, ``np.random.default_rng(42).permutation``, as IBL):
    <out_root>/neural/processed/{train,val,test}_<id>.h5
        spikes (rows, 60, N) uint8 | wheel (rows, 60, 1) running speed, linear interpolation at the bin centres | licks (rows, 60, 1)
        counts per bin | both scaled (x - min) / (max - min + 1e-8) * 10 on the trial rows, NaN -> 0 first (as IBL) |
        reward (rows,) int64: 1 when a reward was delivered on the trial, else 0 | start, end | is_trial (all 1) | gap_id (all -1) |
        trial_index | metadata attrs: uuids (unit ids), cluster_regions, cluster_channels (placeholder 0), subject (= session id), eid (= session id), lab ("allen")
    <out_root>/vocab/{sessions,subjects,regions}.txt   (union with what is there; file-locked)
    <out_root>/neural/mm_allen_report.csv              (one line per session: windows, dropped, neurons, regions)
Only trial rows exist (no inter-trial windows).  Pupil streams are NOT written (arms A and C do not use them).

Neurons: rate over the trial windows > 1 Hz, then only regions with more than 50 neurons are kept.  ``--region_level acronym``
(default) maps Allen CCF acronyms to parent areas (VISp2/3 -> VISp, DG-mo -> DG, LGd-sh -> LGd, SCig / SCiw -> SCm, SCop / SCsg -> SCs);
``--region_level group`` uses Lenny's coarse groups (visctx / thal / hpc / midbrain), which keeps many more neurons.

    python -I make_allen_neural.py --eid 1062755779 --allen_root /projects/beez/laharon/allen_vbn --out_root <ROOT>
    python -I make_allen_neural.py --self_test
"""
from __future__ import annotations

import argparse
import fcntl
import re
import sys
from pathlib import Path

import h5py
import numpy as np

SEED = 42
N_BINS = 60
PRE, POST = -0.2, 0.8
FR_THRESHOLD = 1.0          # Hz
MIN_NEURONS = 50            # a region needs MORE than this many active neurons
EXCLUDE_REGIONS = {"root", "void", "other"}
SCM = {"SCig", "SCiw", "SCdg", "SCdw"}


def parent_area(a: str) -> str:
    """Allen CCF acronym -> parent area (layers and sub-layers merged)."""
    a = str(a)
    if a.startswith("VIS"):
        return re.match(r"VIS[a-z]*", a).group(0)
    if a.startswith("DG"):
        return "DG"
    if a.startswith("LGd"):
        return "LGd"
    if a in SCM:
        return "SCm"
    if a.startswith("SC"):
        return "SCs"
    return a


def match_windows(change_t: np.ndarray, flash_t: np.ndarray, tol: float = 0.2):
    """Nearest flash per planned change time.  Returns (screen_time, kept_mask)."""
    idx = np.abs(flash_t[None, :] - change_t[:, None]).argmin(1)
    s = flash_t[idx]
    return s, np.abs(s - change_t) < tol


def bin_spikes(spike_times: np.ndarray, off: np.ndarray, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """(rows, N_BINS, N) counts; bin k of a row covers [start + k/60 dur, start + (k+1)/60 dur)."""
    frac = np.arange(N_BINS + 1) / N_BINS
    edges = start[:, None] + frac[None, :] * (end - start)[:, None]          # (W, 61)
    out = np.zeros((len(start), N_BINS, len(off) - 1), np.uint8)
    for i in range(len(off) - 1):
        st = spike_times[off[i]:off[i + 1]]
        c = np.searchsorted(st, edges.ravel(), side="left").reshape(edges.shape)
        out[:, :, i] = np.clip(np.diff(c, axis=1), 0, 255)
    return out


def bin_continuous(t: np.ndarray, v: np.ndarray, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """Linear interpolation of a (t, v) series at the 60 bin centres of every window -> (rows, 60, 1)."""
    ok = np.isfinite(t) & np.isfinite(v)
    centres = start[:, None] + (np.arange(N_BINS) + 0.5)[None, :] / N_BINS * (end - start)[:, None]
    return np.interp(centres.ravel(), t[ok], v[ok]).reshape(-1, N_BINS, 1)


def bin_events(ev: np.ndarray, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    ev = np.sort(ev[np.isfinite(ev)])
    frac = np.arange(N_BINS + 1) / N_BINS
    edges = start[:, None] + frac[None, :] * (end - start)[:, None]
    c = np.searchsorted(ev, edges.ravel(), side="left").reshape(edges.shape)
    return np.diff(c, axis=1)[..., None].astype(np.float64)


def scale10(x: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(x, nan=0.0)
    lo, hi = x.min(axis=(0, 1), keepdims=True), x.max(axis=(0, 1), keepdims=True)
    return ((x - lo) / (hi - lo + 1e-8) * 10.0).astype(np.float32)


def union_vocab(path: Path, entries, header: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch(exist_ok=True)
    with open(path, "r+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            have = {s for line in f if (s := line.strip()) and not s.startswith("#")}
            merged = sorted(have | {str(e) for e in entries})
            f.seek(0)
            f.truncate()
            if header:
                f.write(header if header.endswith("\n") else header + "\n")
            f.write("\n".join(merged) + "\n")
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def build(d, eid: str, region_level: str = "acronym", verbose: bool = True):
    """All arrays of one session from the npz dict ``d``.  Returns a dict ready to write, plus a report dict."""
    ct = np.asarray(d["trial_change_time_no_display_delay"], np.float64)
    has_t = np.isfinite(ct)
    fl_ok = np.asarray(d["flash_stimulus_block"]) == 0            # ALL active-block flashes: a catch trial has no change flash,
                                                                  # its planned time falls on an ordinary flash (go trials: the change flash)
    flash_t = np.asarray(d["flash_start_time"], np.float64)[fl_ok]
    flash_t = flash_t[np.isfinite(flash_t)]                       # a NaN would win argmin in match_windows
    trial_ord = np.flatnonzero(has_t)
    s, kept = match_windows(ct[has_t], flash_t)
    n0 = len(s)
    trial_ord, s = trial_ord[kept], s[kept]
    n_unmatched = n0 - len(s)
    rep = dict(eid=eid, finite_change_times=int(has_t.sum()), unmatched=int(n_unmatched))

    o = np.argsort(s)
    trial_ord, s = trial_ord[o], s[o]
    start, end = s + PRE, s + POST
    if len(s) > 1 and np.any(start[1:] < end[:-1]):
        raise RuntimeError(f"{eid}: trial windows overlap")
    cam_lo = max(np.nanmin(d["face_t"]), np.nanmin(d["side_t"]))
    cam_hi = min(np.nanmax(d["face_t"]), np.nanmax(d["side_t"]))
    inside = (start >= cam_lo) & (end <= cam_hi)
    rep["outside_camera"] = int((~inside).sum())
    trial_ord, s, start, end = trial_ord[inside], s[inside], start[inside], end[inside]
    n = len(s)
    rep["windows"] = n

    # neurons
    spikes = bin_spikes(np.asarray(d["spike_times"], np.float64), np.asarray(d["spike_off"], np.int64), start, end)
    rate = spikes.mean(axis=(0, 1)) * N_BINS                                     # Hz (bin = 1/60 s)
    act = np.flatnonzero(rate > FR_THRESHOLD)
    rep["units_total"], rep["units_active"] = spikes.shape[2], int(len(act))
    src = np.asarray(d["unit_group"]) if region_level == "group" else np.asarray([parent_area(a) for a in d["unit_acronym"]], dtype=object)
    reg_all = np.asarray(src, dtype=object)[act]
    uniq, cnt = np.unique(reg_all, return_counts=True)
    keep_reg = [r for r, c in zip(uniq, cnt) if c > MIN_NEURONS and r not in EXCLUDE_REGIONS]
    if not keep_reg:
        raise RuntimeError(f"{eid}: no region has more than {MIN_NEURONS} active neurons: {dict(zip(uniq, cnt))}")
    sel = act[np.isin(reg_all, keep_reg)]
    spikes = spikes[:, :, sel]
    regions = np.asarray(src, dtype=object)[sel]
    order = np.argsort(regions, kind="stable")                                     # contiguous regions, stable within
    sel, spikes, regions = sel[order], spikes[:, :, order], regions[order]
    rep["units_kept"] = int(len(sel))
    rep["regions"] = {r: int((regions == r).sum()) for r in keep_reg}
    rep["regions_dropped"] = {r: int(c) for r, c in zip(uniq, cnt) if r not in keep_reg}

    # behaviors
    wheel = scale10(bin_continuous(np.asarray(d["run_t"], np.float64), np.asarray(d["run_speed"], np.float64), start, end))
    licks = scale10(bin_events(np.asarray(d["lick_t"], np.float64), start, end))
    reward = np.isfinite(np.asarray(d["trial_reward_time"], np.float64)[trial_ord]).astype(np.int64)
    # a rewarded trial's lick may fall outside the window; that is fine, reward is a trial label

    # split (as IBL): permutation of the trial rows, 80 / 10 / 10
    perm = np.random.default_rng(SEED).permutation(n)
    tb = int(n * 0.8); vb = tb + int(n * 0.1)
    parts = {"train": perm[:tb], "val": perm[tb:vb], "test": perm[vb:]}
    out = dict(spikes=spikes, wheel=wheel, licks=licks, reward=reward, start=start, end=end, trial_index=trial_ord,
               uuids=np.asarray(d["unit_id"])[sel].astype(str), regions=regions, parts=parts)
    return out, rep


def write(out: dict, eid: str, out_root: Path) -> None:
    proc = out_root / "neural" / "processed"
    proc.mkdir(parents=True, exist_ok=True)
    for split, ids in out["parts"].items():
        p = proc / f"{split}_{eid}.h5"
        tmp = p.with_suffix(".h5.tmp")
        n = len(ids)
        with h5py.File(tmp, "w") as f:
            f.create_dataset("spikes", data=out["spikes"][ids])
            f.create_dataset("wheel", data=out["wheel"][ids])
            f.create_dataset("licks", data=out["licks"][ids])
            f.create_dataset("reward", data=out["reward"][ids])
            f.create_dataset("start", data=out["start"][ids])
            f.create_dataset("end", data=out["end"][ids])
            f.create_dataset("is_trial", data=np.ones(n, np.int64))
            f.create_dataset("gap_id", data=np.full(n, -1, np.int64))
            f.create_dataset("trial_index", data=out["trial_index"][ids])
            g = f.create_group("metadata")
            g.attrs.create("uuids", np.asarray([str(u) for u in out["uuids"]], dtype=object), dtype=h5py.string_dtype())
            g.attrs.create("cluster_regions", np.asarray([str(r) for r in out["regions"]], dtype=object), dtype=h5py.string_dtype())
            g.attrs["cluster_channels"] = np.zeros(len(out["uuids"]), np.int64)
            g.attrs["subject"] = eid
            g.attrs["eid"] = eid                  # the model keys the per-session heads, stats and calibration by metadata["eid"]
            g.attrs["lab"] = "allen"
        tmp.replace(p)
    vocab = out_root / "vocab"
    union_vocab(vocab / "regions.txt", sorted(set(map(str, out["regions"]))))
    union_vocab(vocab / "subjects.txt", [eid], "# One subject per line (Allen: the session id).")
    union_vocab(vocab / "sessions.txt", [eid], "# One session id per line.")


def self_test() -> None:
    assert parent_area("VISp2/3") == "VISp" and parent_area("VISpm") == "VISpm" and parent_area("DG-mo") == "DG"
    assert parent_area("SCig") == "SCm" and parent_area("SCop") == "SCs" and parent_area("CA1") == "CA1" and parent_area("LGd-sh") == "LGd"
    # windows: nearest change flash, tolerance
    s, k = match_windows(np.array([10.0, 20.0, 31.0]), np.array([10.045, 20.044, 40.0]))
    assert np.allclose(s[:2], [10.045, 20.044]) and k.tolist() == [True, True, False]
    # spike binning: 3 spikes in the first bin, 1 in the last, one outside the window
    st = np.array([5.0, 5.001, 5.002, 5.99, 7.0])
    sp = bin_spikes(st, np.array([0, 5]), np.array([5.0]), np.array([6.0]))
    assert sp.shape == (1, 60, 1) and sp[0, 0, 0] == 3 and sp[0, 59, 0] == 1 and sp.sum() == 4, (sp[0, :2, 0], sp.sum())
    # continuous: linear ramp is reproduced at the bin centres
    t = np.linspace(0, 10, 1001)
    v = bin_continuous(t, 2.0 * t, np.array([1.0]), np.array([2.0]))
    assert np.allclose(v[0, :, 0], 2.0 * (1.0 + (np.arange(60) + 0.5) / 60))
    assert scale10(v).max() == 10.0 * (v.max() - v.min()) / (v.max() - v.min() + 1e-8) or abs(scale10(v).max() - 10.0) < 1e-4
    # end to end on a synthetic session, 3 trials 8 s apart, 70 active units of one region + 5 silent
    rng = np.random.default_rng(0)
    n_u = 75
    times, off = [], [0]
    for i in range(n_u):
        x = np.sort(rng.uniform(0, 100, 20000 if i < 70 else 0))
        times.append(x); off.append(off[-1] + len(x))
    chg = np.array([20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 95.0, np.nan])
    d = dict(trial_change_time_no_display_delay=chg, flash_is_change=np.ones(10), flash_stimulus_block=np.zeros(10),
             flash_start_time=chg + 0.045, face_t=np.r_[np.nan, np.arange(1, 100, 1 / 60)], side_t=np.r_[np.nan, np.arange(1, 100, 1 / 60)],
             spike_times=np.concatenate(times), spike_off=np.array(off), unit_id=np.arange(n_u), unit_acronym=np.array(["VISp2/3"] * n_u, dtype=object),
             unit_group=np.array(["visctx"] * n_u), run_t=np.arange(0, 100, 0.02), run_speed=np.abs(np.sin(np.arange(0, 100, 0.02))),
             lick_t=np.array([20.1, 30.2, 50.3]), trial_reward_time=np.array([20.5] + [np.nan] * 9))
    out, rep = build(d, "1")
    assert rep["windows"] == 9 and rep["units_kept"] == 70 and list(rep["regions"]) == ["VISp"], rep
    assert out["spikes"].shape == (9, 60, 70) and out["wheel"].shape == (9, 60, 1) and out["reward"].tolist()[:2] == [1, 0]
    assert [len(v) for v in out["parts"].values()] == [7, 0, 2], [len(v) for v in out["parts"].values()]
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        write(out, "1", Path(td))
        with h5py.File(Path(td) / "neural" / "processed" / "train_1.h5", "r") as f:
            assert f["spikes"].shape == (7, 60, 70) and f["reward"].dtype == np.int64 and (f["gap_id"][:] == -1).all()
            assert f["end"][0] - f["start"][0] == 1.0 and len(f["metadata"].attrs["uuids"]) == 70
        assert (Path(td) / "vocab" / "regions.txt").read_text().split() == ["VISp"]
    print("self test ok")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eid")
    ap.add_argument("--allen_root", type=Path)
    ap.add_argument("--out_root", type=Path)
    ap.add_argument("--region_level", choices=["acronym", "group"], default="acronym")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--self_test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        self_test()
        return
    if not (a.eid and a.allen_root and a.out_root):
        ap.error("--eid, --allen_root and --out_root are required")
    if all((a.out_root / "neural" / "processed" / f"{s}_{a.eid}.h5").exists() for s in ("train", "val", "test")) and not a.overwrite:
        print(f"{a.eid}: neural h5 exist (--overwrite to redo)")
        return
    d = np.load(a.allen_root / "prep" / f"{a.eid}.npz", allow_pickle=True)
    out, rep = build({k: d[k] for k in d.files}, a.eid, a.region_level)
    write(out, a.eid, a.out_root)
    print(f"{a.eid}: {rep['windows']} windows (finite change times {rep['finite_change_times']}, unmatched {rep['unmatched']}, outside cameras {rep['outside_camera']}); "
          f"units {rep['units_total']} -> active {rep['units_active']} -> kept {rep['units_kept']}")
    print(f"  regions kept: {rep['regions']}")
    print(f"  regions dropped (<= {MIN_NEURONS} neurons): {rep['regions_dropped']}")
    print(f"  split rows: " + ", ".join(f"{k} {len(v)}" for k, v in out["parts"].items()))
    rpt = a.out_root / "neural" / "mm_allen_report.csv"
    new = not rpt.exists()
    with open(rpt, "a") as f:
        if new:
            f.write("eid,windows,unmatched,outside_camera,units_total,units_active,units_kept,n_regions\n")
        f.write(f"{a.eid},{rep['windows']},{rep['unmatched']},{rep['outside_camera']},{rep['units_total']},{rep['units_active']},{rep['units_kept']},{len(rep['regions'])}\n")


if __name__ == "__main__":
    sys.exit(main())
