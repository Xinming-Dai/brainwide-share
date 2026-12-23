"""TEMPLATE converter: your recording -> the neural h5 files the loader reads (trial rows only).

Everything that does not depend on your recording is done here, the same way for every dataset (it is the shared part of
``make_allen_neural.py`` with the window made a parameter):

    * windows ``[align + pre, align + post]`` around one event per trial, ``n_bins = round((post - pre) / bin_size)`` equal bins
      (paper: align event = stimulus onset, pre -0.2 s, post +0.8 s, bin 1/60 s -> 60 bins);
    * spike counts per bin, firing-rate filter (> 1 Hz over the trial windows), region filter (> 50 neurons), regions made contiguous;
    * continuous behaviors interpolated at the bin centres, event behaviors (licks) counted per bin, both scaled to 0-10 on the trial rows
      (``(x - min) / (max - min + 1e-8) * 10``, NaN -> 0), trial labels (reward, choice, block) kept as integers per row;
    * 80 / 10 / 10 split of the trials (seed 42), trial rows first, ``is_trial`` / ``gap_id`` / ``trial_index``, metadata attrs,
      ``<out_root>/vocab/{subjects,sessions,regions}.txt``.

WHAT YOU WRITE: ONE function, ``read_recording(session_id, root)``, in a separate file passed with ``--reader my_reader.py`` (or edit the
stub below).  It returns a dict with exactly these keys (times in seconds, ONE clock for everything, the same clock as your keypoint
frame times):

    spike_times   (S,) float   all spike times of all units, sorted WITHIN each unit, units concatenated in unit order
    spike_off     (N + 1,) int offsets: unit i owns spike_times[spike_off[i]:spike_off[i + 1]]
    unit_id       (N,)  unit ids (anything printable, unique per unit)
    unit_region   (N,)  region name per unit (Beryl / CCF acronym or your own groups; the region filter and the model use these)
    align_times   (n_trials,) float  the event each window is centred on (NaN = trial has no event, dropped)
    continuous    {name: (t (M,), v (M,))}      e.g. {"wheel": (t, speed)}; interpolated at the bin centres
    events        {name: (times,)}              e.g. {"licks": lick_times}; counted per bin
    labels        {name: (n_trials,) int}       e.g. {"reward": ..., "choice": ..., "block": ...}; kept per row, NOT scaled
    time_range    optional (lo, hi): windows outside it are dropped (the keypoint cameras' common time range), else None

Windows must not overlap (raises).  Check the written ``is_trial`` / row counts against what you expect before aligning keypoints.

    python -I make_neural_template.py --eid <id> --root <your raw root> --reader my_reader.py --out_root <ROOT> \\
        [--pre -0.2 --post 0.8 --bin_size 0.016667]
    python -I make_neural_template.py --self_test

A window other than 60 bins is allowed: then pass ``trainer.data.max_time_len=<n_bins>`` at train AND eval (the loader default is 60; RRR
needs one fixed length).  Bins shorter than the video frame period (1/60 s for 60 fps cameras) repeat video frames, so keypoint speed and
position stop gaining resolution.
"""
from __future__ import annotations

import argparse
import fcntl
import importlib.util
import sys
from pathlib import Path

import h5py
import numpy as np

SEED = 42
FR_THRESHOLD = 1.0          # Hz
MIN_NEURONS = 50            # a region needs MORE than this many active neurons
EXCLUDE_REGIONS = {"root", "void", "other"}
REQUIRED = ("spike_times", "spike_off", "unit_id", "unit_region", "align_times", "continuous", "events", "labels")


def read_recording(session_id: str, root: Path) -> dict:
    """REPLACE THIS (or pass ``--reader``): load one session of YOUR dataset into the dict described in the module docstring."""
    raise NotImplementedError("write read_recording() for your dataset, see the module docstring (use --reader my_reader.py)")


# ---------------------------------------------------------------- shared part (no dataset knowledge below this line)
def edges_of(start: np.ndarray, end: np.ndarray, n_bins: int) -> np.ndarray:
    return start[:, None] + (np.arange(n_bins + 1) / n_bins)[None, :] * (end - start)[:, None]          # (W, n_bins + 1)


def bin_spikes(spike_times, off, start, end, n_bins) -> np.ndarray:
    edges = edges_of(start, end, n_bins)
    out = np.zeros((len(start), n_bins, len(off) - 1), np.uint8)
    for i in range(len(off) - 1):
        st = spike_times[off[i]:off[i + 1]]
        c = np.searchsorted(st, edges.ravel(), side="left").reshape(edges.shape)
        out[:, :, i] = np.clip(np.diff(c, axis=1), 0, 255)
    return out


def bin_continuous(t, v, start, end, n_bins) -> np.ndarray:
    ok = np.isfinite(t) & np.isfinite(v)
    centres = start[:, None] + (np.arange(n_bins) + 0.5)[None, :] / n_bins * (end - start)[:, None]
    return np.interp(centres.ravel(), t[ok], v[ok]).reshape(-1, n_bins, 1)


def bin_events(ev, start, end, n_bins) -> np.ndarray:
    ev = np.sort(ev[np.isfinite(ev)])
    c = np.searchsorted(ev, edges_of(start, end, n_bins).ravel(), side="left").reshape(len(start), n_bins + 1)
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


def build(d: dict, eid: str, pre: float, post: float, bin_size: float):
    missing = [k for k in REQUIRED if k not in d]
    if missing:
        raise KeyError(f"read_recording() did not return: {missing}")
    n_bins = int(round((post - pre) / bin_size))
    if abs(n_bins * bin_size - (post - pre)) > 0.05 * bin_size:
        print(f"note: window {post - pre:.4f} s is not a whole number of {bin_size:.5f} s bins; using {n_bins} bins of {(post - pre) / n_bins:.5f} s")
    al = np.asarray(d["align_times"], np.float64)
    trial_ord = np.flatnonzero(np.isfinite(al))
    o = np.argsort(al[trial_ord])
    trial_ord = trial_ord[o]
    s = al[trial_ord]
    start, end = s + pre, s + post
    if len(s) > 1 and np.any(start[1:] < end[:-1]):
        raise RuntimeError(f"{eid}: trial windows overlap (gap between events shorter than {post - pre:.2f} s); drop or merge trials in read_recording()")
    rep = dict(eid=eid, n_bins=n_bins, finite_events=len(s))
    rng_ = d.get("time_range")
    if rng_ is not None:
        inside = (start >= rng_[0]) & (end <= rng_[1])
        rep["outside_time_range"] = int((~inside).sum())
        trial_ord, start, end = trial_ord[inside], start[inside], end[inside]
    n = len(trial_ord)
    rep["windows"] = n
    if n < 10:
        raise RuntimeError(f"{eid}: only {n} usable windows")

    spikes = bin_spikes(np.asarray(d["spike_times"], np.float64), np.asarray(d["spike_off"], np.int64), start, end, n_bins)
    rate = spikes.mean(axis=(0, 1)) * n_bins / (post - pre)                       # Hz
    act = np.flatnonzero(rate > FR_THRESHOLD)
    rep["units_total"], rep["units_active"] = spikes.shape[2], int(len(act))
    src = np.asarray([str(r) for r in d["unit_region"]], dtype=object)
    reg_all = src[act]
    uniq, cnt = np.unique(reg_all, return_counts=True)
    keep_reg = [r for r, c in zip(uniq, cnt) if c > MIN_NEURONS and r not in EXCLUDE_REGIONS]
    if not keep_reg:
        raise RuntimeError(f"{eid}: no region has more than {MIN_NEURONS} active neurons: {dict(zip(uniq, cnt))}")
    sel = act[np.isin(reg_all, keep_reg)]
    regions = src[sel]
    order = np.argsort(regions, kind="stable")
    sel, regions = sel[order], regions[order]
    spikes = spikes[:, :, sel]
    rep["units_kept"] = int(len(sel))
    rep["regions"] = {r: int((regions == r).sum()) for r in keep_reg}
    rep["regions_dropped"] = {r: int(c) for r, c in zip(uniq, cnt) if r not in keep_reg}

    beh = {k: scale10(bin_continuous(np.asarray(t, np.float64), np.asarray(v, np.float64), start, end, n_bins)) for k, (t, v) in d["continuous"].items()}
    beh.update({k: scale10(bin_events(np.asarray(t, np.float64), start, end, n_bins)) for k, t in d["events"].items()})
    labels = {k: np.asarray(v)[trial_ord].astype(np.int64) for k, v in d["labels"].items()}

    perm = np.random.default_rng(SEED).permutation(n)          # as IBL: permutation of the trial rows, 80 / 10 / 10
    tb = int(n * 0.8); vb = tb + int(n * 0.1)
    parts = {"train": perm[:tb], "val": perm[tb:vb], "test": perm[vb:]}
    return dict(spikes=spikes, beh=beh, labels=labels, start=start, end=end, trial_index=trial_ord,
                uuids=np.asarray(d["unit_id"])[sel].astype(str), regions=regions, parts=parts), rep


def write(out: dict, eid: str, out_root: Path, lab: str = "template") -> None:
    proc = out_root / "neural" / "processed"
    proc.mkdir(parents=True, exist_ok=True)
    for split, ids in out["parts"].items():
        p = proc / f"{split}_{eid}.h5"
        tmp = p.with_suffix(".h5.tmp")
        n = len(ids)
        with h5py.File(tmp, "w") as f:
            f.create_dataset("spikes", data=out["spikes"][ids])
            for k, v in out["beh"].items():
                f.create_dataset(k, data=v[ids])
            for k, v in out["labels"].items():
                f.create_dataset(k, data=v[ids])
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
            g.attrs["lab"] = lab
        tmp.replace(p)
    vocab = out_root / "vocab"
    union_vocab(vocab / "regions.txt", sorted(set(map(str, out["regions"]))))
    union_vocab(vocab / "subjects.txt", [eid], "# One subject per line.")
    union_vocab(vocab / "sessions.txt", [eid], "# One session id per line.")


def load_reader(path: Path):
    spec = importlib.util.spec_from_file_location("user_reader", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.read_recording


def synthetic(n_trials: int = 40, gap: float = 3.0, n_active: int = 70) -> dict:
    rng = np.random.default_rng(0)
    times, off = [], [0]
    for i in range(n_active + 5):
        x = np.sort(rng.uniform(0, gap * (n_trials + 2), 20000 if i < n_active else 0))
        times.append(x); off.append(off[-1] + len(x))
    al = np.arange(1, n_trials + 1) * gap + 1.0
    al[-1] = np.nan                                                       # a trial without an event
    t = np.arange(0, gap * (n_trials + 2), 0.02)
    return dict(spike_times=np.concatenate(times), spike_off=np.array(off), unit_id=np.arange(n_active + 5),
                unit_region=np.array(["VISp"] * n_active + ["CA1"] * 5, dtype=object), align_times=al,
                continuous={"wheel": (t, np.abs(np.sin(t)))}, events={"licks": np.array([4.1, 7.2, 10.3])},
                labels={"reward": (np.arange(n_trials) % 2)}, time_range=None)


def self_test() -> None:
    import tempfile
    d = synthetic()
    for pre, post, bs, nb in ((-0.2, 0.8, 1 / 60, 60), (-0.5, 1.5, 0.05, 40)):
        out, rep = build(d, "e1", pre, post, bs)
        assert rep["n_bins"] == nb and rep["windows"] == 39 and rep["units_kept"] == 70 and list(rep["regions"]) == ["VISp"], rep
        assert out["spikes"].shape == (39, nb, 70) and out["beh"]["wheel"].shape == (39, nb, 1) and out["beh"]["licks"].shape == (39, nb, 1)
        assert out["labels"]["reward"].dtype == np.int64 and [len(v) for v in out["parts"].values()] == [31, 3, 5]
    # the same spike in the first bin of the first window, whatever the window
    st = np.array([5.0, 5.001, 5.002, 5.99, 7.0])
    sp = bin_spikes(st, np.array([0, 5]), np.array([5.0]), np.array([6.0]), 60)
    assert sp[0, 0, 0] == 3 and sp[0, 59, 0] == 1 and sp.sum() == 4
    try:
        build(dict(d, align_times=np.arange(1, 41) * 0.5), "e1", -0.2, 0.8, 1 / 60)
        raise AssertionError("overlapping windows must raise")
    except RuntimeError as e:
        assert "overlap" in str(e)
    out, rep = build(d, "e1", -0.2, 0.8, 1 / 60)
    with tempfile.TemporaryDirectory() as td:
        write(out, "e1", Path(td))
        with h5py.File(Path(td) / "neural" / "processed" / "train_e1.h5", "r") as f:
            assert f["spikes"].shape == (31, 60, 70) and (f["gap_id"][:] == -1).all() and f["end"][0] - f["start"][0] > 0.99
            assert f["wheel"].shape == (31, 60, 1) and f["reward"].shape == (31,)
        assert (Path(td) / "vocab" / "regions.txt").read_text().split() == ["VISp"]
    print("self test ok")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eid")
    ap.add_argument("--root", type=Path, help="your raw data root, handed to read_recording()")
    ap.add_argument("--reader", type=Path, help="python file defining read_recording(session_id, root) (default: the stub in this file)")
    ap.add_argument("--out_root", type=Path)
    ap.add_argument("--pre", type=float, default=-0.2, help="window start relative to the align event, s (paper -0.2)")
    ap.add_argument("--post", type=float, default=0.8, help="window end relative to the align event, s (paper +0.8)")
    ap.add_argument("--bin_size", type=float, default=1 / 60, help="bin width, s (paper 1/60: 60 bins)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--self_test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        self_test()
        return
    if not (a.eid and a.root and a.out_root):
        ap.error("--eid, --root and --out_root are required")
    if all((a.out_root / "neural" / "processed" / f"{s}_{a.eid}.h5").exists() for s in ("train", "val", "test")) and not a.overwrite:
        print(f"{a.eid}: neural h5 exist (--overwrite to redo)")
        return
    reader = load_reader(a.reader) if a.reader else read_recording
    out, rep = build(reader(a.eid, a.root), a.eid, a.pre, a.post, a.bin_size)
    write(out, a.eid, a.out_root)
    print(f"{a.eid}: {rep['windows']} windows of {rep['n_bins']} bins; units {rep['units_total']} -> active {rep['units_active']} -> kept {rep['units_kept']}")
    print(f"  regions kept: {rep['regions']}\n  regions dropped (<= {MIN_NEURONS} neurons): {rep['regions_dropped']}")
    print("  split rows: " + ", ".join(f"{k} {len(v)}" for k, v in out["parts"].items()))
    if rep["n_bins"] != 60:
        print(f"  NOTE: {rep['n_bins']} bins, not 60: pass trainer.data.max_time_len={rep['n_bins']} at train AND eval")


if __name__ == "__main__":
    sys.exit(main())
