"""Bin-align per-probe LFP voltage onto the neural h5's rows and time grid.

Input: the IBL Brain-Wide Map lfpack store (``lf_compressed_all_bwm.h5``; 699
recordings, decimated to 250 Hz, session-clock aligned via ``reader.times``).
Download once with::

    from one.remote.aws import s3_download_file
    s3_download_file(source="resources/ibl-agent-data/lf_compressed_all_bwm.h5",
                     destination="<data_path>/lfp/raw/lf_compressed_all_bwm.h5")

Output: ``<data_path>/lfp/processed/{split}_<eid>.h5`` with one dataset per probe,
``lfp_voltage_probe<k>`` of shape ``(n_rows, T, 96)`` float32 in microvolts, where
``n_rows`` / row order / ``T`` are taken from ``neural/processed/{split}_<eid>.h5``
— trial AND inter-trial rows alike, so the loader indexes both files by the same
row.  Each bin is the mean of the LFP samples whose timestamp falls in
``[edge_b, edge_{b+1})``, edges = ``linspace(start, end, T + 1)`` per row (the
neural binning: T=60 bins of 1/60 s over a 1 s window → 4-5 samples per bin).
Channels are binned 4 → 1 by lfpack (``bin_channels=4``); channels lfpack labels
bad (``labels != 0``) are zeroed so the 96-channel layout stays fixed.

probe<k> = the session's k-th insertion sorted by name (probe00, probe01).  The
pids are resolved through ONE (public openalyx) unless given with ``--pids``.

Per-channel layout, used by the region tokenizer (``model.lfp_tokens=region``) to
group channels and to withhold a target region's own LFP: ``chan_region_probe<k>``
(Beryl acronym, the same mapping as the neural ``cluster_regions``),
``chan_xyz_probe<k>`` (metres, the same frame as ``metadata/cluster_xyz``) and
``chan_axial_um_probe<k>`` (depth along the shank).  ``--meta_only`` writes just
these into existing files without recomputing the voltage.

Idempotent: a session whose three output files exist is skipped (``--overwrite``
to redo).  Files are written to ``*.partial.h5`` and renamed, so a killed job
never leaves a truncated file the loader would accept.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import h5py
import numpy as np

from src.constants import LFP_MODS, LFP_N_CHANNELS

SPLITS = ("train", "val", "test")
DEFAULT_DATA = Path("/work/hdd/bfsx/yzhang39/brainwide")
_PUBLIC_ONE = ("intbrainlab", "international")


def resolve_pids(eid: str, cache_dir: Path) -> list[tuple[str, str]]:
    """``[(probe_name, pid), ...]`` sorted by probe name, via ONE remote mode.

    Remote mode with a private cache dir: it queries Alyx's REST endpoint directly
    and never touches the shared ``neural/raw`` cache tables."""
    from one.api import ONE
    one = ONE(base_url=os.environ.get("ONE_BASE_URL", "https://openalyx.internationalbrainlab.org"),
              username=os.environ.get("ONE_USERNAME", _PUBLIC_ONE[0]),
              password=os.environ.get("ONE_PASSWORD", _PUBLIC_ONE[1]),
              silent=True, mode="remote", cache_dir=str(cache_dir))
    ins = one.alyx.rest("insertions", "list", session=eid)
    return sorted(((i["name"], str(i["id"])) for i in ins), key=lambda x: x[0])


def bin_mean(trace: np.ndarray, times: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean of ``trace`` rows whose time is in each ``[edge_b, edge_{b+1})``.

    Args:
        trace: ``(S, C)`` samples.
        times: ``(S,)`` sorted sample times.
        edges: ``(R, T + 1)`` per-row bin edges.

    Returns:
        ``(R, T, C)`` float32 bin means and the ``(R, T)`` per-bin sample counts.
    """
    idx = np.searchsorted(times, edges, side="left")                     # (R, T+1)
    counts = np.diff(idx, axis=1)                                         # (R, T)
    # Prefix sums turn every bin mean into two lookups (float64: 1e6 samples).
    csum = np.zeros((len(trace) + 1, trace.shape[1]), dtype=np.float64)
    np.cumsum(trace, axis=0, dtype=np.float64, out=csum[1:])
    sums = csum[idx[:, 1:]] - csum[idx[:, :-1]]                           # (R, T, C)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = sums / counts[..., None]
    return mean.astype(np.float32), counts


def channel_layout(reader) -> dict[str, np.ndarray]:
    """Beryl region / xyz / depth for each of a reader's binned channels."""
    from iblatlas.regions import BrainRegions
    ch = reader.channels
    region = BrainRegions().acronym2acronym(np.asarray(ch["acronym"]), mapping="Beryl")
    return {
        "chan_region": np.asarray(region).astype("S16"),
        "chan_xyz": np.stack([ch["x"], ch["y"], ch["z"]], axis=1).astype(np.float64),
        "chan_axial_um": np.asarray(ch["axial_um"], dtype=np.float32),
    }


def write_layout(eid: str, data_path: Path, store: Path) -> None:
    """Add the per-channel layout datasets to an already-extracted session."""
    from lfpack import LFPackReader
    for s in SPLITS:
        path = data_path / "lfp" / "processed" / f"{s}_{eid}.h5"
        with h5py.File(path, "r+") as f:
            for mod in LFP_MODS:
                tag = mod.split("_")[-1]
                if f"pid_{tag}" not in f.attrs:
                    continue
                reader = LFPackReader(str(store), recording=str(f.attrs[f"pid_{tag}"]), bin_channels=4)
                for key, val in channel_layout(reader).items():
                    name = f"{key}_{tag}"
                    if name in f:
                        del f[name]
                    f.create_dataset(name, data=val)
    print(f"[lfp] {eid}: wrote channel layout")


def extract_session(eid: str, data_path: Path, store: Path, pids: list[tuple[str, str]],
                    overwrite: bool = False) -> None:
    from lfpack import LFPackReader

    neural = {s: data_path / "neural" / "processed" / f"{s}_{eid}.h5" for s in SPLITS}
    out = {s: data_path / "lfp" / "processed" / f"{s}_{eid}.h5" for s in SPLITS}
    if not overwrite and all(p.exists() for p in out.values()):
        print(f"[lfp] {eid}: all splits exist, skipping (--overwrite to redo)")
        return
    if len(pids) > len(LFP_MODS):
        print(f"[lfp] {eid}: {len(pids)} probes, keeping the first {len(LFP_MODS)} "
              f"({[n for n, _ in pids[:len(LFP_MODS)]]})")
    pids = pids[:len(LFP_MODS)]

    edges, starts = {}, {}
    for s in SPLITS:
        with h5py.File(neural[s], "r") as f:
            start, end = f["start"][:], f["end"][:]
            T = f["spikes"].shape[1]
        starts[s] = start
        edges[s] = np.linspace(start, end, T + 1, axis=1)                 # (R, T+1)

    feats: dict[str, dict[str, np.ndarray]] = {s: {} for s in SPLITS}
    layout: dict[str, np.ndarray] = {}
    attrs: dict[str, object] = {"eid": eid, "units": "microvolt", "bin_channels": 4,
                                "store": str(store), "time_bins": T}
    for k, (pname, pid) in enumerate(pids):
        mod = LFP_MODS[k]
        reader = LFPackReader(str(store), recording=pid, bin_channels=4)
        if reader.nc != LFP_N_CHANNELS:
            raise ValueError(f"{eid}/{pname}: {reader.nc} binned channels, expected {LFP_N_CHANNELS}")
        times = np.asarray(reader.times, dtype=np.float64)
        lo = min(float(e[:, 0].min()) for e in edges.values())
        hi = max(float(e[:, -1].max()) for e in edges.values())
        if lo < times[0] or hi > times[-1]:
            raise ValueError(f"{eid}/{pname}: rows span [{lo:.2f}, {hi:.2f}] s but the LFP "
                             f"covers [{times[0]:.2f}, {times[-1]:.2f}] s")
        # Read only the span the rows touch (+1 sample of margin each side).
        a = max(0, int(np.searchsorted(times, lo)) - 1)
        b = min(len(times), int(np.searchsorted(times, hi, side="right")) + 1)
        trace = np.asarray(reader[a:b, :], dtype=np.float32) * 1e6        # V -> uV
        valid = np.asarray(reader.channels["labels"]) == 0
        trace[:, ~valid] = 0.0
        attrs[f"pid_{LFP_MODS[k].split('_')[-1]}"] = pid
        attrs[f"pname_{LFP_MODS[k].split('_')[-1]}"] = pname
        attrs[f"valid_channels_{LFP_MODS[k].split('_')[-1]}"] = valid
        attrs[f"fs_{LFP_MODS[k].split('_')[-1]}"] = float(reader.fs)
        for key, val in channel_layout(reader).items():
            layout[f"{key}_{LFP_MODS[k].split('_')[-1]}"] = val
        for s in SPLITS:
            mean, counts = bin_mean(trace, times[a:b], edges[s])
            if (counts == 0).any():
                r, t = np.argwhere(counts == 0)[0]
                raise ValueError(f"{eid}/{pname}/{s}: empty bin (row {r}, bin {t}) — "
                                 f"LFP gap inside a row")
            if not np.isfinite(mean).all():
                raise ValueError(f"{eid}/{pname}/{s}: non-finite LFP features")
            feats[s][mod] = mean
            print(f"[lfp] {eid[:8]} {pname} {s}: {mean.shape}, samples/bin "
                  f"{counts.min()}-{counts.max()}, valid ch {int(valid.sum())}/{len(valid)}")

    for s in SPLITS:
        final = out[s]
        final.parent.mkdir(parents=True, exist_ok=True)
        partial = final.with_suffix(".partial.h5")
        with h5py.File(partial, "w") as f:
            for key, val in attrs.items():
                f.attrs[key] = val
            # Row start times, so alignment against the neural h5 is checkable.
            f.create_dataset("start", data=starts[s])
            for mod, arr in feats[s].items():
                f.create_dataset(mod, data=arr, compression="lzf", shuffle=True)
            for name, val in layout.items():
                f.create_dataset(name, data=val)
        partial.replace(final)
    print(f"[lfp] {eid}: wrote {[str(p) for p in out.values()]}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("eids", nargs="*", help="sessions (default: every neural/processed/train_*.h5)")
    ap.add_argument("--data_path", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--store", type=Path, default=None,
                    help="lfpack store (default <data_path>/lfp/raw/lf_compressed_all_bwm.h5)")
    ap.add_argument("--pids", nargs="+", default=None,
                    help="explicit pids in probe order (single-eid runs only; skips ONE)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--meta_only", action="store_true",
                    help="only (re)write the per-channel layout into existing files")
    args = ap.parse_args()

    store = args.store or args.data_path / "lfp" / "raw" / "lf_compressed_all_bwm.h5"
    eids = args.eids or sorted(p.name[len("train_"):-len(".h5")]
                               for p in (args.data_path / "neural" / "processed").glob("train_*.h5"))
    if args.pids and len(eids) != 1:
        ap.error("--pids needs exactly one eid")
    if args.meta_only:
        for eid in eids:
            write_layout(eid, args.data_path, store)
        return
    cache = Path(os.environ.get("TMPDIR", "/tmp")) / f"one_cache_{os.getuid()}"
    for eid in eids:
        pids = ([(f"probe{k:02d}", p) for k, p in enumerate(args.pids)] if args.pids
                else resolve_pids(eid, cache))
        if not pids:
            print(f"[lfp] {eid}: no insertions found, skipping")
            continue
        extract_session(eid, args.data_path, store, pids, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
