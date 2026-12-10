"""Precompute per-neuron spike-WAVEFORM features for the neuron signature.

The per-NEURON counterpart to ``precompute_ephys.py``.  Where that script pools the
ephys-atlas *channel* features by CCF location (identical for co-located site-mates,
so it cannot disambiguate them), this script joins each neuron's OWN spike-waveform
metrics from the IBL ephys-atlas per-cluster table **by UUID** — so co-located
neurons get *different* vectors.  On the current sessions the join is 100% (every
neuron's uuid is in the brain-wide-map cluster table), and ~38% of the waveform-PC
variance remains *between* site-mates, i.e. this is the leakage-free atlas signal
that actually breaks co-location ties (see ``WAVEFORM_FEATURE_COLS`` in constants).

Source table (private aggregate, downloaded once via ONE + S3 if not local)::

    aggregates/atlas/projects/ibl_neuropixel_brainwide_01/cells_aggregates/clusters.table.pqt

Recipe (run *after* ``neural/preprocess.py`` has written the h5s — this needs only
the ``metadata`` attr ``uuids``, NOT ``cluster_xyz``):

1. Load the brain-wide per-cluster table once; keep ``WAVEFORM_FEATURE_COLS`` + uuids.
2. **z-score each feature column** over the whole atlas population (leakage-free
   static stats; cached to ``ephys/ea_waveform_stats.npz``) — the features live on
   very different scales (seconds vs volts vs sample indices).  Clip to ±8 σ and
   fill the rare NaN (0.03% of neurons) with 0 (= population mean).
3. For every session, read the h5's ``metadata.attrs['uuids']`` (the fixed neuron
   order), look up each neuron's standardized row, and write ``cluster_waveform``
   (N, F) back into every split h5's ``metadata`` group (idempotent), with the
   ordered feature-column list stored as a dataset attr.

Leak-free: waveform metrics are a static property of each unit's mean spike shape
in the community atlas, never the trial-resolved spikes the model predicts.

Usage::

    python -m src.datasets.ephys.precompute_waveform --data_dir <root> --eid <EID>
    python -m src.datasets.ephys.precompute_waveform --data_dir <root> --all
    # point at an already-downloaded table (skips the ONE/S3 download):
    python -m src.datasets.ephys.precompute_waveform --data_dir <root> --all \
        --clusters_table <path>/clusters.table.pqt
"""

import argparse
import logging
import os
import re
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from src.constants import WAVEFORM_FEATURE_COLS

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# S3 key of the brain-wide-map per-cluster table on the IBL private aggregates bucket.
CLUSTERS_TABLE_KEY = (
    "aggregates/atlas/projects/ibl_neuropixel_brainwide_01/"
    "cells_aggregates/clusters.table.pqt"
)


def _norm_uuid(u) -> str:
    return str(u).strip()


def _connect_one():
    """ONE client for the private alyx (creds from env, else cached ``~/.one``)."""
    from one.api import ONE

    base = os.environ.get("ONE_BASE_URL", "https://alyx.internationalbrainlab.org")
    user, pwd = os.environ.get("ONE_USERNAME"), os.environ.get("ONE_PASSWORD")
    if user and pwd:
        return ONE(base_url=base, username=user, password=pwd, silent=True)
    return ONE(base_url=base, silent=True)


def resolve_clusters_table(data_dir: Path, explicit: Path | None) -> Path:
    """Return a local path to ``clusters.table.pqt`` (download via ONE/S3 if absent)."""
    if explicit is not None:
        if not explicit.exists():
            raise FileNotFoundError(f"--clusters_table {explicit} does not exist.")
        return explicit
    local = data_dir / "ephys" / "raw" / "clusters.table.pqt"
    if local.exists():
        return local
    logger.info("clusters.table.pqt not found locally — downloading via ONE + S3 ...")
    from one.remote import aws

    one = _connect_one()
    s3, bucket = aws.get_s3_from_alyx(alyx=one.alyx)
    local.parent.mkdir(parents=True, exist_ok=True)
    s3.meta.client.download_file(bucket, CLUSTERS_TABLE_KEY, str(local))
    logger.info(f"  downloaded {local} ({local.stat().st_size / 1e6:.0f} MB)")
    return local


def load_waveform_lookup(
    table_path: Path, feature_cols: list[str],
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Load the per-cluster table → ``uuid -> (F,) standardized vector`` + (mu, sd).

    z-scores each feature over the whole atlas population (finite values only),
    clips to ±8 σ and fills NaN with 0 (= mean).  Returns the lookup dict plus the
    per-column ``mu`` / ``sd`` used, for caching / reproducibility."""
    df = pd.read_parquet(table_path, columns=["uuids"] + list(feature_cols))
    absent = [c for c in feature_cols if c not in df.columns]
    if absent:
        raise KeyError(f"{table_path.name} missing feature columns {absent}.")
    df["uuids"] = df["uuids"].astype(str).map(_norm_uuid)
    df = df.drop_duplicates("uuids")
    feats = df[list(feature_cols)].apply(pd.to_numeric, errors="coerce").to_numpy(np.float64)
    mu = np.nanmean(feats, axis=0)
    sd = np.nanstd(feats, axis=0)
    sd[sd == 0] = 1.0
    z = np.clip((feats - mu) / sd, -8.0, 8.0)
    z = np.nan_to_num(z, nan=0.0).astype(np.float32)
    lookup = {u: z[i] for i, u in enumerate(df["uuids"].to_numpy())}
    logger.info(
        f"  waveform table: {len(lookup):,} unique clusters, F={len(feature_cols)} features"
    )
    return lookup, mu.astype(np.float32), sd.astype(np.float32)


def _h5_uuids(grp) -> list[str]:
    raw = grp.attrs["uuids"]
    return [_norm_uuid(u.decode() if isinstance(u, bytes) else u) for u in list(raw)]


def _write_back(h5_path: Path, vectors: np.ndarray, feature_cols: list[str]) -> None:
    """Overwrite ``metadata/cluster_waveform`` in one split h5 (idempotent)."""
    with h5py.File(h5_path, "r+") as f:
        grp = f["metadata"]
        n_neurons = len(_h5_uuids(grp))
        if n_neurons != len(vectors):
            raise ValueError(
                f"{h5_path.name}: {n_neurons} uuids but {len(vectors)} waveform "
                f"vectors — neuron order mismatch."
            )
        if "cluster_waveform" in grp:
            del grp["cluster_waveform"]
        ds = grp.create_dataset("cluster_waveform", data=vectors)
        ds.attrs["feature_cols"] = list(feature_cols)


def _eids_in(processed_dir: Path) -> list[str]:
    eids = set()
    for p in processed_dir.glob("*_*.h5"):
        m = re.match(r"(?:train|val|test)_(.+)\.h5$", p.name)
        if m:
            eids.add(m.group(1))
    return sorted(eids)


def process_eid(
    eid: str, processed_dir: Path, lookup: dict[str, np.ndarray],
    feature_cols: list[str],
) -> None:
    split_paths = sorted(processed_dir.glob(f"*_{eid}.h5"))
    if not split_paths:
        logger.warning(f"{eid}: no processed h5 found; skipping.")
        return
    with h5py.File(split_paths[0], "r") as f:
        uuids = _h5_uuids(f["metadata"])
    F = len(feature_cols)
    vectors = np.zeros((len(uuids), F), dtype=np.float32)   # 0 = population mean for misses
    n_missing = 0
    for i, u in enumerate(uuids):
        v = lookup.get(u)
        if v is None:
            n_missing += 1
        else:
            vectors[i] = v
    frac_hit = 1.0 - n_missing / max(len(uuids), 1)
    msg = (f"{eid}: {len(uuids)} neurons | {frac_hit * 100:.1f}% matched by uuid "
           f"({n_missing} missing → zero-filled)")
    if frac_hit < 0.5:
        logger.warning(msg + "  ← LOW: are these sessions in the brain-wide-map atlas?")
    else:
        logger.info(msg)
    for p in split_paths:
        _write_back(p, vectors, feature_cols)
    logger.info(f"{eid}: wrote cluster_waveform (N={len(vectors)}, F={F}) to "
                f"{len(split_paths)} split file(s).")


def parse_args():
    ap = argparse.ArgumentParser(description="Precompute per-neuron spike-waveform features.")
    ap.add_argument("--data_dir", type=Path, required=True, help="Base data directory")
    ap.add_argument("--eid", type=str, default=None, help="Single session eid")
    ap.add_argument("--all", action="store_true", help="Process every eid with a processed h5")
    ap.add_argument("--clusters_table", type=Path, default=None,
                    help="Path to clusters.table.pqt (default: <data_dir>/ephys/raw, else download)")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if not (args.all or args.eid):
        raise SystemExit("Pass --eid <EID> or --all.")
    processed_dir = args.data_dir / "neural" / "processed"

    table_path = resolve_clusters_table(args.data_dir, args.clusters_table)
    logger.info(f"Loading per-cluster waveform table from {table_path} ...")
    lookup, mu, sd = load_waveform_lookup(table_path, WAVEFORM_FEATURE_COLS)
    stats_path = args.data_dir / "ephys" / "ea_waveform_stats.npz"
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(stats_path, mu=mu, sd=sd, feature_cols=np.array(WAVEFORM_FEATURE_COLS))
    logger.info(f"  cached standardization stats → {stats_path}")

    eids = _eids_in(processed_dir) if args.all else [args.eid]
    logger.info(f"Processing {len(eids)} session(s).")
    for eid in eids:
        process_eid(eid, processed_dir, lookup, WAVEFORM_FEATURE_COLS)


if __name__ == "__main__":
    main()
