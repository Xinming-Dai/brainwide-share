"""Precompute per-neuron ephys-atlas feature vectors for the spatial neural field.

The electrophysiology analog of ``precompute_merfish.py``.  Where MERFISH gives a
local **cell-type composition** at each neuron's CCF position, the IBL ephys-atlas
gives a local **electrophysiology fingerprint**: pooling the channel-level features
(LFP/AP band power, RMS, spike-waveform metrics, …) of every nearby atlas channel,
aggregated across all ~1000 community probe insertions.

Pooling recipe (run *after* ``neural/preprocess.py`` has written ``cluster_xyz``):

1. Build the reference **channel cloud** once: concatenate every probe's 384
   channels from ``ephys/.../agg_full/df_all_cols_merged.pqt`` into a point cloud of
   ``(xyz, F features)``.  Drop out-of-brain channels (``outside`` / ``void`` /
   ``root``) and **z-score each feature column** over the whole cloud (the features
   live on wildly different scales — dB vs volts vs seconds — so a raw radius-mean
   would be dominated by the large-scale columns).  The standardization stats are
   cached to ``ephys/ea_field_stats.npz`` for reproducibility / Phase-2 queries.
2. For every neuron, KDTree radius-**mean** the standardized features of the
   channels within ``radius`` (meters) → its ``(F,)`` pooled vector.  This mirrors
   ``compute_merfish_celltype_vectors`` exactly, with a continuous mean replacing
   the discrete histogram.

The atlas ``x,y,z`` are CCF meters in the SAME frame as ``cluster_xyz`` and the
MERFISH cells (all ``mlapdv / 1e6`` via iblatlas), so the KDTree query is direct
and self-contained — a ``frac_with < 0.5`` warning is the coordinate-frame sanity
check (identical to the MERFISH pass).

Leak-free: it depends only on coordinates + the static community atlas, never on
the session's own spikes.  (If a session's own probe insertions are part of the
atlas you may exclude them with ``--exclude_pids`` to be fully airtight — the
features are channel-level LFP/waveform, not the trial-resolved spikes predicted,
so any leakage is weak regardless.)

The result ``cluster_ephys`` (N, F) is written back into each split h5's
``metadata`` group as a dataset (idempotent — re-running overwrites), with the
ordered feature-column list stored as a dataset attr.  Splits of one session share
neuron order, so it is computed once per eid and written to every split file.

Usage::

    python -m src.datasets.ephys.precompute_ephys --data_dir <root> --eid <EID>
    python -m src.datasets.ephys.precompute_ephys --data_dir <root> --all
    # tune the neighborhood:
    python -m src.datasets.ephys.precompute_ephys --data_dir <root> --all --radius 0.00015
"""

import argparse
import logging
import re
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Columns of df_all_cols_merged.pqt that are NOT pooled features: probe/channel
# ids, CCF geometry/location, and region labels.  Everything else numeric is a
# feature.  (After reset_index, pid/channel are columns too.)
NON_FEATURE_COLS = frozenset({
    "pid", "channel", "x", "y", "z", "x_target", "y_target", "z_target",
    "acronym", "atlas_id", "Allen_id", "Cosmos_id", "Beryl_id", "outside",
    "channel_labels", "axial_um", "lateral_um",
})


def resolve_feature_cols(df: pd.DataFrame) -> list[str]:
    """Sorted numeric feature columns (deterministic across pandas versions).

    Sorting fixes a stable input-dim ordering for the field's ``ephys_in`` MLP,
    independent of the parquet's physical column order."""
    cols = [
        c for c in df.columns
        if c not in NON_FEATURE_COLS and pd.api.types.is_numeric_dtype(df[c])
    ]
    return sorted(cols)


def load_ephys_cloud(
    table_path: Path, feature_cols: list[str] | None = None,
    exclude_pids: set[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray, np.ndarray]:
    """Load the ephys-atlas channel cloud → standardized ``(xyz, feats, cols, mu, sd)``.

    ``xyz (M,3)`` meters CCF; ``feats (M,F)`` z-scored over the kept channels.
    Out-of-brain channels (``outside`` / ``void`` / ``root``) and any
    ``exclude_pids`` are dropped before computing the stats."""
    df = pd.read_parquet(table_path).reset_index()
    keep = (df["outside"] != True) & (~df["acronym"].isin(["void", "root"]))  # noqa: E712
    if exclude_pids:
        keep &= ~df["pid"].astype(str).isin(exclude_pids)
    df = df[keep]
    if feature_cols is None:
        feature_cols = resolve_feature_cols(df)
    xyz = df[["x", "y", "z"]].to_numpy(dtype=np.float64)
    feats = df[feature_cols].to_numpy(dtype=np.float64)
    mu = np.nanmean(feats, axis=0)
    sd = np.nanstd(feats, axis=0)
    sd[sd == 0] = 1.0
    feats = np.nan_to_num((feats - mu) / sd).astype(np.float32)
    logger.info(
        f"  ephys cloud: {len(df):,} in-brain channels, F={len(feature_cols)} features"
    )
    return xyz, feats, feature_cols, mu.astype(np.float32), sd.astype(np.float32)


def compute_ephys_vectors(
    cluster_xyz: np.ndarray,
    cell_xyz: np.ndarray,
    cell_feats: np.ndarray,
    radius: float,
    knn_fallback: int = 5,
    tree: cKDTree | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-neuron radius-**mean** of standardized channel features within ``radius``.

    Returns ``(vectors (N, F) float32, n_neighbors (N,) int)``.  A neuron with no
    channel in radius falls back to its ``knn_fallback`` nearest channels (so no
    all-zero rows); ``knn_fallback=0`` leaves it zero.  Mirrors
    ``compute_merfish_celltype_vectors`` with a mean replacing the histogram."""
    tree = tree if tree is not None else cKDTree(cell_xyz)
    N, F = len(cluster_xyz), cell_feats.shape[1]
    vectors = np.zeros((N, F), dtype=np.float32)
    n_neighbors = np.zeros(N, dtype=np.int64)
    finite = np.isfinite(cluster_xyz).all(axis=1)

    neighbor_lists = tree.query_ball_point(cluster_xyz[finite], r=radius)
    finite_idx = np.flatnonzero(finite)
    for i, neigh in zip(finite_idx, neighbor_lists):
        if len(neigh) == 0 and knn_fallback > 0:
            _, nn = tree.query(cluster_xyz[i], k=knn_fallback)
            neigh = np.atleast_1d(nn).tolist()
        else:
            n_neighbors[i] = len(neigh)
        if not len(neigh):
            continue
        vectors[i] = cell_feats[neigh].mean(axis=0)
    return vectors, n_neighbors


def _write_back(h5_path: Path, vectors: np.ndarray, feature_cols: list[str]) -> None:
    """Overwrite ``metadata/cluster_ephys`` in one split h5 (idempotent)."""
    with h5py.File(h5_path, "r+") as f:
        grp = f["metadata"]
        n_neurons = grp["cluster_xyz"].shape[0] if "cluster_xyz" in grp else None
        if n_neurons is not None and n_neurons != len(vectors):
            raise ValueError(
                f"{h5_path.name}: cluster_xyz has {n_neurons} neurons but got "
                f"{len(vectors)} ephys vectors — neuron order mismatch."
            )
        if "cluster_ephys" in grp:
            del grp["cluster_ephys"]
        ds = grp.create_dataset("cluster_ephys", data=vectors)
        ds.attrs["feature_cols"] = list(feature_cols)


def _eids_in(processed_dir: Path) -> list[str]:
    """All eids that have a processed neural h5 (any split)."""
    eids = set()
    for p in processed_dir.glob("*_*.h5"):
        m = re.match(r"(?:train|val|test)_(.+)\.h5$", p.name)
        if m:
            eids.add(m.group(1))
    return sorted(eids)


def _find_ephys_table(data_dir: Path) -> Path:
    """Locate the agg_full ephys-atlas parquet under <data_dir>/ephys.

    Globs ``**/agg_full/df_all_cols_merged.pqt`` and picks the lexicographically
    last match (latest vintage, e.g. 2026_W21)."""
    matches = sorted((data_dir / "ephys").rglob("agg_full/df_all_cols_merged.pqt"))
    if not matches:
        raise FileNotFoundError(
            f"No 'agg_full/df_all_cols_merged.pqt' under {data_dir / 'ephys'}; "
            f"pass --ephys_table explicitly."
        )
    return matches[-1]


def process_eid(
    eid: str, processed_dir: Path, cell_xyz, cell_feats, feature_cols, tree,
    radius: float, knn_fallback: int,
) -> None:
    split_paths = sorted(processed_dir.glob(f"*_{eid}.h5"))
    if not split_paths:
        logger.warning(f"{eid}: no processed h5 found; skipping.")
        return
    with h5py.File(split_paths[0], "r") as f:
        if "cluster_xyz" not in f["metadata"]:
            logger.warning(
                f"{eid}: no cluster_xyz in {split_paths[0].name} — re-run "
                f"neural/preprocess.py first; skipping."
            )
            return
        cluster_xyz = f["metadata"]["cluster_xyz"][...].astype(np.float64)

    vectors, n_neighbors = compute_ephys_vectors(
        cluster_xyz, cell_xyz, cell_feats, radius=radius,
        knn_fallback=knn_fallback, tree=tree,
    )
    frac_with = float((n_neighbors > 0).mean())
    msg = (f"{eid}: {len(cluster_xyz)} neurons | {frac_with*100:.1f}% have ≥1 "
           f"channel within {radius*1e6:.0f}µm (median {int(np.median(n_neighbors))})")
    if frac_with < 0.5:
        logger.warning(msg + "  ← LOW: check cluster_xyz vs ephys-atlas frame alignment!")
    else:
        logger.info(msg)
    for p in split_paths:
        _write_back(p, vectors, feature_cols)
    logger.info(f"{eid}: wrote cluster_ephys (N={len(vectors)}, F={len(feature_cols)}) to "
                f"{len(split_paths)} split file(s).")


def parse_args():
    ap = argparse.ArgumentParser(description="Precompute per-neuron ephys-atlas feature vectors.")
    ap.add_argument("--data_dir", type=Path, required=True, help="Base data directory")
    ap.add_argument("--eid", type=str, default=None, help="Single session eid")
    ap.add_argument("--all", action="store_true", help="Process every eid with a processed h5")
    ap.add_argument("--radius", type=float, default=1.5e-4,
                    help="Neighborhood radius in METERS (150µm default; atlas is dense)")
    ap.add_argument("--knn_fallback", type=int, default=5,
                    help="If 0 channels in radius, mean the nearest-k (0 = leave zero vector)")
    ap.add_argument("--ephys_table", type=Path, default=None,
                    help="Path to df_all_cols_merged.pqt (default: autodetect under <data_dir>/ephys)")
    ap.add_argument("--exclude_pids", type=str, nargs="*", default=None,
                    help="Probe-insertion ids to drop from the cloud (e.g. this study's own pids)")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if not (args.all or args.eid):
        raise SystemExit("Pass --eid <EID> or --all.")
    table_path = args.ephys_table or _find_ephys_table(args.data_dir)
    processed_dir = args.data_dir / "neural" / "processed"

    logger.info(f"Loading ephys-atlas channel cloud from {table_path} ...")
    exclude = set(args.exclude_pids) if args.exclude_pids else None
    cell_xyz, cell_feats, feature_cols, mu, sd = load_ephys_cloud(table_path, exclude_pids=exclude)
    stats_path = args.data_dir / "ephys" / "ea_field_stats.npz"
    np.savez(stats_path, mu=mu, sd=sd, feature_cols=np.array(feature_cols))
    logger.info(f"  cached standardization stats → {stats_path}")
    logger.info(f"Building KDTree over {len(cell_xyz):,} channels ...")
    tree = cKDTree(cell_xyz)

    eids = _eids_in(processed_dir) if args.all else [args.eid]
    logger.info(f"Processing {len(eids)} session(s).")
    for eid in eids:
        process_eid(eid, processed_dir, cell_xyz, cell_feats, feature_cols, tree,
                    radius=args.radius, knn_fallback=args.knn_fallback)


if __name__ == "__main__":
    main()
