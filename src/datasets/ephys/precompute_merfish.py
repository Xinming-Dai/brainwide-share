"""Precompute per-neuron MERFISH cell-type vectors for the spatial neural field.

Second enrichment pass over the processed neural h5s (run *after*
``neural/preprocess.py`` has written ``cluster_xyz``).  For every neuron it
builds a local **cell-type composition** vector: a normalized histogram of the
Allen MERFISH cells within a radius of the neuron's CCF position, at a chosen
taxonomy level (``class`` / ``subclass``).  This is the transcriptomic / cell-type
component of ``z(x)`` and is leak-free (it depends only on coordinates + the
static atlas, never on spikes).

Why a radius histogram over the cell table (not the voxel volume): the per-voxel
``merfish_<level>.npy`` grid needs the volume's (undocumented) bin affine, which
is fragile across atlas versions.  The cell table carries explicit CCF ``x,y,z``
in the SAME meters frame as ``cluster_xyz`` (both ``mlapdv / 1e6`` via iblatlas),
so a KDTree radius query is self-contained and verifiable.

The result ``cluster_merfish`` (N, C) is written back into each split h5's
``metadata`` group as a dataset (idempotent — re-running overwrites it).  Splits
of one session share the same neuron order, so the vector is computed once per
eid and written to every split file.

Usage::

    python -m src.datasets.ephys.precompute_merfish --data_dir <root> --eid <EID>
    python -m src.datasets.ephys.precompute_merfish --data_dir <root> --all
    # tune the neighborhood / granularity:
    python -m src.datasets.ephys.precompute_merfish --data_dir <root> --all \
        --level class --radius 0.0002
"""

import argparse
import glob
import logging
import re
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from src.constants import MERFISH_LEVEL, MERFISH_N_CLASSES

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_merfish_cells(merfish_dir: Path, level: str) -> tuple[np.ndarray, np.ndarray]:
    """Load all local MERFISH cell tables → ``(xyz (M,3) meters, labels (M,) int)``.

    Concatenates every ``*_cells.pqt`` donor in ``merfish_dir`` (the C57BL6J
    reference + Zhuang brains) for maximal spatial coverage.  ``labels`` are the
    integer ``level`` ids (1..C; 0 = the empty/unassigned row, dropped)."""
    paths = sorted(merfish_dir.glob("*_cells.pqt"))
    if not paths:
        raise FileNotFoundError(f"No '*_cells.pqt' under {merfish_dir}.")
    xyz_parts, lab_parts = [], []
    for p in paths:
        df = pd.read_parquet(p, columns=["x", "y", "z", level])
        xyz_parts.append(df[["x", "y", "z"]].to_numpy(dtype=np.float64))
        lab_parts.append(df[level].to_numpy())
        logger.info(f"  loaded {len(df):,} cells from {p.name}")
    xyz = np.concatenate(xyz_parts)
    labels = np.concatenate(lab_parts).astype(np.int64)
    keep = labels > 0                                   # drop the empty "" class row (id 0)
    return xyz[keep], labels[keep]


def compute_merfish_celltype_vectors(
    cluster_xyz: np.ndarray,
    cell_xyz: np.ndarray,
    cell_labels: np.ndarray,
    n_classes: int,
    radius: float,
    knn_fallback: int = 1,
    tree: cKDTree | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-neuron normalized cell-type histogram within ``radius`` (meters).

    Returns ``(vectors (N, n_classes) float32, n_neighbors (N,) int)``.  A neuron
    with no cells in radius falls back to its ``knn_fallback`` nearest cells (so
    no all-zero rows); set ``knn_fallback=0`` to leave it zero.  ``n_neighbors``
    is the in-radius count (0 flags fallback/empty) for the alignment check."""
    tree = tree if tree is not None else cKDTree(cell_xyz)
    N = len(cluster_xyz)
    vectors = np.zeros((N, n_classes), dtype=np.float32)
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
        labs = cell_labels[neigh]
        counts = np.bincount(labs - 1, minlength=n_classes)[:n_classes]  # ids 1..C → cols 0..C-1
        total = counts.sum()
        if total:
            vectors[i] = counts / total
    return vectors, n_neighbors


def _write_back(h5_path: Path, vectors: np.ndarray) -> None:
    """Overwrite ``metadata/cluster_merfish`` in one split h5 (idempotent)."""
    with h5py.File(h5_path, "r+") as f:
        grp = f["metadata"]
        n_neurons = grp["cluster_xyz"].shape[0] if "cluster_xyz" in grp else None
        if n_neurons is not None and n_neurons != len(vectors):
            raise ValueError(
                f"{h5_path.name}: cluster_xyz has {n_neurons} neurons but got "
                f"{len(vectors)} merfish vectors — neuron order mismatch."
            )
        if "cluster_merfish" in grp:
            del grp["cluster_merfish"]
        grp.create_dataset("cluster_merfish", data=vectors)


def _eids_in(processed_dir: Path) -> list[str]:
    """All eids that have a processed neural h5 (any split)."""
    eids = set()
    for p in processed_dir.glob("*_*.h5"):
        m = re.match(r"(?:train|val|test)_(.+)\.h5$", p.name)
        if m:
            eids.add(m.group(1))
    return sorted(eids)


def process_eid(
    eid: str, processed_dir: Path, cell_xyz, cell_labels, tree,
    n_classes: int, radius: float, knn_fallback: int,
) -> None:
    split_paths = sorted(processed_dir.glob(f"*_{eid}.h5"))
    if not split_paths:
        logger.warning(f"{eid}: no processed h5 found; skipping.")
        return
    # Read cluster_xyz from the first split (all splits share neuron order).
    with h5py.File(split_paths[0], "r") as f:
        if "cluster_xyz" not in f["metadata"]:
            logger.warning(
                f"{eid}: no cluster_xyz in {split_paths[0].name} — re-run "
                f"neural/preprocess.py first; skipping."
            )
            return
        cluster_xyz = f["metadata"]["cluster_xyz"][...].astype(np.float64)

    vectors, n_neighbors = compute_merfish_celltype_vectors(
        cluster_xyz, cell_xyz, cell_labels, n_classes=n_classes,
        radius=radius, knn_fallback=knn_fallback, tree=tree,
    )
    frac_with = float((n_neighbors > 0).mean())
    msg = (f"{eid}: {len(cluster_xyz)} neurons | {frac_with*100:.1f}% have ≥1 "
           f"cell within {radius*1e6:.0f}µm (median {int(np.median(n_neighbors))})")
    if frac_with < 0.5:
        logger.warning(msg + "  ← LOW: check cluster_xyz vs MERFISH frame alignment!")
    else:
        logger.info(msg)
    for p in split_paths:
        _write_back(p, vectors)
    logger.info(f"{eid}: wrote cluster_merfish (N={len(vectors)}, C={n_classes}) to "
                f"{len(split_paths)} split file(s).")


def parse_args():
    ap = argparse.ArgumentParser(description="Precompute per-neuron MERFISH cell-type vectors.")
    ap.add_argument("--data_dir", type=Path, required=True, help="Base data directory")
    ap.add_argument("--eid", type=str, default=None, help="Single session eid")
    ap.add_argument("--all", action="store_true", help="Process every eid with a processed h5")
    ap.add_argument("--level", type=str, default=MERFISH_LEVEL, choices=list(MERFISH_N_CLASSES),
                    help="MERFISH taxonomy level for the histogram")
    ap.add_argument("--radius", type=float, default=2e-4, help="Neighborhood radius in METERS (200µm default)")
    ap.add_argument("--knn_fallback", type=int, default=1,
                    help="If 0 cells in radius, assign nearest-k labels (0 = leave zero vector)")
    ap.add_argument("--merfish_dir", type=Path, default=None,
                    help="MERFISH parquet dir (default <data_dir>/merfish)")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if not (args.all or args.eid):
        raise SystemExit("Pass --eid <EID> or --all.")
    merfish_dir = args.merfish_dir or (args.data_dir / "merfish")
    n_classes = MERFISH_N_CLASSES[args.level]
    processed_dir = args.data_dir / "neural" / "processed"

    logger.info(f"Loading MERFISH '{args.level}' cells from {merfish_dir} ...")
    cell_xyz, cell_labels = load_merfish_cells(merfish_dir, args.level)
    logger.info(f"Building KDTree over {len(cell_xyz):,} cells ...")
    tree = cKDTree(cell_xyz)

    eids = _eids_in(processed_dir) if args.all else [args.eid]
    logger.info(f"Processing {len(eids)} session(s).")
    for eid in eids:
        process_eid(eid, processed_dir, cell_xyz, cell_labels, tree,
                    n_classes=n_classes, radius=args.radius, knn_fallback=args.knn_fallback)


if __name__ == "__main__":
    main()
