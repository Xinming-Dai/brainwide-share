"""Precompute the brain-wide Gaussian-splat anchor atlas (DESIGN Phase 0).

Builds the *static, brain-wide* tier-2 anchor cloud read by ``GSField``:
voxelize the Allen/Zhuang ABC-MERFISH cell cloud at a coarse pitch (200-300µm),
one anchor per occupied voxel, and give each anchor the SAME 82-dim
``[MERFISH(34) ⊕ ephys(48)]`` feature vector the recorded neurons carry — computed
with the identical radius queries used by ``precompute_merfish.py`` /
``precompute_ephys.py`` so the anchors live in the exact feature space the trained
``gs.payload`` MLP expects.  No spikes, no session data — a reusable asset.

Output ``<data_dir>/ephys/gs_anchors.npz``::

    xyz   (K,3) float32  CCF metres (mlapdv/1e6, same frame as cluster_xyz)
    feat  (K,82) float32 [merfish class-hist (34) | z-scored ephys mean (48)]
    meta  voxel_um, merfish_radius, ephys_radius, n_cells_per_anchor

Register it at inference with ``GlobalSpikeReadout.register_gs_anchors(xyz, feat)``
(replaces the recorded-neuron bootstrap in ``_ensure_anchors``).

Usage::

    python -m src.datasets.ephys.precompute_gs_anchors --data_dir <root>
    python -m src.datasets.ephys.precompute_gs_anchors --data_dir <root> \
        --voxel_um 250 --min_cells 4
"""
import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from src.datasets.ephys.precompute_ephys import load_ephys_cloud, compute_ephys_vectors

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MERFISH_LEVEL = "class"      # 34-class taxonomy == MERFISH_N_FEATURES
MERFISH_N_CLASSES = 34


# --- MERFISH helpers (copied from precompute_merfish.py; that module's top-level
# `from src.constants import MERFISH_LEVEL, ...` import is stale, so we inline the
# two self-contained functions rather than import the module) ------------------
def load_merfish_cells(merfish_dir: Path, level: str):
    paths = sorted(merfish_dir.glob("*_cells.pqt"))
    if not paths:
        raise FileNotFoundError(f"No '*_cells.pqt' under {merfish_dir}.")
    xyz_parts, lab_parts = [], []
    for p in paths:
        df = pd.read_parquet(p, columns=["x", "y", "z", level])
        xyz_parts.append(df[["x", "y", "z"]].to_numpy(dtype=np.float64))
        lab_parts.append(pd.to_numeric(df[level], errors="coerce").to_numpy())
        logger.info(f"  loaded {len(df):,} cells from {p.name}")
    xyz = np.concatenate(xyz_parts)
    labels = np.nan_to_num(np.concatenate(lab_parts), nan=0).astype(np.int64)
    keep = labels > 0
    return xyz[keep], labels[keep]


def compute_merfish_celltype_vectors(query_xyz, cell_xyz, cell_labels, n_classes,
                                     radius, knn_fallback=1, tree=None):
    tree = tree if tree is not None else cKDTree(cell_xyz)
    N = len(query_xyz)
    vectors = np.zeros((N, n_classes), dtype=np.float32)
    n_neighbors = np.zeros(N, dtype=np.int64)
    neighbor_lists = tree.query_ball_point(query_xyz, r=radius)
    for i, neigh in enumerate(neighbor_lists):
        if len(neigh) == 0 and knn_fallback > 0:
            _, nn = tree.query(query_xyz[i], k=knn_fallback)
            neigh = np.atleast_1d(nn).tolist()
        else:
            n_neighbors[i] = len(neigh)
        if not len(neigh):
            continue
        counts = np.bincount(cell_labels[neigh] - 1, minlength=n_classes)[:n_classes]
        total = counts.sum()
        if total:
            vectors[i] = counts / total
    return vectors, n_neighbors


def voxelize(cell_xyz: np.ndarray, voxel_m: float, min_cells: int):
    """Occupied-voxel centroids of the cell cloud → anchor xyz + per-anchor count."""
    keys = np.floor(cell_xyz / voxel_m).astype(np.int64)
    uniq, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    # centroid of the cells in each voxel (more faithful than the grid center)
    sums = np.zeros((len(uniq), 3), dtype=np.float64)
    np.add.at(sums, inv, cell_xyz)
    centroids = sums / counts[:, None]
    keep = counts >= min_cells
    return centroids[keep].astype(np.float32), counts[keep].astype(np.int64)


def main():
    ap = argparse.ArgumentParser(description="Build the brain-wide GS anchor atlas.")
    ap.add_argument("--data_dir", type=Path, required=True)
    ap.add_argument("--voxel_um", type=float, default=250.0, help="Voxel pitch in µm (200-300)")
    ap.add_argument("--min_cells", type=int, default=3, help="Min MERFISH cells to keep a voxel")
    ap.add_argument("--merfish_radius", type=float, default=2e-4, help="MERFISH histogram radius (m)")
    ap.add_argument("--ephys_radius", type=float, default=1.5e-4, help="Ephys pooling radius (m)")
    ap.add_argument("--merfish_dir", type=Path, default=None)
    ap.add_argument("--ephys_table", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    merfish_dir = args.merfish_dir or (args.data_dir / "merfish")
    ephys_table = args.ephys_table or sorted(
        (args.data_dir / "ephys").rglob("agg_full/df_all_cols_merged.pqt"))[-1]
    out = args.out or (args.data_dir / "ephys" / "gs_anchors.npz")

    logger.info(f"Loading MERFISH '{MERFISH_LEVEL}' cells from {merfish_dir} ...")
    cell_xyz, cell_labels = load_merfish_cells(merfish_dir, MERFISH_LEVEL)
    logger.info(f"  {len(cell_xyz):,} labeled cells")

    anchors, n_cells = voxelize(cell_xyz, args.voxel_um * 1e-6, args.min_cells)
    logger.info(f"Voxelized at {args.voxel_um:.0f}µm → {len(anchors):,} anchors "
                f"(min_cells={args.min_cells}, median {int(np.median(n_cells))} cells/anchor)")

    logger.info("Building MERFISH KDTree + anchor cell-type histograms ...")
    mtree = cKDTree(cell_xyz)
    merfish, mn = compute_merfish_celltype_vectors(
        anchors.astype(np.float64), cell_xyz, cell_labels, MERFISH_N_CLASSES,
        radius=args.merfish_radius, tree=mtree)
    logger.info(f"  MERFISH: {(mn>0).mean()*100:.1f}% anchors with ≥1 cell in "
                f"{args.merfish_radius*1e6:.0f}µm")

    logger.info(f"Loading ephys-atlas cloud from {ephys_table} ...")
    exyz, efeat, ecols, _mu, _sd = load_ephys_cloud(ephys_table)
    etree = cKDTree(exyz)
    ephys, en = compute_ephys_vectors(
        anchors.astype(np.float64), exyz, efeat, radius=args.ephys_radius,
        knn_fallback=5, tree=etree)
    logger.info(f"  ephys: {(en>0).mean()*100:.1f}% anchors with ≥1 channel in "
                f"{args.ephys_radius*1e6:.0f}µm (rest use nearest-5)")

    feat = np.concatenate([merfish, ephys], axis=1).astype(np.float32)  # (K,82)
    assert feat.shape[1] == 82, feat.shape
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, xyz=anchors, feat=feat, n_cells=n_cells,
             voxel_um=args.voxel_um, merfish_radius=args.merfish_radius,
             ephys_radius=args.ephys_radius, feature_cols=np.array(ecols))
    logger.info(f"Wrote {out}  |  K={len(anchors)}  feat={feat.shape}")


if __name__ == "__main__":
    main()
