"""Extract ephys-atlas table features + MERFISH cell-type volume.

LoadInsertionData operates on the project-wide aggregate tables (no per-session
filter), so this entry point is keyed by ``--project``/``--agg``/``--vintage``
rather than an eid.  Outputs land under ``<data_dir>/ephys/processed/``.
"""

import argparse
import logging
from pathlib import Path

import numpy as np

from src.datasets.ephys.data_utils import LEVEL, LoadInsertionData, load_merfish_celltypes

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Extract ephys-atlas + MERFISH features.")
    parser.add_argument("--data_dir", type=Path, required=True, help="Path to base data directory")
    parser.add_argument("--project", type=str, default="ea_active", help="ephys-atlas project label")
    parser.add_argument("--agg", type=str, default="agg_full", help="ephys-atlas aggregation level")
    parser.add_argument("--vintage", type=str, default="", help="ephys-atlas table vintage/label")
    parser.add_argument("--level", type=str, default=LEVEL, help="MERFISH cell-type annotation level")
    parser.add_argument("--no_merfish", action="store_true", help="Skip loading the MERFISH volume")
    parser.add_argument(
        "--table_dir", type=Path, default=None,
        help="Where ephys-atlas tables are downloaded (default: <data_dir>/ephys/raw)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    table_dir = args.table_dir or (args.data_dir / "ephys" / "raw")
    table_dir.mkdir(parents=True, exist_ok=True)

    pids, ephys, probe_positions, probe_planned_positions = LoadInsertionData(
        project=args.project,
        agg=args.agg,
        VINTAGE=args.vintage,
        path_data=table_dir,
    )
    logger.info(
        f"Loaded {len(pids)} probes | ephys {ephys.shape} | positions {probe_positions.shape}"
    )

    out_dir = args.data_dir / "ephys" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.project}_{args.agg}.npz"
    save_dict = {
        "pids": pids,
        "ephys": ephys,
        "probe_positions": probe_positions,
        "probe_planned_positions": probe_planned_positions,
    }

    if not args.no_merfish:
        cell_type_vol = load_merfish_celltypes(level=args.level)
        save_dict["merfish_celltype_vol"] = cell_type_vol
        save_dict["merfish_level"] = args.level
        logger.info(f"Loaded MERFISH '{args.level}' cell-type volume {cell_type_vol.shape}")

    np.savez(out_path, **save_dict)
    logger.info(f"Saved features to {out_path}")


if __name__ == "__main__":
    main()
