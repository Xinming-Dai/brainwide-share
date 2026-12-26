"""Turn the EKS output of fit_eks_allen.py into Mighty Mouse tables in the RAW schema, one table root per position source.

The two position sources of the EKS experiment (skills/mighty_mouse_encoding/Allen/eks_analysis/README.md):
    ens_median   x, y = <kp>_x_ens_median, <kp>_y_ens_median   (diag table; median of the 3 seeds, unsmoothed)
    eks_smooth   x, y = <kp>_x, <kp>_y                         (main table; Kalman-smoothed)
Both take ``<kp>_likelihood`` from the EKS main table (= the mean of the 3 seeds' likelihoods).

Output  <out_root>/<arm>/body10/merged/{side-crop,face}/draw0/<id>.pqt    <kp>_x, <kp>_y, <kp>_likelihood for ALL 42 keypoints, raw order
        <out_root>/<arm>/sessions -> <sessions_dir>                       (symlink; the aligner reads sessions/<id>/{side,face}_timestamps.npy)
        <out_root>/<arm>/PROVENANCE.json
so ``align_allen_keypoints.py --allen_root <out_root>/<arm> --source mm [--likelihood_threshold 0.7] --out_root <arm clean root>`` runs unchanged.

Why all 42: ``make_allen_keypoints_json.py`` needs ONE K axis for both cameras and takes the per-camera kept set from ``allen_layout``.  EKS smoothed only
the kept keypoints + tongue (25 body, 36 face), so the other columns are copied from draw0 of the raw seeds.  They are NEVER read by the model
(``allen_layout.kept`` drops them per camera; tongue goes through the flag), so they cannot differ between arms; they are only there so the h5 K axis,
and with it the layout json, is identical to the existing C' arm.

    python -I build_eks_arm_tables.py --self_test
    python -I build_eks_arm_tables.py --preds_root $ALLEN_LOCAL_MM_PREDS --eks_dir $LOCAL_DATA/allen_vbn_mm_eks/eks_default \\
        --sessions_dir <folder with <id>/{side,face}_timestamps.npy> --out_root $LOCAL_DATA/allen_vbn_eks_tables [--arms ens_median eks_smooth]
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

CAMERAS = ("side-crop", "face")
ARMS = ("ens_median", "eks_smooth")


def raw_names(path: Path) -> list[str]:
    cols = pq.ParquetFile(path).schema_arrow.names
    have = set(cols)
    return [c[:-2] for c in cols if c.endswith("_x") and f"{c[:-2]}_y" in have and f"{c[:-2]}_likelihood" in have]


def build_table(raw_pqt: Path, eks_pqt: Path, diag_pqt: Path, arm: str) -> tuple[pd.DataFrame, list[str]]:
    """The raw-schema table of one (camera, session) for ``arm``; returns it and the keypoints that came from EKS."""
    names = raw_names(raw_pqt)
    raw = pd.read_parquet(raw_pqt)
    eks = pd.read_parquet(eks_pqt)
    diag = pd.read_parquet(diag_pqt) if arm == "ens_median" else None
    if len(eks) != len(raw):
        raise ValueError(f"{eks_pqt.name}: {len(eks)} EKS rows vs {len(raw)} raw rows (a benchmark run with --n_frames?)")
    from_eks = [k for k in names if f"{k}_likelihood" in eks.columns]
    if not from_eks:
        raise ValueError(f"{eks_pqt}: none of the raw keypoints is in the EKS table")
    out = {}
    for k in names:                                              # raw column order, so the h5 K axis is the raw one
        if k in from_eks:
            if arm == "ens_median":
                out[f"{k}_x"], out[f"{k}_y"] = diag[f"{k}_x_ens_median"].to_numpy(), diag[f"{k}_y_ens_median"].to_numpy()
            else:
                out[f"{k}_x"], out[f"{k}_y"] = eks[f"{k}_x"].to_numpy(), eks[f"{k}_y"].to_numpy()
            out[f"{k}_likelihood"] = eks[f"{k}_likelihood"].to_numpy()
        else:
            for f in ("x", "y", "likelihood"):
                out[f"{k}_{f}"] = raw[f"{k}_{f}"].to_numpy()
    df = pd.DataFrame(out).astype(np.float32)
    if not np.isfinite(df.to_numpy()).all():
        raise ValueError(f"{eks_pqt}: non-finite values in the {arm} table")
    return df, from_eks


def run(args: argparse.Namespace) -> int:
    preds, eks_dir, out_root = Path(args.preds_root), Path(args.eks_dir), Path(args.out_root)
    sessions = args.sessions or [s for s in (preds / "eids.txt").read_text().split() if not s.startswith("#")]
    failed = 0
    for arm in args.arms:
        root = out_root / arm
        prov = {"arm": arm, "eks_dir": str(eks_dir), "created_utc": datetime.now(timezone.utc).isoformat(), "tables": {}}
        for eid in sessions:
            for cam in CAMERAS:
                dst = root / "body10" / "merged" / cam / "draw0" / f"{eid}.pqt"
                if dst.is_file() and not args.overwrite:
                    continue
                try:
                    df, from_eks = build_table(preds / "merged" / cam / "draw0" / f"{eid}.pqt", eks_dir / cam / f"{eid}.pqt",
                                               eks_dir / cam / f"{eid}.diag.pqt", arm)
                except (FileNotFoundError, ValueError) as e:
                    failed += 1
                    print(f"[FAIL] {arm}/{cam}/{eid}: {e}")
                    continue
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_suffix(".pqt.tmp")
                df.to_parquet(tmp)
                tmp.replace(dst)
                prov["tables"][f"{cam}/{eid}"] = {"rows": len(df), "keypoints_from_eks": len(from_eks), "keypoints_total": df.shape[1] // 3}
                print(f"[ok] {arm}/{cam}/{eid}: {len(df)} rows, {len(from_eks)} of {df.shape[1] // 3} keypoints from EKS")
        if args.sessions_dir:
            link = root / "sessions"
            if not link.exists():
                root.mkdir(parents=True, exist_ok=True)
                link.symlink_to(Path(args.sessions_dir).resolve())
        if prov["tables"]:
            pp = root / "PROVENANCE.json"
            old = json.loads(pp.read_text())["tables"] if pp.is_file() else {}
            prov["tables"] = old | prov["tables"]
            pp.write_text(json.dumps(prov, indent=1) + "\n")
    return 1 if failed else 0


def self_test() -> None:
    rng = np.random.default_rng(0)
    n = 50
    names = ["nose_tip", "wrist_left", "wrist_right", "tongue_tip"]          # wrist_right is not kept on the body camera
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        eid, cam = "7", "side-crop"
        raw = pd.DataFrame({f"{k}_{f}": rng.normal(100, 5, n) if f != "likelihood" else np.ones(n) for k in names for f in ("x", "y", "likelihood")}).astype(np.float32)
        (root / "raw/merged" / cam / "draw0").mkdir(parents=True)
        raw.to_parquet(root / "raw/merged" / cam / "draw0" / f"{eid}.pqt")
        kept = ["nose_tip", "wrist_left", "tongue_tip"]
        eks = pd.DataFrame({f"{k}_{f}": rng.normal(200, 1, n) if f != "likelihood" else np.full(n, 0.9) for k in kept for f in ("x", "y", "likelihood")}).astype(np.float32)
        diag = pd.DataFrame({f"{k}_{f}": rng.normal(300, 1, n) for k in kept for f in ("x_ens_median", "y_ens_median")}).astype(np.float32)
        (root / "eks" / cam).mkdir(parents=True)
        eks.to_parquet(root / "eks" / cam / f"{eid}.pqt")
        diag.to_parquet(root / "eks" / cam / f"{eid}.diag.pqt")
        for arm, centre in (("eks_smooth", 200), ("ens_median", 300)):
            df, from_eks = build_table(root / "raw/merged" / cam / "draw0" / f"{eid}.pqt", root / "eks" / cam / f"{eid}.pqt",
                                       root / "eks" / cam / f"{eid}.diag.pqt", arm)
            assert list(df.columns) == list(raw.columns) and from_eks == kept            # raw schema and order, all 4 keypoints
            assert abs(df["nose_tip_x"].mean() - centre) < 1 and (df["nose_tip_likelihood"] == 0.9).all()
            assert (df["wrist_right_x"] == raw["wrist_right_x"]).all()                   # not kept -> copied from draw0
    print("self-test OK")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--self_test", action="store_true")
    ap.add_argument("--preds_root", help="raw predictions (ALLEN_LOCAL_MM_PREDS)")
    ap.add_argument("--eks_dir", help="<out_root>/<tag> of fit_eks_allen.py")
    ap.add_argument("--out_root", help="one subfolder per arm is written here")
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    ap.add_argument("--sessions", nargs="+")
    ap.add_argument("--sessions_dir", help="folder with <id>/{side,face}_timestamps.npy; linked as <arm>/sessions")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    if not (args.preds_root and args.eks_dir and args.out_root):
        ap.error("--preds_root, --eks_dir and --out_root are required")
    sys.exit(run(args))


if __name__ == "__main__":
    main()
