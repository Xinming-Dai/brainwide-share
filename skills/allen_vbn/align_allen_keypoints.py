"""Bin-align Allen VBN Mighty Mouse keypoints to the neural rows, raw or INTERPOLATED.  Allen twin of
skills/sparse_vs_dense_conf/align_keypoints_interp.py (same output files, same cleaning, same binning): only the loader differs.

Input, per session id (one row per video frame, ~60 Hz, ONE timestamp file PER CAMERA):

    <allen_root>/body10/merged/side-crop/draw<d>/<id>.pqt      body camera -> slot ``left``
    <allen_root>/body10/merged/face/draw<d>/<id>.pqt           face camera -> slot ``right``
    <allen_root>/sessions/<id>/side_timestamps.npy             frame times of the body camera (s)
    <allen_root>/sessions/<id>/face_timestamps.npy             frame times of the face camera (s)

Each pqt has the 42 Mighty Mouse keypoints as ``<kp>_x`` / ``<kp>_y`` / ``<kp>_likelihood``.  Frame 0 has a NaN time in both
timestamp files: that frame is dropped (the pqt row is dropped with it).  Any other non-finite time or position raises.

Sources written (``--source``): ``mm`` = all 42 keypoints (arm C) and ``lp`` = the IBL-like subset ``allen_layout.SPARSE_ORDER``
(arm D, the loader's "sparse" slot).  Output: ``<out_root>/video/{mm,lp}_keypoints/processed/{left,right}/{split}_<id>.h5``,
identical in format to the IBL files.  The neural h5 (``<data_root>/neural/processed/{split}_<id>.h5``) must exist first.

    python -I align_allen_keypoints.py --eid 1062755779 --allen_root /projects/beez/laharon/allen_vbn --data_root <RAW>          # raw
    python -I align_allen_keypoints.py --eid 1062755779 --allen_root ... --data_root <RAW> \\
        --likelihood_threshold 0.7 --out_root <CLEAN>                                                                          # interp
    python -I align_allen_keypoints.py --self_test
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))                                     # allen_layout
sys.path.insert(0, str(HERE.parent / "sparse_vs_dense_conf"))     # align_keypoints_interp (the IBL aligner we reuse)
import align_keypoints_interp as aki  # noqa: E402
from allen_layout import SPARSE_ORDER, VIEW_CAMERA, VIEW_TIMES  # noqa: E402

DRAW = 0   # which of the 3 anchored-LoRA seeds to read (the seeds agree to < 1 px); set by --draw


def pqt_file(allen_root: Path, view: str, eid: str, draw: int) -> Path:
    return allen_root / "body10" / "merged" / VIEW_CAMERA[view] / f"draw{draw}" / f"{eid}.pqt"


def allen_load_view(allen_root: Path, source: str, view: str, eid: str, thr: float | None = None):
    """Same return value as ``align_keypoints_interp.load_view``; ``allen_root`` replaces ``mm_root``."""
    pqt = pqt_file(Path(allen_root), view, eid, DRAW)
    all_names = aki.keypoint_names(pq.ParquetFile(pqt).schema_arrow.names)
    if not all_names:
        raise ValueError(f"{pqt}: no <kp>_x/_y/_likelihood triples found")
    if source == "mm":
        names = all_names                                         # K axis = pqt order
    else:                                                         # lp slot = the sparse subset, in SPARSE_ORDER
        missing = [k for k in SPARSE_ORDER if k not in all_names]
        if missing:
            raise ValueError(f"{pqt.name}: sparse keypoints missing from the file: {missing}")
        names = list(SPARSE_ORDER)
    want = [f"{kp}_{s}" for kp in names for s in ("x", "y", "likelihood")]
    df = pd.read_parquet(pqt, columns=want)
    ts = Path(allen_root) / "sessions" / eid / VIEW_TIMES[view]
    times = np.load(ts).astype(np.float64)
    if len(times) != len(df):
        raise ValueError(f"[{source}/{view}] {len(df)} pqt rows vs {len(times)} frame times in {ts}")
    keep = np.isfinite(times)
    if (~keep).sum() > 3:                                         # only frame 0 is expected to be NaN
        raise ValueError(f"{ts}: {(~keep).sum()} non-finite frame times (expected 1: frame 0)")
    times, df = times[keep], df[keep]
    if not np.all(np.diff(times) > 0):
        raise ValueError(f"{ts}: frame times are not strictly increasing")
    xs = df[[f"{kp}_x" for kp in names]].to_numpy(np.float64)
    ys = df[[f"{kp}_y" for kp in names]].to_numpy(np.float64)
    lik = df[[f"{kp}_likelihood" for kp in names]].to_numpy(np.float32)
    if not (np.isfinite(xs).all() and np.isfinite(ys).all()):
        raise ValueError(f"[{source}/{view}] non-finite positions in {pqt}")
    info = None
    if thr is not None:
        xs, ys, info = aki.clean_keypoints(xs, ys, lik, times, thr)
    speeds = aki.speed_from_positions(xs, ys, times).astype(np.float32)
    pos = np.empty((len(df), 2 * len(names)), np.float32)
    pos[:, 0::2], pos[:, 1::2] = xs, ys
    return names, pos, lik, speeds, times, info


def self_test() -> None:
    import allen_layout as L
    order = ["d1_tip_left", "d1_tip_right", "ear_tip_left", "ear_tip_right", "eye_top_left", "eye_top_right", "lowerlip",
             "nose_tip", "pupil_center_left", "pupil_center_right", "tongue_end_left", "tongue_end_right", "tongue_tip",
             "upperlip_left", "upperlip_right", "wrist_left", "wrist_right"]
    assert L.kept("mm", "left", order) == ["d1_tip_left", "ear_tip_left", "eye_top_left", "lowerlip", "nose_tip",
                                           "pupil_center_left", "upperlip_left", "wrist_left"]   # body camera: left side only
    assert L.kept("mm", "right", order) == ["d1_tip_left", "d1_tip_right", "ear_tip_left", "eye_top_left", "eye_top_right",
                                            "lowerlip", "nose_tip", "pupil_center_left", "pupil_center_right",
                                            "wrist_left", "wrist_right"]
    assert L.kept("lp", "left", L.SPARSE_ORDER) == ["nose_tip", "pupil_center_left", "wrist_left"]
    assert L.kept("lp", "right", L.SPARSE_ORDER) == ["nose_tip", "pupil_center_left", "pupil_center_right", "wrist_left", "wrist_right"]
    assert L.tongue_names(order) == ["tongue_end_left", "tongue_end_right", "tongue_tip"]
    # synthetic session: NaN time at frame 0, a short tracker glitch, both sources, both cameras
    with tempfile.TemporaryDirectory() as d:
        root, eid, n = Path(d), "1", 600
        t = np.arange(n) / 60.0 + 1.0
        for view, cam, ts in (("left", "side-crop", "side_timestamps.npy"), ("right", "face", "face_timestamps.npy")):
            cols = {}
            for i, kp in enumerate(order + [k for k in L.SPARSE_ORDER if k not in order]):
                cols[f"{kp}_x"] = 2.0 * t + i
                cols[f"{kp}_y"] = np.full(n, float(i))
                cols[f"{kp}_likelihood"] = np.ones(n)
            cols["nose_tip_x"][100:103] = 900.0
            cols["nose_tip_likelihood"][100:103] = 0.05
            p = root / "body10" / "merged" / cam / "draw0"
            p.mkdir(parents=True)
            pd.DataFrame(cols).to_parquet(p / f"{eid}.pqt")
            tt = t.copy(); tt[0] = np.nan
            (root / "sessions" / eid).mkdir(parents=True, exist_ok=True)
            np.save(root / "sessions" / eid / ts, tt)
        for source, n_k in (("mm", len(order) + 0), ("lp", len(L.SPARSE_ORDER))):
            for view in ("left", "right"):
                names, pos, lik, sp, times, info = allen_load_view(root, source, view, eid, 0.7)
                assert len(times) == n - 1 and np.isfinite(times).all()                    # frame 0 dropped
                assert (len(names) == n_k) or source == "mm", (source, len(names))
                k = names.index("nose_tip")
                assert pos[:, 2 * k].max() < 300, "glitch not interpolated"
                assert sp[:, k].max() < 5, sp[:, k].max()                                   # speed spike gone, ~2 px/s
                assert names[:len(L.SPARSE_ORDER)] == L.SPARSE_ORDER or source == "mm"
    print("self test ok")


def main() -> None:
    global DRAW
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eid")
    ap.add_argument("--source", choices=["mm", "lp"], nargs="+", default=["mm", "lp"])
    ap.add_argument("--views", nargs="+", choices=list(aki.VIEWS), default=list(aki.VIEWS))
    ap.add_argument("--allen_root", type=Path, help="/projects/beez/laharon/allen_vbn (body10/ and sessions/)")
    ap.add_argument("--data_root", type=Path, help="data root with neural/processed/{split}_<id>.h5 (read-only here)")
    ap.add_argument("--splits", nargs="+", choices=list(aki.SPLITS), default=list(aki.SPLITS))
    ap.add_argument("--draw", type=int, default=0, choices=[0, 1, 2], help="anchored-LoRA seed folder (default 0)")
    ap.add_argument("--likelihood_threshold", type=float, default=None, help="interpolate likelihood < this (0.7); None = raw")
    ap.add_argument("--out_root", type=Path, default=None, help="write video/... under THIS root (the interpolated files)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--self_test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    if not (args.eid and args.allen_root and args.data_root):
        ap.error("--eid, --allen_root and --data_root are required")
    DRAW = args.draw
    args.mm_root = args.allen_root                    # align_view hands args.mm_root to load_view
    aki.load_view = allen_load_view                   # reuse align_view (binning, stats, h5 writing) with the Allen loader
    for source in args.source:
        for view in args.views:
            aki.align_view(args, source, view)


if __name__ == "__main__":
    sys.exit(main())
