"""Ensemble Kalman Smoother (EKS) over the 3 Mighty Mouse seeds of an Allen VBN session, one camera at a time.

Ported from pose2visual ``src/pose2visual/lightningpose/fit_eks_latent_model.py`` (+ ``scripts/delta/lightningpose/fit_eks.sh``,
IBL).  Same model: the single-camera EKS of https://github.com/paninski-lab/eks, i.e. ``eks.singlecam_smoother.
ensemble_kalman_smoother_singlecam`` with ``avg_mode='median'``, ``var_mode='confidence_weighted_var'``, one independent
random-walk state per keypoint and one smoothing scale ``s`` fitted per keypoint.  Differences from the IBL script:

  * input is the Allen parquet (``<kp>_x / _y / _likelihood`` columns, one file per seed) read straight into the frames eks wants,
    not a DLC csv; no csv round trip;
  * only the keypoints the encoding models read are smoothed (``allen_layout.dense_ok`` + the 3 tongue points); eks fits each
    keypoint independently (``blocks=[]``), so a keypoint's output does not depend on which others are in the run.  ``--keypoints all``
    smooths all 42;
  * one output file per (camera, session), written atomically, skipped when it exists (re-run to resume), tasks run in parallel
    with ``--workers`` (spawned processes; jax does not like ``fork``).

Input   <preds_root>/merged/{side-crop,face}/draw{0,1,2}/<id>.pqt          (``--preds_root``; the Globus copy of the Delta staging folder)
Output  <out_root>/<tag>/<camera>/<id>.pqt        <kp>_x, <kp>_y (smoothed), <kp>_likelihood (ensemble)   <- the drop-in table
        <out_root>/<tag>/<camera>/<id>.diag.pqt   <kp>_x_ens_median, _y_ens_median, _x_ens_var, _y_ens_var, _x_posterior_var, _y_posterior_var
        <out_root>/<tag>/<camera>/<id>.json       s per keypoint, run settings, timing, per-keypoint jitter / seed-spread statistics
Rows are the video frames of the input parquets, unchanged (no frame is dropped or reordered), float32.

Usage (env with ``eks``, ``jax``, ``pandas``, ``pyarrow``: ``conda activate eks``)::

    python -I fit_eks_allen.py --self_test
    python -I fit_eks_allen.py --preds_root $ALLEN_LOCAL_MM_PREDS --out_root $LOCAL_DATA/allen_vbn_mm_eks --tag eks_default \\
        --sessions 1062755779 --cameras face --workers 2                       # one session, one camera
    python -I fit_eks_allen.py ... --n_frames 30000 --tag bench                 # time a chunk first
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
import os
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))                                     # allen_layout (python -I drops the script dir from sys.path)
from allen_layout import VIEW_CAMERA, dense_ok, is_tongue  # noqa: E402

CAMERAS = ("side-crop", "face")                                   # folder names under merged/
CAM_VIEW = {cam: view for view, cam in VIEW_CAMERA.items()}       # folder -> allen_layout slot ('left' = body, 'right' = face)
DRAWS = (0, 1, 2)
DIAG_FIELDS = ("x_ens_median", "y_ens_median", "x_ens_var", "y_ens_var", "x_posterior_var", "y_posterior_var")


def pqt_path(preds_root: Path, cam: str, draw: int, eid: str) -> Path:
    return preds_root / "merged" / cam / f"draw{draw}" / f"{eid}.pqt"


def out_path(out_root: Path, tag: str, cam: str, eid: str, suffix: str = ".pqt") -> Path:
    return out_root / tag / cam / f"{eid}{suffix}"


def select_keypoints(cam: str, names: list[str], which: str) -> list[str]:
    """``kept``: what the encoding models read from this camera (``allen_layout.dense_ok``) + the tongue points, in pqt order."""
    if which == "all":
        return list(names)
    view = CAM_VIEW[cam]
    return [k for k in names if dense_ok(view, k) or is_tongue(k)]


def parquet_keypoints(path: Path) -> list[str]:
    cols = pq.ParquetFile(path).schema_arrow.names
    have = set(cols)
    return [c[:-2] for c in cols if c.endswith("_x") and f"{c[:-2]}_y" in have and f"{c[:-2]}_likelihood" in have]


def load_seed(path: Path, keypoints: list[str], start: int, n: int | None) -> pd.DataFrame:
    want = [f"{k}_{f}" for k in keypoints for f in ("x", "y", "likelihood")]
    df = pd.read_parquet(path, columns=want)
    df = df.iloc[start: None if n is None else start + n].reset_index(drop=True)
    arr = df.to_numpy()
    if not np.isfinite(arr).all():
        raise ValueError(f"{path}: {int((~np.isfinite(arr)).sum())} non-finite values (eks needs finite x, y, likelihood)")
    return df


def spread_stats(x: np.ndarray, y: np.ndarray, med_x: np.ndarray, med_y: np.ndarray) -> dict:
    """Seed disagreement around the ensemble median, px, per keypoint (x, y: (seeds, F, K))."""
    d = np.sqrt((x - med_x[None]) ** 2 + (y - med_y[None]) ** 2).max(axis=0)       # worst seed per frame, (F, K)
    return {"seed_spread_med": np.median(d, 0), "seed_spread_p99": np.percentile(d, 99, axis=0), "frac_spread_gt2px": (d > 2.0).mean(0)}


def jitter(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Median frame-to-frame displacement (px), per keypoint; x, y: (F, K)."""
    return np.median(np.hypot(np.diff(x, axis=0), np.diff(y, axis=0)), axis=0)


def fit_one(task: dict) -> dict:
    """One (camera, session): read the 3 seeds, run EKS, write the three files.  Runs in a worker process."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    from eks.marker_array import input_dfs_to_markerArray
    from eks.singlecam_smoother import ensemble_kalman_smoother_singlecam

    cam, eid = task["cam"], task["eid"]
    preds_root, out_root, tag = Path(task["preds_root"]), Path(task["out_root"]), task["tag"]
    t0 = time.time()
    paths = [pqt_path(preds_root, cam, d, eid) for d in task["draws"]]
    names = parquet_keypoints(paths[0])
    kps = select_keypoints(cam, names, task["keypoints"])
    dfs = [load_seed(p, kps, task["start_frame"], task["n_frames"]) for p in paths]
    if len({len(d) for d in dfs}) != 1:
        raise ValueError(f"{cam}/{eid}: the seeds have different row counts {[len(d) for d in dfs]}")
    n_frames = len(dfs[0])
    t_read = time.time() - t0

    marker_array = input_dfs_to_markerArray([dfs], kps, [""])
    s_frames = None if not task["s_frames"] else [tuple(int(v) if v else None for v in r.split(":")) for r in task["s_frames"]]
    t1 = time.time()
    out, s_finals = ensemble_kalman_smoother_singlecam(
        marker_array=marker_array, keypoint_names=kps, smooth_param=task["smooth_param"], s_frames=s_frames, blocks=[],
        avg_mode="median", var_mode="confidence_weighted_var",
    )
    t_fit = time.time() - t1

    cols = {f: np.stack([out[(out.columns[0][0], k, f)].to_numpy() for k in kps], axis=1) for f in ("x", "y", "likelihood", *DIAG_FIELDS)}
    main = pd.DataFrame({f"{k}_{f}": cols[f][:, i].astype(np.float32) for i, k in enumerate(kps) for f in ("x", "y", "likelihood")})
    diag = pd.DataFrame({f"{k}_{f}": cols[f][:, i].astype(np.float32) for i, k in enumerate(kps) for f in DIAG_FIELDS})

    sx = np.stack([d[[f"{k}_x" for k in kps]].to_numpy(np.float64) for d in dfs])
    sy = np.stack([d[[f"{k}_y" for k in kps]].to_numpy(np.float64) for d in dfs])
    sp = spread_stats(sx, sy, cols["x_ens_median"], cols["y_ens_median"])
    j_raw, j_med, j_eks = jitter(sx[0], sy[0]), jitter(cols["x_ens_median"], cols["y_ens_median"]), jitter(cols["x"], cols["y"])
    dev = np.hypot(cols["x"] - cols["x_ens_median"], cols["y"] - cols["y_ens_median"])
    per_kp = {
        k: {"s": float(s_finals[i]), "lik_mean": float(cols["likelihood"][:, i].mean()),
            "jitter_draw0_px": float(j_raw[i]), "jitter_median_px": float(j_med[i]), "jitter_eks_px": float(j_eks[i]),
            "seed_spread_med_px": float(sp["seed_spread_med"][i]), "seed_spread_p99_px": float(sp["seed_spread_p99"][i]),
            "frac_spread_gt2px": float(sp["frac_spread_gt2px"][i]),
            "eks_minus_median_med_px": float(np.median(dev[:, i])), "eks_minus_median_p99_px": float(np.percentile(dev[:, i], 99))}
        for i, k in enumerate(kps)}

    meta = {"camera": cam, "session": eid, "tag": tag, "n_frames": n_frames, "start_frame": task["start_frame"], "draws": list(task["draws"]),
            "keypoints": kps, "smooth_param": task["smooth_param"], "s_frames": task["s_frames"], "avg_mode": "median",
            "var_mode": "confidence_weighted_var", "seconds_read": round(t_read, 1), "seconds_fit": round(t_fit, 1),
            "finished_utc": datetime.now(timezone.utc).isoformat(), "per_keypoint": per_kp}
    final = out_path(out_root, tag, cam, eid)
    final.parent.mkdir(parents=True, exist_ok=True)
    for df, p in ((main, final), (diag, out_path(out_root, tag, cam, eid, ".diag.pqt"))):
        tmp = p.with_suffix(p.suffix + ".tmp")
        df.to_parquet(tmp)
        tmp.replace(p)
    jp = out_path(out_root, tag, cam, eid, ".json")
    jtmp = jp.with_suffix(".json.tmp")
    jtmp.write_text(json.dumps(meta, indent=1) + "\n")
    jtmp.replace(jp)                                              # the json is written LAST: its presence = the task is complete
    return {"camera": cam, "session": eid, "n_frames": n_frames, "n_keypoints": len(kps), "seconds_fit": round(t_fit, 1)}


def run(args: argparse.Namespace) -> int:
    preds_root, out_root = Path(args.preds_root), Path(args.out_root)
    sessions = args.sessions or [s for s in Path(args.eids_file or preds_root / "eids.txt").read_text().split() if not s.startswith("#")]
    tasks, skipped = [], 0
    for eid in sessions:
        for cam in args.cameras:
            missing = [str(pqt_path(preds_root, cam, d, eid)) for d in args.draws if not pqt_path(preds_root, cam, d, eid).is_file()]
            if missing:
                print(f"[skip] {cam}/{eid}: missing input {missing[0]}" + (f" (+{len(missing) - 1})" if len(missing) > 1 else ""))
                continue
            if out_path(out_root, args.tag, cam, eid, ".json").is_file() and not args.overwrite:
                skipped += 1
                continue
            tasks.append(dict(cam=cam, eid=eid, preds_root=str(preds_root), out_root=str(out_root), tag=args.tag, draws=list(args.draws),
                              keypoints=args.keypoints, start_frame=args.start_frame, n_frames=args.n_frames,
                              smooth_param=args.smooth_param, s_frames=args.s_frames))
    print(f"{len(tasks)} task(s) to fit, {skipped} already done, output {out_root / args.tag}")
    failed = []
    if args.workers <= 1:
        for t in tasks:
            try:
                print("done", fit_one(t), flush=True)
            except Exception as e:                                    # keep going: one bad file must not stop the rest
                failed.append((t["cam"], t["eid"], repr(e)))
                print(f"[FAIL] {t['cam']}/{t['eid']}: {e!r}", flush=True)
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(args.workers, len(tasks) or 1),
                                                    mp_context=multiprocessing.get_context("spawn")) as pool:
            futs = {pool.submit(fit_one, t): t for t in tasks}
            for f in concurrent.futures.as_completed(futs):
                t = futs[f]
                try:
                    print("done", f.result(), flush=True)
                except Exception as e:
                    failed.append((t["cam"], t["eid"], repr(e)))
                    print(f"[FAIL] {t['cam']}/{t['eid']}: {e!r}", flush=True)
    for cam, eid, err in failed:
        print(f"FAILED {cam}/{eid}: {err}")
    return 1 if failed else 0


def self_test() -> None:
    """Synthetic 3-seed session through the whole path: smooth truth + noise, one seed throws a 60 px outlier burst."""
    rng = np.random.default_rng(0)
    n = 1500
    t = np.arange(n)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        eid, cam = "999", "face"
        names = ["nose_tip", "wrist_left", "tongue_tip", "upperlip_left"]       # upperlip_* is dropped on the face camera
        truth = {k: (200 + 30 * np.sin(t / 90 + i), 300 + 20 * np.cos(t / 70 + i)) for i, k in enumerate(names)}
        for d in DRAWS:
            cols = {}
            for k, (tx, ty) in truth.items():
                x, y = tx + rng.normal(0, 0.6, n), ty + rng.normal(0, 0.6, n)
                lik = np.ones(n)
                if d == 1 and k == "wrist_left":
                    x[400:430] += 60.0
                    lik[400:430] = 0.2
                cols[f"{k}_x"], cols[f"{k}_y"], cols[f"{k}_likelihood"] = x, y, lik
            p = pqt_path(root, cam, d, eid)
            p.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(cols).to_parquet(p)
        ns = argparse.Namespace(preds_root=str(root), out_root=str(root / "out"), tag="t", sessions=[eid], eids_file=None, cameras=[cam],
                                draws=list(DRAWS), keypoints="kept", start_frame=0, n_frames=None, smooth_param=None, s_frames=None,
                                workers=1, overwrite=False)
        assert run(ns) == 0
        out = pd.read_parquet(out_path(root / "out", "t", cam, eid))
        diag = pd.read_parquet(out_path(root / "out", "t", cam, eid, ".diag.pqt"))
        meta = json.loads(out_path(root / "out", "t", cam, eid, ".json").read_text())
        assert meta["keypoints"] == ["nose_tip", "wrist_left", "tongue_tip"], meta["keypoints"]       # upperlip dropped
        assert len(out) == n and out.dtypes.eq("float32").all()
        assert list(out.columns[:3]) == ["nose_tip_x", "nose_tip_y", "nose_tip_likelihood"]
        assert "wrist_left_x_ens_var" in diag.columns
        for k in meta["keypoints"]:
            err = np.hypot(out[f"{k}_x"] - truth[k][0], out[f"{k}_y"] - truth[k][1])
            assert err.median() < 0.6 and err.max() < 5.0, (k, err.median(), err.max())      # the 60 px burst is gone
        assert meta["per_keypoint"]["wrist_left"]["seed_spread_p99_px"] > 5.0               # ... and the diagnostics saw it
        p_out = out_path(root / "out", "t", cam, eid)
        m0 = p_out.stat().st_mtime_ns
        assert run(ns) == 0 and p_out.stat().st_mtime_ns == m0                              # a finished task is skipped, not refitted
    print("self-test OK")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--self_test", action="store_true")
    ap.add_argument("--preds_root", help="folder with merged/<camera>/draw<d>/<id>.pqt (ALLEN_LOCAL_MM_PREDS)")
    ap.add_argument("--out_root", help="output root; files go to <out_root>/<tag>/<camera>/")
    ap.add_argument("--tag", default="eks_default", help="run name = folder under out_root")
    ap.add_argument("--sessions", nargs="+", help="session ids (default: every id in --eids_file)")
    ap.add_argument("--eids_file", help="default <preds_root>/eids.txt")
    ap.add_argument("--cameras", nargs="+", default=list(CAMERAS), choices=CAMERAS)
    ap.add_argument("--draws", nargs="+", type=int, default=list(DRAWS), help="seed folders forming the ensemble (default 0 1 2)")
    ap.add_argument("--keypoints", choices=["kept", "all"], default="kept", help="kept = the keypoints the encoding models read + tongue; all = 42")
    ap.add_argument("--start_frame", type=int, default=0)
    ap.add_argument("--n_frames", type=int, default=None, help="fit only this many frames from --start_frame (benchmarks; default all)")
    ap.add_argument("--smooth_param", type=float, default=None, help="one fixed s for every keypoint (default: fit one s per keypoint)")
    ap.add_argument("--s_frames", nargs="+", default=None, help="'start:end' frame ranges used only to FIT s, e.g. :60000 (default all frames)")
    ap.add_argument("--workers", type=int, default=1, help="parallel (camera, session) tasks; each needs several GB")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    if not (args.preds_root and args.out_root):
        ap.error("--preds_root and --out_root are required")
    sys.exit(run(args))


if __name__ == "__main__":
    main()
