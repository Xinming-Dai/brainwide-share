"""Overlay the kept Cheese3D keypoints on the left-camera video → a short GIF.

A visual sanity check that the keypoints fed to the model actually track the face.
For one session it resolves the camera mp4 via ONE, reads the per-frame (x, y) for
the kept keypoints straight from the EKS CSV (the same columns align_keypoints.py
uses, i.e. raw pixel coords — NOT the z-scored / bin-aligned h5), draws a colored
dot per keypoint plus a 1σ EKS-posterior-variance ellipse (so a fat ellipse flags a
low-confidence frame) on a contiguous frame window, and writes
``<output_dir>/<eid>_<view>_keypoints.gif``.

With ``--estimate ensemble`` the dot is instead the per-frame ensemble median
(``x_/y_ens_median`` — the ensemble's central estimate before Kalman smoothing), no
ellipse is drawn, and the output is suffixed ``_keypoints_ensemble.gif``.

The ellipse semi-axes are ``sigma * sqrt(x_posterior_var)`` and
``sigma * sqrt(y_posterior_var)`` — the EKS posterior variance is diagonal (the CSV
exposes only per-axis ``x_/y_posterior_var``, no xy covariance), so the ellipse is
axis-aligned. ``--max_axis`` caps the on-screen size so an occluded keypoint's huge
variance doesn't swamp the whole frame.

For the LEFT view, frame i in the mp4 == row i in the CSV, so the decode is a clean
sequential read.  For the RIGHT view the keypoints live in the right image but on
the LEFT camera's 60 Hz grid, so each CSV row is matched to the right mp4 frame
nearest in time (``leftCamera.times[row]`` -> ``rightCamera.times``); frames are
still decoded forward-only (cheap ``grab()`` skips) — no unreliable seek.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib as mpl
import numpy as np
import pandas as pd
from one.api import ONE
from PIL import Image

from src.constants import CHEESE3D_KEYPOINTS, _kp_name


_MP4_DATASET_FOR_VIEW = {
    "left":  "raw_video_data/_iblrig_leftCamera.raw.mp4",
    "right": "raw_video_data/_iblrig_rightCamera.raw.mp4",
}
_CAMERA_FOR_VIEW = {"left": "leftCamera", "right": "rightCamera"}
_TIMES_DATASET_FOR_VIEW = {
    "left":  "alf/_ibl_leftCamera.times.npy",
    "right": "alf/_ibl_rightCamera.times.npy",
}
# Which camera's frame-times each view's keypoints are sampled on (mirror of
# align_keypoints._TIMES_VIEW_FOR_KP): right keypoints live in the right image but
# on the LEFT camera's 60 Hz grid, so a keypoint row must be matched to the right
# mp4 frame nearest in TIME, not by equal index.
_TIMES_VIEW_FOR_KP = {"left": "left", "right": "left"}


def _make_one(cache_dir: Path) -> ONE:
    return ONE(
        base_url="https://openalyx.internationalbrainlab.org",
        username="intbrainlab", password="international",
        silent=True, cache_dir=str(cache_dir),
    )


def _nearest_indices(query_t: np.ndarray, ref_t: np.ndarray) -> np.ndarray:
    """For each time in ``query_t`` return the index of the nearest time in the
    sorted ``ref_t`` (monotonic camera frame-times)."""
    idx = np.searchsorted(ref_t, query_t)
    idx = np.clip(idx, 1, len(ref_t) - 1)
    pick_left = (query_t - ref_t[idx - 1]) <= (ref_t[idx] - query_t)
    idx[pick_left] -= 1
    return idx


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Overlay Cheese3D keypoints on the video → GIF.")
    p.add_argument("--eid", type=str, required=True)
    p.add_argument("--keypoints_dir", type=Path, required=True)
    p.add_argument("--raw_dir", type=Path, required=True,
                   help="ONE alyx cache root for the raw mp4 (e.g. <data_path>/video/raw)")
    p.add_argument("--output_dir", type=Path, required=True)
    p.add_argument("--view", type=str, default="left", choices=list(CHEESE3D_KEYPOINTS))
    p.add_argument("--start_frame", type=int, default=None,
                   help="first frame to show (default: 25%% into the video)")
    p.add_argument("--n_frames", type=int, default=120, help="consecutive frames to read")
    p.add_argument("--step", type=int, default=2, help="keep every step-th frame in the GIF")
    p.add_argument("--width", type=int, default=640, help="output GIF width (px); aspect kept")
    p.add_argument("--fps", type=int, default=15)
    p.add_argument("--sigma", type=float, default=1.0,
                   help="ellipse semi-axes = sigma * sqrt(posterior_var) (n standard deviations)")
    p.add_argument("--max_axis", type=int, default=120,
                   help="cap (px) on each ellipse semi-axis so occluded keypoints don't swamp the frame")
    p.add_argument("--estimate", type=str, default="posterior", choices=["posterior", "ensemble"],
                   help="'posterior': EKS posterior mean + posterior-var ellipse (default); "
                        "'ensemble': per-frame ensemble median (no ellipse)")
    return p.parse_args()


def row_to_frame(eid: str, view: str, one: ONE, rows: np.ndarray) -> np.ndarray:
    """Map keypoint-CSV rows to mp4 frame indices.

    Identity when the keypoints sit on this view's own camera grid (left); for
    right the keypoints are on the LEFT 60 Hz grid, so each row is matched to the
    right mp4 frame nearest in time (leftCamera.times[row] -> rightCamera.times)."""
    kp_view = _TIMES_VIEW_FOR_KP[view]
    if kp_view == view:
        return rows
    kp_t = np.load(one.load_dataset(eid, _TIMES_DATASET_FOR_VIEW[kp_view], download_only=True))
    mp4_t = np.load(one.load_dataset(eid, _TIMES_DATASET_FOR_VIEW[view], download_only=True))
    return _nearest_indices(kp_t[rows], mp4_t)


def read_keypoints(
    csv_path: Path, keypoints: list[str], estimate: str = "posterior"
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(x, y, likelihood, x_var, y_var)`` each ``(N_frames, K)`` for ``keypoints``.

    ``estimate="posterior"`` uses the EKS posterior mean (the ``x`` / ``y`` columns) for
    the point and its per-axis posterior variance (``x_/y_posterior_var``, px²) for the
    ellipse. ``estimate="ensemble"`` uses the per-frame ensemble median
    (``x_/y_ens_median``) — the central estimate of the ensemble *before* Kalman
    smoothing — and returns NaN variances so no confidence ellipse is drawn.
    """
    df = pd.read_csv(csv_path, header=[1, 2], index_col=0)
    df.columns = pd.MultiIndex.from_tuples([(bp, co) for bp, co in df.columns])
    lk = np.stack([df[(k, "likelihood")].to_numpy(dtype=float) for k in keypoints], axis=1)
    if estimate == "ensemble":
        x = np.stack([df[(k, "x_ens_median")].to_numpy(dtype=float) for k in keypoints], axis=1)
        y = np.stack([df[(k, "y_ens_median")].to_numpy(dtype=float) for k in keypoints], axis=1)
        xv = np.full_like(x, np.nan)
        yv = np.full_like(y, np.nan)
        return x, y, lk, xv, yv
    x = np.stack([df[(k, "x")].to_numpy(dtype=float) for k in keypoints], axis=1)
    y = np.stack([df[(k, "y")].to_numpy(dtype=float) for k in keypoints], axis=1)
    xv = np.stack([df[(k, "x_posterior_var")].to_numpy(dtype=float) for k in keypoints], axis=1)
    yv = np.stack([df[(k, "y_posterior_var")].to_numpy(dtype=float) for k in keypoints], axis=1)
    return x, y, lk, xv, yv


def _colors(k: int) -> list[tuple[int, int, int]]:
    """k distinct BGR colors (cv2 order) from tab20."""
    cmap = mpl.colormaps["tab20"].resampled(k)
    return [tuple(int(255 * c) for c in cmap(i)[2::-1]) for i in range(k)]


def draw_legend(frame: np.ndarray, names: list[str], colors: list[tuple[int, int, int]]) -> None:
    """Compact color→keypoint legend in the top-left corner (drawn in place)."""
    pad, row_h, sw = 6, 16, 11
    box_w = 200
    box_h = pad * 2 + row_h * len(names)
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (box_w, box_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, frame)
    for i, (name, col) in enumerate(zip(names, colors)):
        y = pad + row_h * i + row_h // 2
        cv2.rectangle(frame, (pad, y - sw // 2), (pad + sw, y + sw // 2), col, -1)
        cv2.putText(frame, name, (pad + sw + 6, y + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)


def main() -> None:
    args = parse_args()
    view = args.view
    raw_names = CHEESE3D_KEYPOINTS[view]
    stream_names = [_kp_name(k) for k in raw_names]
    colors = _colors(len(raw_names))

    cam = _CAMERA_FOR_VIEW[view]
    csv_path = args.keypoints_dir / view / f"_iblrig_{cam}.{args.eid}_eks.csv"
    if not csv_path.exists():
        raise FileNotFoundError(csv_path)
    x, y, lk, xv, yv = read_keypoints(csv_path, raw_names, args.estimate)
    n_total = x.shape[0]
    start = args.start_frame if args.start_frame is not None else int(0.25 * n_total)

    one = _make_one(args.raw_dir)
    mp4 = Path(one.load_dataset(args.eid, _MP4_DATASET_FOR_VIEW[view], download_only=True))
    size_gb = mp4.stat().st_size / 1e9

    # Keypoint rows to show, and the mp4 frame each maps to (identity for left;
    # nearest-in-time for right, whose keypoints are on the left camera's grid).
    rows = np.arange(start, min(start + args.n_frames, n_total), args.step)
    mp4_frames = row_to_frame(args.eid, view, one, rows)
    print(f"[{args.eid}] mp4={mp4.name} ({size_gb:.2f} GB)  csv frames={n_total}  "
          f"rows=[{rows[0]}, {rows[-1]}]  mp4 frames=[{mp4_frames.min()}, {mp4_frames.max()}]")

    cap = cv2.VideoCapture(str(mp4))
    frames: list[Image.Image] = []
    next_frame = 0                              # index of the frame cap.read() returns next
    for kp_row, fno in zip(rows.tolist(), mp4_frames.tolist()):
        while next_frame < fno:                 # cheap skip (no pixel decode)
            cap.grab(); next_frame += 1
        ok, frame = cap.read(); next_frame += 1
        if not ok:
            break
        for j in range(len(raw_names)):
            xj, yj = x[kp_row, j], y[kp_row, j]
            if not (np.isfinite(xj) and np.isfinite(yj)):
                continue
            cx, cy = int(round(xj)), int(round(yj))
            # 1σ EKS-posterior-variance ellipse (axis-aligned; diagonal covariance).
            # Fatter ellipse == lower confidence this frame.
            ax = int(round(args.sigma * np.sqrt(xv[kp_row, j]))) if np.isfinite(xv[kp_row, j]) else 0
            ay = int(round(args.sigma * np.sqrt(yv[kp_row, j]))) if np.isfinite(yv[kp_row, j]) else 0
            ax, ay = min(ax, args.max_axis), min(ay, args.max_axis)
            if ax > 0 and ay > 0:
                cv2.ellipse(frame, (cx, cy), (ax, ay), 0, 0, 360, colors[j], 1, cv2.LINE_AA)
            # low-confidence points drawn as a hollow ring so jitter is obvious
            filled = -1 if lk[kp_row, j] >= 0.9 else 1
            cv2.circle(frame, (cx, cy), 4, colors[j], filled, cv2.LINE_AA)
        draw_legend(frame, stream_names, colors)
        cv2.putText(frame, f"frame {fno}", (frame.shape[1] - 150, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        caption = ("ensemble median (pre-EKS)" if args.estimate == "ensemble"
                   else f"ellipse = {args.sigma:g}sigma EKS post. var")
        cv2.putText(frame, caption, (8, frame.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        h, w = frame.shape[:2]
        out_w = args.width
        out_h = int(round(h * out_w / w))
        frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
        frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    cap.release()

    if not frames:
        raise RuntimeError(f"no frames decoded for {args.eid} at window {start}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_ensemble" if args.estimate == "ensemble" else ""
    out = args.output_dir / f"{args.eid}_{view}_keypoints{suffix}.gif"
    frames[0].save(out, save_all=True, append_images=frames[1:],
                   duration=int(1000 / args.fps), loop=0, optimize=True, disposal=2)
    print(f"[{args.eid}] wrote {out}  ({len(frames)} frames, {out.stat().st_size/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
