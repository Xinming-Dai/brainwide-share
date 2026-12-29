#!/usr/bin/env python3
"""QC video of the Mighty Mouse tracking on Allen VBN: raw seed (draw0) vs EKS, both cameras.

Port of pose2visual's `python -m pose2visual.qc.video` (scripts/delta/qc/render_video.sh) to the Allen
VBN layout: parquet tables instead of DLC csvs, the body camera shown through its 256-px corpus crop box,
and the TOP row is the RAW single-seed prediction (`draw0`, what the C' encoding arm reads) instead of the
ensemble median, because the question is "how does the raw tracking look, and what does EKS do to it".

Layout (one mp4 per session, 60 fps, `--duration` seconds):
    banner: legend, session, what each row is, the likelihood gate
    one column per camera: BODY (side.mp4, zoomed to the crop box) | FACE (face.mp4, full frame)
      TOP row    raw Mighty Mouse draw0: dot per keypoint; strip prints its likelihood and |raw - EKS| in px
      BOTTOM row EKS (median of 3 seeds, Kalman smoothed): dot + ±1 posterior-SD cross magnified x`--bar_scale`;
                 strip prints the seed-mean likelihood and the TRUE posterior SD in px
    traces: trailing x / y of a few keypoints per camera (`--trace_body`, `--trace_face`), raw white, EKS green
A keypoint is drawn only on frames where ITS OWN likelihood exceeds `--conf_threshold` (draw0's likelihood on
the top row and in the white trace; the seed-mean likelihood of the EKS table on the bottom row and in the
green trace). The keypoints shown are the ones EKS smoothed (25 body, 36 face: the encoding keypoints + tongue).

Coordinates. Face: full-frame pixels (658x492). Body: the merged `side-crop` tables are in the 256x256 CROP
frame of `chunk_body10.py` (crop `round(side)` px at `(round(x0), round(y0))`, scaled to 256), so
`full = round(x0, y0) + crop_px * round(side) / 256` (boxes: `<allen_root>/body10/boxes/<id>.json`).

Clip choice (`--pick licks`, default): the hit trial (not auto-rewarded) in the first hour whose window
[change - 2 s, change - 2 s + duration] holds the most licks, so the tongue, the paws and the pupil all move.
`--start_time <s>` overrides it. Frame indices come from each camera's own `*_timestamps.npy` (frame 0 is NaN).

Examples:
    python -I render_eks_video_allen.py --eid 1062755779 --still                     # one PNG, smoke test
    python -I render_eks_video_allen.py --eid 1062755779 1048189115                  # 8-s mp4 per session
    python -I render_eks_video_allen.py --eid 1062755779 --start_time 1830 --duration 10 --tag t1830
Output: `<out_dir>/eks_qc.<session>.<keyset>.body_face.t<start>s_<duration>s[.<tag>].mp4` + `.json` sidecar.
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

logger = logging.getLogger("eks_qc_video")

DEFAULT_EKS_ROOT = Path("/projects/beez/xdai3/allen_vbn_mm_eks/eks_default")
DEFAULT_ALLEN_ROOT = Path("/projects/beez/laharon/allen_vbn")
CROP_SIZE = 256                                   # chunk_body10.py: crop -> scale=256:256
CAMERAS = {"body": dict(folder="side-crop", video="side.mp4", times="side_timestamps.npy"),
           "face": dict(folder="face", video="face.mp4", times="face_timestamps.npy")}
DEFAULT_TRACE = {"body": ["wrist_left", "d2_tip_left", "eye_top_left"],
                 "face": ["pupil_center_left", "nose_tip", "wrist_left"]}

# ---- style (pose2visual.qc.video.style) ---------------------------------------------------------------
KEYPOINT_GROUPS = [                               # (label, BGR, name prefixes)
    ("eye", (255, 255, 0), ["eye_"]), ("pupil", (0, 255, 255), ["pupil_"]), ("ear", (255, 0, 255), ["ear_"]),
    ("nose", (0, 140, 255), ["nose_"]), ("whisker pad", (150, 190, 0), ["pad_"]),
    ("mouth/lips", (255, 130, 60), ["mouth", "lowerlip", "upperlip_"]), ("tongue", (170, 110, 255), ["tongue_"]),
    ("wrist", (255, 0, 127), ["wrist_"]),
    ("digit tips R", (0, 255, 120), [f"d{i}_tip_right" for i in range(1, 5)]),
    ("digit tips L", (0, 0, 255), [f"d{i}_tip_left" for i in range(1, 5)]),
]
UNKNOWN_COLOR, TEXT_COLOR, FONT = (200, 200, 200), (235, 235, 235), cv2.FONT_HERSHEY_SIMPLEX
PANEL_IMAGE_HEIGHT, PANEL_HEADER, PANEL_FOOTER, STRIP_WIDTH, BANNER_HEIGHT = 512, 26, 24, 250, 76
CANVAS_BACKGROUND, FULL_ROW_HEIGHT, COMPACT_ROW_HEIGHT, STRIP_HEADER_Y, STRIP_FIRST_ROW = 14, 60, 18, 22, 50
METHOD_NAMES, METHOD_COLORS, LINE_THICKNESS = ("raw draw0", "EKS"), ((240, 240, 240), (75, 245, 90)), (3, 2)
TRACE_BG, TRACE_HEADER, TRACE_ROW, TRACE_FOOTER = 18, 100, 152, 16


def keypoint_color(kp: str) -> tuple[int, int, int]:
    for _, color, prefixes in KEYPOINT_GROUPS:
        if kp.startswith(tuple(prefixes)):
            return color
    return UNKNOWN_COLOR


def put_text(img, xy, text, scale=0.5, color=TEXT_COLOR) -> int:
    cv2.putText(img, text, xy, FONT, scale, color, 1, cv2.LINE_AA)
    return xy[0] + cv2.getTextSize(text, FONT, scale, 1)[0][0]


def fit_font_scale(text, width, scale=0.5, floor=0.28) -> float:
    while cv2.getTextSize(text, FONT, scale, 1)[0][0] > width and scale > floor:
        scale -= 0.02
    return scale


def draw_legend_row(canvas, keypoints, xy=(8, 20), radius=5) -> int:
    x, y = xy
    for name, color, prefixes in KEYPOINT_GROUPS:
        if any(k.startswith(tuple(prefixes)) for k in keypoints):
            cv2.circle(canvas, (x + radius, y - 4), radius, color, -1, cv2.LINE_AA)
            x = put_text(canvas, (x + 2 * radius + 3, y), name, fit_font_scale(name, 200, 0.42)) + 12
    return x


# ---- data ------------------------------------------------------------------------------------------------
@dataclass
class CameraData:
    """One camera, one clip. Positions in FULL-frame pixels, shape (n_frames, n_kp, 2)."""
    camera: str
    keypoints: list[str]
    start_frame: int
    xy_raw: np.ndarray
    lik_raw: np.ndarray
    xy_eks: np.ndarray
    lik_eks: np.ndarray
    post_sd: np.ndarray
    ens_sd: np.ndarray
    times: np.ndarray                                     # session seconds of every clip frame (camera timestamps)
    crop_box: tuple[int, int, int, int] | None = None     # full-frame (x0, y0, x1, y1) of the corpus crop

    @property
    def n_frames(self) -> int:
        return self.xy_raw.shape[0]


def eks_keypoints(pqt: Path) -> list[str]:
    """Keypoints of an EKS main table, in table order."""
    return [c[:-2] for c in pq.ParquetFile(pqt).schema.names if c.endswith("_x")]


def read_rows(pqt: Path, columns: list[str], start: int, n: int) -> dict[str, np.ndarray]:
    """Rows [start, start + n) of `columns`, streamed in batches (the tables have one 591k-row group)."""
    f = pq.ParquetFile(pqt)
    if f.metadata.num_rows < start + n:
        raise ValueError(f"{pqt} has {f.metadata.num_rows} rows, need {start + n}")
    missing = sorted(set(columns) - set(f.schema.names))
    if missing:
        raise ValueError(f"{pqt} lacks columns {missing[:5]}{'...' if len(missing) > 5 else ''}")
    out = {c: np.empty(n, np.float64) for c in columns}
    seen = 0
    for batch in f.iter_batches(batch_size=1 << 16, columns=columns):
        lo, hi = max(start, seen), min(start + n, seen + batch.num_rows)
        if lo < hi:
            for c in columns:
                out[c][lo - start:hi - start] = batch.column(c).to_numpy(zero_copy_only=False)[lo - seen:hi - seen]
        seen += batch.num_rows
        if seen >= start + n:
            break
    return out


def stack_xy(d: dict[str, np.ndarray], kps: list[str], sx: str, sy: str) -> np.ndarray:
    return np.stack([np.stack([d[f"{k}{sx}"], d[f"{k}{sy}"]], -1) for k in kps], 1)


def load_box(boxes_dir: Path, eid: str) -> tuple[int, int, int]:
    b = json.loads((boxes_dir / f"{eid}.json").read_text())["box"]
    return round(b["x0"]), round(b["y0"]), round(b["side"])     # exactly what chunk_body10.py cropped


def load_camera(camera: str, eid: str, start_frame: int, n: int, times: np.ndarray, eks_root: Path,
                allen_root: Path, draw: int, keypoints: list[str] | None) -> CameraData:
    folder = CAMERAS[camera]["folder"]
    eks_pqt, diag_pqt = eks_root / folder / f"{eid}.pqt", eks_root / folder / f"{eid}.diag.pqt"
    raw_pqt = allen_root / "body10" / "merged" / folder / f"draw{draw}" / f"{eid}.pqt"
    kps = eks_keypoints(eks_pqt)
    if keypoints:
        kps = [k for k in kps if k in keypoints]
        if not kps:
            raise ValueError(f"{camera}: none of {keypoints} in {eks_pqt}")
    cols = lambda sfx: [f"{k}{s}" for k in kps for s in sfx]   # noqa: E731
    eks = read_rows(eks_pqt, cols(("_x", "_y", "_likelihood")), start_frame, n)
    diag = read_rows(diag_pqt, cols(("_x_posterior_var", "_y_posterior_var", "_x_ens_var", "_y_ens_var")),
                     start_frame, n)
    raw = read_rows(raw_pqt, cols(("_x", "_y", "_likelihood")), start_frame, n)
    xy_raw, xy_eks = stack_xy(raw, kps, "_x", "_y"), stack_xy(eks, kps, "_x", "_y")
    post_sd = np.sqrt(np.clip(stack_xy(diag, kps, "_x_posterior_var", "_y_posterior_var"), 0, None))
    ens_sd = np.sqrt(np.clip(stack_xy(diag, kps, "_x_ens_var", "_y_ens_var"), 0, None))
    box = None
    if camera == "body":                                        # 256-px crop frame -> full frame
        x0, y0, side = load_box(allen_root / "body10" / "boxes", eid)
        s = side / CROP_SIZE
        for arr in (xy_raw, xy_eks):
            arr *= s
            arr += (x0, y0)
        post_sd *= s
        ens_sd *= s
        box = (x0, y0, x0 + side, y0 + side)
    return CameraData(camera, kps, start_frame, xy_raw, np.stack([raw[f"{k}_likelihood"] for k in kps], 1),
                      xy_eks, np.stack([eks[f"{k}_likelihood"] for k in kps], 1), post_sd, ens_sd,
                      times[start_frame:start_frame + n], box)


# ---- clip choice ----------------------------------------------------------------------------------------
def load_times(allen_root: Path, eid: str, camera: str) -> np.ndarray:
    t = np.load(allen_root / "sessions" / eid / CAMERAS[camera]["times"]).astype(np.float64)
    return np.where(np.isfinite(t), t, -np.inf)                 # frame 0 is NaN: never chosen by searchsorted


def frame_at(times: np.ndarray, t: float) -> int:
    """First video frame whose timestamp is >= t."""
    return int(np.searchsorted(times, t, side="left"))


def pick_window(allen_root: Path, eid: str, duration: float, pre: float = 2.0, first_hours: float = 1.0) -> dict:
    """Hit trial (not auto-rewarded) with the most licks in [change - pre, change - pre + duration]."""
    z = np.load(allen_root / "prep" / f"{eid}.npz", allow_pickle=True)
    change, licks = z["trial_change_time_no_display_delay"], z["lick_t"]
    ok = z["trial_hit"].astype(bool) & ~z["trial_auto_rewarded"].astype(bool) & np.isfinite(change)
    t0 = np.nanmin(change)
    early = ok & (change - t0 < first_hours * 3600)
    cand = np.flatnonzero(early if early.any() else ok)
    if len(cand) == 0:
        raise ValueError(f"{eid}: no hit trial to pick a clip from; pass --start_time")
    n_licks = np.array([np.sum((licks >= change[i] - pre) & (licks < change[i] - pre + duration)) for i in cand])
    i = int(cand[int(np.argmax(n_licks))])                      # argmax -> earliest on ties
    return dict(rule="most licks in a hit-trial window, first hour", trial_index=i,
                change_time_s=float(change[i]), start_time_s=float(change[i] - pre),
                n_licks_in_window=int(n_licks.max()), n_candidate_trials=int(len(cand)))


# ---- geometry (pose2visual.qc.video.render_compare) --------------------------------------------------------
@dataclass(frozen=True)
class PanelGeometry:
    crop: tuple[int, int, int, int]
    width: int
    frame_size: tuple[int, int]

    @property
    def scale_x(self) -> float:
        return self.width / (self.crop[2] - self.crop[0])

    @property
    def scale_y(self) -> float:
        return PANEL_IMAGE_HEIGHT / (self.crop[3] - self.crop[1])

    @property
    def is_cropped(self) -> bool:
        return self.crop != (0, 0, *self.frame_size)


def fit_crop_box(box, frame_size) -> tuple[int, int, int, int]:
    """Expand a box to the frame's aspect ratio and keep it inside the frame (whole frame if it cannot fit)."""
    fw, fh = frame_size
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    if w <= 0 or h <= 0:
        raise ValueError(f"crop box {box} is empty")
    aspect = fw / fh
    if w / h < aspect:
        w = h * aspect
    else:
        h = w / aspect
    if w >= fw or h >= fh:
        return 0, 0, fw, fh
    nx0 = min(max((x0 + x1) / 2 - w / 2, 0), fw - w)
    ny0 = min(max((y0 + y1) / 2 - h / 2, 0), fh - h)
    return round(nx0), round(ny0), min(fw, round(nx0 + w)), min(fh, round(ny0 + h))


def make_geometry(crop, frame_size) -> PanelGeometry:
    width = round(PANEL_IMAGE_HEIGHT * (crop[2] - crop[0]) / (crop[3] - crop[1]))
    return PanelGeometry(crop, width + width % 2, frame_size)


# ---- drawing ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class RowSpec:
    label: str
    sd_label: str
    xy_attr: str
    lik_attr: str
    sd_attr: str | None          # None: no cross, the strip prints |this row - EKS|


ROWS = (RowSpec("Raw Mighty Mouse draw0", "|raw-EKS| x/y", "xy_raw", "lik_raw", None),
        RowSpec("EKS: median of 3 seeds, Kalman smoothed", "post SD x/y", "xy_eks", "lik_eks", "post_sd"))


@dataclass
class Job:
    eid: str
    data: dict[str, CameraData]
    video_paths: dict[str, Path]
    out_path: Path
    n_frames: int
    fps: float
    conf_threshold: float = 0.7
    bar_scale: float = 5.0
    trace_window: int = 300
    trace_keypoints: dict[str, list[str]] = field(default_factory=dict)
    body_pad: int = 10
    labels: str = "auto"
    window: dict = field(default_factory=dict)


def gate_mask(lik: np.ndarray, thr: float) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        return lik > thr


def _draw_strip(strip, sd_label, entries) -> None:
    height, width = strip.shape[:2]
    available = height - STRIP_FIRST_ROW - 6
    if len(entries) * FULL_ROW_HEIGHT <= available:
        put_text(strip, (8, STRIP_HEADER_Y), "keypoint", 0.43)
        put_text(strip, (width - 100, STRIP_HEADER_Y), "likelihood", 0.43)
        for i, (label, color, lik, sx, sy) in enumerate(entries):
            y = STRIP_FIRST_ROW + i * FULL_ROW_HEIGHT
            put_text(strip, (8, y), label, fit_font_scale(label, width - 80, 0.47), color)
            put_text(strip, (width - 62, y), f"{lik:.3f}", 0.47, color)
            put_text(strip, (8, y + 20), f"{sd_label}  {sx:.3f} / {sy:.3f}", 0.43)
        return
    put_text(strip, (8, STRIP_HEADER_Y), "keypoint", 0.4)
    put_text(strip, (124, STRIP_HEADER_Y), "lik", 0.4)
    put_text(strip, (166, STRIP_HEADER_Y), sd_label, 0.4)
    capacity = available // COMPACT_ROW_HEIGHT
    shown = entries if len(entries) <= capacity else entries[:capacity - 1]
    for i, (label, color, lik, sx, sy) in enumerate(shown):
        y = STRIP_FIRST_ROW + i * COMPACT_ROW_HEIGHT
        put_text(strip, (8, y), label, fit_font_scale(label, 112, 0.38), color)
        put_text(strip, (124, y), f"{lik:.2f}", 0.36, color)
        put_text(strip, (166, y), f"{sx:.2f}/{sy:.2f}", 0.36)
    if len(shown) < len(entries):
        put_text(strip, (8, STRIP_FIRST_ROW + len(shown) * COMPACT_ROW_HEIGHT), f"+{len(entries) - len(shown)} more", 0.36)


def draw_row(image, geom: PanelGeometry, data: CameraData, row: RowSpec, i: int, job: Job):
    width, height = geom.width, PANEL_IMAGE_HEIGHT + PANEL_HEADER + PANEL_FOOTER
    panel = np.zeros((height, width, 3), np.uint8)
    panel[PANEL_HEADER:PANEL_HEADER + PANEL_IMAGE_HEIGHT] = image
    strip = np.full((height, STRIP_WIDTH, 3), 24, np.uint8)
    xy, lik = getattr(data, row.xy_attr)[i], getattr(data, row.lik_attr)[i]
    sd = np.abs(xy - data.xy_eks[i]) if row.sd_attr is None else getattr(data, row.sd_attr)[i]
    gate = gate_mask(lik, job.conf_threshold)
    show_labels = job.labels == "on" or (job.labels == "auto" and len(data.keypoints) <= 12)
    ox, oy = geom.crop[:2]
    entries = []
    for k, name in enumerate(data.keypoints):
        if not gate[k] or not np.isfinite(xy[k]).all():
            continue
        color = keypoint_color(name)
        x = round((xy[k, 0] - ox) * geom.scale_x)
        y = round((xy[k, 1] - oy) * geom.scale_y) + PANEL_HEADER
        if row.sd_attr is not None:
            ax = round(sd[k, 0] * geom.scale_x * job.bar_scale)
            ay = round(sd[k, 1] * geom.scale_y * job.bar_scale)
            cv2.line(panel, (x - ax, y), (x + ax, y), color, 1, cv2.LINE_AA)
            cv2.line(panel, (x, y - ay), (x, y + ay), color, 1, cv2.LINE_AA)
        cv2.circle(panel, (x, y), 3, color, -1, cv2.LINE_AA)
        if show_labels:
            put_text(panel, (x + 5, y - 5), name, 0.4, color)
        entries.append((name, color, float(lik[k]), float(sd[k, 0]), float(sd[k, 1])))
    _draw_strip(strip, row.sd_label, entries)
    header = f"{row.label} | {data.camera} camera | {len(entries)}/{len(data.keypoints)} gated keypoints"
    if geom.is_cropped:
        header += " | crop {},{}-{},{}".format(*geom.crop)
    cv2.rectangle(panel, (0, 0), (width, 24), (0, 0, 0), -1)
    put_text(panel, (5, 17), header, fit_font_scale(header, width - 10, 0.46))
    cv2.rectangle(panel, (0, height - PANEL_FOOTER), (width, height), (0, 0, 0), -1)
    vf = data.start_frame + i
    put_text(panel, (5, height - 8), f"frame {vf} | {i + 1}/{job.n_frames} | session time {data.times[i]:.2f} s", 0.42)
    return panel, strip


def draw_banner(canvas, job: Job) -> None:
    width = canvas.shape[1]
    kps = [k for d in job.data.values() for k in d.keypoints]
    x = draw_legend_row(canvas, kps)
    w = job.window
    what = f"session {job.eid} | Allen VBN | Mighty Mouse keypoints, body + face camera"
    if w.get("trial_index") is not None:
        what += f" | hit trial {w['trial_index']}, image change at {w['change_time_s']:.1f} s, {w['n_licks_in_window']} licks"
    put_text(canvas, (x + 8, 20), what, fit_font_scale(what, width - x - 16, 0.5))
    line = ("TOP: raw single-seed prediction (draw0, what the C' encoding arm reads) | BOTTOM: EKS of the 3 seeds "
            "(ensemble median, Kalman smoothed) +/- posterior SD")
    put_text(canvas, (10, 46), line, fit_font_scale(line, width - 20, 0.5))
    line = (f"Each row drawn where ITS OWN likelihood > {job.conf_threshold:g} (draw0's / seed mean) | +/-1 SD bars "
            f"magnified x{job.bar_scale:g}; strips show TRUE pixel values | no ground truth")
    put_text(canvas, (10, 67), line, fit_font_scale(line, width - 20, 0.48))


# ---- traces (pose2visual.qc.video.trace_panels) ----------------------------------------------------------
@dataclass
class TraceData:
    camera: str
    names: list[str]
    values: np.ndarray          # (2 methods, n_frames, n_kp, 2)
    gates: np.ndarray           # (2 methods, n_frames, n_kp)
    limits: np.ndarray          # (n_kp, 2 axes, 2)


def build_trace(data: CameraData, names: list[str], thr: float) -> TraceData:
    idx = [data.keypoints.index(n) for n in names]
    values = np.stack([data.xy_raw[:, idx], data.xy_eks[:, idx]])
    gates = np.stack([gate_mask(data.lik_raw[:, idx], thr), gate_mask(data.lik_eks[:, idx], thr)])
    limits = np.zeros((len(idx), 2, 2))
    for k in range(len(idx)):
        for a in range(2):
            series = values[:, :, k, a]
            valid = np.where(gates[:, :, k], series, np.nan)
            if np.isnan(valid).all():
                valid = series
            if np.isnan(valid).all():
                limits[k, a] = (0.0, 1.0)
                continue
            lo, hi = np.nanmin(valid), np.nanmax(valid)
            pad = max(0.4, (hi - lo) * 0.12)
            if hi - lo < 2.0:
                mid = (hi + lo) / 2
                lo, hi = mid - 1.0, mid + 1.0
            limits[k, a] = (lo - pad, hi + pad)
    return TraceData(data.camera, names, values, gates, limits)


def trace_panel_height(n_rows: int) -> int:
    return TRACE_HEADER + n_rows * TRACE_ROW + TRACE_FOOTER


def render_trace_panel(traces: list[TraceData], i: int, width: int, col_widths: list[int], window: int,
                       fps: float, t0s: list[float], thr: float) -> np.ndarray:
    """`t0s` = session time of clip frame 0 per camera; the tick labels are session seconds."""
    n_rows = max(len(t.names) for t in traces)
    panel = np.full((trace_panel_height(n_rows), width, 3), TRACE_BG, np.uint8)
    put_text(panel, (12, 21), f"COORDINATE TRACES | trailing {window / fps:.1f} seconds | full-frame pixels | "
                              "fixed vertical scales | ticks = session time", 0.49)
    x = 12
    for name, color, thick in zip(METHOD_NAMES, METHOD_COLORS, LINE_THICKNESS):
        cv2.line(panel, (x, 42), (x + 25, 42), color, thick, cv2.LINE_AA)
        put_text(panel, (x + 31, 47), name, 0.46, color)
        x += 205
    put_text(panel, (12, 67), f"Each trace drawn where its own likelihood > {thr:g}; gaps are hidden. "
                              "Smoothness is not accuracy.", 0.43)
    col_x0 = 0
    first = max(0, i - window)
    frames = np.arange(first, i + 1)
    for trace, col_w, t0 in zip(traces, col_widths, t0s):
        put_text(panel, (col_x0 + 12, 91), f"{trace.camera.upper()} CAMERA", 0.5)
        box_w = col_w // 2
        for k, name in enumerate(trace.names):
            for a in range(2):
                x0, y0 = col_x0 + a * box_w, TRACE_HEADER + k * TRACE_ROW
                left, right, top, bottom = x0 + 55, x0 + box_w - 13, y0 + 22, y0 + TRACE_ROW - 29
                lo, hi = trace.limits[k, a]
                put_text(panel, (left, y0 + 14), f"{name}: {'xy'[a]} (px)", 0.44)
                for v in np.linspace(lo, hi, 3):
                    yl = round(bottom - (v - lo) / (hi - lo) * (bottom - top))
                    cv2.line(panel, (left, yl), (right, yl), (48, 48, 48), 1)
                    put_text(panel, (x0 + 3, yl + 4), f"{v:.1f}", 0.34)
                x_pts = left + (frames - (i - window)) / window * (right - left)
                for m, (color, thick) in enumerate(zip(METHOD_COLORS, LINE_THICKNESS)):
                    series = trace.values[m, first:i + 1, k, a]
                    y_pts = bottom - (series - lo) / (hi - lo) * (bottom - top)
                    shown = trace.gates[m, first:i + 1, k] & np.isfinite(y_pts)
                    pts = np.rint(np.column_stack([x_pts, np.nan_to_num(y_pts)])).astype(np.int32)
                    runs = np.flatnonzero(shown)
                    for run in np.split(runs, np.flatnonzero(np.diff(runs) > 1) + 1):
                        if len(run) > 1:
                            cv2.polylines(panel, [pts[run]], False, color, thick, cv2.LINE_AA)
                        elif len(run) == 1:
                            cv2.circle(panel, tuple(pts[run[0]]), 1, color, -1)
                cv2.line(panel, (right, top), (right, bottom), (225, 225, 225), 1)
                for frac in (0, 0.5, 1):
                    tick = left + round(frac * (right - left))
                    put_text(panel, (tick - 15, bottom + 17), f"{t0 + (i - window + frac * window) / fps:.1f}s", 0.34)
        col_x0 += col_w
    return panel


# ---- video io ---------------------------------------------------------------------------------------------
def ffmpeg_exe() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError as e:
        raise RuntimeError("ffmpeg not found: `module load ffmpeg` or `pip install imageio-ffmpeg`") from e


def video_size(path: Path) -> tuple[int, int, float, int]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video {path}")
    out = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
           float(cap.get(cv2.CAP_PROP_FPS)), int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    cap.release()
    return out


class FrameReader:
    """Streams `n` BGR frames from video frame `start` through an ffmpeg pipe (seek half a frame early so the
    first decoded frame is exactly `start`; the videos are constant 60 fps, pts = frame / fps)."""

    def __init__(self, path: Path, start: int, n: int, size: tuple[int, int], fps: float):
        self.w, self.h = size
        cmd = [ffmpeg_exe(), "-v", "error", "-ss", f"{(start - 0.5) / fps:.6f}", "-i", str(path), "-frames:v", str(n),
               "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def read(self) -> np.ndarray:
        buf = self.proc.stdout.read(self.w * self.h * 3)
        if len(buf) < self.w * self.h * 3:
            err = self.proc.stderr.read().decode(errors="replace")
            raise RuntimeError(f"ffmpeg decode ended early: {err}")
        return np.frombuffer(buf, np.uint8).reshape(self.h, self.w, 3)

    def close(self) -> None:
        self.proc.stdout.close()
        self.proc.stderr.close()
        self.proc.wait()


def open_encoder(out_path: Path, size: tuple[int, int], fps: float, log_path: Path, crf: int):
    w, h = size
    if w % 2 or h % 2:
        raise ValueError(f"frame size {w}x{h} must be even")
    cmd = [ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
           "-r", f"{fps:g}", "-i", "-", "-an", "-c:v", "libx264", "-preset", "fast", "-crf", str(crf), "-threads", "2",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_path)]
    log = log_path.open("w")
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=log), log


# ---- render -----------------------------------------------------------------------------------------------
def render(job: Job, still: bool, crf: int) -> Path:
    cv2.setNumThreads(1)
    cams = list(job.data)
    sizes = {c: video_size(job.video_paths[c]) for c in cams}
    geoms = {}
    for c in cams:
        w, h, fps, n_avail = sizes[c]
        d = job.data[c]
        if abs(fps - job.fps) > 0.01:
            raise ValueError(f"{c} video fps {fps} != {job.fps}")
        if n_avail < d.start_frame + job.n_frames:
            raise ValueError(f"{c} video has {n_avail} frames, need {d.start_frame + job.n_frames}")
        if d.crop_box is not None:
            x0, y0, x1, y1 = d.crop_box
            p = job.body_pad
            crop = fit_crop_box((x0 - p, y0 - p, x1 + p, y1 + p), (w, h))
        else:
            crop = (0, 0, w, h)
        geoms[c] = make_geometry(crop, (w, h))
        logger.info(f"  {c}: frame {w}x{h}, start frame {d.start_frame}, crop {crop}, {len(d.keypoints)} keypoints")
    width = sum(geoms[c].width + STRIP_WIDTH for c in cams)
    col_widths = [width // len(cams)] * len(cams)
    col_widths[-1] += width - sum(col_widths)
    panel_h = PANEL_IMAGE_HEIGHT + PANEL_HEADER + PANEL_FOOTER
    traces = [build_trace(job.data[c], job.trace_keypoints[c], job.conf_threshold) for c in cams]
    overlay_h = BANNER_HEIGHT + len(ROWS) * panel_h
    height = overlay_h + trace_panel_height(max(len(t.names) for t in traces))
    height += height % 2
    t0s = [float(job.data[c].times[0]) for c in cams]

    job.out_path.parent.mkdir(parents=True, exist_ok=True)
    n_render = 1 if still else job.n_frames
    readers = {c: FrameReader(job.video_paths[c], job.data[c].start_frame, n_render, sizes[c][:2], job.fps) for c in cams}
    proc = log = None
    if not still:
        log_path = job.out_path.with_suffix(".ffmpeg.log")
        proc, log = open_encoder(job.out_path, (width, height), job.fps, log_path, crf)
    logger.info(f"  rendering {n_render} frames of {width}x{height} -> {job.out_path}")
    try:
        for i in range(n_render):
            canvas = np.full((height, width, 3), CANVAS_BACKGROUND, np.uint8)
            draw_banner(canvas, job)
            cx = 0
            for c in cams:
                frame, g = readers[c].read(), geoms[c]
                x0, y0, x1, y1 = g.crop
                image = cv2.resize(frame[y0:y1, x0:x1], (g.width, PANEL_IMAGE_HEIGHT), interpolation=cv2.INTER_CUBIC)
                for r, row in enumerate(ROWS):
                    panel, strip = draw_row(image, g, job.data[c], row, i, job)
                    yr = BANNER_HEIGHT + r * panel_h
                    canvas[yr:yr + panel_h, cx:cx + g.width] = panel
                    canvas[yr:yr + panel_h, cx + g.width:cx + g.width + STRIP_WIDTH] = strip
                cx += g.width + STRIP_WIDTH
            tp = render_trace_panel(traces, i, width, col_widths, job.trace_window, job.fps, t0s, job.conf_threshold)
            canvas[overlay_h:overlay_h + tp.shape[0]] = tp
            if still:
                out = job.out_path.with_suffix(".png")
                cv2.imwrite(str(out), canvas)
                return out
            proc.stdin.write(canvas.tobytes())
            if i % 120 == 0:
                logger.info(f"  rendered {i}/{job.n_frames}")
    finally:
        for r in readers.values():
            r.close()
        if proc is not None:
            proc.stdin.close()
            rc = proc.wait()
            log.close()
            if rc != 0:
                raise RuntimeError(f"ffmpeg failed (exit {rc}); see {log_path}")
            log_path.unlink()
    cap = cv2.VideoCapture(str(job.out_path))
    n_written = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if n_written != job.n_frames:
        raise RuntimeError(f"{job.out_path} has {n_written} frames, expected {job.n_frames}")
    return job.out_path


# ---- main ---------------------------------------------------------------------------------------------------
def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eid", nargs="+", required=True, help="Allen VBN session ids")
    p.add_argument("--eks_root", type=Path, default=DEFAULT_EKS_ROOT, help="<root>/{side-crop,face}/<id>.{pqt,diag.pqt}")
    p.add_argument("--allen_root", type=Path, default=DEFAULT_ALLEN_ROOT,
                   help="has sessions/<id>/{side,face}.mp4 + *_timestamps.npy, body10/merged/<cam>/draw<d>/<id>.pqt, "
                        "body10/boxes/<id>.json, prep/<id>.npz")
    p.add_argument("--draw", type=int, default=0, help="raw seed shown on the top row (default 0)")
    p.add_argument("--out_dir", type=Path, default=None, help="default <eks_root>/qc/video_qc")
    p.add_argument("--duration", type=float, default=8.0, help="clip length in seconds (default 8)")
    p.add_argument("--start_time", type=float, default=None, help="clip start in session seconds (default: --pick rule)")
    p.add_argument("--conf_threshold", type=float, default=0.7)
    p.add_argument("--bar_scale", type=float, default=5.0, help="magnification of the +/-1 posterior-SD cross")
    p.add_argument("--trace_window", type=int, default=300, help="trailing frames in the traces (default 300 = 5 s)")
    p.add_argument("--trace_body", nargs="*", default=DEFAULT_TRACE["body"], help="body-camera keypoints traced")
    p.add_argument("--trace_face", nargs="*", default=DEFAULT_TRACE["face"], help="face-camera keypoints traced")
    p.add_argument("--keypoints", nargs="*", default=None, help="draw only these keypoints (default: all EKS ones)")
    p.add_argument("--cameras", nargs="+", choices=list(CAMERAS), default=list(CAMERAS))
    p.add_argument("--body_pad", type=int, default=10, help="full-frame px around the body crop box")
    p.add_argument("--labels", choices=["auto", "on", "off"], default="auto", help="keypoint names on the image (auto: <= 12 kps)")
    p.add_argument("--crf", type=int, default=22, help="x264 quality (lower = bigger file)")
    p.add_argument("--tag", default=None, help="extra part of the file name")
    p.add_argument("--still", action="store_true", help="write one PNG of the first frame instead of the mp4 (smoke test)")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args(argv)
    if a.duration <= 0:
        p.error("--duration must be > 0")
    return a


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    a = parse_args(argv)
    out_dir = a.out_dir or a.eks_root / "qc" / "video_qc"
    status = 0
    for eid in a.eid:
        try:
            logger.info(f"=== session {eid} ===")
            window = dict(start_time_s=a.start_time, rule="--start_time") if a.start_time is not None \
                else pick_window(a.allen_root, eid, a.duration)
            times = {c: load_times(a.allen_root, eid, c) for c in a.cameras}
            fps = video_size(a.allen_root / "sessions" / eid / CAMERAS[a.cameras[0]]["video"])[2]
            n_frames = int(round(a.duration * fps))
            data = {}
            for c in a.cameras:
                start = frame_at(times[c], window["start_time_s"])
                data[c] = load_camera(c, eid, start, n_frames, times[c], a.eks_root, a.allen_root, a.draw, a.keypoints)
                window[f"{c}_start_frame"] = start
            trace_kps = {}
            for c in a.cameras:
                wanted = {"body": a.trace_body, "face": a.trace_face}[c]
                trace_kps[c] = [k for k in wanted if k in data[c].keypoints]
                if len(trace_kps[c]) < len(wanted):
                    logger.warning(f"  {c}: traced keypoints not in the table: {sorted(set(wanted) - set(trace_kps[c]))}")
            keyset = "all" if a.keypoints is None else "sel"
            parts = ["eks_qc", eid, keyset, "_".join(a.cameras), f"t{window['start_time_s']:.1f}s_{a.duration:g}s"]
            if a.tag:
                parts.append(a.tag)
            out_path = out_dir / (".".join(parts) + ".mp4")
            final = out_path.with_suffix(".png") if a.still else out_path
            if final.exists() and not a.overwrite:
                logger.info(f"  exists, skipping: {final}")
                continue
            job = Job(eid, data, {c: a.allen_root / "sessions" / eid / CAMERAS[c]["video"] for c in a.cameras}, out_path,
                      n_frames, fps, a.conf_threshold, a.bar_scale, a.trace_window, trace_kps, a.body_pad, a.labels, window)
            written = render(job, a.still, a.crf)
            meta = dict(session=eid, window=window, duration_s=a.duration, n_frames=n_frames, fps=fps, draw=a.draw,
                        conf_threshold=a.conf_threshold, bar_scale=a.bar_scale, eks_root=str(a.eks_root),
                        keypoints={c: data[c].keypoints for c in a.cameras}, traced=trace_kps,
                        body_crop_box_full_px=data["body"].crop_box if "body" in data else None,
                        coordinate_note="body: full = round(x0,y0) + crop_px * round(side)/256 (chunk_body10.py); face: full frame",
                        output=str(written))
            out_path.with_suffix(".json").write_text(json.dumps(meta, indent=1))
            logger.info(f"  wrote {written}")
        except Exception as e:  # keep going over sessions, report at the end
            logger.error(f"  session {eid} FAILED: {e}", exc_info=True)
            status = 1
    return status


if __name__ == "__main__":
    sys.exit(main())
