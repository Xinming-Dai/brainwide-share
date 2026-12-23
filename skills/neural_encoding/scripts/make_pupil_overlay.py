"""Pupil check for one Allen VBN session: Allen's eye-camera ellipse vs the Mighty Mouse (MM) face-camera keypoints.

Outputs (png + pdf stills, short mp4 clips, one trace figure, events.json, guide.md):
  1. traces.png    Allen pupil (log area, center x/y) next to MM pupil_center and eyelid opening, with correlations.
  2. event_<kind>.png / .pdf   still: Allen eye frame + ellipse | MM face frame + pupil_center + eyelid points.
  3. event_<kind>.mp4          the same two panels for CLIP_S seconds.
Events are picked from the Allen trace: the biggest dilation, a clean blink, the fastest pupil-center jump (saccade).

Eye video is read over HTTP (public S3), face video from the local copy; ffmpeg decodes only the needed seconds.
Frame 0 of both videos has a NaN timestamp, so NWB sample i is video frame i + 1.

  python make_pupil_overlay.py --eid 1062755779 --out_dir <dir> [--results_dir <dir>] [--no_clips]
"""
import argparse
import json
import subprocess
from pathlib import Path

import cv2
import h5py
import numpy as np
import pyarrow.parquet as pq

ROOT = Path("/projects/beez/laharon/allen_vbn")
EYE_URL = "https://allen-brain-observatory.s3.us-west-2.amazonaws.com/visual-behavior-neuropixels/raw-data/{eid}/behavior_videos/eye.mp4"
W, H, FPS = 658, 492, 60.0
CLIP_S = 8.0
GREEN, RED, CYAN, YELLOW = (60, 220, 60), (60, 60, 240), (240, 220, 60), (60, 230, 240)
LID = ["eye_front", "eye_top", "eye_back", "eye_bottom"]


def load_allen(eid):
    with h5py.File(ROOT / f"sessions/{eid}/ecephys_session_{eid}.nwb", "r") as f:
        g = f["/acquisition/EyeTracking"]
        p = g["pupil_tracking"]
        e = g["eye_tracking"]
        d = dict(t=p["timestamps"][:], area=p["area"][:], xy=p["data"][:], w=p["width"][:], h=p["height"][:],
                 ang=p["angle"][:], blink=g["likely_blink/data"][:], eye_w=e["width"][:], eye_h=e["height"][:],
                 eye_xy=e["data"][:], eye_ang=e["angle"][:])
    return d                                           # sample i <-> eye video frame i + 1


def load_mm(eid, draw=0):
    f = pq.ParquetFile(ROOT / f"body10/merged/face/draw{draw}/{eid}.pqt")
    cols = []
    for k in ["pupil_center_left", "pupil_center_right"] + [f"{n}_{s}" for n in LID for s in ("left", "right")]:
        cols += [f"{k}_x", f"{k}_y", f"{k}_likelihood"]
    cols = [c for c in cols if c in f.schema.names]
    return f.read(columns=cols).to_pandas()            # row i <-> face video frame i


def kp(df, name, i):
    return np.array([df[f"{name}_x"].values[i], df[f"{name}_y"].values[i]]), df[f"{name}_likelihood"].values[i]


def to_grid(t_src, y, t_grid):
    ok = np.isfinite(t_src) & np.isfinite(y)
    return np.interp(t_grid, t_src[ok], y[ok], left=np.nan, right=np.nan)


def zs(x):
    return (x - np.nanmean(x)) / np.nanstd(x)


def pick_events(A):
    """Return {kind: allen sample index}. Non-blink frames only; at least 1 s away from a blink for dilation / saccade."""
    n = len(A["t"])
    blink = A["blink"].astype(bool)
    near_blink = np.convolve(blink, np.ones(121), mode="same") > 0
    la = np.log(np.where(blink, np.nan, A["area"]))
    s = np.where(np.isfinite(la), la, np.nanmedian(la))
    c = np.cumsum(np.r_[0, s])
    k = 60
    ev = {}
    i = np.arange(k, n - k)
    dil = (c[i + k] - c[i]) / k - (c[i] - c[i - k]) / k           # mean of next 1 s minus mean of previous 1 s
    dil = np.where(near_blink[i], 0, dil)
    ev["dilation"] = int(i[np.nanargmax(dil)])
    x = np.where(blink, np.nan, A["xy"][:, 0])
    j = np.arange(6, n - 6)
    jump = np.abs(x[j + 3] - x[j - 3])
    jump = np.where(near_blink[j] | ~np.isfinite(jump), 0, jump)
    ev["saccade"] = int(j[np.argmax(jump)])
    on = np.flatnonzero(blink[1:] & ~blink[:-1]) + 1                # blink onsets
    dur = np.array([np.argmax(~blink[o:o + 60]) if (~blink[o:o + 60]).any() else 60 for o in on])
    ok = (dur >= 3) & (dur <= 20) & (on > 60 * 60) & (on < n - 60)
    ev["blink"] = int(on[ok][np.argmax(dur[ok])]) if ok.any() else int(on[len(on) // 2])
    return ev


def read_frames(src, frame0, n, local):
    """n gray frames starting at video frame `frame0`, via ffmpeg pipe."""
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{frame0 / FPS:.4f}", "-i", str(src), "-frames:v", str(n),
           "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    m = len(raw) // (W * H)
    return np.frombuffer(raw[:m * W * H], np.uint8).reshape(m, H, W)


def draw_eye(img, A, i):
    im = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if not A["blink"][i] and np.isfinite(A["area"][i]):
        for (xy, w, h, a, col) in [(A["xy"][i], A["w"][i], A["h"][i], A["ang"][i], GREEN),
                                   (A["eye_xy"][i], A["eye_w"][i], A["eye_h"][i], A["eye_ang"][i], CYAN)]:
            if np.isfinite([*xy, w, h, a]).all():
                cv2.ellipse(im, (int(round(xy[0])), int(round(xy[1]))), (int(round(w)), int(round(h))),
                            float(np.degrees(a)), 0, 360, col, 1, cv2.LINE_AA)
        cv2.circle(im, (int(round(A["xy"][i][0])), int(round(A["xy"][i][1]))), 2, GREEN, -1)
    txt = f"Allen eye cam  area={A['area'][i]:.0f}  blink={bool(A['blink'][i])}"
    cv2.putText(im, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return im


def draw_face(img, M, row):
    im = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    for side in ("left", "right"):
        for nm in LID:
            if f"{nm}_{side}_x" in M:
                p, c = kp(M, f"{nm}_{side}", row)
                if c > 0.5 and np.isfinite(p).all():
                    cv2.circle(im, (int(round(p[0])), int(round(p[1]))), 2, YELLOW, -1)
        if f"pupil_center_{side}_x" in M:
            p, c = kp(M, f"pupil_center_{side}", row)
            if c > 0.5 and np.isfinite(p).all():
                cv2.circle(im, (int(round(p[0])), int(round(p[1]))), 3, RED, -1)
                cv2.circle(im, (int(round(p[0])), int(round(p[1]))), 7, RED, 1, cv2.LINE_AA)
    cv2.putText(im, "MM face cam  red=pupil_center  yellow=eyelid", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (255, 255, 255), 1, cv2.LINE_AA)
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eid", default="1062755779")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--results_dir", default=None)
    ap.add_argument("--draw", type=int, default=0)
    ap.add_argument("--no_clips", action="store_true")
    ap.add_argument("--no_traces", action="store_true")
    a = ap.parse_args()
    out = Path(a.out_dir)
    for s in ("png", "pdf", "mp4"):
        (out / s).mkdir(parents=True, exist_ok=True)
    res = Path(a.results_dir) if a.results_dir else out
    res.mkdir(parents=True, exist_ok=True)
    eid = a.eid
    A = load_allen(eid)
    M = load_mm(eid, a.draw)
    face_ts = np.load(ROOT / f"sessions/{eid}/face_timestamps.npy")
    t_eye = A["t"]                                                    # sample i = eye frame i + 1
    ev = pick_events(A)
    info = {}
    for kind, i in ev.items():
        t0 = float(t_eye[i])
        row = int(np.searchsorted(face_ts, t0))
        info[kind] = dict(allen_sample=i, eye_frame=i + 1, t=t0, face_frame=row)
    print(json.dumps(info, indent=1))
    (res / "events.json").write_text(json.dumps(info, indent=1))

    if not a.no_traces:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        g = np.arange(max(t_eye[0], face_ts[1]), min(t_eye[-1], face_ts[-1]), 1 / FPS)
        la = np.log(np.where(A["blink"], np.nan, A["area"]))
        al = dict(logarea=to_grid(t_eye, la, g), x=to_grid(t_eye, np.where(A["blink"], np.nan, A["xy"][:, 0]), g),
                  y=to_grid(t_eye, np.where(A["blink"], np.nan, A["xy"][:, 1]), g),
                  open=to_grid(t_eye, A["eye_h"], g))
        mm = {}
        for side in ("left", "right"):
            if f"pupil_center_{side}_x" not in M:
                continue
            c = M[f"pupil_center_{side}_likelihood"].values
            mm[f"conf_{side}"] = float((c > 0.7).mean())
            for ax in ("x", "y"):
                v = np.where(c > 0.7, M[f"pupil_center_{side}_{ax}"].values, np.nan)
                mm[f"pupil_{side}_{ax}"] = to_grid(face_ts, v, g)
            if f"eye_top_{side}_y" in M and f"eye_bottom_{side}_y" in M:
                ok = (M[f"eye_top_{side}_likelihood"].values > 0.7) & (M[f"eye_bottom_{side}_likelihood"].values > 0.7)
                v = np.where(ok, M[f"eye_bottom_{side}_y"].values - M[f"eye_top_{side}_y"].values, np.nan)
                mm[f"lid_open_{side}"] = to_grid(face_ts, v, g)

        def corr(u, v):
            m = np.isfinite(u) & np.isfinite(v)
            return float(np.corrcoef(u[m], v[m])[0, 1]) if m.sum() > 1000 else float("nan")

        rows = []
        for an, av in al.items():
            for mn, mv in mm.items():
                if mn.startswith("conf_"):
                    continue
                side = "left" if mn.endswith("left") or "_left_" in mn else "right"
                rows.append((an, mn, corr(av, mv), mm[f"conf_{side}"]))
        with open(res / "correlations.csv", "w") as f:
            f.write("allen,mm,pearson,mm_pupil_conf_frac\n")
            for r in rows:
                f.write(f"{r[0]},{r[1]},{r[2]:.4f},{r[3]:.4f}\n")
        fig, ax = plt.subplots(4, 1, figsize=(11, 8), sharex=True)
        t0 = float(g[0]) + 1800
        sel = (g >= t0) & (g < t0 + 120)
        ax[0].plot(g[sel], zs(al["logarea"])[sel], color="#2a9d4a", lw=0.8, label="Allen log pupil area")
        if "lid_open_left" in mm:
            ax[0].plot(g[sel], zs(mm["lid_open_left"])[sel], color="#d9822b", lw=0.8, label="MM eyelid opening (left)")
        ax[1].plot(g[sel], zs(al["x"])[sel], color="#2a9d4a", lw=0.8, label="Allen pupil x")
        ax[2].plot(g[sel], zs(al["y"])[sel], color="#2a9d4a", lw=0.8, label="Allen pupil y")
        for side, col in (("left", "#c0392b"), ("right", "#7a3b8f")):
            if f"pupil_{side}_x" in mm:
                ax[1].plot(g[sel], zs(mm[f"pupil_{side}_x"])[sel], color=col, lw=0.8, label=f"MM pupil_center_{side} x")
                ax[2].plot(g[sel], zs(mm[f"pupil_{side}_y"])[sel], color=col, lw=0.8, label=f"MM pupil_center_{side} y")
        ax[3].plot(g[sel], np.interp(g[sel], t_eye, A["blink"].astype(float)), color="k", lw=0.8)
        ax[3].set_ylabel("Allen blink")
        for k in range(3):
            ax[k].legend(loc="upper right", fontsize=7, ncol=3)
            ax[k].set_ylabel("z-score")
        ax[3].set_xlabel("session time (s)")
        fig.suptitle(f"{eid}: Allen eye-camera pupil vs MM face-camera keypoints (2 min from t0 = {t0:.0f} s)")
        fig.tight_layout()
        fig.savefig(out / "png/traces.png", dpi=150)
        fig.savefig(out / "pdf/traces.pdf")
        plt.close(fig)

    eye_src = EYE_URL.format(eid=eid)
    face_src = ROOT / f"sessions/{eid}/face.mp4"
    nclip = int(CLIP_S * FPS)
    for kind, d in info.items():
        # clip starts 2 s before the event so the event is in the middle of the first part
        f_eye0 = max(1, d["eye_frame"] - 120)
        f_face0 = max(1, d["face_frame"] - 120)
        n = nclip if not a.no_clips else 180
        ef = read_frames(eye_src, f_eye0, n, False)
        ff = read_frames(face_src, f_face0, n, True)
        m = min(len(ef), len(ff))
        panels = []
        for k in range(m):
            i = f_eye0 + k - 1                                       # allen sample index
            row = f_face0 + k
            panels.append(np.hstack([draw_eye(ef[k], A, i), draw_face(ff[k], M, row)]))
        k_ev = 120 if f_eye0 == d["eye_frame"] - 120 else d["eye_frame"] - f_eye0
        import matplotlib.pyplot as plt
        picks = [max(0, k_ev - 30), k_ev, min(m - 1, k_ev + 30)]
        fig, axs = plt.subplots(3, 1, figsize=(11, 12))
        for axk, kk in zip(axs, picks):
            axk.imshow(cv2.cvtColor(panels[kk], cv2.COLOR_BGR2RGB))
            axk.set_title(f"{kind}   t = {d['t'] + (kk - k_ev) / FPS:.2f} s ({(kk - k_ev) / FPS:+.2f} s from event)", fontsize=9)
            axk.axis("off")
        fig.tight_layout()
        fig.savefig(out / f"png/event_{kind}.png", dpi=130)
        fig.savefig(out / f"pdf/event_{kind}.pdf")
        plt.close(fig)
        if kind == "blink":
            ks = [max(0, k_ev + o) for o in (-6, -3, 0, 1, 2, 3, 4, 6, 8, 12, 16, 24)]
            fig, axs = plt.subplots(3, 4, figsize=(14, 8))
            for axk, kk in zip(axs.ravel(), ks):
                kk = min(kk, m - 1)
                axk.imshow(cv2.cvtColor(panels[kk][:, :W], cv2.COLOR_BGR2RGB))
                i = f_eye0 + kk - 1
                axk.set_title(f"{kk - k_ev:+d} frames  blink={bool(A['blink'][i])}", fontsize=9)
                axk.axis("off")
            fig.tight_layout()
            fig.savefig(out / "png/event_blink_strip.png", dpi=110)
            fig.savefig(out / "pdf/event_blink_strip.pdf")
            plt.close(fig)
        if not a.no_clips:
            vw = cv2.VideoWriter(str(out / f"mp4/event_{kind}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (2 * W, H))
            for p in panels[::2]:                                    # 60 Hz -> 30 fps, real-time speed 1x
                vw.write(p)
            vw.release()
        print("done", kind, m, "frames")


if __name__ == "__main__":
    main()
