# QC videos: raw Mighty Mouse tracking vs EKS, Allen VBN

Made for the advisor's question of 2026-12-29 ("can you share a couple vids showing the eks tracking?") after the
`../README.md` report. One 8-second mp4 per session, 10 sessions, both cameras, raw single-seed tracking and the
EKS output side by side. Same idea and look as pose2visual's QC video
(`scripts/delta/qc/render_video.sh` -> `python -m pose2visual.qc.video`), ported to the Allen layout.

## Files

| what | where |
|---|---|
| renderer | `render_eks_video_allen.py` (this folder) (`python -I ... --help`) |
| SLURM launcher (all 10 sessions) | `render_video.sh` (this folder) |
| videos + sidecars | `/projects/beez/xdai3/allen_vbn_mm_eks/eks_default/qc/video_qc/eks_qc.<session>.all.body_face.t<start>s_8s.{mp4,json}` |
| logs | `render_video_<jobid>.log` (this folder) |

```bash
sbatch skills/mighty_mouse_encoding/Allen/eks_analysis/qc/render_video.sh                 # 10 sessions, ~1 min each
sbatch --export=ALL,SESSIONS="1062755779",DURATION=12,START_TIME=1830,TAG=t1830 render_video.sh   # one fixed window
python -I skills/mighty_mouse_encoding/Allen/eks_analysis/qc/render_eks_video_allen.py --eid 1062755779 --still --out_dir /tmp/x   # one PNG
```

## The videos (job 25771552, 2026-12-29, 7 min for all 10)

Directory on Delta: `/projects/beez/xdai3/allen_vbn_mm_eks/eks_default/qc/video_qc/` (99 MB). Each clip starts 2 s
before the image change of the chosen hit trial; `licks` = licks in the 8-s window.

| session | file | trial | change (s) | licks | MB |
|---|---|---|---|---|---|
| 1048189115 | `eks_qc.1048189115.all.body_face.t707.5s_8s.mp4` | 124 | 709.5 | 26 | 11.6 |
| 1062755779 | `eks_qc.1062755779.all.body_face.t1003.6s_8s.mp4` | 147 | 1005.6 | 20 | 11.5 |
| 1071300149 | `eks_qc.1071300149.all.body_face.t289.9s_8s.mp4` | 53 | 291.9 | 23 | 10.9 |
| 1087720624 | `eks_qc.1087720624.all.body_face.t1397.3s_8s.mp4` | 308 | 1399.3 | 23 | 7.5 |
| 1093638203 | `eks_qc.1093638203.all.body_face.t1911.6s_8s.mp4` | 305 | 1913.6 | 22 | 11.6 |
| 1093864136 | `eks_qc.1093864136.all.body_face.t956.2s_8s.mp4` | 182 | 958.2 | 13 | 8.0 |
| 1095138995 | `eks_qc.1095138995.all.body_face.t1959.1s_8s.mp4` | 293 | 1961.1 | 24 | 10.9 |
| 1112302803 | `eks_qc.1112302803.all.body_face.t728.3s_8s.mp4` | 116 | 730.3 | 21 | 10.8 |
| 1116941914 | `eks_qc.1116941914.all.body_face.t451.2s_8s.mp4` | 63 | 453.2 | 17 | 11.1 |
| 1118512505 | `eks_qc.1118512505.all.body_face.t2712.9s_8s.mp4` | 322 | 2714.9 | 21 | 9.0 |

Each mp4 has a `.json` sidecar with the window, the start frame of each camera and the keypoint list.
Copy to Google Drive: Globus, "ACCESS Delta" (`7e936164-de58-4e3d-85da-21aa23c07169`) -> "RCS-LionMail-Drive"
(`7043c845-0ea5-4b35-9a57-4292734c4070`, Columbia's Drive connector; link the Google account once in the web app).

## What a video shows

- **Banner**: colour legend (one colour per keypoint group), session, the trial the clip is centred on, the gate.
- **Two columns**: BODY camera (`side.mp4`, zoomed to the 256-px corpus crop box that Mighty Mouse was run on,
  plus 10 px) | FACE camera (`face.mp4`, full frame). Each image panel has a strip listing every drawn keypoint.
- **Top row, "Raw Mighty Mouse draw0"**: the single-seed prediction the existing C' encoding arm reads.
  Strip: its likelihood and `|raw - EKS|` in pixels (x / y).
- **Bottom row, "EKS"**: ensemble median of the 3 seeds, Kalman smoothed (`eks_default`, `../README.md`). Dot +
  a `+-1 posterior SD` cross magnified x5 (the SDs are fractions of a pixel). Strip: seed-mean likelihood and
  the TRUE posterior SD in pixels.
- **Traces**: trailing 5 s of x and y for 3 keypoints per camera (body `wrist_left`, `d2_tip_left`, `eye_top_left`;
  face `pupil_center_left`, `nose_tip`, `wrist_left`), raw white, EKS green, fixed vertical scales, ticks in
  session seconds. This is where the smoothing is visible: the eye / pupil traces lose their frame-to-frame
  jitter, the wrist traces barely change (`../README.md`, "What EKS does to the keypoints").

Keypoints shown: the ones EKS smoothed (25 on the body camera, 36 on the face camera) = the encoding keypoints
of `allen_layout.dense_ok` plus the 3 tongue points. Names are drawn on the image only when 12 or fewer
keypoints are shown (`--labels on` forces them; `--keypoints wrist_left d1_tip_left ...` restricts the set).

## Rules

- **Likelihood gate 0.7, each row on its own likelihood.** The raw row (and the white trace) uses draw0's
  likelihood, the EKS row (and the green trace) the seed-mean likelihood that EKS passes through. So a point can
  be present in one row and absent in the other; that is real (the two likelihoods differ), not a bug. The
  never-good face keypoints (`mouth`, `lowerlip`, `tongue_end_*`) therefore never appear. `--conf_threshold 0`
  draws every finite point.
- **Clip choice** (`--pick licks` rule, the default): the hit trial (not auto-rewarded) in the first hour whose
  window `[image change - 2 s, + 6 s]` holds the most licks, so tongue, paws and pupil all move (Lenny's note:
  licking happens mostly in the first hour). `--start_time <session s>` overrides it. The sidecar json records
  the trial, the change time and the start frame of each camera.
- **Frames**: each camera's start frame comes from its own `*_timestamps.npy` (frame 0 is NaN and never
  chosen), then 480 consecutive frames (60 fps). The ffmpeg seek is frame-exact (checked against cv2 on
  session 1062755779, frames 60141 to 60143). The footer prints the session time of the frame.
- **Body coordinates**: the merged `side-crop` tables are in the 256x256 crop frame of `chunk_body10.py`
  (crop `round(side)` px at `(round(x0), round(y0))`, scaled to 256), so the renderer maps
  `full = round(x0, y0) + crop_px * round(side) / 256`. Checked on a still: eye, ear, nose and digit points
  land on the mouse. (The staging README of `allen_vbn_mm_preds` used to say `crop px = full px - (x0, y0)`,
  which was wrong by the 256 / side scale; fixed 2026-12-29.) This scale does not affect the encoding model,
  whose inputs are z-scored.
- No ground truth in these videos: smoothness is not accuracy.

## Output size and runtime

Canvas 1872 x 1772 px at 60 fps, x264 `fast` crf 22. One session takes about 1 min on a CPU node, most of it
reading the three parquet tables per camera (EKS main, EKS diag, draw0; 591k rows each, streamed in batches).
Memory well under 2 GB. If a file is too big for Slack, re-encode: `ffmpeg -i in.mp4 -vf scale=iw/2:ih/2 -crf 26 out.mp4`.
