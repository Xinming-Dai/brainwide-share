---
name: mighty_mouse_encoding_allen
description: Replicate the Mighty Mouse paper's keypoint encoding study on the Allen Visual Behavior Neuropixels (VBN) dataset (10 sessions, TCN and RRR): arms A' (behaviors + Allen's own pupil and eye tracking) and C' (A' + all Mighty Mouse keypoints). NWB-derived neural extraction, keypoint alignment with per-camera timestamps, layout json, commands. Read ../SKILL.md first for the general pipeline.
---

# Allen VBN: Allen pupil and eye (A') vs + Mighty Mouse keypoints (C')

General pipeline, decisions and rules: `../SKILL.md`. This file records what the paper did on Allen VBN. Measured numbers: `RESULTS.md`. `NE=skills/mighty_mouse_encoding/scripts`. Paths like `/projects/beez/laharon/allen_vbn` are the lab's; set `ALLEN` to yours.

**Question.** Does a dense Mighty Mouse keypoint set predict spiking better than everything Allen itself provides (behaviors + pupil and eye tracking), on a second dataset and task? TCN (`--arch tcn`) and RRR (`--arch rrr`), encoding only, one model per session, trial rows, no video latents, no stimulus stream, same recipe as IBL (`--mm_feat speed pos tongue conf` on INTERPOLATED keypoints, likelihood threshold 0.7).

## What the paper did (decisions)
| decision | Allen choice |
|---|---|
| trial | one window per **image change of the active block** (`flash_stimulus_block == 0`), catch trials included, **-0.2 s to +0.8 s of `flash_start_time` of the change flash** (the time on the screen; the planned change time is ~45 ms earlier), matched to the nearest active-block flash within 0.2 s, 60 bins of 1/60 s. Windows never overlap (shortest gap 7.5 s); flash-aligned windows would (a flash every 0.75 s), so they are not used. Trial rows only; no inter-trial windows |
| behaviors | `wheel reward licks` + the five Allen eye streams (see Step 3). **Licks stay** (a lick sensor, it does not duplicate the tongue keypoints), so run with `NO_LICKS=0`. Dropped: `block` (constant in a session), whiskers (none in Allen), `choice` (almost `reward`) |
| keypoints | Mighty Mouse, `--mm_feat speed pos tongue conf`, interpolated (likelihood < 0.7) |
| EKS | **to be filled by the repo owner.** The source folder has 3 seeds (`draw0/1/2` under `body10/merged/...`) and `align_allen_keypoints.py` reads ONE (`--draw 0`, the seeds agree to < 1 px), so the documented runs are single-model, no EKS, unless `merged` is already an ensemble product |
| cameras | slot `left` = body camera (`side.mp4`, whole body, corpus crop), slot `right` = face camera (`face.mp4`, front view); both 60.0024 FPS with their own `*_timestamps.npy` |
| regions | `--region_level group` (visctx, thal, hpc, midbrain): 4 regions, 734 neurons in `1062755779` |
| models | TCN and RRR, RRR swept per arm. Arms: A' and C' only |

## The dataset
- Visual Behavior Neuropixels (not Visual Coding). Session ids are integers (`1062755779`). Head-fixed go/no-go image-change detection; the mouse licks when the image changes. 10 sessions from 10 mice, about 2.7 h each, 8,072 good units. None of the mice are in the Mighty Mouse training set.
- Source files (`$ALLEN`, e.g. `/projects/beez/laharon/allen_vbn/`): `sessions/<id>/ecephys_session_<id>.nwb`, `prep/<id>.npz` (made by `scripts/prep_allen.py`, dataset owner Lenny), `body10/merged/{side-crop,face}/draw{0,1,2}/<id>.pqt` (Mighty Mouse keypoints, 3 seeds), `sessions/<id>/{side,face}_timestamps.npy`.
- EKS output (`eks_default`, from the 3 Mighty Mouse seeds), on Delta: `/projects/beez/xdai3/allen_vbn_mm_eks/eks_default/{side-crop,face}/<id>.{pqt,diag.pqt,json}`; how it was made and what it gives the encoding model: `eks_analysis/README.md`. Overlay videos (raw draw0 vs EKS): `eks_analysis/qc/README.md`.
- Separate data root and vocab: never write into an IBL root or the repo's `src/datasets/neural/*.txt`.

## Arms (same model, same recipe, same behaviors)
| arm | `ARMS` name | local RRR arm | inputs |
|---|---|---|---|
| A' | `eye` | `eye` | `wheel reward licks` + `pupil-pos pupil-speed eye-pos eye-speed pupil-flag` (17 input columns), no keypoints (`--mm_keypoints none`) |
| C' | `dense` with `SUFFIX=_interp_conf_eye` | `denseeye` | A' + all Mighty Mouse keypoints (`--mm_keypoints dense --mm_feat speed pos tongue conf`) |

C' minus A' = the gain from Mighty Mouse keypoints over everything Allen itself provides. Both arms get the same `BEHAVIORS` list (with the eye streams) at train and eval. Not run, code kept: an IBL-like keypoint subset (`--mm_keypoints sparse`, needs `align_allen_keypoints.py --source lp`; layout in `allen_layout.SPARSE_ORDER`).

## Cameras and keypoints
Checked on all 10 sessions (median likelihood per keypoint, `draw0`; limit of the check: model likelihood, one seed, all frames):
- Body camera: keep `*_left` and the unsided points (22). The right-side points score 0.00 (wrist is ambiguous, as in IBL).
- Face camera: keep both sides, minus `upperlip_*` and `ear_*_right` (both 0.00): 33 keypoints. The right pupil and `d1` are weaker.
- Tongue: one visible / invisible flag per camera (likelihood > 0.7), as in IBL.
The rule lives in `NE/allen_layout.py`.

## Step 0: neural h5 (from the Allen NWB-derived npz)
`make_allen_neural.py` writes `<RAW>/neural/processed/{train,val,test}_<id>.h5` with the IBL rules (60 bins, > 1 Hz, regions with > 50 neurons, scaling to 0-10, 80/10/10 split with seed 42, trial rows first) plus `<RAW>/vocab/{subjects,sessions,regions}.txt`:
```bash
python -I $NE/make_allen_neural.py --self_test
python -I $NE/make_allen_neural.py --eid <id> --allen_root $ALLEN --out_root $RAW --region_level group   # CPU, 16 GB, about 1 min
```
It needs `prep/<id>.npz`. Datasets per file: `spikes (rows,60,N)` uint8; `wheel`, `licks (rows,60)`; `reward (rows,)` int (1 rewarded, 0 not); `start`, `end` (s); `is_trial`, `gap_id` (-1), `trial_index`; attrs `uuids`, `cluster_regions` (CCF parent area, or the coarse group), `cluster_channels`, `subject`. `--region_level acronym` keeps few neurons (3 regions / 283 of 734 in `1062755779`); `group` keeps nearly all.
(This file is the dataset-specific half of `NE/make_neural_template.py`; for another dataset use the template.)

## Step 1: align the keypoints (CPU, one session at a time, about 10 s and under 2 GB each)
```bash
export HOME_DIR=$PWD RAW=<raw root> CLEAN=${RAW}_clean ALLEN=<allen root>
python -I $NE/align_allen_keypoints.py --self_test
for id in $(grep -vE '^\s*(#|$)' $EIDS_FILE); do
  python -I $NE/align_allen_keypoints.py --eid $id --allen_root $ALLEN --data_root $RAW --source mm                                     # raw
  python -I $NE/align_allen_keypoints.py --eid $id --allen_root $ALLEN --data_root $RAW --source mm --likelihood_threshold 0.7 --out_root $CLEAN   # interpolated
done
```
Same cleaning, binning and h5 layout as `align_keypoints_interp.py` (reused); only the loader differs (per-camera timestamps, NaN frame 0 dropped). Options: `--draw 0|1|2` (seed folder, default 0), `--source mm lp`, `--overwrite`. Check the printed `max |z|` of position and speed per split: on the interpolated root it should be near the train maximum (about 20). Then link `$CLEAN/neural` and `$CLEAN/vocab` to `$RAW`.

## Step 2: layout json (required before any train, eval or `mm_streams.py`)
```bash
python -I $NE/make_allen_keypoints_json.py --data_root $CLEAN --eid <one id> --out $CLEAN/mm_keypoints.allen.json
export BRAINWIDE_MM_KEYPOINTS_JSON=$CLEAN/mm_keypoints.allen.json     # SAME value at train and eval, in every shell and job
```
Without the variable the code reads the IBL file `src/datasets/video/mm_keypoints.json` (wrong keypoint names for Allen). `sbatch` exports it to the job (default `--export=ALL`). Check: `python scripts/mm_streams.py --source dense --feat speed pos tongue conf` (speed widths: body 22, face 33).

## Step 3: Allen pupil and eye streams (needed by both arms)
Keep BOTH eye sources: on the eye video, Allen's eye-camera pupil ellipse sits on the pupil, while Mighty Mouse's face-camera `pupil_center` (eye about 10 px wide) jitters 1 to 2 px and mostly follows head motion (session `1062755779`: Allen pupil x vs MM pupil x r = 0.05; Allen eye height vs MM eyelid opening r = 0.73).

**Streams** (60 Hz, NWB `/acquisition/EyeTracking`, same clock as the spikes, written INTO the neural h5 in raw units; `input_norm` z-scores them with train statistics):
- `pupil-pos` (3): centre x, centre y, log area. `pupil-speed` (2): centre speed (px/s), |d log area / dt|.
- `eye-pos` (4): eye-ellipse centre x, y, width, height. `eye-speed` (3): centre speed, |d width/dt|, |d height/dt|.
- `pupil-flag` (1): 1 on an interpolated frame. It bypasses `input_norm` (like `-conf`).
- A frame is bad if Allen's `likely_blink` is true or any used field is NaN (0.3 % to 5.7 % of frames per session). Bad frames are interpolated linearly in time; speeds are computed from the interpolated traces at frame rate, before binning; bins take the nearest frame to the bin centre. `area_raw` is never used (about 7x too large on flagged frames).
- Caveat: most bad frames sit in gaps longer than 0.25 s, so much of the filled path is invented. `pupil-flag` marks it. The flag means "tracker lost the pupil", not always a closed eyelid. Frame-rate speeds of the eye ellipse are noisy (median 29 px/s).

**Data.** `python -I $NE/align_allen_pupil.py --eid <id> --allen_root $ALLEN --data_root $RAW [--overwrite]` ADDS the five datasets to the neural h5 (self test: `--self_test`). A machine without `$ALLEN` only needs the updated neural h5.

## Step 4: smoke test, then the runs
```bash
export BRAINWIDE_DATA=$CLEAN BRAINWIDE_MM_KEYPOINTS_JSON=$CLEAN/mm_keypoints.allen.json
EYE="wheel reward licks pupil-pos pupil-speed eye-pos eye-speed pupil-flag"
sbatch --export=ALL --account=$ACCOUNT --mem=10G --time=0-00:10:00 scripts/train.sh --arch tcn --mode encoding --sessions <id> \
  --mm_keypoints dense --mm_feat speed pos tongue conf --behaviors $EYE \
  trainer.data.row_filter=trial trainer.max_steps=20 --tag smoke_allen_tcn.<id>        # repeat once with --mm_keypoints none
```
Read the startup lines (stream list and widths, neuron count, row count; the stream list must include `pupil-pos ... pupil-flag` and `licks`), then delete the smoke run dirs.

**TCN, arms A' and C'.**
```bash
export HOME_DIR=$PWD EIDS_FILE=<ids> ACCOUNT=<gpu account> BRAINWIDE_DATA=$CLEAN
export BRAINWIDE_MM_KEYPOINTS_JSON=$CLEAN/mm_keypoints.allen.json        # MUST be set
export SBATCH_PARTITION=<your GPU partitions>                            # avoid nodes where CUDA fails for you
export BEHAVIORS="wheel reward licks pupil-pos pupil-speed eye-pos eye-speed pupil-flag" NO_LICKS=0 SUFFIX=_interp_conf_eye ARMS="eye dense"
ARCH=tcn bash $NE/run_sessions.sh                 # dry run
ARCH=tcn SUBMIT=1 bash $NE/run_sessions.sh
```
Tags: `mm_eye_tcn_trial_interp_conf_eye.<id>` (A'), `mm_dense_tcn_trial_interp_conf_eye.<id>` (C'). Eval needs the SAME `BEHAVIORS`, `NO_LICKS=0` and `BRAINWIDE_MM_KEYPOINTS_JSON` (`run_sessions.sh` repeats them for you).

**RRR: tune EACH arm on one session, then all sessions.** `n_comp` and `l2` depend on the input width (A' is narrow, C' is wide), so sweep each arm separately, widening `l2`. Single machine (CPU, macOS or Linux; needs `conda activate brainwide`, bash >= 4 and a clone of this repo as `HOME_DIR`):
```bash
export BRAINWIDE_DATA=<local allen_vbn_brainwide_clean>     # neural/ video/ vocab/ mm_keypoints.allen.json eids.txt
L2S="20 75 200 600 1500" bash $NE/local_rrr_allen.sh sweep eye      <one id>    # A', 15 cells, 6000 steps each
L2S="20 75 200 600 1500" bash $NE/local_rrr_allen.sh sweep denseeye <one id>    # C' (slower: about 0.28 s/step on 8 cores)
python scripts/analysis/collect_rrr_sweep.py --ckpt_root $BRAINWIDE_DATA/checkpoints     # pick n_comp, l2 on VALIDATION BPS, one winner per arm
bash $NE/local_rrr_allen.sh final eye      <n_comp> <l2> [<id> ...]    # train + eval per session ($EIDS_FILE if none given)
bash $NE/local_rrr_allen.sh final denseeye <n_comp> <l2> [<id> ...]
```
The sweep grid is `NCOMPS` ("3 6 9") x `L2S`. `final` uses weight decay 0.05, up to 30,000 steps, early stop patience 8; a run needs `best/` (steps above `validate_every`). Run copies with disjoint session lists to use more cores. A winner on the grid edge: extend that axis and rerun (or say in the table that you did not). Sweep tags `allen_eye_rrr_nc<k>_l2<l>_lr3e-4`, `allen_denseeye_rrr_...`; final tags `mm_eye_rrr_trial_interp_conf_eye.<id>`, `mm_dense_rrr_trial_interp_conf_eye.<id>`. Cluster route: `ARCH=rrr DEVICE=cpu RRR_ARGS="model.rrr.n_comp=<k> model.rrr.l2=<l2> ..." ARMS="eye dense" run_sessions.sh`.
Smoke test first: `DRY=1 bash $NE/local_rrr_allen.sh final eye 9 200 <id>` to read the commands, then `STEPS=300 EXTRA="trainer.validate_every=100" bash $NE/local_rrr_allen.sh final denseeye 3 200 <id>` (without the `EXTRA` no validation runs, no `best/` is written and the run is reported FAILED). The GLM-baseline log line shows `F=239` (226 + 13 eye columns) and the startup lists `pupil-pos ... pupil-flag`.

## Summary table
```bash
python -I $NE/summarize.py --ckpt_root $CLEAN/checkpoints --eids_file $EIDS_FILE \
  --arm "TCN A' +Allen eye=mm_eye_tcn_trial_interp_conf_eye" --arm "TCN C' dense+Allen eye=mm_dense_tcn_trial_interp_conf_eye"
```
(repeat with `rrr` in place of `tcn`). `Allen/RESULTS.md` holds the recorded numbers.

## Rules that must hold for Allen
- Every input flag at train is repeated at eval (`--mm_keypoints`, `--mm_feat`, `--behaviors`, `--no_licks`, `--arch`), with the same `BRAINWIDE_DATA` and the same `BRAINWIDE_MM_KEYPOINTS_JSON`. A mismatch loads with `strict=False` and scores garbage. `BEHAVIORS` (with the 5 eye streams) is repeated at eval like every other flag. The general rules in `../SKILL.md` (licks, layout json, constant columns, partial checkpoint dirs, `HOME_DIR`) apply.
- Compare arms only on the same sessions, trial rows and step budget. One run per session and arm: run-to-run variation is not measured.
- No stimulus stream: visual areas are partly unexplained. A second pass can add a flash on / off stream to ALL arms.
- `--behaviors <list>` and `--mm_keypoints none` in `scripts/train.sh` / `scripts/inference/eval.sh`, the `BRAINWIDE_MM_KEYPOINTS_JSON` override and the Allen eye streams (`ALLEN_EYE_DIMS` in `src/constants.py`) are what make this possible; without them every command resolves as for IBL.
