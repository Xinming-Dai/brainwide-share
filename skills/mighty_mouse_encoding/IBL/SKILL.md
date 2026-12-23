---
name: mighty_mouse_encoding_ibl
description: Replicate the Mighty Mouse paper's sparse-vs-dense keypoint encoding study on the IBL brainwide map (10 sessions, TCN and RRR). Neural extraction, keypoint tables, interpolation, the exact behavior list, commands and the reference numbers to compare against. Read ../SKILL.md first for the general pipeline.
---

# IBL: sparse (Lightning Pose) vs dense (Mighty Mouse) keypoints

General pipeline, decisions and rules: `../SKILL.md`. This file only records what the paper did on IBL. Measured numbers: `RESULTS.md`. `NE=skills/mighty_mouse_encoding/scripts`.

**Question.** Does a dense keypoint set (`mm`, Mighty Mouse, 42 keypoints) predict spiking better than a sparse one (`lp`, IBL's own **Lightning Pose** model, 11 keypoints)? Both arms get the same behaviors, the same model and the same recipe; only the keypoint source differs. Note: `lp` here is real Lightning Pose output, not a subset of Mighty Mouse. TCN (`--arch tcn`) and RRR (`--arch rrr`), encoding only, **one model per session**, **trial rows only**, **no video latents**.

## What the paper did (decisions)
| decision | IBL choice |
|---|---|
| trial | window **-0.2 s to +0.8 s around `stimOn_times`**, 60 bins of 1/60 s (`align_time`, `time_window`, `binsize` in `src/datasets/neural/preprocess.py`). The h5 also holds inter-trial (ITI) windows, 71-89% of the rows; they are excluded at train (`trainer.data.row_filter=trial`) and at eval (`eval_rows` defaults to `trial`) |
| behaviors | `block choice reward wheel left-whisker right-whisker` (10 columns). **`licks` are dropped (`--no_licks`)**: IBL licks are derived from the Lightning Pose tongue labels, so they duplicate the keypoint `tongue` flag. Users on other datasets keep licks |
| keypoint features | `--mm_feat speed pos tongue conf`: per camera speed (px/s), position (x, y px), raw likelihood `conf` of every kept keypoint, plus one `tongue` visible/invisible flag |
| interpolation | **yes**, likelihood < 0.7 interpolated linearly in time per keypoint over the whole session, before speed and before binning. Raw likelihood kept as `conf` |
| EKS | **to be filled by the repo owner** (was EKS or a single model used for the paper's IBL runs?). The scripts here read one model's table per source (`mightyMouse`, `lightningPose`), so nothing here applies EKS |
| keypoints per camera | fixed in `src/datasets/video/mm_keypoints.json` (same rule for every session, no confidence filter). Stream names `<lp|mm>-<left|right>-<speed|pos|conf|tongue>` |
| models | TCN and RRR; RRR tuned on the dense set and reused for sparse |
| split | 80 / 10 / 10, seed 42, 10 sessions |

## What is fed
| | sparse (`--mm_keypoints sparse`) | dense (`--mm_keypoints dense`) |
|---|---|---|
| behaviors | the 10 columns above | same |
| keypoints | `lp`: 11 keypoints, 2 cameras | `mm`: all kept Mighty Mouse keypoints, 2 cameras |

`conf` is the raw likelihood in [0, 1]; it is never z-scored (every other input is z-scored per session with train statistics). `tongue` is kept so that the only change from the plain `speed pos tongue` runs is `conf`.

## Data
```
neural/processed/{split}_<eid>.h5            # spikes + behaviors (src/datasets/neural/preprocess.py, --eid <eid> --data_dir $RAW --vocab_dir <your vocab dir>)
video/lp_keypoints/processed/{left,right}/{split}_<eid>.h5      # written by NE/align_keypoints_interp.py
video/mm_keypoints/processed/{left,right}/{split}_<eid>.h5      # with the likelihood, needed for `conf`
vocab/{subjects,sessions,regions}.txt        # YOUR sessions and regions; train.sh / eval.sh export BRAINWIDE_VOCAB_DIR=$BRAINWIDE_DATA/vocab
```
(The `sbatch scripts/data/extract_neural_data.sh <EID>` wrapper named in `CLAUDE.md` is not in every checkout; `preprocess.py` is what it runs.) The repo's `src/datasets/neural/*.txt` list other sessions and are not used. Keypoint h5 rows must equal the neural h5 rows (the loader raises otherwise).

Keypoint inputs of `align_keypoints_interp.py` (CPU, about 10 s and under 2 GB per session):
```
$MM_ROOT/{left,right}Camera.poses_mm/_ibl_<view>Camera.mightyMouse.<eid>.pqt     # dense; <kp>_x, <kp>_y, <kp>_likelihood
$MM_ROOT/{left,right}Camera.poses_lp/_ibl_<view>Camera.lightningPose.<eid>.pqt   # sparse, same columns
$MM_ROOT/timestamps/_ibl_leftCamera.times.<eid>.npy                             # one time (s) per frame, left camera clock for both cameras
```
```bash
export HOME_DIR=$PWD RAW=<raw data root> MM_ROOT=<raw keypoint dir> EIDS_FILE=<eids file>
python -I $NE/align_keypoints_interp.py --self_test
N=$(grep -cvE '^\s*(#|$)' $EIDS_FILE)
sbatch --account=<cpu account> --partition=<cpu partition> --array=0-$((N-1))%5 $NE/align_keypoints_interp.sh $EIDS_FILE   # raw under $RAW, interpolated under ${RAW}_clean
```
Options (env): `THR` (0.7), `SOURCES` (`"mm lp"`), `MODE=raw|interp|both`, `CLEAN`, `OVERWRITE=1`. Check the printed `max |z|` of position and speed per split (hundreds raw on a glitchy session, about 20 interpolated). Why interpolate: a keypoint the tracker cannot see (likelihood ~0) still gets coordinates that wander or jump, and after the per-session z-score a jump reaches |z| of 100-600. Interpolation only changes the h5 files: the train/eval flags are identical for raw and interp runs, only `BRAINWIDE_DATA` differs (`$RAW` vs `$CLEAN`). `checkpoints/` is written under whichever root you export as `BRAINWIDE_DATA`.

Stream check: `python scripts/mm_streams.py --source sparse --feat speed pos tongue conf` and `--source dense`. It exits with an error if `mm_keypoints.json` is missing.

## Smoke test, then the runs
```bash
BRAINWIDE_DATA=$CLEAN sbatch --export=ALL --account=$ACCOUNT --mem=10G --time=0-00:10:00 scripts/train.sh --arch tcn --mode encoding --sessions <eid> \
  --mm_keypoints dense --mm_feat speed pos tongue conf --no_licks trainer.data.row_filter=trial trainer.max_steps=20 --tag smoke_tcn.<eid>
```
**TCN, sparse + dense, every session** (main arm on the interpolated root):
```bash
export HOME_DIR=$PWD EIDS_FILE=<eids> ACCOUNT=<gpu account> BRAINWIDE_DATA=$CLEAN
export NO_LICKS=1 SUFFIX=_nolick_interp_conf               # IBL drops licks, see above
ARCH=tcn bash $NE/run_sessions.sh                          # dry run
ARCH=tcn SUBMIT=1 bash $NE/run_sessions.sh
```
For the "what does interp add" comparison repeat on the raw root: `BRAINWIDE_DATA=$RAW SUFFIX=_nolick_conf`, and `FEAT="speed pos tongue" SUFFIX=_nolick` for the no-`conf` baseline. Tag `mm_<arm>_tcn_trial<SUFFIX>.<eid>`; 29 min / 10 G per train job.

**RRR: sweep on ONE session, dense set, interpolated root, then all sessions.**
```bash
export HOME_DIR=$PWD BRAINWIDE_DATA=$CLEAN
DEVICE=cpu ACCOUNT=<account>-gpu SESSIONS=<one eid> SETS=mmdenseconf TAG_PREFIX=cpu_interp_ NCOMPS="2 3 5" L2S="200 600 2000" LRS="3e-4" \
  EXTRA="--no_licks trainer.data.row_filter=trial" SUBMIT=1 bash scripts/sweep_rrr.sh
python scripts/analysis/collect_rrr_sweep.py --ckpt_root $CLEAN/checkpoints          # winner = best validation mean BPS
BRAINWIDE_DATA=$CLEAN NO_LICKS=1 SUFFIX=_nolick_interp_conf ARCH=rrr DEVICE=cpu ACCOUNT=<account>-cpu \
  RRR_ARGS="model.rrr.n_comp=<k> model.rrr.l2=<l2> trainer.optimizer.lr=<lr> trainer.scheduler.max_lr=<lr>" SUBMIT=1 bash $NE/run_sessions.sh
```
`conf` widens the input, so do not reuse RRR numbers tuned without it. The raw-root RRR arms reuse the same hyperparameters (`BRAINWIDE_DATA=$RAW`, `SUFFIX=_nolick_conf`); say so next to the numbers.

**Summary table**
```bash
python -I $NE/summarize.py --ckpt_root $CLEAN/checkpoints --eids_file $EIDS_FILE \
  --arm "TCN sparse=mm_sparse_tcn_trial_nolick_interp_conf" --arm "TCN dense=mm_dense_tcn_trial_nolick_interp_conf" \
  --arm "RRR sparse=mm_sparse_rrr_trial_nolick_interp_conf" --arm "RRR dense=mm_dense_rrr_trial_nolick_interp_conf" \
  --arm "TCN dense raw conf=mm_dense_tcn_trial_nolick_conf@$RAW/checkpoints"
```

## Reference numbers (did you reproduce the paper?)
Mean of the 10 session means, test BPS, `interp + conf`: **TCN sparse 0.205, TCN dense 0.256, RRR sparse 0.182, RRR dense 0.205**. Dense beats sparse in 10 of 10 sessions for both models. One run per session and arm; run-to-run variation was NOT measured, so there is no measured tolerance. As a working check, same ordering (dense above sparse in most sessions) and means within about 0.01 of these is "close"; larger gaps deserve a look at the curves and the rules below. Full table, the raw and `conf`-only arms, and caveats: `RESULTS.md`.

## IBL-only rules
- Every input flag at train is repeated at eval (`--mm_keypoints`, `--mm_feat`, `--no_licks`, `--arch`) and the same `BRAINWIDE_DATA`: an eval pointed at the raw root scores an interp checkpoint on raw keypoints.
- `--mm_views left` keeps only one camera and also drops that camera's `<view>-whisker` behavior (the IBL whisker behaviors are read from the camera videos). The whisker rule exists only for IBL's `left` / `right`.
- The dense arm has about 3x the inputs of the sparse one (that is the point of the comparison). The RRR winner is tuned on dense and reused for sparse, where a different `l2` might be better.
- One session (`687017d4`) has tracker glitches that make raw dense worse than raw sparse; interpolation repairs it. Check your own data for the same.
