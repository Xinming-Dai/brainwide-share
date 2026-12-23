---
name: sparse_vs_dense_conf
description: Run the TCN and RRR encoding baselines (behaviors + keypoints -> spikes, one model per session, trial rows, no video) on a dataset, comparing SPARSE keypoints (IBL Lightning Pose, lp) against DENSE keypoints (Mighty Mouse, mm), with the best input set found so far - position + speed + likelihood on INTERPOLATED keypoints (interp + conf). Covers the finding, the keypoint cleaning step, a smoke test, the TCN runs, the RRR sweep and runs, and the summary table. Has a second part for the Allen Visual Behavior Neuropixels (VBN) dataset (behaviors-only arm vs all-Mighty-Mouse-keypoints arm): input files, keypoint alignment, layout json, the RRR sweep record and the runs.
---

# sparse vs dense keypoints, position + speed + likelihood on interpolated keypoints

**Two datasets in this file.** Parts 1 to 3 below are the IBL study. The section "Allen VBN" at the end repeats it on the Allen Visual Behavior Neuropixels data (its own arms, input files and RRR sweep); all the Allen scripts are in this folder.

**Question.** Does a dense keypoint set (`mm`, 42 keypoints) predict spiking better than a sparse one (`lp`, 11)? Both arms get the same behaviors, the same model and the same recipe; only the keypoint source differs.
Models: TCN (`--arch tcn`) and RRR (`--arch rrr`), encoding only, **one model per session**, **trial rows only**, **no video latents**.

## Current finding (10 sessions, 1 seed per session and arm)
**Use `interp + conf`.** Test BPS, mean of the 10 session means (mean over regions inside a session):

| input set | TCN sparse | TCN dense | RRR sparse | RRR dense |
|---|---|---|---|---|
| `speed pos tongue` (raw keypoints) | 0.195 | 0.221 | 0.171 | 0.195 |
| + `conf` (raw likelihood) | 0.205 | 0.232 | 0.176 | 0.193 |
| **+ `interp` + `conf`** | **0.205** | **0.256** | **0.182** | **0.205** |

- **dense > sparse with interp + conf: +0.051 (TCN) and +0.023 (RRR), higher in 10 of 10 sessions** for both models (exact Wilcoxon p = 0.002, Holm-corrected 0.012 for TCN). With raw keypoints and no `conf` the same contrast is only +0.026 (TCN: 8 of 10 sessions, Wilcoxon p = 0.08) and +0.024 (RRR), so the interpolation and `conf` are what make it clear.
- interp + conf is the best (or tied-best) arm for every (model, keypoint set) pair, but the gain comes mostly from the **dense** set: dense interp + conf vs dense + conf is +0.024 TCN (9 of 10 sessions) and +0.011 RRR (10 of 10). For **sparse** TCN, interp adds nothing beyond `conf` (+0.000 +- 0.010); sparse RRR +0.006.
- `conf` alone helps the TCN (+0.010 sparse, +0.011 dense, 9 of 10 sessions each) but not RRR dense (-0.002).
- One session (`687017d4`) has tracker glitches that make raw dense worse than raw sparse (mean BPS of the kept neurons there: dense -0.04, sparse +0.09); interpolation is what repairs it. Check your own data for the same.
- Caveats: one training run per session and arm (the tests do not include run-to-run variation), 10 sessions of one dataset, and the dense arm has about 3x the inputs of the sparse one.

## What is fed
| | sparse (`--mm_keypoints sparse`) | dense (`--mm_keypoints dense`) |
|---|---|---|
| behaviors | `block choice reward wheel left-whisker right-whisker` (10 columns; `licks` is dropped by `--no_licks`) | same |
| keypoint features `--mm_feat speed pos tongue conf` | per camera: speed (px/s), position (x, y px), raw likelihood `conf` of every kept keypoint, plus one `tongue` visible/invisible flag | same, more keypoints |

- `speed pos conf` = the "position + speed + likelihood" input. `tongue` is kept so that the only change from the plain `speed pos tongue` runs is `conf`; drop it from `FEAT` if you want exactly three.
- `conf` is the raw likelihood in [0, 1]. It is never z-scored (the models z-score every other input per session with train-split stats).
- Which keypoints each camera feeds is fixed in `src/datasets/video/mm_keypoints.json` (same rule for every session, no confidence filter). Stream names are `<lp|mm>-<left|right>-<speed|pos|conf|tongue>`.

## What "interp" means, and how to create the data (done once, when the keypoint h5s are written)
A coordinate whose likelihood is **below 0.7** (NaN counts as missing) is treated as missing and **linearly interpolated in time**, per keypoint, over the whole session, **before** speed is computed and before binning to the neural rows:
- speed = `hypot(gradient(x, t), gradient(y, t))` of the cleaned path, so a tracker jump does not become a speed spike;
- gaps at row boundaries are filled from their neighbours; a leading / trailing gap holds the nearest good value;
- the `likelihood` (the `conf` stream) is written **raw**, not interpolated.

Without this, a keypoint the tracker cannot see (likelihood ~0) still gets coordinates that wander or jump, and after the per-session z-score a jump reaches |z| of 100-600 (a clean train set reaches ~20). Interpolation only changes the h5 files: **the train / eval flags are identical** for raw and interp runs, the two differ only in `BRAINWIDE_DATA`.

### Creating the keypoint h5s (raw and interp) with `align_keypoints_interp.sh`
One script writes both: the raw h5s under `$RAW` and the interpolated ones under a second root `$CLEAN` (default `${RAW}_clean`), so raw and interp runs can be A/B'd. It also creates `$CLEAN/neural` and `$CLEAN/vocab` as symlinks to `$RAW`, because `train.sh` reads `$BRAINWIDE_DATA/neural` and `$BRAINWIDE_DATA/vocab`.

Inputs it needs (CPU only, about 10 s and under 2 GB per session):
```
$MM_ROOT/{left,right}Camera.poses_mm/_ibl_<view>Camera.mightyMouse.<eid>.pqt      # dense (mm); <kp>_x, <kp>_y, <kp>_likelihood columns
$MM_ROOT/{left,right}Camera.poses_lp/_ibl_<view>Camera.lightningPose.<eid>.pqt    # sparse (lp), same columns
$MM_ROOT/timestamps/_ibl_leftCamera.times.<eid>.npy                              # one time (s) per video frame, left camera clock for both cameras
$RAW/neural/processed/{train,val,test}_<eid>.h5                                  # needs `start`, `end` (row window, s) and `spikes` (rows, bins, neurons)
```
```bash
export HOME_DIR=$PWD RAW=<raw data root> MM_ROOT=<raw keypoint dir> EIDS_FILE=<eids file>
python -I skills/sparse_vs_dense_conf/align_keypoints_interp.py --self_test          # login node ok: synthetic checks, 1 s
N=$(grep -cvE '^\s*(#|$)' $EIDS_FILE)
sbatch --account=<cpu account> --partition=<cpu partition> --array=0-$((N-1))%5 \
  skills/sparse_vs_dense_conf/align_keypoints_interp.sh $EIDS_FILE                   # one session per task, raw + interp
```
Options (env): `THR` (default 0.7), `SOURCES` (default `"mm lp"`), `MODE=raw|interp|both`, `CLEAN`, `OVERWRITE=1`. Finished sessions are skipped. Each task prints, per camera, the fraction of keypoint-frames interpolated (worst keypoint) and per split `max |z|` of position and speed against the train stats. **Check those**: on the raw root a glitchy session shows `max |z|` in the hundreds, on the clean root it should drop to about the train maximum (~20).
Output per (source, camera, split): `video/{mm,lp}_keypoints/processed/<view>/{split}_<eid>.h5` with `positions`, `likelihood` (raw), `speeds`, row-for-row with the neural h5. The neural rows must lie inside the video time range, otherwise it raises.
On a synthetic session with a 10-frame glitch (likelihood 0.02, x = 900 px) it gave max x 900 -> 110 and max speed 24,300 -> 10.5 px/s, with the likelihood unchanged.

Note: this script reads the Mighty Mouse parquet layout above. Keypoints in another layout need a loader that produces the same `x`, `y`, `likelihood` per frame (`load_view` is the only function to change).

`checkpoints/` is written under whichever root you export as `BRAINWIDE_DATA`, so the interp runs land in `$CLEAN/checkpoints`.
After cleaning, spot-check the `max |z|` of position and speed per split in the loader log: it should be near the train maximum (~20), not hundreds. `model.tcn.input_clip=10` (a clamp of every z-scored TCN input to +-10) is available as a backstop for confident-but-wrong keypoints.

## Prerequisites (read-only checks, login node is fine)
1. Environment: the repo's python env (`pip install -e .`, see CLAUDE.md).
2. `export HOME_DIR=$PWD BRAINWIDE_DATA=<data root>`. A data root must contain the following (the two keypoint folders are what `align_keypoints_interp.sh` writes, see above):
   ```
   neural/processed/{split}_<eid>.h5                       # spikes + behaviors
   video/lp_keypoints/processed/{left,right}/{split}_<eid>.h5
   video/mm_keypoints/processed/{left,right}/{split}_<eid>.h5   # each with the likelihood, needed for `conf`
   vocab/{subjects,sessions,regions}.txt                    # the sessions/regions of YOUR dataset
   ```
   `train.sh` / `eval.sh` export `BRAINWIDE_VOCAB_DIR=$BRAINWIDE_DATA/vocab` for you. The repo's `src/datasets/neural/*.txt` list other sessions and are not used.
   Keypoint h5 rows must equal the neural h5 rows (the loader raises otherwise).
3. The stream list is what you expect:
   ```bash
   python scripts/mm_streams.py --source sparse --feat speed pos tongue conf
   python scripts/mm_streams.py --source dense  --feat speed pos tongue conf
   ```
   It exits with an error if `mm_keypoints.json` is missing. If your keypoint names differ from the Mighty Mouse ones, the json must be regenerated first: ask the repo owner.
4. A requested stream that exists for NO session stops the run (e.g. `conf` when the h5s have no likelihood). That is intended.
5. Slurm: `train.sh` / `eval.sh` carry Delta partitions and a default account in their `#SBATCH` headers; `run_sessions.sh` overrides the account with `ACCOUNT`. Change the partitions in the headers if your cluster differs.

## Smoke test first (compute node, not the login node)
One session, 20 steps, on the cleaned root, then read the startup stream/width lines and delete the run dir:
```bash
BRAINWIDE_DATA=$CLEAN sbatch --export=ALL --account=$ACCOUNT --mem=10G --time=0-00:10:00 scripts/train.sh --arch tcn --mode encoding --sessions <eid> \
  --mm_keypoints dense --mm_feat speed pos tongue conf --no_licks \
  trainer.data.row_filter=trial trainer.max_steps=20 --tag smoke_tcn.<eid>
```

## 1. TCN, sparse + dense, every session
Main arm (interpolated keypoints, root `$CLEAN`):
```bash
export HOME_DIR=$PWD EIDS_FILE=<your eids file> ACCOUNT=<gpu account>
export BRAINWIDE_DATA=$CLEAN SUFFIX=_nolick_interp_conf
ARCH=tcn bash skills/sparse_vs_dense_conf/run_sessions.sh              # dry run: prints the sbatch lines
ARCH=tcn SUBMIT=1 bash skills/sparse_vs_dense_conf/run_sessions.sh     # submit
```
For the "what does interp add" comparison, repeat on the raw root: `BRAINWIDE_DATA=$RAW SUFFIX=_nolick_conf` (and `FEAT="speed pos tongue" SUFFIX=_nolick` for the no-`conf` baseline).
Per (session, arm) it submits a train job and an eval job (`--dependency=afterany`), tag `mm_<arm>_tcn_trial<SUFFIX>.<eid>`, results under
`$BRAINWIDE_DATA/checkpoints/<tag>/best/results/in_all/<eid>/{results.npz,per_region_bps.json}`.
Defaults: 29 min / 10 G per train job (30,000-step schedule, early stop after 8 non-improving validations). If runs are cut by the wall clock
(`TIMEOUT` is fine, `best/` is the best validation checkpoint), state "equal time, not equal steps" next to the numbers, or raise `TRAIN_TIME`.

## 2. RRR: sweep first, on ONE session, then run all sessions
RRR hyperparameters (`n_comp`, `l2`, `lr`) depend on the input width, and `conf` widens it, so do not reuse numbers tuned without `conf`.
Tune on the **dense** set (the wider one), on the cleaned root, and reuse the winner for sparse.
```bash
export HOME_DIR=$PWD BRAINWIDE_DATA=$CLEAN
DEVICE=cpu ACCOUNT=<account stem>-gpu SESSIONS=<one eid> SETS=mmdenseconf TAG_PREFIX=cpu_interp_ \
  NCOMPS="2 3 5" L2S="200 600 2000" LRS="3e-4" \
  EXTRA="--no_licks trainer.data.row_filter=trial" SUBMIT=1 bash scripts/sweep_rrr.sh
python scripts/analysis/collect_rrr_sweep.py --ckpt_root $CLEAN/checkpoints     # winner = best validation mean BPS
```
- `SETS=mmdenseconf` = `--mm_keypoints dense --mm_feat speed pos tongue conf` (`mmsparseconf` is the sparse twin). Leave `SUBMIT=1` off first to see the jobs.
- `DEVICE=cpu` runs RRR on the CPU partition (the account is mapped `<stem>-gpu` -> `<stem>-cpu`); one job per `l2`, 6000 steps per cell.
- A winner on the edge of a grid axis (e.g. the largest `l2`)? extend that axis and resubmit; finished cells are skipped.
- `trainer.optimizer.lr` and `trainer.scheduler.max_lr` must be equal.

Then all sessions with the winner:
```bash
BRAINWIDE_DATA=$CLEAN SUFFIX=_nolick_interp_conf ARCH=rrr DEVICE=cpu ACCOUNT=<account stem>-cpu \
  RRR_ARGS="model.rrr.n_comp=<k> model.rrr.l2=<l2> trainer.optimizer.lr=<lr> trainer.scheduler.max_lr=<lr>" \
  SUBMIT=1 bash skills/sparse_vs_dense_conf/run_sessions.sh
```
(RRR on a GPU also works: drop `DEVICE=cpu` and use the GPU account.) Defaults on CPU: 8 G, 1 h 30 train, 1 h eval, 30,000 steps (`RRR_STEPS`).
For the raw-root RRR arms reuse the same hyperparameters (`BRAINWIDE_DATA=$RAW`, `SUFFIX=_nolick_conf`) and say so next to the numbers.

## 3. Summary table
An arm is `LABEL=TAG_PREFIX`; add `@<ckpt root>` when its runs live in a different root (the interp runs are under `$CLEAN/checkpoints`):
```bash
python -I skills/sparse_vs_dense_conf/summarize.py --ckpt_root $CLEAN/checkpoints --eids_file $EIDS_FILE \
  --arm "TCN sparse=mm_sparse_tcn_trial_nolick_interp_conf" --arm "TCN dense=mm_dense_tcn_trial_nolick_interp_conf" \
  --arm "RRR sparse=mm_sparse_rrr_trial_nolick_interp_conf" --arm "RRR dense=mm_dense_rrr_trial_nolick_interp_conf" \
  --arm "TCN dense raw conf=mm_dense_tcn_trial_nolick_conf@$RAW/checkpoints"
```
Prints mean test BPS (mean over regions) per session and arm, the mean over sessions, and `n` (how many sessions had results; a `missing` is a failed run).

## Rules that must hold
- **Every input flag at train is repeated at eval** (`--mm_keypoints`, `--mm_feat`, `--no_licks`, `--arch`) **and the same `BRAINWIDE_DATA`**: an eval pointed at the raw root scores an interp checkpoint on raw keypoints. A mismatch of flags loads with `strict=False` and does not raise, it scores garbage. `run_sessions.sh` does this for you; do it by hand if you evaluate manually.
- Compare arms only at the **same sessions, same row filter (trial), same step budget / wall clock**. BPS is scored against the mean rate of the rows it is given, so only trial-only evals are comparable to each other.
- A different feature set or data root needs a different tag: change `SUFFIX` together with `FEAT` and `BRAINWIDE_DATA`, or the new runs mix checkpoints with the old ones.
- **Check how many steps each run reached** before trusting a number (`last/custom_checkpoint_0.pkl`, key `step`). A run below about 6,000 steps is invalid (slow node, cut off early): delete its run dir and rerun it. A rerun into an existing tag mixes checkpoints.
- The dense arm has about 3x the inputs of the sparse one (that is the point of the comparison; state it next to the results). The RRR winner is tuned on dense and reused for sparse, where a different `l2` might be better.
- Optional TCN-only ablation, likelihood gate (x, y multiplied by the likelihood): add `ROW_EXTRA="model.tcn.likelihood_gate=true" SUFFIX=_nolick_gate` to the TCN command (it is passed to train and eval). Not available for RRR.


---

# Allen VBN: the same study on Visual Behavior Neuropixels

**Status (2026-12-17).** NEW: arms A′ and C′ (Allen pupil + eye) are coded and their data is written; see "Arms A′ and C′" below. Data built for all 10 sessions (96 files; `MANIFEST.sha256` has the checksums). 300-step smoke test passed on a Mac (RRR train + eval: 226 inputs, 734 neurons on `1062755779`). RRR sweep recorded below, winners used without extending the grid. RRR final runs (10 sessions x 2 arms) are queued on the Mac; **no final result yet**, so there is no summary table. TCN not run.

**Question.** Does a dense Mighty Mouse keypoint set predict spiking better than behaviors alone, on a second dataset and task? Models: TCN (`--arch tcn`) and RRR (`--arch rrr`), encoding only, one model per session, trial rows, no video latents, no stimulus stream, same recipe as the IBL main arm (`--mm_feat speed pos tongue conf` on INTERPOLATED keypoints, likelihood threshold 0.7).

## The dataset
- Visual Behavior Neuropixels (not Visual Coding). Session ids are integers (`1062755779`). Head-fixed go/no-go image-change detection; the mouse licks when the image changes. 10 sessions from 10 mice, about 2.7 h each, 8,072 good units. None of the mice are in the Mighty Mouse training set.
- Source files (dataset owner Lenny): `/projects/beez/laharon/allen_vbn/`: `sessions/<id>/ecephys_session_<id>.nwb`, `prep/<id>.npz` (only 5 exist, 2 of them among the 10 sessions), `body10/merged/{side-crop,face}/draw{0,1,2}/<id>.pqt` (Mighty Mouse keypoints, 3 seeds).
- Cameras: `side.mp4` (whole body, 658x492) and `face.mp4` (front view), both 60.0024 FPS, each with its own `*_timestamps.npy`.
- Windows: one per image change, **-0.2 s to +0.8 s of `flash_start_time` of the change flash** (time on the screen; the planned change time is 45 ms earlier), active block only, catch trials included, 60 bins of 1/60 s. They never overlap (shortest gap between two changes: 7.5 s). Flash-aligned windows would overlap (a flash starts every 0.75 s), so they are not used.
- Trial rows only for train and eval. Separate data root and vocab (never write into an IBL root or the repo's `src/datasets/neural/*.txt`).

## Arms (two; same model, same recipe, same behaviors)
| arm | `ARMS` name | RRR set | flags | inputs |
|---|---|---|---|---|
| A | `none` | `mmnone` | `--mm_keypoints none --behaviors wheel reward licks` | running speed (`wheel`), `reward`, `licks` |
| C | `dense` | `mmdenseconf` | `--mm_keypoints dense --mm_feat speed pos tongue conf --behaviors wheel reward licks` | A + all Mighty Mouse keypoints (226 inputs on `1062755779`) |

C minus A = the gain from Mighty Mouse keypoints. **A′ and C′ (added 2026-12-17) are in their own section below**: A′ = A + Allen pupil and eye, C′ = A′ + all Mighty Mouse keypoints; C′ minus A′ is the gain from Mighty Mouse keypoints over everything Allen itself provides. Dropped from the IBL list: `block` (constant in a session), whiskers (none in Allen), `choice` (almost `reward`). `licks` stay (a lick sensor, not the tongue keypoints), so Allen runs use `NO_LICKS=0`. Not run, code kept: arm D = an IBL-like keypoint subset (`--mm_keypoints sparse`, needs `align_allen_keypoints.py --source lp`; layout in `allen_layout.SPARSE_ORDER`).

## Cameras and keypoints
Slots: `left` = body camera (corpus crop; sees the mouse's LEFT side), `right` = face camera (full frames, front view). Checked on all 10 sessions (median likelihood per keypoint, `draw0`):
- Body camera: keep `*_left` and the unsided points (22). The right-side points score 0.00 (wrist is ambiguous, as in IBL).
- Face camera: keep both sides, minus `upperlip_*` and `ear_*_right` (both 0.00): 33 keypoints. The right pupil and `d1` are weaker.
- Tongue: one visible / invisible flag per camera (likelihood > 0.7), as in IBL.
The rule lives in `allen_layout.py`. Limit of the check: model likelihood, one seed, all frames.

## Step 0: neural h5 (from the Allen NWB files)
`make_allen_neural.py` writes `<RAW>/neural/processed/{train,val,test}_<id>.h5` with the IBL rules (60 bins, > 1 Hz, regions with > 50 neurons, scaling to 0-10, 80/10/10 split with seed 42, trial rows first) plus `<RAW>/vocab/{subjects,sessions,regions}.txt`:
```bash
python -I skills/sparse_vs_dense_conf/make_allen_neural.py --self_test
python -I skills/sparse_vs_dense_conf/make_allen_neural.py --eid <id> --allen_root /projects/beez/laharon/allen_vbn --out_root $RAW   # CPU, 16 GB, about 1 min
```
It needs `prep/<id>.npz` (made by `scripts/prep_allen.py`, Lenny). Datasets per file: `spikes (rows,60,N)` uint8; `wheel`, `licks (rows,60)`; `reward (rows,)` int (1 rewarded, 0 not, **-1 on non-trial rows**); `start`, `end` (s); `is_trial`, `gap_id` (-1 on trial rows), `trial_index`; attrs `uuids`, `cluster_regions` (CCF parent area), `cluster_channels`, `subject`. **Trial rows come first** (a contiguous prefix; some code reads `spikes[:64]` as "the first trials").
**Region rule.** `--region_level acronym` keeps few neurons (3 regions / 283 of 734 in `1062755779`); `--region_level group` (visctx, thal, hpc, midbrain) keeps nearly all. The runs here use `group` (4 regions, 734 neurons in `1062755779`).

## Step 1: align the keypoints (CPU, one session at a time, about 10 s and under 2 GB each)
```bash
export HOME_DIR=$PWD RAW=<raw root> CLEAN=${RAW}_clean ALLEN=/projects/beez/laharon/allen_vbn
python -I skills/sparse_vs_dense_conf/align_allen_keypoints.py --self_test
for id in $(grep -vE '^\s*(#|$)' $EIDS_FILE); do
  python -I skills/sparse_vs_dense_conf/align_allen_keypoints.py --eid $id --allen_root $ALLEN --data_root $RAW --source mm                                     # raw
  python -I skills/sparse_vs_dense_conf/align_allen_keypoints.py --eid $id --allen_root $ALLEN --data_root $RAW --source mm --likelihood_threshold 0.7 --out_root $CLEAN   # interpolated
done
```
Same cleaning, binning and h5 layout as `align_keypoints_interp.py` (reused); only the loader differs (per-camera timestamps, NaN frame 0 dropped). Options: `--draw 0|1|2` (seed folder, default 0), `--source mm lp`, `--overwrite`. Check the printed `max |z|` of position and speed per split: on the interpolated root it should be near the train maximum (about 20). Then link `$CLEAN/neural` and `$CLEAN/vocab` to `$RAW` (as `align_keypoints_interp.sh` does).

## Step 2: layout json (required before any train, eval or `mm_streams.py`)
```bash
python -I skills/sparse_vs_dense_conf/make_allen_keypoints_json.py --data_root $CLEAN --eid <one id> --out $CLEAN/mm_keypoints.allen.json
export BRAINWIDE_MM_KEYPOINTS_JSON=$CLEAN/mm_keypoints.allen.json     # SAME value at train and eval, in every shell and job
```
Without the variable the code reads the IBL file `src/datasets/video/mm_keypoints.json` (wrong keypoint names for Allen). `sbatch` exports it to the job (default `--export=ALL`). Check: `python scripts/mm_streams.py --source dense --feat speed pos tongue conf` (speed widths: body 22, face 33).

## Step 3: smoke test, then the runs
```bash
export BRAINWIDE_DATA=$CLEAN
sbatch --export=ALL --account=$ACCOUNT --mem=10G --time=0-00:10:00 scripts/train.sh --arch tcn --mode encoding --sessions <id> \
  --mm_keypoints dense --mm_feat speed pos tongue conf --behaviors wheel reward licks \
  trainer.data.row_filter=trial trainer.max_steps=20 --tag smoke_allen_tcn.<id>        # repeat once with --mm_keypoints none
```
Read the startup lines (stream list and widths, neuron count, row count), then delete the smoke run dirs.
TCN, both arms (`run_sessions.sh` takes the behavior list from `BEHAVIORS`, and the arm names `none` / `dense`):
```bash
export HOME_DIR=$PWD EIDS_FILE=<allen ids file> ACCOUNT=<gpu account> BRAINWIDE_DATA=$CLEAN
export BEHAVIORS="wheel reward licks" NO_LICKS=0 SUFFIX=_interp_conf ARMS="none dense"
ARCH=tcn bash skills/sparse_vs_dense_conf/run_sessions.sh            # dry run
ARCH=tcn SUBMIT=1 bash skills/sparse_vs_dense_conf/run_sessions.sh
```
Tags: `mm_<arm>_tcn_trial_interp_conf.<id>` (and `..._rrr_...`).

## RRR: tune EACH arm on one session, then all sessions
RRR's `n_comp` and `l2` depend on the input width, so tune per arm (the IBL values do not carry over, and the two arms need different values).
**Recorded sweep** (session `1062755779`, lr 3e-4, 6000 steps per cell, no early stop, weight decay 0; best VALIDATION region-mean BPS of one session, not test, not pooled; ran on a Delta CPU node with `scripts/sweep_rrr.sh`, 2026-12-16):
```
C (dense)   l2:   75     200    600        A (behaviors)  l2:   75     200    600
n_comp  3        0.3115 0.3404 0.3478      n_comp  3          0.2320 0.2072 0.1422
        6        0.3153 0.3395 0.3519              6          0.2419 0.2162 0.1505
        9        0.2830 0.3227 0.3533              9          0.2423 0.2169 0.1517
```
- **Winners:** C `n_comp 9, l2 600` (0.3533); A `n_comp 9, l2 75` (0.2423). With `l2 600`, A scores only 0.15 and C 0.35: do not reuse one arm's winner for the other.
- **Both winners are on the grid edge, and the grid was NOT extended (decision 2026-12-17): the finals use these two winners as they are.** A better setting may lie outside the grid; to look, extend along the winner's axes (`n_comp` +3, `l2` x3 at the largest, `l2` /3 at the smallest) and rerun. `n_comp 6, l2 600` for C (0.3519) is almost equal to the winner.
- C peaks early (step 1000), so a final run with `early_stop_patience 8` stops near step 3000 to 5000; A is still rising at step 6000.
- Speed on 8 CPU cores: about 0.11 s/step for A, 0.28 s/step for C; use `--time` of 2.5 h or more for three C cells.
- Files: checkpoints `<clean root>/checkpoints/cpu_allen_{mmnone,mmdenseconf}_rrr_nc<k>_l2<l>_lr3e-4`; table via `python scripts/analysis/collect_rrr_sweep.py --ckpt_root <clean root>/checkpoints` (use the `brainwide` env Python, the login node Python is too old).
**Final runs on the Mac** (dense `n_comp 9, l2 600`; none `n_comp 9, l2 75`): `local_rrr_allen.sh` runs one arm on one machine (CPU, macOS or Linux; needs `conda activate brainwide`, bash >= 4 and a clone of this repo as `HOME_DIR`):
```bash
export BRAINWIDE_DATA=<local allen_vbn_brainwide_clean>     # neural/ video/ vocab/ mm_keypoints.allen.json eids.txt
bash skills/sparse_vs_dense_conf/local_rrr_allen.sh sweep dense <one id>   # its built-in grid is n_comp 3 6 9 x l2 75 200 600; it cannot take other cells, so run extra cells with scripts/train.sh directly (same flags, tag allen_<arm>_rrr_nc<k>_l2<l>_lr3e-4)
bash skills/sparse_vs_dense_conf/local_rrr_allen.sh final dense <n_comp> <l2> [<id> ...]   # train + eval per session; same for arm none
```
Tags: `mm_<arm>_rrr_trial_interp_conf.<id>`. `final` uses weight decay 0.05, up to 30,000 steps, early stop patience 8; a run needs `best/` (steps above `validate_every`). Run three copies with disjoint session lists to use three cores. Not run on the cluster for Allen yet (`ARCH=rrr DEVICE=cpu RRR_ARGS="model.rrr.n_comp=<k> model.rrr.l2=<l2> ..." run_sessions.sh` is the cluster route).

### RRR result, arms A and C (10 sessions, 2026-12-17, run on a Mac, one run per session and arm)
Test BPS (mean over regions inside a session). A = `n_comp 9, l2 75`; C = `n_comp 9, l2 600` (the recorded-sweep winners, used as they are: both sat on the grid edge and the grid was not extended). Weight decay 0.05, up to 30,000 steps, early stop patience 8, trial rows, `group` regions.

| session | A behaviors | C dense | C - A |
|---|---|---|---|
| 1048189115 | 0.1874 | 0.2424 | +0.0550 |
| 1062755779 | 0.2572 | 0.3707 | +0.1135 |
| 1071300149 | 0.1830 | 0.2373 | +0.0543 |
| 1087720624 | 0.0832 | 0.1665 | +0.0833 |
| 1093638203 | 0.2011 | 0.2790 | +0.0779 |
| 1093864136 | 0.1718 | 0.2409 | +0.0691 |
| 1095138995 | 0.2097 | 0.2904 | +0.0807 |
| 1112302803 | 0.1908 | 0.2692 | +0.0784 |
| 1116941914 | 0.1729 | 0.2669 | +0.0940 |
| 1118512505 | 0.1244 | 0.2235 | +0.0991 |
| **mean** | **0.1782** | **0.2587** | **+0.0805** |

- **Dense keypoints beat behaviors alone in 10 of 10 sessions** (exact two-sided Wilcoxon signed-rank p = 0.002). The gain, +0.081 BPS, is larger than the IBL dense-vs-sparse gap (+0.023 RRR), but the comparison is different: here the baseline has no keypoints at all.
- Steps: dense runs stopped just after step 10,000 (`last/` is saved every 10,000 steps, so 10,000 is a lower bound); behaviors-only runs ran 19,000 to 30,000. No run is near the 6,000-step invalid limit.
- Caveats: one run per session and arm, tuned on ONE session (`1062755779`) and reused for the other nine; C has far more inputs than A (226 vs a few), and RRR's `l2` was tuned per arm. TCN not run yet. The summary table is `local_rrr_logs/summary.txt`.

## Arms A′ and C′: Allen pupil and eye (coded 2026-12-17; RRR run on 10 sessions 2026-12-18, results below; TCN not run)
**Decision (Mia, 2026-12-17).** Two more arms. **A′** = A + Allen's own pupil and eye tracking. **C′** = A′ + all Mighty Mouse keypoints (same `--mm_keypoints dense --mm_feat speed pos tongue conf`, interpolated). Keep BOTH eye sources: on the eye video, Allen's eye-camera pupil ellipse sits on the pupil, while MM's face-camera `pupil_center` (eye about 10 px wide) jitters 1 to 2 px and mostly follows head motion (session `1062755779`: Allen pupil x vs MM pupil x r = 0.05; Allen eye height vs MM eyelid opening r = 0.73).

| arm | `ARMS` name | local RRR arm | inputs |
|---|---|---|---|
| A′ | `eye` | `eye` | wheel, reward, licks + `pupil-pos pupil-speed eye-pos eye-speed pupil-flag` (17 input columns) |
| C′ | `dense` with `SUFFIX=_interp_conf_eye` | `denseeye` | A′ + all Mighty Mouse keypoints |

**Streams** (60 Hz, NWB `/acquisition/EyeTracking`, same clock as the spikes, written INTO the neural h5 in raw units; `input_norm` z-scores them with train statistics):
- `pupil-pos` (3): centre x, centre y, log area. `pupil-speed` (2): centre speed (px/s), |d log area / dt|.
- `eye-pos` (4): eye-ellipse centre x, y, width, height. `eye-speed` (3): centre speed, |d width/dt|, |d height/dt|.
- `pupil-flag` (1): 1 on an interpolated frame. It bypasses `input_norm` (like `-conf`).
- A frame is bad if Allen's `likely_blink` is true or any used field is NaN (0.3 % to 5.7 % of frames per session). Bad frames are interpolated linearly in time; speeds are computed from the interpolated traces at frame rate, before binning; bins take the nearest frame to the bin centre. `area_raw` is never used (about 7x too large on flagged frames).
- **Caveat.** Most bad frames sit in gaps longer than 0.25 s (session `1048189115`: 5.34 % of the 5.65 % interpolated), so much of the filled path is invented. `pupil-flag` marks it. The flag means "tracker lost the pupil", not always a closed eyelid (one episode inspected: eye open, pupil small). Frame-rate speeds of the eye ellipse are noisy (median 29 px/s).

**Data (done on Delta; copied to the Mac).** The 30 neural h5 files (`{train,val,test}_<id>.h5` x 10 sessions) now hold the 5 extra datasets. To redo one session: `python -I skills/sparse_vs_dense_conf/align_allen_pupil.py --eid <id> --allen_root /projects/beez/laharon/allen_vbn --data_root $RAW [--overwrite]` (it ADDS datasets to the neural h5; self test: `--self_test`). The Mac does not need `/projects/beez/laharon/allen_vbn`: it only needs the updated neural h5.

**Smoke test first (CPU, a few minutes).** Check that both arms train and evaluate:
```bash
export BRAINWIDE_DATA=<local allen_vbn_brainwide_clean>
DRY=1 bash skills/sparse_vs_dense_conf/local_rrr_allen.sh final eye 9 200 1062755779            # read the commands
STEPS=300 EXTRA="trainer.validate_every=100" bash skills/sparse_vs_dense_conf/local_rrr_allen.sh final denseeye 3 200 1062755779   # 300 steps; WITHOUT the EXTRA no validation runs (validate_every is 1000), no best/ is written and the run is reported FAILED; the GLM-baseline log line shows F=239 (226 + 13 eye columns); startup lists 'pupil-pos ... pupil-flag'; then delete mm_dense_rrr_trial_interp_conf_eye.1062755779
```

**TCN (Delta, GPU).** Same `run_sessions.sh`; the arm names are `eye` (A′) and `dense` (C′); the suffix keeps the old A and C tags untouched:
```bash
export HOME_DIR=$PWD EIDS_FILE=<ids> ACCOUNT=<gpu account> BRAINWIDE_DATA=$CLEAN
export BRAINWIDE_MM_KEYPOINTS_JSON=$CLEAN/mm_keypoints.allen.json        # MUST be set (see the pitfalls below)
export SBATCH_PARTITION=gpuA40x4,gpuA100x4                                # not the 8-GPU nodes: gpuc02/03/06 gave CUDA error 802
export BEHAVIORS="wheel reward licks pupil-pos pupil-speed eye-pos eye-speed pupil-flag" NO_LICKS=0 SUFFIX=_interp_conf_eye ARMS="eye dense"
ARCH=tcn SUBMIT=1 bash skills/sparse_vs_dense_conf/run_sessions.sh        # drop SUBMIT=1 for a dry run
```
Tags: `mm_eye_tcn_trial_interp_conf_eye.<id>` (A′), `mm_dense_tcn_trial_interp_conf_eye.<id>` (C′). Eval needs the SAME `BEHAVIORS`, `NO_LICKS=0` and `BRAINWIDE_MM_KEYPOINTS_JSON`.

**Pitfalls found on 2026-12-18 (the first A′/C′ TCN batch had to be thrown away).** Check these before you submit:
1. `NO_LICKS=0` is not the default of `run_sessions.sh` (it is 1). Without it `--no_licks` removes `licks` from train AND eval, and A′/C′ no longer match A/C. Check `data_streams` in `<ckpt>/best/run_config.json`: it must contain `licks`.
2. Without `BRAINWIDE_MM_KEYPOINTS_JSON` the loader uses the IBL layout `src/datasets/video/mm_keypoints.json`, not the Allen one. C′ then had 178 Mighty Mouse columns instead of 222, and 3 to 10 of them were constant in train (std 1e-8, the floor). `input_norm` divides by that std, so the first training loss was 1e9 to 1e10 and 4 of 10 sessions ended with BPS below 0 (one at -171,964). A good run starts at a loss near 1.3. A check that works for any run: `_insd_<id>` in `model.safetensors` must have no value below 1e-2 (the `conf` columns are pinned to 1).
3. When a train job fails and leaves a partial `checkpoints/<tag>/`, the next run writes to `<tag>_<timestamp>/` and eval cannot find `<tag>/best`. Move the partial folder away before you resubmit.
4. `eval.sh` needs `HOME_DIR` (the repo folder). `run_sessions.sh` exports it; a hand-written loop must do it too, or the job falls back to another user's path.

**RRR (the Mac).** The old winners (A: `n_comp 9, l2 75`; C: `n_comp 9, l2 600`) do NOT apply: the inputs changed. Tune each new arm on ONE session first. The sweep grid is now overridable (`NCOMPS`, `L2S`); the old grid hit its edge, so widen `l2`:
```bash
export BRAINWIDE_DATA=<local allen_vbn_brainwide_clean>
L2S="20 75 200 600 1500" bash skills/sparse_vs_dense_conf/local_rrr_allen.sh sweep eye      1062755779    # A', 15 cells, 6000 steps each
L2S="20 75 200 600 1500" bash skills/sparse_vs_dense_conf/local_rrr_allen.sh sweep denseeye 1062755779    # C', 15 cells (slower: about 0.28 s/step on 8 cores)
python scripts/analysis/collect_rrr_sweep.py --ckpt_root $BRAINWIDE_DATA/checkpoints                      # pick n_comp, l2 on VALIDATION BPS, one winner per arm
bash skills/sparse_vs_dense_conf/local_rrr_allen.sh final eye      <n_comp> <l2>                          # all sessions in $EIDS_FILE
bash skills/sparse_vs_dense_conf/local_rrr_allen.sh final denseeye <n_comp> <l2>
```
Sweep tags `allen_eye_rrr_nc<k>_l2<l>_lr3e-4` and `allen_denseeye_rrr_...`. Final tags `mm_eye_rrr_trial_interp_conf_eye.<id>` and `mm_dense_rrr_trial_interp_conf_eye.<id>`. If a winner is again on the grid edge, say so in the table and extend (same rule as above). The A and C finals that are already running keep their own tags and are not affected.

### RRR result, all four arms (10 sessions, 2026-12-18, run on a Mac, one run per session and arm)
Test BPS (mean over regions inside a session). Hyperparameters: A `n_comp 9, l2 75`; C `n_comp 9, l2 600` (recorded Delta sweep, grid not extended); **A′ `n_comp 3, l2 20`; C′ `n_comp 9, l2 600`** (swept on `1062755779` on the Mac, grid `n_comp 3 6 9` x `l2 20 75 200 600 1500`, 6000 steps per cell, then extended once: A′ `(1,20)` 0.3166 and `(3,6)` 0.3414 both below the winner 0.3447, C′ `(12,600)` below 0.3673, so both winners are interior). Weight decay 0.05, up to 30,000 steps, early stop patience 8, trial rows, `group` regions.

| session | A behaviors | A′ + Allen eye | C dense | C′ dense + Allen eye |
|---|---|---|---|---|
| 1048189115 | 0.1874 | 0.2284 | 0.2424 | 0.2482 |
| 1062755779 | 0.2572 | 0.3535 | 0.3707 | 0.3837 |
| 1071300149 | 0.1830 | 0.1769 | 0.2373 | 0.2407 |
| 1087720624 | 0.0832 | 0.1352 | 0.1665 | 0.1749 |
| 1093638203 | 0.2011 | 0.2427 | 0.2790 | 0.2872 |
| 1093864136 | 0.1718 | 0.1806 | 0.2409 | 0.2456 |
| 1095138995 | 0.2097 | 0.2699 | 0.2904 | 0.2977 |
| 1112302803 | 0.1908 | 0.2651 | 0.2692 | 0.2779 |
| 1116941914 | 0.1729 | 0.2440 | 0.2669 | 0.2735 |
| 1118512505 | 0.1244 | 0.2122 | 0.2235 | 0.2270 |
| **mean** | **0.1782** | **0.2308** | **0.2587** | **0.2656** |

Paired differences (exact two-sided Wilcoxon signed-rank, n = 10):
- **A′ - A = +0.053** (higher in 9 of 10 sessions, p = 0.004): Allen's own pupil and eye tracking helps, but less than the keypoints do (**C - A = +0.081**, 10 of 10, p = 0.002).
- **C′ - A′ = +0.035** (10 of 10, p = 0.002): the Mighty Mouse keypoints still add a clear gain on top of everything Allen provides.
- **C′ - C = +0.007** (10 of 10, p = 0.002): the Allen eye data adds a small but consistent gain on top of the keypoints.
- C′ - A = +0.088 (10 of 10): everything vs behaviors alone.
- **The sweep session overstates A′.** On the sweep session (`1062755779`, validation) A′ scored 0.345, almost as high as C (0.353); on test across 10 sessions A′ is 0.028 below C. Do not read the one-session sweep as the effect size.
- Steps: runs stopped at 10,000 to 30,000 steps (`last/` is saved every 10,000 steps, so the C and C′ value of 10,000 is a lower bound); none is near the 6,000-step invalid limit.
- Caveats: one run per session and arm; each arm tuned on ONE session and reused for the other nine; A′ and C′ widen A and C by 13 input columns (the five eye streams). The 3 p-values are not corrected for multiple comparisons (the smallest possible exact p for n = 10 is 0.002). Summary table: `local_rrr_logs/summary_4arms.txt`.

**Summary table with all four arms:**
```bash
python -I skills/sparse_vs_dense_conf/summarize.py --ckpt_root $CLEAN/checkpoints --eids_file $EIDS_FILE \
  --arm "TCN A behaviors=mm_none_tcn_trial_interp_conf" --arm "TCN A' +Allen eye=mm_eye_tcn_trial_interp_conf_eye" \
  --arm "TCN C dense=mm_dense_tcn_trial_interp_conf" --arm "TCN C' dense+Allen eye=mm_dense_tcn_trial_interp_conf_eye"
```
(repeat with `rrr` in place of `tcn`; the RRR eye arm is `mm_eye_rrr_trial_interp_conf_eye`).

## Summary
```bash
python -I skills/sparse_vs_dense_conf/summarize.py --ckpt_root $CLEAN/checkpoints --eids_file $EIDS_FILE \
  --arm "TCN A behaviors=mm_none_tcn_trial_interp_conf" --arm "TCN C dense=mm_dense_tcn_trial_interp_conf" \
  --arm "RRR A behaviors=mm_none_rrr_trial_interp_conf" --arm "RRR C dense=mm_dense_rrr_trial_interp_conf"
```

## Rules that must hold for Allen
- Every input flag at train is repeated at eval (`--mm_keypoints`, `--mm_feat`, `--behaviors`, `--no_licks`, `--arch`), with the same `BRAINWIDE_DATA` and the same `BRAINWIDE_MM_KEYPOINTS_JSON`. A mismatch loads with `strict=False` and scores garbage.
- Compare arms only on the same sessions, trial rows and step budget. One run per session and arm: run-to-run variation is not measured.
- For A′ and C′, `BEHAVIORS` (with the 5 eye streams) is repeated at eval like every other flag.
- No stimulus stream: visual areas are partly unexplained. A second pass can add a flash on / off stream to ALL arms.
- `--behaviors <list>` and `--mm_keypoints none` in `scripts/train.sh` / `scripts/inference/eval.sh`, the `BRAINWIDE_MM_KEYPOINTS_JSON` override and the Allen eye streams (`ALLEN_EYE_DIMS` in `src/constants.py`) are what make this possible; without the new flags and variable every command resolves as for IBL.
