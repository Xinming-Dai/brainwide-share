---
name: sparse_vs_dense_conf
description: Run the TCN and RRR encoding baselines (behaviors + keypoints -> spikes, one model per session, trial rows, no video) on a dataset, comparing SPARSE keypoints (IBL Lightning Pose, lp) against DENSE keypoints (Mighty Mouse, mm), with the best input set found so far - position + speed + likelihood on INTERPOLATED keypoints (interp + conf). Covers the finding, the keypoint cleaning step, a smoke test, the TCN runs, the RRR sweep and runs, and the summary table.
---

# sparse vs dense keypoints, position + speed + likelihood on interpolated keypoints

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
