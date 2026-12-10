---
name: sparse_vs_dense_conf
description: Run the TCN and RRR encoding baselines (behaviors + keypoints -> spikes, one model per session, trial rows, no video) on a dataset, comparing SPARSE keypoints (IBL Lightning Pose, lp) against DENSE keypoints (Mighty Mouse, mm), with the input set position + speed + likelihood. Covers prerequisites, a smoke test, the TCN runs, the RRR sweep and runs, and the summary table.
---

# sparse vs dense keypoints, position + speed + likelihood

**Question.** Does a dense keypoint set (`mm`, 42 keypoints) predict spiking better than a sparse one (`lp`, 11)? Both arms get the same behaviors, the same model and the same recipe; only the keypoint source differs.
Models: TCN (`--arch tcn`) and RRR (`--arch rrr`), encoding only, **one model per session**, **trial rows only**, **no video latents**.

## What is fed
| | sparse (`--mm_keypoints sparse`) | dense (`--mm_keypoints dense`) |
|---|---|---|
| behaviors | `block choice reward wheel left-whisker right-whisker` (10 columns; `licks` is dropped by `--no_licks`) | same |
| keypoint features `--mm_feat speed pos tongue conf` | per camera: speed (px/s), position (x, y px), raw likelihood `conf` of every kept keypoint, plus one `tongue` visible/invisible flag | same, more keypoints |

- `speed pos conf` = the "position + speed + likelihood" input. `tongue` is kept so that the only change from the plain `speed pos tongue` runs is `conf`; drop it from `FEAT` if you want exactly three.
- `conf` is the raw Lightning Pose likelihood in [0, 1]. It is never z-scored (the models z-score every other input per session with train-split stats).
- Which keypoints each camera feeds is fixed in `src/datasets/video/mm_keypoints.json` (same rule for every session, no confidence filter). Stream names are `<lp|mm>-<left|right>-<speed|pos|conf|tongue>`.

## Prerequisites (read-only checks, login node is fine)
1. Environment: the repo's python env (`pip install -e .`, see CLAUDE.md).
2. `export HOME_DIR=$PWD BRAINWIDE_DATA=<data root>`. `$BRAINWIDE_DATA` must contain:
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
One session, 20 steps, then read the startup stream/width lines and delete the run dir:
```bash
sbatch --account=$ACCOUNT --mem=10G --time=0-00:10:00 scripts/train.sh --arch tcn --mode encoding --sessions <eid> \
  --mm_keypoints dense --mm_feat speed pos tongue conf --no_licks \
  trainer.data.row_filter=trial trainer.max_steps=20 --tag smoke_tcn.<eid>
```

## 1. TCN, sparse + dense, every session
```bash
export BRAINWIDE_DATA=<data root>; export EIDS_FILE=<your eids file>; export ACCOUNT=<gpu account>
ARCH=tcn bash skills/sparse_vs_dense_conf/run_sessions.sh              # dry run: prints the sbatch lines
ARCH=tcn SUBMIT=1 bash skills/sparse_vs_dense_conf/run_sessions.sh     # submit
```
Per (session, arm) it submits a train job and an eval job (`--dependency=afterany`), tag `mm_<arm>_tcn_trial_nolick_conf.<eid>`, results under
`$BRAINWIDE_DATA/checkpoints/<tag>/best/results/in_all/<eid>/{results.npz,per_region_bps.json}`.
Defaults: 29 min / 10 G per train job (30,000-step schedule, early stop after 8 non-improving validations). If runs are cut by the wall clock
(`TIMEOUT` is fine, `best/` is the best validation checkpoint), state "equal time, not equal steps" next to the numbers, or raise `TRAIN_TIME`.

## 2. RRR: sweep first, on ONE session, then run all sessions
RRR hyperparameters (`n_comp`, `l2`, `lr`) depend on the input width, and `conf` widens it, so do not reuse numbers tuned without `conf`.
Tune on the **dense** set (the wider one) and reuse the winner for sparse.
```bash
export HOME_DIR=$PWD BRAINWIDE_DATA=<data root>
DEVICE=cpu ACCOUNT=<account stem>-gpu SESSIONS=<one eid> SETS=mmdense TAG_PREFIX=cpu_conf_ \
  NCOMPS="2 3 5" L2S="200 600 2000" LRS="3e-4" \
  EXTRA="--no_licks --mm_feat speed pos tongue conf trainer.data.row_filter=trial" SUBMIT=1 bash scripts/sweep_rrr.sh
python scripts/analysis/collect_rrr_sweep.py --ckpt_root $BRAINWIDE_DATA/checkpoints     # winner = best validation mean BPS
```
- `DEVICE=cpu` runs RRR on the CPU partition (the account is mapped `<stem>-gpu` -> `<stem>-cpu`); one job per `l2`, 6000 steps per cell. Leave `SUBMIT=1` off first to see the jobs.
- A winner on the edge of a grid axis (e.g. the largest `l2`)? extend that axis and resubmit; finished cells are skipped.
- `trainer.optimizer.lr` and `trainer.scheduler.max_lr` must be equal.

Then all sessions with the winner:
```bash
ARCH=rrr DEVICE=cpu ACCOUNT=<account stem>-cpu \
  RRR_ARGS="model.rrr.n_comp=<k> model.rrr.l2=<l2> trainer.optimizer.lr=<lr> trainer.scheduler.max_lr=<lr>" \
  SUBMIT=1 bash skills/sparse_vs_dense_conf/run_sessions.sh
```
(RRR on a GPU also works: drop `DEVICE=cpu` and use the GPU account.) Defaults on CPU: 8 G, 1 h 30 train, 1 h eval, 30,000 steps (`RRR_STEPS`).

## 3. Summary table
```bash
python -I skills/sparse_vs_dense_conf/summarize.py --ckpt_root $BRAINWIDE_DATA/checkpoints --eids_file $EIDS_FILE \
  --arm "TCN sparse=mm_sparse_tcn_trial_nolick_conf" --arm "TCN dense=mm_dense_tcn_trial_nolick_conf" \
  --arm "RRR sparse=mm_sparse_rrr_trial_nolick_conf" --arm "RRR dense=mm_dense_rrr_trial_nolick_conf"
```
Prints mean test BPS (mean over regions) per session and arm, the mean over sessions, and `n` (how many sessions had results; a `missing` is a failed run).

## Rules that must hold
- **Every input flag at train is repeated at eval** (`--mm_keypoints`, `--mm_feat`, `--no_licks`, `--arch`). A mismatch loads with `strict=False` and does not raise, it scores garbage. `run_sessions.sh` does this for you; do it by hand if you evaluate manually.
- Compare arms only at the **same sessions, same row filter (trial), same step budget / wall clock**. BPS is scored against the mean rate of the rows it is given, so only trial-only evals are comparable to each other.
- A different feature set needs a different tag: change `SUFFIX` together with `FEAT` (e.g. `FEAT="speed pos tongue"` -> `SUFFIX=_nolick`), or the new runs mix checkpoints with the old ones.
- **Check how many steps each run reached** before trusting a number (`last/custom_checkpoint_0.pkl`, key `step`). A run below about 6,000 steps is invalid (slow node, cut off early): delete its run dir and rerun it. A rerun into an existing tag mixes checkpoints.
- The dense arm has about 3x the inputs of the sparse one (that is the point of the comparison; state it next to the results). The RRR winner is tuned on dense and reused for sparse, where a different `l2` might be better.
- Optional TCN-only ablation, likelihood gate (x, y multiplied by the likelihood): add `ROW_EXTRA="model.tcn.likelihood_gate=true" SUFFIX=_nolick_gate` to the TCN command (it is passed to train and eval). Not available for RRR.
