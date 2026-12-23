---
name: mighty_mouse_encoding
description: Mighty Mouse paper encoding models. Predict spiking from behaviors + Mighty Mouse keypoints with a TCN or an RRR model (user's choice; one model per session, trial rows, no video) on your own dataset. NOT the repo's transformer. Walks the user through the decisions (public behaviors, what a trial is, EKS, keypoint interpolation, TCN / RRR), converts the neural data and the keypoints to the loader's format, trains, evaluates and summarizes test BPS. IBL/SKILL.md and Allen/SKILL.md replicate the paper's sparse-vs-dense study.
---

# Mighty Mouse keypoint encoding models (TCN and RRR)

**What you get.** For every session, a model that predicts the binned spiking of every neuron from behaviors and **dense Mighty Mouse keypoints** (position, speed, likelihood). Models: **TCN** (`--arch tcn`, needs a GPU) and **RRR** (`--arch rrr`, runs on a CPU). One model per session, encoding only, trial rows only, no video. Score: test bits-per-spike (BPS), per region and averaged.

**Not the transformer.** This repo also contains a multimodal transformer (`scripts/train.sh --mode encoding|all` with no `--arch`, described in `CLAUDE.md`; it takes behaviors and ResNet video latents, needs video preprocessing, and can also predict held-out regions). **This skill never uses it.** Every command here passes `--arch tcn` or `--arch rrr`. The user picks TCN, RRR or both. If the user asks for the transformer, point them to `CLAUDE.md` instead of this skill.

**Scope.** This skill is the *dense keypoint encoding model* of the Mighty Mouse paper. The paper's sparse-vs-dense comparison is replicated on two datasets, with exact commands and reference numbers: `IBL/SKILL.md` and `Allen/SKILL.md`. Read the one that matches your data as a worked example. Numbers measured there are in `IBL/RESULTS.md` and `Allen/RESULTS.md`; they are results, not settings.

**Why dense, interpolated, with likelihood** (IBL, 10 sessions, mean test BPS): dense beats sparse in 10 of 10 sessions with `interp + conf`: TCN 0.256 vs 0.205, RRR 0.205 vs 0.182. Without interpolation and `conf` the gap is smaller and not clear in every session. Details in `IBL/RESULTS.md`.

All scripts below are in `skills/mighty_mouse_encoding/scripts/` (`NE` = that path). Run commands from the repo root.

## 1. Ask the user these decisions first (in this order)

Ask, wait for the answers, then write them down in one place (a `decisions.md` next to the data) so train and eval use the same values. Offer the recommended default; do not invent alternatives beyond what is listed.

1. **Where is the data?** First read `skills/mighty_mouse_encoding/data_paths.local.env` (git-ignored; copy of `data_paths.example.env`, `source` it to get `IBL_*`, `ALLEN_*` or your own `<NAME>_RAW` / `_CLEAN` variables) and ask only for what is missing; offer to write the answers into it. Never put real paths in a tracked file. The neural recordings (spike times, behavior), the Mighty Mouse keypoint files and their frame times, and the repo's Python env (`pip install -e .`, see `CLAUDE.md`). Ask which cameras exist (see "Cameras").
2. **Which public behaviors?** Default: `wheel`, `reward`, `licks`; add `choice` and `block` if the task has them. Leave out a behavior that is constant in a session (e.g. `block` in Allen) or that repeats another (Allen `choice` is almost `reward`). **Keep `licks` unless they come from the same tracker's tongue labels**: IBL licks are derived from Lightning Pose tongue labels and duplicate the keypoint `tongue` flag, so IBL drops them (`--no_licks`); a lick sensor does not duplicate anything. Ask: "where do your licks come from?". Encoding is what the dataset file documents (continuous behaviors are z-scored per session with train statistics, discrete ones are fed as stored); if the user wants something different, they say so.
3. **What is a trial?** The windows the neural activity is cut into define everything downstream (neural bins, keypoint alignment, the BPS null). Ask:
   - the **align event** each window is centred on (paper: IBL stimulus onset `stimOn_times`; Allen the screen time `flash_start_time` of the image-change flash);
   - the **window** relative to it (paper: -0.2 s to +0.8 s) and the **bin size** (paper: 1/60 s, so 60 bins);
   - which events count as trials (all kept trials? only one block? catch trials?). Windows must not overlap (the converter raises);
   - whether the data also has inter-trial windows. Training and scoring here use **trial rows only** (`trainer.data.row_filter=trial`), because BPS is scored against the mean rate of the rows it is given and trial-only numbers are the comparable ones.
   The split is 80 / 10 / 10 of the trials with seed 42, trial rows first in the h5.
4. **Do you have more than one Mighty Mouse model run on the same videos (an ensemble, or several seeds)?** If yes, **EKS** (ensemble Kalman smoothing) can combine them into one smoother keypoint track. If no, skip EKS. EKS runs *outside* this repo (https://github.com/paninski-lab/eks); its output must be a table with `<kp>_x`, `<kp>_y`, `<kp>_likelihood` per frame, which is then the keypoint input in step 3 of the pipeline. `TODO(EKS)`: the repo owner will add the EKS commands here. Until then, EKS is something the user does before this skill and hands over the result.
5. **Interpolate low-likelihood keypoints?** Asked *after* EKS (independent switch): default **yes, likelihood below 0.7 is treated as missing and linearly interpolated in time**, applied to the EKS output if EKS was used, otherwise to the single model's output. State this order to the user and ask them to confirm. The likelihood itself stays raw as the `conf` stream.
6. **Which model: TCN, RRR, or both?** Only these two are offered, not the repo's transformer. TCN needs a GPU. RRR runs on a CPU (a laptop is enough) but needs a hyperparameter sweep (section 5). Ask the user what they have.
7. **Where does it run?** A Slurm cluster (`sbatch`, account and partitions are yours to set) or a single machine without Slurm (`scripts/train_cpu.sh`, or `local_rrr_allen.sh` as a pattern for a laptop RRR run).

Fixed, not asked: input set `--mm_keypoints dense --mm_feat speed pos tongue conf` (position + speed + likelihood of every kept keypoint, plus one tongue visible/invisible flag per camera), `--mode encoding`, `trainer.data.row_filter=trial`.

## 2. The dataset contract (what you must provide)

Everything after the neural h5 and the keypoint h5 is shared code. Per session `<eid>` (any string):

**Neural h5** `<RAW>/neural/processed/{train,val,test}_<eid>.h5` plus `<RAW>/vocab/{subjects,sessions,regions}.txt`. Datasets: `spikes (rows, T, N)` uint8 counts; each behavior `(rows, T, 1)` (`wheel`, `licks`) or `(rows,)` int (`reward`, `choice`, `block`); `start`, `end` (s, the window of each row); `is_trial` (1), `gap_id` (-1), `trial_index`. Attrs under `metadata`: `uuids`, `cluster_regions`, `cluster_channels`, `subject`, `eid`. **Trial rows come first.** `T` = number of bins (paper: 60).

Write it with the **template converter** `NE/make_neural_template.py`: it does the binning, the firing-rate filter (> 1 Hz), the region filter (regions with more than 50 neurons), 0-10 scaling of behaviors, the split and the h5 writing, for any window. You write one function, `read_recording(session_id, root)`, in a file you pass with `--reader`; its return value is documented at the top of the template (spike times and unit offsets, unit regions, one align time per trial, continuous / event behaviors, integer trial labels, optional camera time range). Worked examples of the dataset-specific part: `NE/make_allen_neural.py` (reads an Allen NWB-derived `.npz`) and the IBL pipeline in `IBL/SKILL.md`.
```bash
python -I $NE/make_neural_template.py --self_test
python -I $NE/make_neural_template.py --eid <eid> --root <raw root> --reader my_reader.py --out_root $RAW   # add --pre/--post/--bin_size for another window
```
If `T` is not 60, pass `trainer.data.max_time_len=<T>` at train **and** eval (RRR needs one fixed length), and note that bins shorter than the video frame period (1/60 s for 60 fps cameras) repeat video frames.

**Keypoint input** (one table per camera per session; the same in the IBL and Allen loaders):
- a parquet with **one row per video frame** and, for each Mighty Mouse keypoint, three columns `<kp>_x`, `<kp>_y` (pixels), `<kp>_likelihood` (0-1). Keypoint names are read from the columns;
- a **frame-time array in seconds** per camera, same length as the table, strictly increasing (NaN frame times are dropped together with their row; positions must be finite), on **the same clock as the neural `start`/`end`**. Neural windows must lie inside the video time range or the aligner raises.

| | IBL | Allen VBN |
|---|---|---|
| table | `$MM_ROOT/{left,right}Camera.poses_mm/_ibl_<view>Camera.mightyMouse.<eid>.pqt` | `<allen>/body10/merged/{side-crop,face}/draw{0,1,2}/<id>.pqt` |
| frame times | one file, `$MM_ROOT/timestamps/_ibl_leftCamera.times.<eid>.npy` | per camera, `sessions/<id>/{side,face}_timestamps.npy` |
| loader | `load_view` in `NE/align_keypoints_interp.py` | `allen_load_view` in `NE/align_allen_keypoints.py` |

For a new dataset, copy `align_allen_keypoints.py` (it reuses all of `align_keypoints_interp.py` and replaces only the loader) and change the path templates and the clock. The aligner then writes, per source (`mm` dense, `lp` sparse), camera and split, `<root>/video/mm_keypoints/processed/<camera>/{split}_<eid>.h5` with `positions`, `likelihood` (raw) and `speeds`, row for row with the neural h5.

**Layout json** (`BRAINWIDE_MM_KEYPOINTS_JSON`): which keypoints each camera feeds. Rule used in the paper: a point that exists per body side is kept only on the camera that sees that side; unsided points stay on both; tongue keypoints only feed the tongue flag. **Check the side rule on your own data**: take the median likelihood per keypoint and camera (a side that is not visible scores about 0) and drop what does not reach it, as done for Allen in `NE/allen_layout.py`. `NE/make_allen_keypoints_json.py` writes the json from such a layout. Without the variable the loader reads the IBL layout `src/datasets/video/mm_keypoints.json`, which has the wrong keypoint names for any other dataset. Export the same value at train and eval, in every shell and job.

### Cameras
A camera is a **slot name** (`left`, `right` by default). Every (source, camera, feature) becomes its own input stream `mm-<camera>-<speed|pos|conf|tongue>`, and the models concatenate all streams along the feature axis. So **more than two cameras need no modelling change**: give each extra camera a name, write its keypoint h5s under `video/mm_keypoints/processed/<name>/`, and list it in the layout json (`kept.mm.<name>`). The slot list is read from the layout json (`left`, `right` first, then the others in json order; no json means `left right`). Pass `--views a b c` to the aligner. Names are free text, identical at train and eval. Check: `python scripts/mm_streams.py --source dense --feat speed pos tongue conf` lists one stream per camera and feature. `--mm_views <names>` keeps a subset of cameras.

## 3. Pipeline (one pass, same for every dataset)

```bash
export HOME_DIR=$PWD NE=skills/mighty_mouse_encoding/scripts
export RAW=<raw data root> CLEAN=${RAW}_clean          # CLEAN receives the interpolated keypoints; neural/ and vocab/ are linked there
```
1. **Neural h5** (section 2) into `$RAW`.
2. **Keypoint h5s**, raw (`$RAW`) and interpolated (`$CLEAN`), for IBL-style tables: `NE/align_keypoints_interp.sh` (Slurm array, one session per task) or `NE/align_keypoints_interp.py` directly; for another loader copy `align_allen_keypoints.py`. Run `--self_test` first. Read the printed `max |z|` of position and speed per split: on the raw root a glitchy session shows hundreds, on the interpolated root it should drop to about the train maximum (~20). Link `$CLEAN/neural` and `$CLEAN/vocab` to `$RAW` (the `.sh` does it). Use `$CLEAN` as `BRAINWIDE_DATA` from here on.
3. **Layout json** and `export BRAINWIDE_MM_KEYPOINTS_JSON=...` (section 2). Check `python scripts/mm_streams.py --source dense --feat speed pos tongue conf`.
4. **Smoke test** on one session (a compute node, not a login node), then read the startup stream and width lines and delete the run dir:
   ```bash
   BRAINWIDE_DATA=$CLEAN sbatch --export=ALL --account=$ACCOUNT --mem=10G --time=0-00:10:00 scripts/train.sh --arch tcn --mode encoding --sessions <eid> \
     --mm_keypoints dense --mm_feat speed pos tongue conf --behaviors <your list> trainer.data.row_filter=trial trainer.max_steps=20 --tag smoke.<eid>
   ```
   Check in the startup lines: the stream list and widths you expect, the neuron count, the row count; the first training loss should be near 1 (not 1e9: see rules).
5. **Train and evaluate**, every session: `NE/run_sessions.sh` submits a train job and a chained eval job per (session, arm) (dry run by default, `SUBMIT=1` to submit). Arms for a new dataset: `ARMS=dense`. See "TCN" and "RRR" below.
6. **Summarize**: `NE/summarize.py` prints mean test BPS per session and arm.

## 4. TCN (needs a GPU)
```bash
export BRAINWIDE_DATA=$CLEAN EIDS_FILE=<eids file> ACCOUNT=<gpu account>
export BEHAVIORS="<your behaviors>" ARMS=dense SUFFIX=_interp_conf      # NO_LICKS defaults to 0 when BEHAVIORS names licks; the tag says whether licks were fed
ARCH=tcn bash $NE/run_sessions.sh                # dry run: prints the sbatch lines
ARCH=tcn SUBMIT=1 bash $NE/run_sessions.sh
```
Tag `mm_dense_tcn_trial<SUFFIX>.<eid>`; results `$BRAINWIDE_DATA/checkpoints/<tag>/best/results/in_all/<eid>/{results.npz,per_region_bps.json}`. Defaults: 29 min and 10 G per train job, early stop after 8 non-improving validations. A job cut by the wall clock still leaves `best/` (the best validation checkpoint); say "equal time, not equal steps" next to numbers from such runs, or raise `TRAIN_TIME`. Partitions in the `#SBATCH` headers of `train.sh` / `eval.sh` are the lab cluster's: change them.

## 5. RRR (runs on a CPU)
RRR's `n_comp` (rank) and `l2` depend on the input width, so **sweep them on ONE session first**, then run every session with the winner. Re-sweep when the input set changes.
```bash
export BRAINWIDE_DATA=$CLEAN
DEVICE=cpu ACCOUNT=<account>-gpu SESSIONS=<one eid> SETS=mmdenseconf TAG_PREFIX=cpu_interp_ \
  NCOMPS="3 6 9" L2S="75 200 600" LRS="3e-4" EXTRA="--behaviors <your behaviors> trainer.data.row_filter=trial" SUBMIT=1 bash scripts/sweep_rrr.sh
python scripts/analysis/collect_rrr_sweep.py --ckpt_root $CLEAN/checkpoints      # winner = best VALIDATION mean BPS
```
- `SETS=mmdenseconf` is `--mm_keypoints dense --mm_feat speed pos tongue conf`. Leave `SUBMIT=1` off first to see the jobs. `trainer.optimizer.lr` and `trainer.scheduler.max_lr` must be equal.
- **A winner on the edge of the grid** (largest or smallest value on an axis) may not be the best: extend that axis (`n_comp` +3, `l2` x3 at the top, `/3` at the bottom) and rerun; finished cells are skipped. Say so next to the numbers if you do not.
- Then all sessions: `ARCH=rrr DEVICE=cpu RRR_ARGS="model.rrr.n_comp=<k> model.rrr.l2=<l2> trainer.optimizer.lr=<lr> trainer.scheduler.max_lr=<lr>" SUBMIT=1 bash $NE/run_sessions.sh`. Defaults on CPU: 8 G, 1 h 30 train, 1 h eval, 30,000 steps (`RRR_STEPS`).
- No Slurm: `NE/local_rrr_allen.sh` is a self-contained pattern (sweep, then `final` per session) for a laptop; adapt its tags and behavior list.

## 6. Summary
```bash
python -I $NE/summarize.py --ckpt_root $CLEAN/checkpoints --eids_file $EIDS_FILE \
  --arm "TCN dense=mm_dense_tcn_trial_interp_conf" --arm "RRR dense=mm_dense_rrr_trial_interp_conf"
```
An arm is `LABEL=TAG_PREFIX` (add `@<checkpoint root>` for runs in another root). The table gives mean test BPS (mean over regions) per session and arm, the mean over sessions, and `n` (sessions with results; `missing` is a failed run).

## Rules that must hold
- **Every input flag at train is repeated at eval**: `--mm_keypoints`, `--mm_feat`, `--behaviors`, `--no_licks`, `--mm_views`, `--arch`, and the same `BRAINWIDE_DATA`, `BRAINWIDE_MM_KEYPOINTS_JSON`, `trainer.data.max_time_len`. A mismatch loads with `strict=False`, does not raise, and scores garbage. `run_sessions.sh` does this for you; do it by hand if you evaluate manually. `eval.sh` needs `HOME_DIR`.
- **Licks**: kept by default (see decision 2). After a run, `data_streams` in `<ckpt>/best/run_config.json` must contain `licks` if you meant to feed them. `run_sessions.sh` prints `licks: kept|DROPPED` at the start.
- **Compare arms only on the same sessions, rows (trial) and budget.** BPS is scored against the mean rate of the rows it is given.
- **Look at the training and validation curves before you trust a number.** There is no fixed step threshold. A run cut off early, still rising, or stopped by the wall clock is not converged, and `best/` is only the best validation checkpoint seen. Check the step reached (`last/custom_checkpoint_0.pkl`, key `step`) or wandb, and report steps next to every result. A rerun into an existing tag mixes checkpoints: delete the old run dir first.
- **A different feature set or data root needs a different tag**: change `SUFFIX` together with the features and `BRAINWIDE_DATA`.
- **Partial checkpoint dirs**: when a train job fails and leaves `checkpoints/<tag>/`, the next run writes to `<tag>_<timestamp>/` and eval cannot find `<tag>/best`. Move the partial folder away before resubmitting.
- **Constant columns**: a keypoint stream that is constant in the train rows (std at the 1e-8 floor) makes `input_norm` blow it up: first training loss 1e9 to 1e10 and negative BPS. A good run starts near a loss of 1.3. Check that `_insd_<eid>` in `model.safetensors` has no value below 1e-2 (`conf` columns are pinned to 1). The usual cause is the wrong layout json.
- A requested stream that exists for NO session stops the run (e.g. `conf` when the h5s have no likelihood). That is intended.
- The dense arm has many more inputs than a behaviors-only arm; state it next to results.
- Optional TCN-only ablation: likelihood gate (x, y multiplied by likelihood), `ROW_EXTRA="model.tcn.likelihood_gate=true" SUFFIX=..._gate`. `model.tcn.input_clip=10` clamps every z-scored TCN input to +-10 as a backstop for confident-but-wrong keypoints.
