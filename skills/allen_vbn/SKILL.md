---
name: allen_vbn
description: Run the TCN and RRR encoding baselines on Allen Visual Behavior Neuropixels (VBN) sessions, one model per session, trial rows only. Four input arms - behaviors only (A), + Allen pupil (B), + all Mighty Mouse keypoints (C), + an IBL-like Mighty Mouse subset (D) - with position + speed + likelihood on interpolated keypoints. Covers the input h5 spec, the keypoint alignment, the layout json, the smoke test, the TCN and RRR runs and the summary. Use after reading skills/sparse_vs_dense_conf/SKILL.md (the IBL version of the same study).
---

# allen_vbn

**Status (2026-12-15): code written, NOT run on a compute node.** The self tests of the two new scripts pass, `train.sh` / `eval.sh` pass `bash -n`, and the dry run of `run_sessions.sh` prints the expected commands. No training job and no alignment of real Allen files has run. Do the smoke test (below) first.

**Question.** Same as [`../sparse_vs_dense_conf/SKILL.md`](../sparse_vs_dense_conf/SKILL.md), on VBN: does a dense keypoint set predict spiking better than a sparse one? Both arms use the same model and recipe. **Same recipe as the IBL main arm: behaviors + keypoint `speed pos tongue conf` on INTERPOLATED keypoints** (`--mm_feat speed pos tongue conf`, likelihood threshold 0.7). Models: TCN (`--arch tcn`) and RRR (`--arch rrr`), encoding only, one model per session, trial rows, no video latents, no stimulus stream.

## Arms
| arm | `ARMS` name | flags | inputs |
|---|---|---|---|
| A | `none` | `--mm_keypoints none` | running speed (`wheel`), `reward`, `licks` |
| B | `pupil` | `--mm_keypoints none` + 2 behaviors | A + `pupil-area`, `pupil-xy` (Allen eye tracking) |
| C | `dense` | `--mm_keypoints dense` | A + all Mighty Mouse keypoints |
| D | `sparse` | `--mm_keypoints sparse` | A + IBL-like subset: nose tip, pupil centre, wrist, tongue |

For Allen, `sparse` is NOT Lightning Pose. It is a subset of the same Mighty Mouse predictions, stored in the loader's `lp` slot (`video/lp_keypoints/`). B vs C mixes tracker and keypoint count. D vs C isolates the keypoint count. D vs B isolates the tracker.
Dropped from the IBL behavior list: `block` (familiar vs novel is constant in a session), whiskers (Allen has none), `choice` (almost the same as `reward`). `licks` stays: Allen licks come from a lick sensor, so they do not duplicate the tongue keypoints (in IBL they did, hence `--no_licks` there). Allen runs use `NO_LICKS=0`.

## Cameras and keypoints
Slots: `left` = body camera (`side.mp4`, corpus crop, sees the mouse's LEFT side), `right` = face camera (`face.mp4`, full frames, front view). Rules and the data check behind them: `allen_layout.py` and `skills/mighty_mouse_data_preparation/train/allen_vbn/SKILL.md` in the owner's repo.
- Body camera: `*_left` + unsided points (22, same as IBL left camera).
- Face camera: both sides, minus `upperlip_*` and `ear_*_right`, which score 0.00 (33 keypoints).
- Tongue: one visible / invisible flag per camera (likelihood > 0.7), as in IBL.
- Arm D per camera: body 3 (nose_tip, pupil_center_left, wrist_left), face 5 (+ pupil_center_right, wrist_right) + tongue flag.

## Step 0: neural h5 (written from the Allen NWB files)
One file per split and session: `<RAW>/neural/processed/{train,val,test}_<id>.h5`. Reference: `src/datasets/neural/preprocess.py` (it writes the IBL files).

| dataset | shape | content |
|---|---|---|
| `spikes` | `(rows, 60, N)` | binned counts, uint8 |
| `wheel` | `(rows, 60)` | running speed, scaled like preprocess.py scales `wheel` |
| `licks` | `(rows, 60)` | licks per bin |
| `pupil-area`, `pupil-xy` | `(rows, 60)`, `(rows, 60, 2)` | arm B only; NaN (blinks) linearly interpolated by the converter |
| `reward` | `(rows,)` int | 1 on rewarded trials, 0 otherwise, **-1 on non-trial rows** (the loader turns -1 into an all-zero one-hot) |
| `start`, `end` | `(rows,)` | window start and end, seconds, session clock |
| `is_trial` | `(rows,)` | 1 on trial rows |
| `gap_id` | `(rows,)` | -1 on trial rows |
| `trial_index` | `(rows,)` | trial number |
| `metadata` (attrs) | | `uuids`, `cluster_regions`, `cluster_channels`, `subject` |

- Windows: one per image change, **-0.2 s to +0.8 s of `flash_start_time` of the change flash** (the time on the screen; the planned change time is 45 ms earlier), active block only, catch trials included, 60 bins of 1/60 s. Trial windows never overlap (shortest gap between two changes: 7.5 s).
- **Trial rows come first** (a contiguous prefix). Some code reads `spikes[:64]` as "the first trials".
- Neuron rule as IBL: more than 1 Hz, and a region needs more than 50 neurons. `cluster_regions` = CCF parent area (`VISp`, not `VISp2/3`).
- Windows must lie inside the camera time range.
- `<RAW>/vocab/{subjects,sessions,regions}.txt` list YOUR sessions, subjects and regions (`train.sh` reads `$BRAINWIDE_DATA/vocab`).
- Session ids are plain integers. Filenames separate the id from the rest with `.`, as for IBL.

## Step 1: align the keypoints (CPU only, one session per task)
```bash
export HOME_DIR=$PWD RAW=<raw data root> CLEAN=${RAW}_clean ALLEN=/projects/beez/laharon/allen_vbn
python -I skills/allen_vbn/align_allen_keypoints.py --self_test                  # login node ok, 1 s
for id in $(grep -vE '^\s*(#|$)' $EIDS_FILE); do                                   # one session after the other; no array job
  python -I skills/allen_vbn/align_allen_keypoints.py --eid $id --allen_root $ALLEN --data_root $RAW                                  # raw
  python -I skills/allen_vbn/align_allen_keypoints.py --eid $id --allen_root $ALLEN --data_root $RAW --likelihood_threshold 0.7 --out_root $CLEAN   # interp
done
```
Run it as a job on a compute node (about 10 s and under 2 GB per session and source, as for IBL). Options: `--draw 0|1|2` (anchored-LoRA seed folder, default 0), `--source mm lp`, `--overwrite`.
It writes `video/{mm,lp}_keypoints/processed/{left,right}/{split}_<id>.h5`, row for row with the neural h5. Frame 0 (NaN time) is dropped. Check the printed `max |z|` of position and speed per split: with interp it should be near the train maximum (about 20).
Then link the neural folder and vocab into the clean root (`$CLEAN/neural`, `$CLEAN/vocab` as symlinks to `$RAW`), as `align_keypoints_interp.sh` does.

## Step 2: layout json (needed before any train, eval or `mm_streams.py`)
```bash
python -I skills/allen_vbn/make_allen_keypoints_json.py --data_root $CLEAN --eid <one id> --out $CLEAN/mm_keypoints.allen.json
export BRAINWIDE_MM_KEYPOINTS_JSON=$CLEAN/mm_keypoints.allen.json            # SAME value at train and eval; in every shell and job
```
Without this variable the code reads the IBL file `src/datasets/video/mm_keypoints.json`, which has the wrong keypoint names for Allen. `sbatch` exports it to the job (default `--export=ALL`).
Check the streams (login node ok): `python scripts/mm_streams.py --source dense --feat speed pos tongue conf` and `--source sparse`. Expected widths: dense body 22, face 33 (`speed`), sparse body 3, face 5.

## Step 3: smoke test (compute node), then the runs
```bash
export BRAINWIDE_DATA=$CLEAN
sbatch --export=ALL --account=$ACCOUNT --mem=10G --time=0-00:10:00 scripts/train.sh --arch tcn --mode encoding --sessions <id> \
  --mm_keypoints dense --mm_feat speed pos tongue conf --behaviors wheel reward licks \
  trainer.data.row_filter=trial trainer.max_steps=20 --tag smoke_allen_tcn.<id>
```
Read the startup lines: the stream list and widths, the neuron count, the row count. Repeat once with `--mm_keypoints none --behaviors wheel reward licks pupil-area pupil-xy`. Delete the smoke run dirs.

TCN, all four arms (`SUFFIX` and the arm names tell arms apart; the id is separated by `.`):
```bash
export HOME_DIR=$PWD EIDS_FILE=<allen ids file> ACCOUNT=<gpu account> BRAINWIDE_DATA=$CLEAN
export BEHAVIORS="wheel reward licks" NO_LICKS=0 SUFFIX=_interp_conf ARMS="none pupil dense sparse"
ARCH=tcn bash skills/sparse_vs_dense_conf/run_sessions.sh            # dry run: prints the sbatch lines
ARCH=tcn SUBMIT=1 bash skills/sparse_vs_dense_conf/run_sessions.sh
```
RRR: sweep on ONE session first (the IBL values do not carry over), widest arm C, then all sessions:
```bash
DEVICE=cpu ACCOUNT=<account stem>-gpu SESSIONS=<one id> SETS=mmdenseconf TAG_PREFIX=cpu_allen_ NCOMPS="2 3 5" L2S="200 600 2000" LRS="3e-4" \
  EXTRA="--behaviors wheel reward licks trainer.data.row_filter=trial" SUBMIT=1 bash scripts/sweep_rrr.sh
python scripts/analysis/collect_rrr_sweep.py --ckpt_root $CLEAN/checkpoints
```
(`sweep_rrr.sh` appends `EXTRA` after the flags of the set, so `--behaviors` works there. Not run for Allen.) Then `ARCH=rrr DEVICE=cpu RRR_ARGS="model.rrr.n_comp=<k> model.rrr.l2=<l2> trainer.optimizer.lr=<lr> trainer.scheduler.max_lr=<lr>"` with the same `run_sessions.sh` line. Set `--time` near the smoke-test time + 30 to 50 %.

## Step 4: summary
```bash
python -I skills/sparse_vs_dense_conf/summarize.py --ckpt_root $CLEAN/checkpoints --eids_file $EIDS_FILE \
  --arm "TCN A behaviors=mm_none_tcn_trial_interp_conf" --arm "TCN B +pupil=mm_pupil_tcn_trial_interp_conf" \
  --arm "TCN C dense=mm_dense_tcn_trial_interp_conf" --arm "TCN D sparse=mm_sparse_tcn_trial_interp_conf"
```

## Rules that must hold (same as IBL, plus three)
- Every input flag at train is repeated at eval (`--mm_keypoints`, `--mm_feat`, `--behaviors`, `--no_licks`, `--arch`), with the same `BRAINWIDE_DATA` and the same `BRAINWIDE_MM_KEYPOINTS_JSON`. A mismatch loads with `strict=False` and scores garbage.
- Compare arms only on the same sessions, trial rows, and step budget.
- Run-to-run variation is not measured (one run per session and arm).
- No stimulus stream: visual areas are partly unexplained. A second pass can add a flash on / off stream to ALL arms.
- Arm B uses `pupil-area` / `pupil-xy` names; they are in `MODALITY_INFO` and `CONTINUOUS_BEHAVIOR` (`src/constants.py`).

## What changed in the code (2026-12-15)
- `src/constants.py`: `BRAINWIDE_MM_KEYPOINTS_JSON` overrides the layout json path; new behaviors `pupil-area` (1), `pupil-xy` (2).
- `scripts/train.sh`, `scripts/inference/eval.sh`: `--behaviors <list>` replaces the IBL behavior list; `--mm_keypoints none` = behaviors only.
- `skills/sparse_vs_dense_conf/run_sessions.sh`: `BEHAVIORS`, and arms `none` / `pupil`.
- New: `skills/allen_vbn/{allen_layout.py, align_allen_keypoints.py, make_allen_keypoints_json.py}`. The aligner reuses the cleaning, binning and h5 writing of `align_keypoints_interp.py` and replaces only the loader (per-camera timestamps, NaN frame 0, Allen folders, the subset for arm D).
- IBL behavior is unchanged: without the new flags and variable, every command resolves as before.
