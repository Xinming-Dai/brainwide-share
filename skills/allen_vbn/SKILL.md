---
name: allen_vbn
description: Run the TCN and RRR encoding baselines on Allen Visual Behavior Neuropixels (VBN) sessions, one model per session, trial rows only. Two input arms - A = behaviors only (running speed, reward, licks), C = A + all Mighty Mouse keypoints (position + speed + likelihood on interpolated keypoints). Covers the input h5 spec, the keypoint alignment, the layout json, the smoke test, the TCN and RRR runs and the summary. Use after reading skills/sparse_vs_dense_conf/SKILL.md (the IBL version of the same study).
---

# allen_vbn

**Status (2026-12-15): data built for all 10 sessions, no model has trained yet.** Neural h5 (`make_allen_neural.py`) and raw + interpolated keypoint h5 (`align_allen_keypoints.py`) exist for all 10 sessions with matching row counts, and the layout json is written. Open: the region rule (`acronym` keeps 74 to 491 neurons per session, `group` keeps nearly all) and the first smoke test.

**Question.** Same as [`../sparse_vs_dense_conf/SKILL.md`](../sparse_vs_dense_conf/SKILL.md), on VBN: does a dense keypoint set predict spiking better than a sparse one? Both arms use the same model and recipe. **Same recipe as the IBL main arm: behaviors + keypoint `speed pos tongue conf` on INTERPOLATED keypoints** (`--mm_feat speed pos tongue conf`, likelihood threshold 0.7). Models: TCN (`--arch tcn`) and RRR (`--arch rrr`), encoding only, one model per session, trial rows, no video latents, no stimulus stream.

## Arms
Two arms (2026-12-15). Same model, same recipe, same behaviors; only the keypoints differ. The Allen pupil is NOT used.

| arm | `ARMS` name | flags | inputs |
|---|---|---|---|
| A | `none` | `--mm_keypoints none --behaviors wheel reward licks` | running speed (`wheel`), `reward`, `licks` |
| C | `dense` | `--mm_keypoints dense --mm_feat speed pos tongue conf --behaviors wheel reward licks` | A + all Mighty Mouse keypoints |

C minus A is the gain from Mighty Mouse keypoints. Not run (code kept): arm B = A + Allen pupil (`pupil-area`, `pupil-xy`; add them to `BEHAVIORS` and use `ARMS=pupil`) and arm D = an IBL-like keypoint subset (`--mm_keypoints sparse`, needs `align_allen_keypoints.py --source lp`).
Dropped from the IBL behavior list: `block` (familiar vs novel is constant in a session), whiskers (Allen has none), `choice` (almost the same as `reward`). `licks` stays: Allen licks come from a lick sensor, so they do not duplicate the tongue keypoints (in IBL they did, hence `--no_licks` there). Allen runs use `NO_LICKS=0`.

## Cameras and keypoints
Slots: `left` = body camera (`side.mp4`, corpus crop, sees the mouse's LEFT side), `right` = face camera (`face.mp4`, full frames, front view). Rules and the data check behind them: `allen_layout.py` and `skills/mighty_mouse_data_preparation/train/allen_vbn/SKILL.md` in the owner's repo.
- Body camera: `*_left` + unsided points (22, same as IBL left camera).
- Face camera: both sides, minus `upperlip_*` and `ear_*_right`, which score 0.00 (33 keypoints).
- Tongue: one visible / invisible flag per camera (likelihood > 0.7), as in IBL.
- (Arm D, not run: body 3 keypoints, face 5, + tongue flag; layout in `allen_layout.SPARSE_ORDER`.)

## Step 0: neural h5 (written from the Allen NWB files)
One file per split and session: `<RAW>/neural/processed/{train,val,test}_<id>.h5`. Reference: `src/datasets/neural/preprocess.py` (it writes the IBL files).

| dataset | shape | content |
|---|---|---|
| `spikes` | `(rows, 60, N)` | binned counts, uint8 |
| `wheel` | `(rows, 60)` | running speed, scaled like preprocess.py scales `wheel` |
| `licks` | `(rows, 60)` | licks per bin |
| `pupil-area`, `pupil-xy` | `(rows, 60)`, `(rows, 60, 2)` | NOT needed for arms A and C (only the unused arm B). Treat every blink frame (`blink` flag; area is NaN exactly there) as missing in BOTH streams and linearly interpolate in time, before binning. Same idea as the keypoint cleaning. Measured on 5 sessions: inside trial windows 0.0 to 3.4 % of samples are blinks (one session: 19.6 % of windows have a blink, 2 of 275 windows are more than half blink) |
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

**Converter (written 2026-12-15, ran on 2 sessions):** `make_allen_neural.py` builds exactly these files from Lenny's `prep/<id>.npz`, with the IBL rules (60 bins, > 1 Hz, regions with > 50 neurons, scaling to 0-10, 80/10/10 split with seed 42, trial rows only) and the vocab files.
```bash
python -I skills/allen_vbn/make_allen_neural.py --self_test
python -I skills/allen_vbn/make_allen_neural.py --eid <id> --allen_root /projects/beez/laharon/allen_vbn --out_root $RAW        # CPU, 16 GB, about 1 min
```
It needs one `prep/<id>.npz` per session. Only 5 exist, and only 2 of them (1062755779, 1093638203) are among the 10 sessions that have keypoints. The other 8 need `scripts/prep_allen.py` (Lenny; it reads `/u/laharon/allen_vbn/metadata/units.csv`).
**Region rule.** `--region_level acronym` (default, IBL rule on parent areas) keeps only 3 regions / 283 of 734 active neurons in 1062755779 and 7 regions / 491 of 873 in 1093638203. `--region_level group` (visctx, thal, hpc, midbrain) keeps 734 / 873 (4 and 3 regions). Decide before the real runs; the keypoint files do not depend on it.

## Step 1: align the keypoints (CPU only, one session per task)
```bash
export HOME_DIR=$PWD RAW=<raw data root> CLEAN=${RAW}_clean ALLEN=/projects/beez/laharon/allen_vbn
python -I skills/allen_vbn/align_allen_keypoints.py --self_test                  # login node ok, 1 s
for id in $(grep -vE '^\s*(#|$)' $EIDS_FILE); do                                   # one session after the other; no array job
  python -I skills/allen_vbn/align_allen_keypoints.py --eid $id --allen_root $ALLEN --data_root $RAW --source mm                                  # raw
  python -I skills/allen_vbn/align_allen_keypoints.py --eid $id --allen_root $ALLEN --data_root $RAW --source mm --likelihood_threshold 0.7 --out_root $CLEAN   # interp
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
Check the streams (login node ok): `python scripts/mm_streams.py --source dense --feat speed pos tongue conf`. Expected widths of `speed`: body 22, face 33.

## Step 3: smoke test (compute node), then the runs
```bash
export BRAINWIDE_DATA=$CLEAN
sbatch --export=ALL --account=$ACCOUNT --mem=10G --time=0-00:10:00 scripts/train.sh --arch tcn --mode encoding --sessions <id> \
  --mm_keypoints dense --mm_feat speed pos tongue conf --behaviors wheel reward licks \
  trainer.data.row_filter=trial trainer.max_steps=20 --tag smoke_allen_tcn.<id>
```
Read the startup lines: the stream list and widths, the neuron count, the row count. Repeat once with `--mm_keypoints none --behaviors wheel reward licks`. Delete the smoke run dirs.

TCN, both arms (`SUFFIX` and the arm names tell arms apart; the id is separated by `.`):
```bash
export HOME_DIR=$PWD EIDS_FILE=<allen ids file> ACCOUNT=<gpu account> BRAINWIDE_DATA=$CLEAN
export BEHAVIORS="wheel reward licks" NO_LICKS=0 SUFFIX=_interp_conf ARMS="none dense"
ARCH=tcn bash skills/sparse_vs_dense_conf/run_sessions.sh            # dry run: prints the sbatch lines
ARCH=tcn SUBMIT=1 bash skills/sparse_vs_dense_conf/run_sessions.sh
```
RRR: sweep on ONE session first (the IBL values do not carry over), widest arm C, then all sessions:
```bash
DEVICE=cpu ACCOUNT=<account stem>-gpu SESSIONS=<one id> SETS=mmdenseconf TAG_PREFIX=cpu_allen_ NCOMPS="2 3 5" L2S="200 600 2000" LRS="3e-4" \
  EXTRA="--behaviors wheel reward licks trainer.data.row_filter=trial" SUBMIT=1 bash scripts/sweep_rrr.sh
python scripts/analysis/collect_rrr_sweep.py --ckpt_root $CLEAN/checkpoints
```
RRR on a laptop (CPU, macOS or Linux) instead of the cluster: `skills/allen_vbn/local_rrr_allen.sh`. It needs a clone of this repo as `HOME_DIR`, the data root copied over, and `conda activate brainwide`. One sweep per arm, then the winner on all sessions:
```bash
export BRAINWIDE_DATA=<local allen_vbn_brainwide_clean>          # neural/ video/ vocab/ mm_keypoints.allen.json eids.txt
bash skills/allen_vbn/local_rrr_allen.sh sweep dense <one id>     # 3 x 3 grid, 6000 steps each; DRY=1 prints the commands
python scripts/analysis/collect_rrr_sweep.py --ckpt_root $BRAINWIDE_DATA/checkpoints
bash skills/allen_vbn/local_rrr_allen.sh final dense <n_comp> <l2> [<id> ...]   # train + eval per session; same for arm none
```
Run three `final` copies with disjoint session lists to use three cores at a time. Tags: `allen_<arm>_rrr_nc<k>_l2<l>_lr<lr>` (sweep) and `mm_<arm>_rrr_trial_interp_conf.<id>` (final, as for TCN). Not run on a Mac yet.

(`sweep_rrr.sh` appends `EXTRA` after the flags of the set, so `--behaviors` works there. Not run for Allen.) Then `ARCH=rrr DEVICE=cpu RRR_ARGS="model.rrr.n_comp=<k> model.rrr.l2=<l2> trainer.optimizer.lr=<lr> trainer.scheduler.max_lr=<lr>"` with the same `run_sessions.sh` line. Set `--time` near the smoke-test time + 30 to 50 %.

## Step 4: summary
```bash
python -I skills/sparse_vs_dense_conf/summarize.py --ckpt_root $CLEAN/checkpoints --eids_file $EIDS_FILE \
  --arm "TCN A behaviors=mm_none_tcn_trial_interp_conf" --arm "TCN C dense=mm_dense_tcn_trial_interp_conf" \
  --arm "RRR A behaviors=mm_none_rrr_trial_interp_conf" --arm "RRR C dense=mm_dense_rrr_trial_interp_conf"
```

## Rules that must hold (same as IBL, plus three)
- Every input flag at train is repeated at eval (`--mm_keypoints`, `--mm_feat`, `--behaviors`, `--no_licks`, `--arch`), with the same `BRAINWIDE_DATA` and the same `BRAINWIDE_MM_KEYPOINTS_JSON`. A mismatch loads with `strict=False` and scores garbage.
- Compare arms only on the same sessions, trial rows, and step budget.
- Run-to-run variation is not measured (one run per session and arm).
- No stimulus stream: visual areas are partly unexplained. A second pass can add a flash on / off stream to ALL arms.
- The unused pupil streams `pupil-area` / `pupil-xy` exist in `MODALITY_INFO` and `CONTINUOUS_BEHAVIOR` (`src/constants.py`) if arm B is ever run.

## What changed in the code (2026-12-15)
- `src/constants.py`: `BRAINWIDE_MM_KEYPOINTS_JSON` overrides the layout json path; new behaviors `pupil-area` (1), `pupil-xy` (2).
- `scripts/train.sh`, `scripts/inference/eval.sh`: `--behaviors <list>` replaces the IBL behavior list; `--mm_keypoints none` = behaviors only.
- `skills/sparse_vs_dense_conf/run_sessions.sh`: `BEHAVIORS`, and arms `none` / `pupil` (= no keypoints; only the tag differs).
- New: `skills/allen_vbn/{allen_layout.py, align_allen_keypoints.py, make_allen_keypoints_json.py, make_allen_neural.py, local_rrr_allen.sh}`. The aligner reuses the cleaning, binning and h5 writing of `align_keypoints_interp.py` and replaces only the loader (per-camera timestamps, NaN frame 0, Allen folders, the subset for arm D).
- IBL behavior is unchanged: without the new flags and variable, every command resolves as before.
