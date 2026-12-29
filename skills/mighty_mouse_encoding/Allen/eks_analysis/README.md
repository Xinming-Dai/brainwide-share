# EKS post-processing of Mighty Mouse keypoints on Allen VBN

Question: does post-processing the 3 Mighty Mouse seeds with the Ensemble Kalman Smoother (EKS) improve the keypoint encoding model (RRR, arm C′ of `../RESULTS.md`)?
Base pipeline: `../SKILL.md`. Numbers of the base arms: `../RESULTS.md`.

Status (2026-12-26): **done.** EKS ran on all 20 camera/session tracks, 4 new arms x 10 sessions = 40 RRR runs finished, plus a 10-run confound check. 0 runs failed.
QC videos (2026-12-29, for the advisor): raw draw0 vs EKS overlays, both cameras, 8 s per session, all 10 sessions, in `/projects/beez/xdai3/allen_vbn_mm_eks/eks_default/qc/video_qc/` on Delta; how they were made and what they show: `qc/README.md`.

## Bottom line

- **Feed the encoding model the EKS-smoothed positions** (`<kp>_x`, `<kp>_y` of the EKS table, plus the seed-mean `<kp>_likelihood`). Mean test BPS **0.2751 vs 0.2656** for the existing C′ (+0.0095, +3.6 % relative). Better in **10 of 10 sessions** (p = 0.002) and in **51 % of neurons** (worse in 23 %, within noise in 26 %).
- **The gain comes from the Kalman smoothing, not from the ensemble.** Taking the median of the 3 seeds instead of one seed does nothing (-0.0016; 3 of 10 sessions better). Smoothing the median adds +0.011 (10 of 10 sessions, 52 % of neurons better).
- **With smoothing, the 0.7 likelihood threshold + interpolation is not needed.** `eks_smooth` with and without it: 0.2751 vs 0.2741 (p = 0.43). Skipping it simplifies the pipeline at no measurable cost. Without smoothing the threshold still helps a little on average (+0.005 on the median arm), carried mostly by one session.
- **The gain is not an artefact of the frozen dead face keypoints.** Removing `mouth` and `lowerlip` from the baseline changes nothing (+0.0001), and EKS stays +0.0111 above it (10 of 10 sessions).
- **How big is it?** Small per neuron (median neuron +0.005 BPS), but consistent. It is larger than the gain from adding the Allen eye data (+0.007, `../RESULTS.md`). One run per (arm, session), so run-to-run noise is not measured; see Caveats.

## Encoding results

Test BPS, mean over regions inside a session. Exactly the C′ recipe of `../RESULTS.md` (RRR `n_comp 9`, `l2 600`, lr 3e-4, weight decay 0.05, trial rows, up to 30,000 steps, early-stop patience 8, same input width F=239). C′ = raw draw0, likelihood < 0.7 interpolated (the existing runs, not re-run). Arm names are explained under Experiment design.

| session | C′ | ens_median thr | eks_smooth thr | ens_median raw | eks_smooth raw |
|---|---|---|---|---|---|
| 1048189115 | 0.2482 | 0.2453 | 0.2617 | 0.2456 | 0.2608 |
| 1062755779 | 0.3837 | 0.3828 | 0.3903 | 0.3778 | 0.3881 |
| 1071300149 | 0.2407 | 0.2391 | 0.2469 | 0.2290 | 0.2460 |
| 1087720624 | 0.1749 | 0.1704 | 0.1867 | 0.1734 | 0.1816 |
| 1093638203 | 0.2872 | 0.2824 | 0.2934 | 0.2507 | 0.2950 |
| 1093864136 | 0.2456 | 0.2451 | 0.2495 | 0.2365 | 0.2410 |
| 1095138995 | 0.2977 | 0.2985 | 0.3096 | 0.2997 | 0.3130 |
| 1112302803 | 0.2779 | 0.2787 | 0.2944 | 0.2802 | 0.2944 |
| 1116941914 | 0.2735 | 0.2701 | 0.2844 | 0.2729 | 0.2865 |
| 1118512505 | 0.2270 | 0.2277 | 0.2344 | 0.2257 | 0.2342 |
| **mean** | **0.2656** | 0.2640 | **0.2751** | 0.2592 | 0.2741 |

### How much better is each variant than its base?

![How much better is each variant than its base: per-session BPS differences and the share of neurons that are worse, the same or better](report/neuron_session_compare.png)

*Figure: `report/plot_neuron_session_compare.py`. Left: dot = one session (the small vertical offsets only keep the dots apart), black bar = mean. Right: share of neurons, centred on "same". The p-values, ranges and median neuron differences are in the table below.*

Each row is `test - base`. **Sessions** columns: mean BPS difference over the 10 sessions, how many sessions are better, exact two-sided Wilcoxon p (10 of 10 gives the smallest possible p, 0.002). **Neurons** columns: all 6,547 neurons of the 10 sessions pooled; *better* / *worse* = BPS higher / lower by more than 0.005, *same* = within +-0.005. Raw numbers: `report/rrr_bps_by_arm.json`, `report/neuron_better_counts.json` (made by `report/neuron_better_counts.py`).

| test - base | what it isolates | mean diff | sessions better | p | neurons better | neurons worse | neurons same | median neuron diff |
|---|---|---|---|---|---|---|---|---|
| **eks_smooth thr - C′** | **EKS in total** | **+0.0095** | **10 / 10** | **0.002** | **3,336 (51.0 %)** | 1,528 (23.3 %) | 1,683 (25.7 %) | +0.0054 |
| eks_smooth thr - ens_median thr | Kalman smoothing, with threshold | +0.0111 | 10 / 10 | 0.002 | 3,434 (52.5 %) | 1,371 (20.9 %) | 1,742 (26.6 %) | +0.0060 |
| eks_smooth raw - ens_median raw | Kalman smoothing, no threshold | +0.0149 | 10 / 10 | 0.002 | 3,651 (55.8 %) | 1,434 (21.9 %) | 1,462 (22.3 %) | +0.0077 |
| ens_median thr - C′ | ensembling 3 seeds vs 1 seed | -0.0016 | 3 / 10 | 0.084 | 1,735 (26.5 %) | 1,973 (30.1 %) | 2,839 (43.4 %) | -0.0003 |
| ens_median thr - ens_median raw | threshold, on the median | +0.0049 | 5 / 10 | 0.32 | 2,524 (38.6 %) | 1,802 (27.5 %) | 2,221 (33.9 %) | +0.0013 |
| eks_smooth thr - eks_smooth raw | threshold, on the smoothed track | +0.0011 | 7 / 10 | 0.43 | 1,894 (28.9 %) | 1,717 (26.2 %) | 2,936 (44.8 %) | +0.0002 |

The two unthresholded arms have no matched raw baseline (C′ is interpolated), so their gaps to C′ mix two changes (`ens_median raw - C′` -0.0065, `eks_smooth raw - C′` +0.0084) and are left out of the table on purpose; compare the unthresholded arms with each other.

Reading:
- **Kalman smoothing is the effect that matters**, with and without the threshold: about half of the neurons gain more than 0.005 BPS and about one in five loses that much. The gain appears in all 10 sessions.
- **Ensembling alone has no measurable effect**: 26.5 % of neurons improve and 30.1 % get worse, and the mean difference is -0.0016 (p = 0.084).
- **The threshold does not matter once the track is smoothed** (28.9 % better, 26.2 % worse, 44.8 % same). On the unsmoothed median it is worth +0.005 on average, but one session carries it: `1093638203` `ens_median raw` is 0.2507 vs 0.2824 with the threshold (-0.032), presumably tracking outliers that interpolation removes; on the other nine sessions the two are within about 0.01.
- Neurons of one session share the same trials, so the neuron counts are descriptive. The p values use sessions as the unit.

### Does the gain depend on how well a neuron is predicted already?

![EKS gain per neuron against the neuron's baseline BPS, with binned mean and median](report/neuron_trend.png)

*Figure: `report/plot_neuron_trend.py`; binned numbers in `report/neuron_trend_bins.csv`. Headline contrast `eks_smooth thr - C′`, all 6,547 neurons, nothing trimmed.*

- **Yes, moderately.** The mean gain rises from +0.005 in the lowest tenth of neurons (baseline BPS below -0.008) to +0.018 in the highest tenth (above +0.81); the median is +0.001 to +0.005 in the two lowest tenths and +0.012 in the highest. The rank correlation over all neurons is weak (Spearman 0.11), so this is a trend with a lot of spread, not a rule.
- **EKS helps most where the model already works.** Neurons with baseline BPS above 0.24 (the top 4 tenths) gain on average +0.014 to +0.018, and 58 to 60 % of them improve by more than 0.005. At the low end the gain is small and uncertain: in the lowest tenth the mean (+0.005) is no larger than its error bar and 50 % improve while 38 % get worse; in the next tenth (baseline -0.008 to +0.028) 27 % improve and 15 % get worse.
- **Outliers are rare and two-sided.** 64 neurons (1.0 %) change by more than 0.25 BPS: 25 better, 39 worse. They are spread over all 10 sessions (2 to 15 each; 15 in `1087720624`, the lowest-BPS session) and all 4 regions (0.7 to 1.6 % of each region's neurons), so no session or region drives them. They are listed in `report/neuron_outliers.csv`. They hardly move the average: the mean gain is +0.0104 with them and +0.0115 without.

### Confound check: the dead face keypoints

Question: in `eks_smooth` the face keypoints that never reach likelihood 0.7 (`mouth`, `lowerlip`, ...) become frozen constants, while in C′ and `ens_median` they stay as noisy raw tracks. Is part of the EKS gain just those inputs going quiet?

Test: arm `ens_median_thr_drop2` = `ens_median thr` with face `mouth` and `lowerlip` removed from the layout (F 239 to 231). These are the only two of the four dead face keypoints that enter as x, y or speed; `tongue_end_left/right` feed only the tongue-visible flag, which is a constant 0 in every arm. 10 sessions, same recipe.

| test - base | mean diff | sessions better | p | neurons better | neurons worse | neurons same |
|---|---|---|---|---|---|---|
| ens_median thr without `mouth`, `lowerlip` - ens_median thr | +0.0001 | 4 / 10 | 1.00 | 1,877 (28.7 %) | 1,932 (29.5 %) | 2,738 (41.8 %) |
| eks_smooth thr - ens_median thr without `mouth`, `lowerlip` | +0.0111 | 10 / 10 | 0.002 | 3,459 (52.8 %) | 1,508 (23.0 %) | 1,580 (24.1 %) |

Dropping the two dead keypoints is worth nothing, and EKS stays +0.0111 above the dropped baseline (range +0.0045 to +0.0161 over sessions), the same as against the full `ens_median thr`. Not covered: `nose_bottom` (see Next steps).

### Caveats
1. One run per (arm, session): run-to-run noise is unmeasured. The 10-of-10 pattern makes noise an unlikely explanation for the smoothing effect, but the small differences (ensembling, threshold) are within what noise could produce.
2. The mechanism (less jitter in the speed inputs of the eye, nose and pad keypoints) is a guess from the jitter table below. No per-keypoint ablation was run.
3. 10 sessions, one tuning session (`1062755779`) for the C′ hyperparameters, reused unchanged for every arm (no per-arm re-tuning, on purpose).
4. `nose_bottom` on the face camera is almost dead (about 2 % of frames >= 0.7) and was left in every arm.

## What EKS does to the keypoints

Medians over the 10 sessions; `jitter` = median frame-to-frame displacement, EKS divided by raw draw0. Full tracks of about 570,000 to 611,000 frames per camera and session. Per-keypoint tables and trace figures: `report/`.

- EKS acts mostly where the seeds disagree and on keypoints that barely move. Median jitter ratio over keypoints: **0.63 (face), 0.85 (body)**; 16 of 36 face keypoints and 5 of 25 body keypoints drop below 0.5.
- **Eye keypoints (face):** ratio 0.02 to 0.05 (0.2 to 0.3 px of jitter becomes 0.007 px), fitted `s` about 0 (the heaviest smoothing). Pads, nose, pupil: 0.4 to 0.9.
- **Wrists and digits:** ratio 0.85 to 1.0, `s` in the hundreds to about 2000, i.e. EKS is almost the ensemble median. But these are the keypoints where the seeds disagree most: p99 worst-seed distance from the median is 34 to 141 px, and a seed is more than 2 px off the median in 7 to 23 % of frames (face `d1_tip_right` 45 %). Where one seed jumps, EKS follows the other two; where all three disagree it gives a blend, not a verdict (see `ear_bottom_left` in the body trace figure).

> **So expect `eks_smooth` to differ from `ens_median` mainly through the slow, low-motion keypoints (eyes, pupil, pads, nose), and `ens_median` to differ from raw draw0 mainly through the limbs.**
> The encoding results agree in direction (ensembling the limbs: no gain; smoothing on top: +0.011), but which keypoints carry the gain was not tested.

- **Does the heavy eye smoothing keep real dynamics?** Checked on sessions 1062755779 and 1093638203 (face): 1-second averages of the EKS and median tracks correlate at 0.97 to 0.9997 for the eye keypoints, so slow movement is kept. `pupil_center_left` is the exception (correlation 0.72 and 0.83; the EKS track keeps only 40 to 70 % of the median track's standard deviation). Possibly over-smoothed; not investigated further.

### Dead keypoints, all 10 sessions

Fraction of frames with likelihood >= 0.7, draw0 vs the EKS seed-mean; `never good` = no frame >= 0.7.

| camera | keypoint | draw0 | seed mean | sessions never good |
|---|---|---|---|---|
| face | `mouth`, `lowerlip`, `tongue_end_left`, `tongue_end_right` | 0.000 | 0.000 | **10 of 10** (both) |
| face | `nose_bottom` | 0.021 | 0.015 | 0 (median; min 0.001 / 0.000) |
| face | `tongue_tip` | 0.017 | 0.015 | 0 |
| face | `pupil_center_right`, `d1_tip_right` | 0.79, 0.42 | 0.75, 0.39 | 0 (weak) |
| body | `tongue_end_left/right`, `tongue_tip` | 0.01 to 0.03 | 0.01 to 0.03 | 0 (the lick flag comes from these) |
| body | all other kept keypoints (lowest: `d4_tip_left`, `d1_tip_left`) | >= 0.85 (median) | >= 0.82 | 0 |

- The seed-mean is only slightly stricter than draw0 (0.6 to 0.7 percentage points fewer frames >= 0.7), and **the never-good sets are identical**, so the EKS arms do not threshold a meaningfully stricter likelihood.
- The never-good face keypoints are left RAW by the aligner in every arm (C′ feeds a noisy track of an invisible point). In `eks_smooth` they are frozen points (`s` about 0, jitter 0.00 px). Tested above: this does not explain the gain.
- Face `nose_bottom`: the thresholded arms interpolate it from a few good frames; its EKS track sits far from the seeds' median (p99 about 47 px) and is not worth reading.

## Experiment design

**4 arms x 10 sessions = 40 RRR runs** (agreed 2026-12-23). Baseline = the existing **C′**, not re-run. The arms replace `<kp>_x, <kp>_y, <kp>_likelihood` of the C′ model (same feature set `--mm_feat speed pos tongue conf`, same 5 Allen eye streams and behaviors):

| arm | positions | likelihood | 0.7 threshold + interpolation |
|---|---|---|---|
| `ens_median_thr` | `<kp>_x_ens_median`, `<kp>_y_ens_median` | `<kp>_likelihood` (seed mean) | yes |
| `ens_median_raw` | same | same | no |
| `eks_smooth_thr` | `<kp>_x`, `<kp>_y` (Kalman-smoothed) | `<kp>_likelihood` (seed mean) | yes |
| `eks_smooth_raw` | same | same | no |

Naming: `<kp>_x` of the EKS table is the **smoothed** position, not a mean of the seeds, so the arm is `eks_smooth`, not `ens_mean`.

What the contrasts answer: `ens_median_thr` vs C′ = does ensembling help; `eks_smooth_thr` vs `ens_median_thr` = does smoothing add anything on top; the same two without the threshold = is interpolation still needed once EKS has repaired low-confidence frames. What they do NOT answer: the two `raw` arms have no matched raw baseline (draw0 without threshold was left out on purpose), so read them against each other.

Recipe, fixed across arms: the C′ RRR recipe above, same 10 sessions, **no per-arm re-tuning** (it would mix tuning with input quality). Statistics: paired exact two-sided Wilcoxon over the 10 sessions, as in `RESULTS.md`.

Pipeline for one arm:
1. EKS: `fit_eks_allen.py` -> `eks_default/{side-crop,face}/<id>.{pqt,diag.pqt,json}`.
2. `build_eks_arm_tables.py` writes one table root per position source (`ens_median`, `eks_smooth`) in the RAW schema (`<kp>_x, <kp>_y, <kp>_likelihood`; for `ens_median` it joins the diag positions to the main-table likelihood), with ALL 42 keypoints in raw order. The 17 / 6 keypoints EKS did not smooth are copied from draw0: the model never reads them, and keeping them gives the same h5 K axis and layout json as C′.
3. `align_arms.sh` runs `align_allen_keypoints.py --allen_root <root>/<source> --source mm [--likelihood_threshold 0.7] --out_root <arm root>`. **Always pass `--out_root`**, otherwise the aligner writes under `--data_root` and touches the existing C′ inputs. Each arm has its own root `data/allen_vbn_eks_arms/<arm>/` (own `video/mm_keypoints/`, `checkpoints/`; `neural/`, `vocab/` linked from the C′ clean root). The layout json is identical in content to C′'s, so every arm has F=239 inputs.
4. `run_one.sh <arm> <eid>` = `local_rrr_allen.sh final denseeye 9 600 <eid>` with `BRAINWIDE_DATA` = the arm root, exactly how C′ was run. Launched as `xargs -P 3 -L 1 ./run_one.sh < queue.txt` (3 jobs at once, 3 threads each, about 1.5 GB per run on the Mac). The runner's "already running" check matches on the tag, which is the same in every arm root, so `queue.txt` visits the sessions in a rotated order per arm and `run_one.sh` takes a per-session lock. A run is done when `checkpoints/<tag>/eval_done` exists.

Frame timestamps: the aligner reads `<allen_root>/sessions/<id>/{side,face}_timestamps.npy` (the same files the C′ alignment used; the aligned h5s keep no frame times). All 20 came from Delta by Globus into `$ALLEN_LOCAL_MM_PREDS/sessions/<id>/`; each has the same row count as its 3 raw parquets and exactly one non-finite time (frame 0, dropped by the aligner).

## Reference: EKS settings, columns, code

**What EKS is here.** Single-camera EKS of paninski-lab/eks (`ensemble_kalman_smoother_singlecam`), same settings as pose2visual: ensemble median over the seeds, confidence-weighted variance, one independent random-walk state per keypoint, one smoothing scale `s` fitted per keypoint on all frames. Each camera and session is fitted separately; the three seeds `draw0/1/2` are the ensemble. Keypoints smoothed: the ones the encoding models read from that camera (`allen_layout.dense_ok`) plus the 3 tongue points: **25 on the body camera, 36 on the face camera**. Each keypoint is fitted independently (`blocks=[]`).

**Columns EKS gives** (one row per video frame, same rows as the raw tables, float32):
- `<session>.pqt` (3 per keypoint): `<kp>_x`, `<kp>_y` = EKS-smoothed position (px); `<kp>_likelihood` = **mean of the three seeds' likelihoods** in that frame (eks passes it through; the smoother does not recompute it).
- `<session>.diag.pqt` (6 per keypoint): `<kp>_x_ens_median`, `<kp>_y_ens_median` (median of the seeds, unsmoothed); `<kp>_x_ens_var`, `<kp>_y_ens_var` (seed disagreement / mean confidence); `<kp>_x_posterior_var`, `<kp>_y_posterior_var` (the smoother's own uncertainty).
- `<session>.json`: `s` per keypoint, timing, per-keypoint statistics (jitter, seed spread, EKS minus median).

| what | where |
|---|---|
| raw predictions, 3 seeds x 2 cameras x 10 sessions (Globus copy of Delta `ALLEN_MM_PREDS_STAGING`) | `$ALLEN_LOCAL_MM_PREDS/merged/{side-crop,face}/draw{0,1,2}/<id>.pqt` (`/Users/dai/Documents/Phd/Research/brainwide_project/code/data/allen_vbn_mm_preds`) |
| EKS output of the run `eks_default` | `$LOCAL_DATA/allen_vbn_mm_eks/eks_default/{side-crop,face}/<id>.{pqt,diag.pqt,json}` |
| EKS script (ported from pose2visual `fit_eks_latent_model.py` / `fit_eks.sh`, which are IBL and csv based) | `../../scripts/fit_eks_allen.py` |
| arm tables | `../../scripts/build_eks_arm_tables.py`, `align_arms.sh`, `run_one.sh`, `queue.txt`, `queue_drop2.txt` (this folder) |
| summary tables and trace figures | `../../scripts/summarize_eks_allen.py` -> `report/` |
| neuron-level comparison and its figure | `report/neuron_better_counts.py` -> `report/neuron_better_counts.json` -> `report/plot_neuron_session_compare.py` -> `report/neuron_session_compare.png` |
| gain vs baseline BPS, outlier list | `report/plot_neuron_trend.py` -> `report/neuron_trend.png`, `report/neuron_trend_bins.csv`, `report/neuron_outliers.csv` |
| QC videos (raw draw0 vs EKS overlays, 8 s per session, both cameras; made 2026-12-29 for the advisor) | `qc/README.md`, `qc/render_video.sh` -> `qc/render_eks_video_allen.py` -> `/projects/beez/xdai3/allen_vbn_mm_eks/eks_default/qc/video_qc/` |
| conda env | `eks` (python 3.11, eks 4.7.0, jax 0.4.36); the `brainwide` env is not touched |
| logs | `logs/` |

Run EKS: `conda activate eks`, then `python -I $NE/fit_eks_allen.py --preds_root $ALLEN_LOCAL_MM_PREDS --out_root $LOCAL_DATA/allen_vbn_mm_eks --tag eks_default --workers 2` (`NE=skills/mighty_mouse_encoding/scripts`). A finished task is skipped, so the same command resumes. 2 workers is the sweet spot on a 24 GB Mac (3 thrash; each needs 6 to 9 GB at full length). `--self_test` runs a synthetic check (a 60 px outlier burst in one seed must disappear).

## Next steps
1. Decide which input to use for the encoding model (see Bottom line).
2. Optional: drop or interpolate `nose_bottom` (face) in a thresholded arm, the one near-dead keypoint the confound check left in.
3. Optional: raw draw0 without threshold, the matched baseline for the two `raw` arms.
4. Optional: a second seed of the C′ and `eks_smooth thr` runs to measure run-to-run noise.
