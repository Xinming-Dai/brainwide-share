#!/bin/bash
#SBATCH --account=bezq-delta-gpu
#SBATCH --partition=gpuA40x4,gpuA100x4,gpuA100x8
#SBATCH --job-name="train"
#SBATCH --output="train.%j.out"
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100000
# NOTE: accumulation is off (grad_accum=1), so trainer.max_steps=30000 is 30k
# micro-steps here — but the 1-GPU batch is 64 (doubled 2026-08-09), so each step
# costs ~2x what it did at 32 and the full budget may not fit this 5 h wall on a
# slower node or under --mode all. Prefer scripts/train_multigpu.sh; if you must run
# on one GPU, raise --time or lower trainer.max_steps — and say which you did,
# because the step budget IS the recipe.
#SBATCH --time 0-05:00:00
#SBATCH --export=ALL

# Usage:
#   sbatch train.sh --mode encoding                                    # behavior/video -> all-region spikes
#   sbatch train.sh --mode cross_region                                # other regions' spikes -> held-out region (no behavior/video)
#   sbatch train.sh --mode all                                         # behavior/video + other regions' spikes -> held-out region
#   sbatch train.sh --mode all --cheese3d                              # ...also feed cheese3d facial keypoints
#   sbatch train.sh --mode all --dense_keypoints                       # ...also feed the dense Lightning Pose keypoints (--litpose is an alias)
#   sbatch train.sh --mode encoding --dense_keypoints --kp_pos --kp_conf  # ...plus keypoint positions + per-keypoint likelihood (run align_litpose.sh extras=1 first)
#   sbatch train.sh --mode encoding --dense_keypoints --kp_gate [--kp_conf]  # ...confidence-gated position+speed (+ raw likelihood channel)
#   sbatch train.sh --mode encoding --dense_keypoints --kp_gate --kp_conf --no_video  # ...keypoints WITHOUT the video latents (keypoint-only ablation)
#   sbatch train.sh --mode encoding --lfp                              # ...also feed per-probe LFP voltage (any mode)
#   sbatch train.sh --mode cross_region --lfp_region --no_spike_context --lfp_exclude 200
#        # LFP-only, one token per (probe, region), each target's own LFP (+200 um) withheld
#   sbatch train.sh --sessions <eid> --mode all                        # ONE session, same recipe as the 6-session run
#   sbatch train.sh --model single_session --mode all                  # small-trunk ablation preset
#   sbatch train.sh --sessions all --model multi_session --mode all    # train on EVERY preprocessed session
#   sbatch train.sh --sessions <eid1> <eid2> --mode all                # train on a specific set of sessions
#   sbatch train.sh --streams spikes wheel choice video_latents_left video_latents_right   # choose the behavior/video inputs
#   sbatch train.sh --target_mods VISa                                 # only reconstruct/score VISa
#   sbatch train.sh --mode all model.region_target_max=3               # override the cross-region target count
#   sbatch train.sh --mode all --signature merfish                     # neuron signature = MERFISH features only (vs calibration)
#   sbatch train.sh --mode all --signature ephys                       # neuron signature = ephys-atlas CHANNEL features only (pooled by location)
#   sbatch train.sh --mode all --signature waveform                    # neuron signature = per-NEURON spike-waveform features (break co-location ties)
#   sbatch train.sh --mode all --signature calibration_waveform        # fuse calibration + per-neuron waveform
#   sbatch train.sh --mode all --signature calibration_merfish_ephys   # neuron signature = calibration + MERFISH + ephys (fused, no xyz)
#   sbatch train.sh --arch tcn --mode encoding                         # ported facemap-style TCN baseline (encoding only)
#   sbatch train.sh --arch tcn --mode encoding                         # TCN; objective=mse is its default too
#   sbatch train.sh --arch rrr --mode encoding                         # reduced-rank regression (pose2visual RRR; encoding only)
#   sbatch train.sh --mode encoding                                    # objective=mse is now the DEFAULT (smoothed+z-scored target, + per-session input norm)
#   sbatch train.sh --mode encoding --objective poisson                # opt OUT back to raw-count Poisson NLL (the pre-2026-08-08 default)
#   sbatch train.sh --mode encoding --spatial_field                    # global locate→identify spatial readout (behavior/video -> spikes)
#   sbatch train.sh --mode all --spatial_field                         # ...+ other neurons' spikes as context (GlobalSpikeTokenizer)
#   sbatch train.sh --mode encoding --signature stats                  # COMPUTED neuron fingerprint (rate/acf/spectrum/population-coupling) instead of the learned MLP
#   # --signature tokens are any '_'-joined subset of {calibration,merfish,ephys,waveform,stats};
#   #   merfish/ephys/waveform need precompute_{merfish,ephys,waveform}.py; stats is computed from the calibration trials (no preprocessing)
#
#   --sessions    = sessions to train on.  One or more eids, or "all" (every
#                   session with a processed train_<eid>.h5).  Overrides the
#                   single --session_id default.  Batches are session-homogeneous.
#
# THE RECIPE IS INVARIANT TO SESSION COUNT, BUT *NOT* TO GPU COUNT.
#   * Effective batch = trainer.data.train_batch_size (32, per DEVICE)
#     x trainer.grad_accum_step (2) x world_size: 1 GPU -> 64, 4 GPUs -> 256.
#     Per-device 32 x accum 2 is the DEFAULT for every run, single- and
#     multi-session alike (64 per device OOMs a 40 GB A40).  To fit a bigger
#     model, halve train_batch_size and double grad_accum_step — the recipe is
#     unchanged as long as the product holds.  Do not touch the LR for this.
#   * LR is the SINGLE-GPU value (1e-4), multiplied by world_size to match the
#     batch (linear scaling): 1 GPU -> 1e-4, 4 GPUs -> 4e-4.
#   * The budget is trainer.max_steps OPTIMIZER steps (30000), not epochs, so it
#     does not shrink when you train on one session instead of six.
# Consequence: runs are only comparable at the SAME GPU count.  The startup
# `Recipe | ...` line prints the resolved batch and lr — read it.
# The July 4-GPU checkpoints predate the 2026-08-09 doubling (they ran 128 @ 2e-4);
# reproduce with trainer.data.train_batch_size=32 trainer.optimizer.lr=5e-5
# trainer.scheduler.max_lr=5e-5.
#
# After --model / --mode / --input_mods / --target_mods / --streams / --cheese3d,
# anything else is passed through as Hydra overrides.
#   --model       = model CAPACITY preset (configs/model/<preset>.yaml), not a
#                   session-count switch — single- and multi-session runs use the
#                   same architecture so they stay comparable.
#                   multi_session:  ~17.7M-param shared MAE trunk (DEFAULT).
#                   single_session: ~1.4M-param trunk, small-model ablation only.
#                   The per-region spike tokenizer is shared in both; same region
#                   name -> same detokenizer across sessions (union regions.txt).
#   --input_mods  = which behavior/video to feed (empty = all available).
#   --target_mods = which regions to reconstruct/score (empty = all active).
#   --cheese3d    = also include the cheese3d facial-keypoint streams in the
#                   behavior/video set (encoding / all modes only).
#   --dense_keypoints = ALSO include the extra Lightning Pose streams (digits, eye, ear,
#                   mouth, tongue visibility; constants.LITPOSE_EXTRA_MODS).  The
#                   old name --litpose still works as an alias.
#   --kp_pos / --kp_conf = ALSO feed, for every selected Lightning Pose speed group, its
#                   keypoint POSITIONS (<group>-pos, x/y, z-scored) / per-keypoint LIKELIHOOD
#                   (<group>-conf, RAW in [0,1]: never z-scored).  Combine with --dense_keypoints
#                   for all groups.  Needs
#                   `sbatch --array=0-5 scripts/data/align_litpose.sh extras=1` first; structural
#                   at eval (pass the same flags).
#   --kp_gate    = confidence-aware keypoints: REPLACE each selected group's speed stream with
#                   <group>-gate = per keypoint [c*z(x), c*z(y), min(c_prev,c)*z(speed)] with c the
#                   raw likelihood (so c=1 is the plain z-scored value, c=0 is exactly 0). 
#   --legacy_behaviors = feed the old left/right-paw + left/right-nose INSTEAD of the
#                   Lightning Pose wrist / nose-pad (to reproduce or compare older runs).
#
# --mode picks what the model uses to predict a region (sets --streams /
# --input_mods / model.region_target_max unless given explicitly):
#   encoding     = behavior/video ONLY.  region_target_max=0 (no cross-region).
#                  streams + input_mods = spikes + every behavior + video (+ kp).
#   cross_region = OTHER regions' spikes ONLY (no behavior/video).  region MAE on
#                  (region_target_max>0); streams = spikes only, no behavior fed.
#   all          = BOTH behavior/video AND other regions' spikes.  region MAE on;
#                  streams + input_mods = spikes + every behavior + video (+ kp).

. ~/.bashrc
conda activate "${CONDA_ENV:-brainwide}"
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"

# Override per user: sbatch --export=ALL,HOME_DIR=<repo>,BRAINWIDE_DATA=<data root>,CONDA_ENV=<env>
# (or just `export` them before sbatch -- the job inherits the environment).
HOME_DIR="${HOME_DIR:-/u/yzhang39/brainwide}"
# Run the code of THIS repo even when the conda env has an editable install of another checkout (`src.*` would resolve there).
export PYTHONPATH="$HOME_DIR${PYTHONPATH:+:$PYTHONPATH}"

# Stage wandb's local media cache on node-local /tmp (per-node block storage,
# 1.2T free, no project quota, auto-cleaned on node restart).  Wandb syncs to
# cloud in real time, so a preempted job loses at most a few seconds of media
# buffer.
export WANDB_DIR="/tmp/$(whoami)/wandb_cache"
mkdir -p "$WANDB_DIR"

# The readout allocates a few very large, short-lived tensors per step whose size
# varies with the batch's target-neuron count, which fragments the caching
# allocator badly: the OOM that killed job 21208889 reported 6.17 GiB "reserved but
# unallocated" out of 38 GiB, i.e. ~16% of the card lost to fragmentation.
# expandable_segments lets the allocator grow one segment instead of hunting for a
# contiguous block, which is exactly the variable-shape case it exists for.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

session_id="4b00df29-3769-43be-bb40-128b1cba6d35"
sessions=()          # --sessions <eid...> | --sessions all  (multi-session pretraining)
arch=""              # --arch tcn|rrr: ported TCN / reduced-rank-regression baselines (encoding only)
# Capacity preset, NOT a session-count switch: single- and multi-session runs use
# the same architecture so they stay comparable.  `--model single_session` is the
# small-model ablation.
model_preset="multi_session"
model_preset_explicit=false
input_mods=()
target_mods=()
streams=()
behaviors=()         # --behaviors a b c: REPLACE the IBL behavior list below (Allen VBN: wheel reward licks ...; must match at eval)
mode=""
use_cheese3d=false   # --cheese3d: add the keypoint streams to the behavior/video set
use_litpose=false    # --dense_keypoints (alias --litpose): ALSO feed the extra Lightning Pose streams (digits/eye/ear/mouth/tongue)
use_kp_pos=false     # --kp_pos: ALSO feed each selected Lightning Pose group's keypoint POSITIONS (x, y; needs align_litpose.sh extras=1)
use_kp_conf=false    # --kp_conf: ALSO feed each selected group's per-keypoint LIKELIHOOD, RAW in [0,1] (bypasses input_norm; needs align_litpose.sh extras=1)
use_kp_gate=false    # --kp_gate: REPLACE each group's speed stream with the confidence-gated [c*x, c*y, min(c_prev,c)*speed] stream (needs align_litpose.sh extras=1)
use_legacy=false     # --legacy_behaviors: feed IBL left/right-paw + left/right-nose INSTEAD of the Lightning Pose wrist/nose-pad speeds
mm_source=""         # --mm_keypoints sparse|dense|resnet|resnetpre (resnetpre = resnet fed from the preprocessed-video latents, video/latents_preprocessed): Mighty Mouse paper keypoints (sparse=IBL Lightning Pose lp, dense=mm) replace the pose2visual/IBL paw+nose set and imply no video; resnet = NO keypoints, behaviors + the ResNet-AE video_latents_{left,right}
mm_feat=()           # --mm_feat speed|pos|conf|tongue ...: which keypoint features to feed (default: speed pos tongue; tongue = one visible/invisible flag per camera)
mm_video=false       # --mm_video: with --mm_keypoints sparse|dense, ALSO feed the ResNet-AE video_latents_{left,right} (keypoints + video in one model; must match at eval)
mm_views=()          # --mm_views left [right]: keep only these cameras: the keypoint streams AND the <view>-whisker behavior of the dropped camera (default: both; must match at eval)
no_video=false       # --no_video: drop the video_latents_{left,right} streams from the behavior/video set (keypoint/behavior-only ablation)
no_licks=false       # --no_licks: drop ONE's `licks` behavior (derived from Lightning Pose tongue labels, so it duplicates the keypoints; must match at eval)
use_lfp=false        # --lfp: add the per-probe LFP voltage streams (any mode)
use_stim_pos=false    # --stim_pos: ALSO feed the reconstructed on-screen stimulus azimuth + on flag (stim-pos; needs scripts/data/align_stim.sh)
use_stim_contrast=false # --stim_contrast: ALSO feed contrastLeft / contrastRight (stim-contrast; needs scripts/data/align_stim.sh); --stim = both
spatial_field=false  # --spatial_field: global locate→identify spatial readout (encoding-only for now)
objective=""         # --objective mse: train the transformer under the TCN's objective (+ input norm)
run_name=""          # --tag <name>: explicit checkpoint-dir name (else auto multi{N}_in_..._out_...)
extra_args=()

# Behavior/video stream catalogue.  --mode sets default --streams / --input_mods
# from these when those flags are not explicitly given; target_mods is mode-independent.
ALL_BEHAVIORS=(block choice reward wheel licks left-whisker right-whisker)
ALL_VIDEO_VIEWS=(video_latents_left video_latents_right)
ALL_LFP=(lfp_voltage_probe0 lfp_voltage_probe1)   # --lfp (one stream per probe, constants.LFP_MODS)
# Cheese3D facial-keypoint streams (one per kept keypoint; must match
# constants.KEYPOINT_MODS — 13 left + 9 right).  Folded into the behavior/video set
# only with --cheese3d.
ALL_KEYPOINTS=(center-lowerlip center-nose-bottom center-nose-top center-pad-center left-upperlip left-eye-front left-eye-top left-eye-back left-eye-bottom left-ear-base left-ear-bottom left-pad-top left-pad-side right-upperlip right-eye-front right-eye-top right-eye-back right-eye-bottom right-ear-base right-ear-bottom right-pad-top right-pad-side)

while [[ $# -gt 0 ]]; do
  case "$1" in
    --arch)        arch="$2"; shift 2 ;;
    --session_id)  session_id="$2"; shift 2 ;;
    --sessions)    shift; while [[ $# -gt 0 && "$1" != --* && "$1" != *=* ]]; do sessions+=("$1"); shift; done ;;
    --model)       model_preset="$2"; model_preset_explicit=true; shift 2 ;;
    --mode)        mode="$2"; shift 2 ;;
    --cheese3d)    use_cheese3d=true; shift ;;
    --dense_keypoints|--litpose) use_litpose=true; shift ;;
    --kp_pos)               use_kp_pos=true; shift ;;
    --kp_conf)              use_kp_conf=true; shift ;;
    --kp_gate)              use_kp_gate=true; shift ;;
    --legacy_behaviors)     use_legacy=true; shift ;;
    --mm_keypoints)         mm_source="$2"; shift 2 ;;
    --mm_feat)     shift; while [[ $# -gt 0 && "$1" != --* && "$1" != *=* ]]; do mm_feat+=("$1"); shift; done ;;
    --mm_views)    shift; while [[ $# -gt 0 && "$1" != --* && "$1" != *=* ]]; do mm_views+=("$1"); shift; done ;;
    --mm_video)             mm_video=true; shift ;;
    --no_video)             no_video=true; shift ;;
    --no_licks)             no_licks=true; shift ;;
    --behaviors)   shift; while [[ $# -gt 0 && "$1" != --* && "$1" != *=* ]]; do behaviors+=("$1"); shift; done ;;
    --stim)        use_stim_pos=true; use_stim_contrast=true; shift ;;
    --stim_pos)    use_stim_pos=true; shift ;;
    --stim_contrast) use_stim_contrast=true; shift ;;
    --lfp)         use_lfp=true; shift ;;
    --lfp_region)  use_lfp=true; extra_args+=("model.lfp_tokens=region"); shift ;;
    --lfp_exclude) extra_args+=("model.lfp_exclude_target=true" "model.lfp_exclude_buffer_um=$2"); shift 2 ;;
    --no_spike_context) extra_args+=("model.spike_context=false"); shift ;;
    --spatial_field) spatial_field=true; shift ;;
    --objective)   objective="$2"; shift 2 ;;
    --input_mods)  shift; while [[ $# -gt 0 && "$1" != --* && "$1" != *=* ]]; do input_mods+=("$1"); shift; done ;;
    --target_mods) shift; while [[ $# -gt 0 && "$1" != --* && "$1" != *=* ]]; do target_mods+=("$1"); shift; done ;;
    --streams)     shift; while [[ $# -gt 0 && "$1" != --* && "$1" != *=* ]]; do streams+=("$1"); shift; done ;;
    --tag)         run_name="$2"; shift 2 ;;
    --signature)   extra_args+=("model.region_tokenizer.signature_source=$2"); shift 2 ;;
    *)             extra_args+=("$1"); shift ;;
  esac
done

# --mm_keypoints resnetpre = the `resnet` arm (same streams) fed from the latents of the AE run over the PREPROCESSED videos
# (video/latents_preprocessed/, keypoints/align_resnet_latents.sh VARIANT=preprocessed). Every `== resnet` branch below applies as is.
if [[ "$mm_source" == resnetpre ]]; then mm_source=resnet; export BRAINWIDE_LATENTS_DIR=latents_preprocessed; echo "[train] resnetpre: video latents from video/$BRAINWIDE_LATENTS_DIR"; fi
if [[ "$mm_source" == resnet75 || "$mm_source" == resnetpre75 ]]; then
  [[ "$mm_source" == resnet75 ]] && export BRAINWIDE_LATENTS_DIR=latents75 || export BRAINWIDE_LATENTS_DIR=latents75_preprocessed
  export BRAINWIDE_LATENT_DIM=75; mm_source=resnet
  echo "[train] 75-latent ResNet arm: video latents from video/$BRAINWIDE_LATENTS_DIR (width $BRAINWIDE_LATENT_DIM)"
fi
# --arch cnn <-> --mm_keypoints pixels|pixelsonly (the CNN reads raw frames; no other arch can).
if [[ "$mm_source" == pixels || "$mm_source" == pixelsonly ]]; then
  [[ "$arch" == cnn ]] || { echo "--mm_keypoints $mm_source needs --arch cnn." >&2; exit 1; }
elif [[ "$arch" == cnn ]]; then
  echo "--arch cnn needs --mm_keypoints pixels (behaviors + frames) or pixelsonly (frames only)." >&2; exit 1
fi
[[ ${#behaviors[@]} -gt 0 ]] && ALL_BEHAVIORS=("${behaviors[@]}")   # --behaviors replaces the IBL list; --no_licks still applies
$no_licks && mapfile -t ALL_BEHAVIORS < <(printf '%s\n' "${ALL_BEHAVIORS[@]}" | grep -vx licks)
if [[ ${#mm_views[@]} -gt 0 ]]; then   # camera subset: a camera's whisker behavior goes with it (left-whisker = left camera)
  [[ -n "$mm_source" && "$mm_source" != resnet* ]] || { echo "--mm_views needs --mm_keypoints sparse|dense|newkps (or a + join of them)." >&2; exit 1; }
  for v in "${mm_views[@]}"; do [[ "$v" == left || "$v" == right ]] || { echo "--mm_views takes left and/or right (got $v)." >&2; exit 1; }; done
  for v in left right; do
    [[ " ${mm_views[*]} " == *" $v "* ]] || { mapfile -t ALL_BEHAVIORS < <(printf '%s\n' "${ALL_BEHAVIORS[@]}" | grep -vx "$v-whisker"); echo "[train] --mm_views ${mm_views[*]}: dropping $v-whisker and every $v-camera keypoint stream" >&2; }
  done
fi
# Behavior/video input set (+ cheese3d keypoints when --cheese3d).
BV=("${ALL_BEHAVIORS[@]}" "${ALL_VIDEO_VIEWS[@]}")
$no_video && BV=("${ALL_BEHAVIORS[@]}")   # before the litpose streams are appended: only video is dropped
$use_cheese3d && BV+=("${ALL_KEYPOINTS[@]}")
if [[ -n "$mm_source" ]]; then
  # Mighty Mouse paper: behaviors + that source's keypoints, NO video, none of the pose2visual / IBL paw+nose streams (resnet: behaviors + ResNet video latents, no keypoints).
  if $use_litpose || $use_kp_pos || $use_kp_conf || $use_kp_gate || $use_legacy || $use_cheese3d; then
    echo "--mm_keypoints replaces the Lightning Pose / cheese3d keypoint flags; do not combine them." >&2; exit 1
  fi
  BV=("${ALL_BEHAVIORS[@]}")
  if [[ "$mm_source" == pixels || "$mm_source" == pixelsonly ]]; then
    # Direct pixels-to-spikes CNN (--arch cnn): raw grayscale frames of each camera (video/frames/processed, keypoints/align_frames.sh),
    # NO keypoints and NO video latents.  pixels = behaviors + frames; pixelsonly = frames only (the paper's input).
    [[ "$mm_source" == pixelsonly ]] && BV=()
    pv=(left right); [[ ${#mm_views[@]} -gt 0 ]] && pv=("${mm_views[@]}")
    for v in "${pv[@]}"; do BV+=("pixels_$v"); done
    [[ ${#mm_feat[@]} -gt 0 ]] && echo "[train] note: --mm_feat is ignored for --mm_keypoints $mm_source (no keypoint streams)" >&2
  elif [[ "$mm_source" == none ]]; then
    # Behaviors only: no keypoints, no video (Allen VBN arms A and B).  Same vocab dir handling as the other --mm_keypoints values.
    [[ ${#mm_feat[@]} -gt 0 ]] && echo "[train] note: --mm_feat is ignored for --mm_keypoints none (no keypoint streams)" >&2
  elif [[ "$mm_source" == resnet ]]; then
    # ResNet-AE video latents instead of keypoints: behaviors + video_latents_{left,right} (video/latents/processed, align_resnet_latents.sh).
    [[ ${#mm_feat[@]} -gt 0 ]] && echo "[train] note: --mm_feat is ignored for --mm_keypoints resnet (no keypoint streams)" >&2
    BV+=("${ALL_VIDEO_VIEWS[@]}")
  else
    [[ ${#mm_feat[@]} -eq 0 ]] && mm_feat=(speed pos tongue)
    mm_out=$(PYTHONPATH="$HOME_DIR" python "$HOME_DIR/scripts/mm_streams.py" --tag train --source "$mm_source" --feat "${mm_feat[@]}" ${mm_views[@]:+--views "${mm_views[@]}"}) || exit 1
    mapfile -t mm_streams <<< "$mm_out"
    BV+=("${mm_streams[@]}")
    $mm_video && BV+=("${ALL_VIDEO_VIEWS[@]}")   # keypoints + ResNet-AE latents in one model
  fi
  if $mm_video && [[ "$mm_source" == resnet ]]; then
    echo "--mm_video is for --mm_keypoints sparse|dense (resnet already feeds the video latents)." >&2; exit 1
  fi
  # This paper keeps its own regions/subjects/sessions vocab (the repo's txt files list other sessions).
  export BRAINWIDE_VOCAB_DIR="${BRAINWIDE_VOCAB_DIR:-${BRAINWIDE_DATA:-/work/hdd/bfsx/$(whoami)/brainwide}/vocab}"
elif $mm_video; then
  echo "--mm_video needs --mm_keypoints sparse|dense." >&2; exit 1
fi
if [[ -z "$mm_source" && "$mode" != cross?region ]] && ! [[ ${#streams[@]} -gt 0 && ${#input_mods[@]} -gt 0 ]]; then
  lp_flags=(--tag train)
  $use_legacy  && lp_flags+=(--legacy)
  $use_litpose && lp_flags+=(--dense_keypoints)
  $use_kp_pos  && lp_flags+=(--kp_pos)
  $use_kp_conf && lp_flags+=(--kp_conf)
  $use_kp_gate && lp_flags+=(--kp_gate)
  lp_out=$(PYTHONPATH="$HOME_DIR" python "$HOME_DIR/scripts/litpose_streams.py" "${lp_flags[@]}") || exit 1
  mapfile -t lp_streams <<< "$lp_out"
  BV+=("${lp_streams[@]}")
fi
# Reconstructed on-screen stimulus (wheel + trial events -> azimuth / contrast), appended LAST so the
# stream order of every other arm is unchanged.  Structural at eval: must match how the model was trained.
$use_stim_pos && BV+=(stim-pos)
$use_stim_contrast && BV+=(stim-contrast)

# --arch tcn: the ported TCN reference architecture (configs/model/tcn.yaml).
# Encoding only — upstream has no cross-region path — so reject the other modes
# loudly instead of training something that silently isn't the baseline.
if [[ "$arch" == "tcn" ]]; then
  $model_preset_explicit || model_preset="tcn"
  if [[ "$mode" == "all" || "$mode" == "cross_region" || "$mode" == "cross-region" ]]; then
    echo "--arch tcn is encoding-only (no cross-region path); use --mode encoding." >&2
    exit 1
  fi
  [[ -z "$mode" ]] && mode="encoding"
elif [[ "$arch" == "rrr" ]]; then
  # --arch rrr: pose2visual's reduced-rank regression (configs/model/rrr.yaml); encoding only.
  $model_preset_explicit || model_preset="rrr"
  if [[ "$mode" == "all" || "$mode" == "cross_region" || "$mode" == "cross-region" ]]; then
    echo "--arch rrr is encoding-only (no cross-region path); use --mode encoding." >&2
    exit 1
  fi
  [[ -z "$mode" ]] && mode="encoding"
elif [[ "$arch" == "cnn" ]]; then
  # --arch cnn: Wang et al.'s direct pixels-to-spikes CNN (configs/model/cnn.yaml); encoding only, like the TCN.
  $model_preset_explicit || model_preset="cnn"
  if [[ "$mode" == "all" || "$mode" == "cross_region" || "$mode" == "cross-region" ]]; then
    echo "--arch cnn is encoding-only (no cross-region path); use --mode encoding." >&2
    exit 1
  fi
  [[ -z "$mode" ]] && mode="encoding"
elif [[ -n "$arch" && "$arch" != "transformer" ]]; then
  echo "unknown --arch: $arch (supported: transformer, tcn, rrr, cnn)" >&2; exit 1
fi

# Add a Hydra override only if the user didn't already pass that key (avoids a
# duplicate-key error when e.g. --mode all and model.region_target_max=3 are both given).
has_override() { local k="$1"; for a in "${extra_args[@]}"; do [[ "$a" == "$k="* ]] && return 0; done; return 1; }

case "$mode" in
  "") ;;  # no named mode; use --streams / --input_mods / config as given
  encoding)
    # behavior/video -> all regions; cross-region MAE OFF.
    [[ ${#streams[@]} -eq 0 ]]    && streams=(spikes "${BV[@]}")
    [[ ${#input_mods[@]} -eq 0 ]] && input_mods=("${BV[@]}")
    has_override model.region_target_max || extra_args+=("model.region_target_max=0")
    ;;
  cross_region|cross-region)
    # OTHER regions' spikes -> held-out region; NO behavior/video.  Spikes-only
    # streams => no behavior/video embedders are built, so none are ever fed.
    $use_cheese3d && echo "[train] note: --cheese3d ignored in cross_region mode (no behavior/video fed)" >&2
    $use_litpose  && echo "[train] note: --dense_keypoints ignored in cross_region mode (no behavior/video fed)" >&2
    { $use_kp_pos || $use_kp_conf || $use_kp_gate; } && echo "[train] note: --kp_pos/--kp_conf/--kp_gate ignored in cross_region mode (no behavior/video fed)" >&2
    [[ ${#streams[@]} -eq 0 ]]    && streams=(spikes)
    has_override model.region_target_max || extra_args+=("model.region_target_max=4")
    ;;
  all)
    # behavior/video + OTHER regions' spikes -> held-out region; cross-region MAE ON.
    [[ ${#streams[@]} -eq 0 ]]    && streams=(spikes "${BV[@]}")
    [[ ${#input_mods[@]} -eq 0 ]] && input_mods=("${BV[@]}")
    has_override model.region_target_max || extra_args+=("model.region_target_max=4")
    ;;
  *) echo "unknown --mode: $mode (supported: encoding, cross_region, all)" >&2; exit 1 ;;
esac

# --lfp: per-probe LFP voltage (lfp/processed/{split}_<eid>.h5, extract_lfp.sh) as
# extra INPUT streams, in any mode — LFP is not behavior/video, so it rides along
# with cross_region too.  Appended after --mode so the mode's defaults stay intact.
if $use_lfp; then
  for m in "${ALL_LFP[@]}"; do
    [[ " ${streams[*]} " == *" $m "* ]] || streams+=("$m")
    [[ ${#input_mods[@]} -gt 0 && " ${input_mods[*]} " != *" $m "* ]] && input_mods+=("$m")
  done
fi

# Training objective.  "mse" is the DEFAULT for BOTH the transformer
# (configs/model/{multi,single}_session.yaml) and the TCN (configs/model/tcn.yaml),
# so the two are method-comparable with no flag at all.  It regresses the
# Gaussian-smoothed, per-neuron z-scored target and de-standardizes back to a rate
# for BPS; its per-neuron mean-rate offset and low-passed target are the two things
# the Poisson path lacks.
#
# objective / input_norm / zero_init_readout FLIP AS A SET — comparing objectives
# means comparing the whole preprocessing, and the off-diagonal combinations are
# actively wrong (see src/config.py): "mse" without zero_init_readout forfeits the
# start-at-the-null-model benefit, and zero_init_readout under "poisson" puts the
# untrained head at rate = 1 spike/bin vs a true ~0.05.  So apply the whole bundle
# in BOTH directions, never just the objective.  An explicit `model.X=` override on
# the command line always wins.
apply_objective_bundle() {
  local obj="$1" norm zero
  case "$obj" in
    mse)     norm=true;  zero=true  ;;
    poisson) norm=false; zero=false ;;
    *) echo "unknown --objective: $obj (supported: mse, poisson)" >&2; exit 1 ;;
  esac
  has_override model.objective   || extra_args+=("model.objective=${obj}")
  has_override model.input_norm  || extra_args+=("model.input_norm=${norm}")
  has_override model.region_tokenizer.zero_init_readout \
    || extra_args+=("model.region_tokenizer.zero_init_readout=${zero}")
}

# For --arch tcn this sets the TCN's own switch (model.tcn.*) instead.
if [[ -n "$objective" ]]; then
  if [[ "$arch" == "cnn" ]]; then
    has_override model.cnn.objective || extra_args+=("model.cnn.objective=${objective}")
  elif [[ "$arch" == "tcn" ]]; then
    has_override model.tcn.objective || extra_args+=("model.tcn.objective=${objective}")
  elif [[ "$arch" == "rrr" ]]; then
    [[ "$objective" == "mse" ]] || { echo "--arch rrr only supports --objective mse (it is linear in z-space)." >&2; exit 1; }
  else
    apply_objective_bundle "$objective"
  fi
fi

# Global spatial readout (opt-in).  Supports all three modes: encoding
# (behavior/video only), cross_region (other neurons' spikes only, via
# GlobalSpikeTokenizer), and all (both).
if $spatial_field; then
  has_override model.use_spatial_field || extra_args+=("model.use_spatial_field=true")
  # objective="mse" IS supported here (the spatial readout keeps regions as eval
  # buckets, which is all the per-(session, region) target stats need), so the
  # default bundle applies unchanged — no pinning.
  #
  # --- spatial-only defaults (an explicit override always wins) --------------
  # These are set HERE, not in the presets, so the per-region path stays
  # byte-identical: region_tokenizer.{hidden_dim,num_ctx_tokens,...} are shared
  # config keys that both readouts read.
  #
  # signature_source = calibration (was calibration_merfish_ephys, 2026-08-09 ->
  # reverted 2026-08-16).  merfish/ephys are location-POOLED — byte-identical for
  # co-located site-mates — and they already enter the model through `gs`, which
  # IS the merfish⊕ephys atlas interpolation and is the locate arm's query.  Putting
  # them in the identify query too meant 2 of that arm's 3 branches could not
  # separate site-mates, i.e. the one channel that exists to break co-location ties
  # was mostly fed location.  Keeping identity purely per-neuron restores the
  # design's locate/identify split (and matches the other TF arms, removing a
  # confound from the cmp6 comparison).
  has_override model.region_tokenizer.signature_source \
    || extra_args+=("model.region_tokenizer.signature_source=calibration")
  # num_ctx_tokens (16), locate_layers (2) and identify_layers (2) are NOT set here
  # — they are read only by GlobalSpikeReadout, so they are inert on the per-region
  # path and live in configs/model/{multi,single}_session.yaml as the defaults.
  # One source of truth, and eval.sh picks them up from the same preset for free.
  #
  # hidden_dim CANNOT go there: RegionSpikeEmbedding reads the same key, so a preset
  # bump would silently resize the per-region readout too.  Readout capacity is the
  # design's main deficit (measured on the cmp6 checkpoints: 1.04M shared spatial
  # readout params against 80.8M across 19 per-region encoders+detokenizers), so
  # width goes up here, per run.
  has_override model.region_tokenizer.hidden_dim \
    || extra_args+=("model.region_tokenizer.hidden_dim=192")
  # MEMORY ONLY — the recipe is unchanged (effective batch is still
  # train_batch_size x grad_accum_step x world_size = 64 x world_size, same LR).
  # The readout's cross-attention materializes (B*T, N_t, 4*hidden_dim) inside a
  # single layer, which gradient checkpointing cannot shrink (it only avoids
  # STORING across layers).  At per-device 32, T=60 and N_t~1100 target neurons
  # that is a 3.3 GB bf16 tensor — and its fp32 LayerNorm — which OOMs a 40 GB A40
  # the moment hidden_dim goes past 128 (measured: job 21208551 died in
  # GlobalSpikeDetokenizer.forward's locate arm).  16 x 4 halves B and fits.
  has_override trainer.data.train_batch_size \
    || extra_args+=("trainer.data.train_batch_size=16")
  has_override trainer.grad_accum_step \
    || extra_args+=("trainer.grad_accum_step=4")
  # aux_parcel_mean is deliberately NOT set here — it stays at the ModelConfig
  # default of 0 (OFF).  It used to default to 1.0, on the argument that
  # log_rate = mu_loc + delta is unidentified without something pinning mu_loc to
  # the location baseline.  Measured on 0841d188 (1 session, encoding, matched at
  # step 2500): aux=0 -> val mean BPS 0.1606, aux=1.0 -> 0.1370, vs 0.1292 for the
  # earlier mis-specified aux target.  Identifiability is not worth the gradient it
  # costs — the aux is as large as the main loss and delta absorbing the baseline is
  # apparently harmless.  Pass model.aux_parcel_mean=1.0 to put it back.
fi

base_path="${BRAINWIDE_DATA:-/work/hdd/bfsx/$(whoami)/brainwide}"

# Session selection.  --sessions overrides the single --session_id default:
#   one token  -> a single eid OR the "all" sentinel (every preprocessed session)
#   many tokens-> a Hydra list session_id=[e1,e2,...]
if [[ ${#sessions[@]} -eq 1 ]]; then
  session_arg="session_id=${sessions[0]}"
elif [[ ${#sessions[@]} -gt 1 ]]; then
  session_arg="session_id=[$(IFS=, ; echo "${sessions[*]}")]"
else
  session_arg="session_id=${session_id}"
fi

# data_streams defaults:
#   - if --streams given, use them
#   - else if input/target mods given, union them
#   - else just spikes
if [[ ${#streams[@]} -gt 0 ]]; then
  streams_str=$(IFS=, ; echo "${streams[*]}")
elif [[ ${#input_mods[@]} -gt 0 || ${#target_mods[@]} -gt 0 ]]; then
  streams_str=$(echo "${input_mods[@]} ${target_mods[@]}" | tr ' ' '\n' | sort -u | paste -sd,)
else
  streams_str="spikes"
fi

hydra_args=(
  "model=${model_preset}"
  "$session_arg"
  "data_path=${base_path}"
  "log_path=${base_path}/logs"
  "checkpoint_base=${base_path}"
  "data_streams=[${streams_str}]"
)
[[ ${#input_mods[@]} -gt 0 ]]  && { IFS=','; hydra_args+=("input_mods=[${input_mods[*]}]");  unset IFS; }
[[ ${#target_mods[@]} -gt 0 ]] && { IFS=','; hydra_args+=("target_mods=[${target_mods[*]}]"); unset IFS; }
[[ -n "$run_name" ]]           && hydra_args+=("run_name=${run_name}")

cd $HOME_DIR

entry="${TRAIN_ENTRY:-src/train.py}"
num_gpus="${SLURM_GPUS_ON_NODE:-1}"
if [[ "$num_gpus" -gt 1 ]]; then
  export MASTER_ADDR="$(scontrol show hostname "$SLURM_NODELIST" | awk 'NR==1{print;exit}')"
  export MASTER_PORT="${MASTER_PORT:-29500}"
  accelerate launch --num_processes "$num_gpus" --num_machines 1 --machine_rank 0 \
    "$entry" "${hydra_args[@]}" "${extra_args[@]}"
else
  python "$entry" "${hydra_args[@]}" "${extra_args[@]}"
fi
