#!/bin/bash
#SBATCH --account=bfsx-delta-gpu
#SBATCH --partition=gpuA40x4,gpuA100x4,gpuA100x8,gpuA40x4-preempt,gpuA100x4-preempt
#SBATCH --job-name="eval"
#SBATCH --output="eval.%j.out"
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=100000
#SBATCH --time 0-00:20:00
#SBATCH --export=ALL

# Default (--mode encoding): evaluate ALL behavior/video -> ALL regions (per-region
# BPS), matching `train.sh --mode encoding`.
#
# Usage:
#   sbatch eval.sh --checkpoint_path PATH/best                                         # behavior/video -> all regions (default)
#   sbatch eval.sh --checkpoint_path PATH/best --mode cross_region                      # other regions' spikes -> held-out region
#   sbatch eval.sh --checkpoint_path PATH/best --mode all                               # behavior/video + other regions -> held-out region
#   sbatch eval.sh --checkpoint_path PATH/best --mode all --cheese3d                    # ...also feed cheese3d facial keypoints
#   sbatch eval.sh --checkpoint_path PATH/best --mode all --dense_keypoints             # REQUIRED for a --dense_keypoints (--litpose) checkpoint
#   sbatch eval.sh --checkpoint_path PATH/best --dense_keypoints --kp_pos --kp_conf    # REQUIRED for a --kp_pos / --kp_conf checkpoint (same flags as training)
#   sbatch eval.sh --checkpoint_path PATH/best --dense_keypoints --kp_gate [--kp_conf] # REQUIRED for a --kp_gate checkpoint (same flags as training)
#   sbatch eval.sh --checkpoint_path PATH/best --mode encoding --lfp                    # REQUIRED for a --lfp checkpoint
#   sbatch eval.sh --checkpoint_path PATH/best --mode cross_region --lfp_region --no_spike_context --lfp_exclude 200
#        # same flags as training; --lfp_exclude can also be flipped at eval to probe an include-trained model
#   sbatch eval.sh --checkpoint_path PATH/best --input_mods wheel video_latents_left   # feed only this subset
#   sbatch eval.sh --checkpoint_path PATH/best --target_mods VISa                      # only score VISa
#   sbatch eval.sh --checkpoint_path PATH/best save_plot=true max_plot_neurons=50      # single-neuron viz
#   sbatch eval.sh --checkpoint_path PATH/best --streams spikes wheel choice           # custom trained stream set
#   sbatch eval.sh --checkpoint_path PATH/best --sessions all                          # eval every preprocessed test session
#   sbatch eval.sh --checkpoint_path PATH/best --sessions <eid1> <eid2>                # eval a specific set of sessions
#   sbatch eval.sh --checkpoint_path PATH/best --model single_session --mode all      # small-trunk preset (model_dim/depth MUST match training)
#   sbatch eval.sh --checkpoint_path PATH/best --signature calibration_merfish_ephys   # neuron signature (MUST match training)
#   sbatch eval.sh --checkpoint_path PATH/best --spatial_field                         # REQUIRED for a checkpoint trained with --spatial_field
#   sbatch eval.sh --checkpoint_path PATH/best --arch tcn --mode encoding --sessions all  # ported TCN baseline (encoding only)
#   sbatch eval.sh --checkpoint_path PATH/best --arch rrr --mode encoding --sessions all  # reduced-rank regression (encoding only)
#   sbatch eval.sh --checkpoint_path PATH/best                                          # objective=mse is the DEFAULT since 2026-08-08
#   sbatch eval.sh --checkpoint_path PATH/best --objective poisson                      # REQUIRED for any pre-2026-08-08 checkpoint (MUST match training)
#
# --sessions: one or more eids, or "all" (every session with a processed test_<eid>.h5).
#   Each session is scored on its own neuron layout; results land under
#   <ckpt>/results/in_<tag>/<eid>/ with a cross-session summary.json alongside.
#
# --model / --signature: pin the model-config preset (single_session | multi_session)
#   and neuron-signature source (any '_'-joined subset of
#   {calibration, merfish, ephys, waveform, stats}, e.g. calibration_merfish_ephys or
#   calibration_waveform) the checkpoint was TRAINED with.  Both load via
#   strict=False, so a mismatch is silent — wrong-width/depth or a missing
#   signature module just drops weights or random-inits them, no error.  eval.py
#   now prints signature_source and warns on any dropped/random-init keys.
#
# --mode picks what the model uses to predict a region (sets --streams + eval_mode).
#   Eval a checkpoint in the SAME mode it was trained with:
#   encoding     = behavior/video ONLY -> all regions (eval_mode=encoding).
#   cross_region = OTHER regions' spikes ONLY, leave-one-region-out, no behavior/
#                  video (eval_mode=cross_region; streams = spikes only).
#   all          = behavior/video + OTHER regions' spikes, leave-one-region-out
#                  (eval_mode=cross_region; streams = spikes + behavior/video).
# --cheese3d  = add the cheese3d facial-keypoint streams to the behavior/video set
#   (encoding / all modes; ignored in cross_region).  The plain set omits them, so
#   a keypoint-trained model would otherwise never be fed its keypoints.
# Lightning Pose wrist / nose-pad speeds are in the DEFAULT set (they replaced paw / nose);
#   a checkpoint trained BEFORE that needs --legacy_behaviors
# --input_mods  = behavior/video to feed (empty = all the checkpoint has embedders
#   for). --target_mods = regions to score (empty = all). Extra args -> Hydra overrides.
#
# ROWS (the h5s hold inter-trial/ITI windows since 2026-08-17):
#   eval_rows=trial (DEFAULT) scores only the stimulus-locked windows, which is what
#     every pre-ITI table reports.  eval_rows=all / non_trial score the other row
#     sets and write to <ckpt>/results/in_<tag>_rows-<value>/ so they cannot
#     overwrite trial-only numbers.  BPS derives its null from the mean rate of the
#     rows it is given, so the three are scored against different nulls and are not
#     interchangeable.
#   trainer.data.non_trial_ratio MUST match training when it was non-default: the
#     per-session input-normalization stats are non-persistent buffers that eval
#     RECOMPUTES from the train split at this mix, so a mismatch silently z-scores
#     the inputs differently than training did (same class of trap as --objective).

. ~/.bashrc
conda activate "${CONDA_ENV:-brainwide}"

# Override per user: sbatch --export=ALL,HOME_DIR=<repo>,BRAINWIDE_DATA=<data root>,CONDA_ENV=<env>
# (the account is also yzhang39's: pass `sbatch --account=<yours>` to run under another).
HOME_DIR="${HOME_DIR:-/u/yzhang39/brainwide}"
# Run the code of THIS repo even when the conda env has an editable install of another checkout (`src.*` would resolve there).
export PYTHONPATH="$HOME_DIR${PYTHONPATH:+:$PYTHONPATH}"

session_id="4b00df29-3769-43be-bb40-128b1cba6d35"
sessions=()          # --sessions <eid...> | --sessions all  (multi-session eval)
checkpoint_path="none"
mode="encoding"
arch=""              # --arch tcn|rrr: ported TCN / reduced-rank-regression baselines (encoding only)
# Empty = configs/config.yaml's default (multi_session), which is also train.sh's
# default — keep the two in sync or eval rebuilds a different architecture.
model_preset=""      # --model single_session: pin the preset the checkpoint was trained with
signature=""         # --signature <src>: neuron-signature source (must match training)
objective=""         # --objective mse: training objective (must match training)
spatial_field=false  # --spatial_field: global locate→identify readout (must match training)
use_cheese3d=false   # --cheese3d: add the keypoint streams to the behavior/video set
use_litpose=false    # --dense_keypoints (alias --litpose): ALSO feed the extra Lightning Pose streams (digits/eye/ear/mouth/tongue)
use_kp_pos=false     # --kp_pos: ALSO feed each selected Lightning Pose group's keypoint POSITIONS (x, y; needs align_litpose.sh extras=1)
use_kp_conf=false    # --kp_conf: ALSO feed each selected group's per-keypoint LIKELIHOOD, RAW in [0,1] (bypasses input_norm; needs align_litpose.sh extras=1)
use_kp_gate=false    # --kp_gate: REPLACE each group's speed stream with the confidence-gated [c*x, c*y, min(c_prev,c)*speed] stream (needs align_litpose.sh extras=1)
use_legacy=false     # --legacy_behaviors: feed IBL left/right-paw + left/right-nose INSTEAD of the Lightning Pose wrist/nose-pad speeds
mm_source=""         # --mm_keypoints sparse|dense|resnet|resnetpre (resnetpre = resnet fed from the preprocessed-video latents, video/latents_preprocessed): Mighty Mouse paper keypoints (sparse=IBL Lightning Pose lp, dense=mm) replace the pose2visual/IBL paw+nose set and imply no video; resnet = NO keypoints, behaviors + the ResNet-AE video_latents_{left,right}
mm_feat=()           # --mm_feat speed|pos|conf|tongue ...: which keypoint features to feed (default: speed pos tongue; tongue = one visible/invisible flag per camera)
mm_video=false       # --mm_video: with --mm_keypoints sparse|dense, ALSO feed the ResNet-AE video_latents_{left,right} (must match training)
mm_views=()          # --mm_views left [right ...]: keep only these cameras (any slot name of the layout json): the keypoint streams AND the <view>-whisker behavior of the dropped camera (default: both; must match training)
no_video=false       # --no_video: drop the video_latents_{left,right} streams (must match training)
no_licks=false       # --no_licks: drop ONE's `licks` behavior (must match training)
use_lfp=false        # --lfp: add the per-probe LFP voltage streams (any mode)
use_stim_pos=false    # --stim_pos: ALSO feed the reconstructed on-screen stimulus azimuth + on flag (stim-pos; needs scripts/data/align_stim.sh)
use_stim_contrast=false # --stim_contrast: ALSO feed contrastLeft / contrastRight (stim-contrast; needs scripts/data/align_stim.sh); --stim = both
input_mods=()
target_mods=()
streams=()
behaviors=()         # --behaviors a b c: REPLACE the IBL behavior list below (must match training)
extra_args=()

# Full behavior/video stream set (must match how the model was trained).
ALL_BEHAVIORS=(block choice reward wheel licks left-whisker right-whisker)
ALL_VIDEO_VIEWS=(video_latents_left video_latents_right)
ALL_LFP=(lfp_voltage_probe0 lfp_voltage_probe1)   # --lfp (one stream per probe, constants.LFP_MODS)
# Cheese3D facial-keypoint streams (one per kept keypoint; must match
# constants.KEYPOINT_MODS — 13 left + 9 right).  Folded into the behavior/video set
# only with --cheese3d.
ALL_KEYPOINTS=(center-lowerlip center-nose-bottom center-nose-top center-pad-center left-upperlip left-eye-front left-eye-top left-eye-back left-eye-bottom left-ear-base left-ear-bottom left-pad-top left-pad-side right-upperlip right-eye-front right-eye-top right-eye-back right-eye-bottom right-ear-base right-ear-bottom right-pad-top right-pad-side)

while [[ $# -gt 0 ]]; do
  case "$1" in
    --arch)            arch="$2";            shift 2 ;;
    --session_id)      session_id="$2";      shift 2 ;;
    --sessions)        shift; while [[ $# -gt 0 && "$1" != --* && "$1" != *=* ]]; do sessions+=("$1"); shift; done ;;
    --checkpoint_path) checkpoint_path="$2"; shift 2 ;;
    --mode)            mode="$2";            shift 2 ;;
    --model)           model_preset="$2";    shift 2 ;;
    --signature)       signature="$2";       shift 2 ;;
    --objective)       objective="$2";       shift 2 ;;
    --spatial_field)   spatial_field=true;   shift ;;
    --cheese3d)        use_cheese3d=true;    shift ;;
    --dense_keypoints|--litpose) use_litpose=true; shift ;;
    --kp_pos)                   use_kp_pos=true;     shift ;;
    --kp_conf)                  use_kp_conf=true;    shift ;;
    --kp_gate)                  use_kp_gate=true;    shift ;;
    --legacy_behaviors)         use_legacy=true;     shift ;;
    --mm_keypoints)             mm_source="$2"; shift 2 ;;
    --mm_feat)     shift; while [[ $# -gt 0 && "$1" != --* && "$1" != *=* ]]; do mm_feat+=("$1"); shift; done ;;
    --mm_views)    shift; while [[ $# -gt 0 && "$1" != --* && "$1" != *=* ]]; do mm_views+=("$1"); shift; done ;;
    --mm_video)                 mm_video=true;       shift ;;
    --no_video)                 no_video=true;       shift ;;
    --no_licks)                 no_licks=true;       shift ;;
    --behaviors)   shift; while [[ $# -gt 0 && "$1" != --* && "$1" != *=* ]]; do behaviors+=("$1"); shift; done ;;
    --stim)        use_stim_pos=true; use_stim_contrast=true; shift ;;
    --stim_pos)    use_stim_pos=true; shift ;;
    --stim_contrast) use_stim_contrast=true; shift ;;
    --lfp)             use_lfp=true;         shift ;;
    --lfp_region)      use_lfp=true; extra_args+=("model.lfp_tokens=region"); shift ;;
    --lfp_exclude)     extra_args+=("model.lfp_exclude_target=true" "model.lfp_exclude_buffer_um=$2"); shift 2 ;;
    --no_spike_context) extra_args+=("model.spike_context=false"); shift ;;
    --input_mods)  shift; while [[ $# -gt 0 && "$1" != --* && "$1" != *=* ]]; do input_mods+=("$1");  shift; done ;;
    --target_mods) shift; while [[ $# -gt 0 && "$1" != --* && "$1" != *=* ]]; do target_mods+=("$1"); shift; done ;;
    --streams)     shift; while [[ $# -gt 0 && "$1" != --* && "$1" != *=* ]]; do streams+=("$1");     shift; done ;;
    *)             extra_args+=("$1"); shift ;;
  esac
done

base_path="${BRAINWIDE_DATA:-/work/hdd/bfsx/$(whoami)/brainwide}"

# --arch tcn: the ported TCN reference architecture.  Encoding only, so refuse the
# cross-region modes rather than letting forward() raise mid-eval.
if [[ "$arch" == "tcn" ]]; then
  [[ -z "$model_preset" ]] && model_preset="tcn"
  if [[ "$mode" != "encoding" ]]; then
    echo "--arch tcn is encoding-only (no cross-region path); use --mode encoding." >&2
    exit 1
  fi
elif [[ "$arch" == "rrr" ]]; then
  # --arch rrr: reduced-rank regression; encoding only, like the TCN.
  [[ -z "$model_preset" ]] && model_preset="rrr"
  if [[ "$mode" != "encoding" ]]; then
    echo "--arch rrr is encoding-only (no cross-region path); use --mode encoding." >&2
    exit 1
  fi
elif [[ "$arch" == "cnn" ]]; then
  # --arch cnn: Wang et al.'s direct pixels-to-spikes CNN (configs/model/cnn.yaml); encoding only, like the TCN.
  [[ -z "$model_preset" ]] && model_preset="cnn"
  if [[ "$mode" == "all" || "$mode" == "cross_region" || "$mode" == "cross-region" ]]; then
    echo "--arch cnn is encoding-only (no cross-region path); use --mode encoding." >&2
    exit 1
  fi
elif [[ -n "$arch" && "$arch" != "transformer" ]]; then
  echo "unknown --arch: $arch (supported: transformer, tcn, rrr, cnn)" >&2; exit 1
fi

# --mm_keypoints resnetpre = the `resnet` arm (same streams) fed from the latents of the AE run over the PREPROCESSED videos
# (video/latents_preprocessed/); must match training. Every `== resnet` branch below applies as is.
if [[ "$mm_source" == resnetpre ]]; then mm_source=resnet; export BRAINWIDE_LATENTS_DIR=latents_preprocessed; echo "[eval] resnetpre: video latents from video/$BRAINWIDE_LATENTS_DIR"; fi
if [[ "$mm_source" == resnet75 || "$mm_source" == resnetpre75 ]]; then
  [[ "$mm_source" == resnet75 ]] && export BRAINWIDE_LATENTS_DIR=latents75 || export BRAINWIDE_LATENTS_DIR=latents75_preprocessed
  export BRAINWIDE_LATENT_DIM=75; mm_source=resnet
  echo "[eval] 75-latent ResNet arm: video latents from video/$BRAINWIDE_LATENTS_DIR (width $BRAINWIDE_LATENT_DIM)"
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
  # Any camera slot name in the layout json is accepted (mm_streams.py rejects an unknown one); the <view>-whisker coupling below exists only for left / right (IBL).
  for v in left right; do
    [[ " ${mm_views[*]} " == *" $v "* ]] || { mapfile -t ALL_BEHAVIORS < <(printf '%s\n' "${ALL_BEHAVIORS[@]}" | grep -vx "$v-whisker"); echo "[eval] --mm_views ${mm_views[*]}: dropping $v-whisker and every $v-camera keypoint stream" >&2; }
  done
fi
# Behavior/video stream set (+ cheese3d keypoints when --cheese3d).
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
    [[ ${#mm_feat[@]} -gt 0 ]] && echo "[eval] note: --mm_feat is ignored for --mm_keypoints $mm_source (no keypoint streams)" >&2
  elif [[ "$mm_source" == none ]]; then
    # Behaviors only: no keypoints, no video (Allen VBN arms A and B).  Must match training.
    [[ ${#mm_feat[@]} -gt 0 ]] && echo "[eval] note: --mm_feat is ignored for --mm_keypoints none (no keypoint streams)" >&2
  elif [[ "$mm_source" == resnet ]]; then
    # ResNet-AE video latents instead of keypoints: behaviors + video_latents_{left,right} (video/latents/processed, align_resnet_latents.sh).
    [[ ${#mm_feat[@]} -gt 0 ]] && echo "[eval] note: --mm_feat is ignored for --mm_keypoints resnet (no keypoint streams)" >&2
    BV+=("${ALL_VIDEO_VIEWS[@]}")
  else
    [[ ${#mm_feat[@]} -eq 0 ]] && mm_feat=(speed pos tongue)
    mm_out=$(PYTHONPATH="$HOME_DIR" python "$HOME_DIR/scripts/mm_streams.py" --tag eval --source "$mm_source" --feat "${mm_feat[@]}" ${mm_views[@]:+--views "${mm_views[@]}"}) || exit 1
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
# Lightning Pose speeds replace the IBL paw / nose behaviors. 
if [[ -z "$mm_source" && "$mode" != cross?region ]] && ! [[ ${#streams[@]} -gt 0 && ${#input_mods[@]} -gt 0 ]]; then
  lp_flags=(--tag eval)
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

# Add a Hydra override only if the user didn't already pass that key.
has_override() { local k="$1"; for a in "${extra_args[@]}"; do [[ "$a" == "$k="* ]] && return 0; done; return 1; }

# --mode fills --streams (unless given explicitly) and selects eval_mode:
#   encoding     -> behavior/video only -> all regions.
#   cross_region -> other regions' spikes only (no behavior/video), leave-one-out.
#   all          -> behavior/video + other regions' spikes, leave-one-out.
eval_mode=""
case "$mode" in
  encoding)
    [[ ${#streams[@]} -eq 0 ]] && streams=(spikes "${BV[@]}")
    eval_mode="encoding"
    # Mirror train.sh: the preset ships region_target_max=4, so without this the
    # model is BUILT differently than the encoding checkpoint was trained (inert
    # for eval_recon today, but it is exactly the kind of silent divergence
    # run_config.json now reports).
    has_override model.region_target_max || extra_args+=("model.region_target_max=0")
    ;;
  cross_region|cross-region)
    $use_cheese3d && echo "[eval] note: --cheese3d ignored in cross_region mode (no behavior/video fed)" >&2
    $use_litpose  && echo "[eval] note: --dense_keypoints ignored in cross_region mode (no behavior/video fed)" >&2
    { $use_kp_pos || $use_kp_conf || $use_kp_gate; } && echo "[eval] note: --kp_pos/--kp_conf/--kp_gate ignored in cross_region mode (no behavior/video fed)" >&2
    [[ ${#streams[@]} -eq 0 ]] && streams=(spikes)
    eval_mode="cross_region"
    ;;
  all)
    [[ ${#streams[@]} -eq 0 ]] && streams=(spikes "${BV[@]}")
    eval_mode="cross_region"
    ;;
  *) echo "unknown --mode: $mode (supported: encoding, cross_region, all)" >&2; exit 1 ;;
esac
# --lfp: REQUIRED for a checkpoint trained with --lfp — without it no LFP embedder
# is built and its weights are dropped as unexpected keys (strict=False).
if $use_lfp; then
  for m in "${ALL_LFP[@]}"; do
    [[ " ${streams[*]} " == *" $m "* ]] || streams+=("$m")
    [[ ${#input_mods[@]} -gt 0 && " ${input_mods[*]} " != *" $m "* ]] && input_mods+=("$m")
  done
fi
streams_str=$(IFS=, ; echo "${streams[*]}")

# Session selection (mirrors train.sh): --sessions overrides --session_id.
#   one token -> single eid or the "all" sentinel; many -> session_id=[e1,e2,...].
if [[ ${#sessions[@]} -eq 1 ]]; then
  session_arg="session_id=${sessions[0]}"
elif [[ ${#sessions[@]} -gt 1 ]]; then
  session_arg="session_id=[$(IFS=, ; echo "${sessions[*]}")]"
else
  session_arg="session_id=${session_id}"
fi

hydra_args=(
  "$session_arg"
  "data_path=${base_path}"
  "checkpoint_path=${checkpoint_path}"
  "data_streams=[${streams_str}]"
)
# Model config + neuron-signature source MUST match how the checkpoint was trained
# (single_session vs multi_session preset; calibration vs xyz_*/calibration_merfish_ephys).
# A mismatch loads silently via strict=False (whole modules dropped / random-init), so
# pin them here.  --model is a config-group override; place it first.
[[ -n "$model_preset" ]] && ! has_override model && hydra_args=("model=${model_preset}" "${hydra_args[@]}")
[[ -n "$signature" ]] && ! has_override model.region_tokenizer.signature_source \
  && hydra_args+=("model.region_tokenizer.signature_source=${signature}")
# --spatial_field is STRUCTURAL: it swaps the whole readout, so a checkpoint trained
# with it loads into the per-region model as a pile of dropped keys.  Mirror EVERY
# spatial-only default train.sh sets — signature_source, num_ctx_tokens, the two arm
# depths and hidden_dim all change tensor shapes or module presence, and strict=False
# turns any mismatch into silently dropped / random-init weights rather than an error.
# (aux_parcel_mean is training-only, so it needs no eval counterpart.)
#
# !! These defaults CHANGED on 2026-08-16.  A spatial checkpoint trained before that
# !! (m2_spatial_v2, spatial_all_1sess_0841d, cmp4_tf_spatialall_*, cmp6_tf_spatialall_6sess)
# !! ran signature=calibration_merfish_ephys, num_ctx_tokens=32, locate_layers=1,
# !! hidden_dim=128 — evaluate those with:
# !!   --signature calibration_merfish_ephys \
# !!   model.region_tokenizer.num_ctx_tokens=32 \
# !!   model.region_tokenizer.locate_layers=1 model.region_tokenizer.hidden_dim=128
# !! (and --objective poisson for the pre-2026-08-08 ones).  eval.py warns on dropped
# !! keys — read that warning, it is the only signal you will get.
#
# !! 2026-08-17 (v3): the field's anchor identity moved from a LEARNED
# !! region_embedding.anchor_pe parameter to a FIXED orthogonal buffer, and GSField
# !! gained a learned per-anchor codebook + a k-th-NN-normalized kernel.  These come
# !! from RegionTokenizerConfig, so eval resolves them automatically and needs no new
# !! flag — but a pre-v3 spatial checkpoint carries anchor_pe (now ignored) and NO
# !! gs.code / gs.code_proj (now random-init), so evaluate one with
# !!   model.region_tokenizer.gs_code_dim=0 \
# !!   model.region_tokenizer.gs_normalize_knn_dist=false \
# !!   model.region_tokenizer.anchor_code_scale=0
# !! The codebook is sized by the ATLAS (33,652 anchors), so it also silently
# !! mismatches if <data_path>/ephys/gs_anchors.npz is missing and the recorded-neuron
# !! bootstrap runs instead — heed build.py's "no GS anchor atlas" warning.
if $spatial_field; then
  has_override model.use_spatial_field || hydra_args+=("model.use_spatial_field=true")
  # num_ctx_tokens / locate_layers / identify_layers come from the model preset
  # (they are spatial-only keys), so they need no mirror here — only the two SHARED
  # keys that train.sh has to override per run do.
  [[ -n "$signature" ]] || has_override model.region_tokenizer.signature_source \
    || hydra_args+=("model.region_tokenizer.signature_source=calibration")
  has_override model.region_tokenizer.hidden_dim \
    || hydra_args+=("model.region_tokenizer.hidden_dim=192")
fi
# The objective is NOT stored in the checkpoint, but it changes how the head's output
# is READ: under "mse" the readout emits a z-scored value that must be de-standardized
# with the train-split stats, under "poisson" it already is a log rate.  Evaluating a
# checkpoint under the wrong one silently scores the wrong quantity — the state dict
# still LOADS (the difference is buffers + how the output is interpreted), so there is
# no error to catch it.  Pin the same bundle --objective pinned at train time.
#
# !! The default is "mse" since 2026-08-08.  Every checkpoint trained BEFORE that
# !! (abl_calib, m2_spatial_v2, tf_stats_6sess_4gpu, m1_*, and any run whose name is
# !! not tf_mse_*) is a POISSON checkpoint and MUST be evaluated with
# !! `--objective poisson`, or its BPS is meaningless.  When in doubt, read
# !! model.objective off the run's wandb config.
if [[ -n "$objective" ]]; then
  if [[ "$arch" == "cnn" ]]; then
    has_override model.cnn.objective || hydra_args+=("model.cnn.objective=${objective}")
  elif [[ "$arch" == "tcn" ]]; then
    has_override model.tcn.objective || hydra_args+=("model.tcn.objective=${objective}")
  elif [[ "$arch" == "rrr" ]]; then
    [[ "$objective" == "mse" ]] || { echo "--arch rrr only supports --objective mse." >&2; exit 1; }
  else
    case "$objective" in
      mse)     obj_norm=true  ;;
      poisson) obj_norm=false ;;
      *) echo "unknown --objective: $objective (supported: mse, poisson)" >&2; exit 1 ;;
    esac
    has_override model.objective  || hydra_args+=("model.objective=${objective}")
    has_override model.input_norm || hydra_args+=("model.input_norm=${obj_norm}")
  fi
fi
[[ ${#input_mods[@]} -gt 0 ]]  && { IFS=','; hydra_args+=("input_mods=[${input_mods[*]}]");  unset IFS; }
[[ ${#target_mods[@]} -gt 0 ]] && { IFS=','; hydra_args+=("target_mods=[${target_mods[*]}]"); unset IFS; }
# eval_mode from --mode (encoding | cross_region), unless overridden explicitly.
[[ -n "$eval_mode" ]] && ! has_override eval_mode && hydra_args+=("eval_mode=${eval_mode}")

cd $HOME_DIR

python src/eval.py "${hydra_args[@]}" "${extra_args[@]}"
