#!/usr/bin/env bash
# RRR on Allen VBN, on a laptop (macOS or Linux, CPU only).  One model per session, trial rows, behaviors (+ Mighty Mouse keypoints).
#
#   conda activate brainwide                                             # the script refuses to run otherwise
#   export BRAINWIDE_DATA=<local copy of allen_vbn_brainwide_clean>      # has neural/ video/ vocab/ mm_keypoints.allen.json eids.txt
#   bash skills/mighty_mouse_encoding/scripts/local_rrr_allen.sh sweep dense 1062755779                    # stage 1: 3 x 3 grid on ONE session, one arm
#   python scripts/analysis/collect_rrr_sweep.py --ckpt_root $BRAINWIDE_DATA/checkpoints   # pick n_comp, l2 on VALIDATION BPS
#   bash skills/mighty_mouse_encoding/scripts/local_rrr_allen.sh final dense 6 200                         # stage 2: winner on every session in $EIDS_FILE
#   bash skills/mighty_mouse_encoding/scripts/local_rrr_allen.sh final none  6 200 1062755779 1093638203   # ...or on the sessions you name
#
# arm  none  = behaviors only (arm A);  dense = behaviors + all Mighty Mouse keypoints, interpolated, speed pos tongue conf (arm C).
#      eye   = A + Allen pupil and eye (arm A');  denseeye = A' + all Mighty Mouse keypoints (arm C').  Needs align_allen_pupil.py first.
# RRR's l2 and n_comp depend on the input width, so each arm gets its own sweep (A is narrow, C is wide).
# Sweep tags: allen_<arm>_rrr_nc<k>_l2<l>_lr<lr>.  Final tags: mm_none_rrr_trial_interp_conf.<id>, mm_dense_rrr_trial_interp_conf.<id>,
# mm_eye_rrr_trial_interp_conf_eye.<id>, mm_dense_rrr_trial_interp_conf_eye.<id>  (A, C, A', C').
#
# Three runs at once: start three copies of `final` in three terminals with DISJOINT session lists.  A run that is done
# (eval_done) or running is skipped, but that check is not atomic, so do not give two copies the same session.
# A run that stops half way is moved to $BRAINWIDE_DATA/checkpoints_incomplete/, never deleted.
#
# Env (defaults):
#   BRAINWIDE_DATA (required)   BRAINWIDE_MM_KEYPOINTS_JSON ($BRAINWIDE_DATA/mm_keypoints.allen.json; same at train and eval)
#   HOME_DIR (the repo this script is in)   EIDS_FILE ($BRAINWIDE_DATA/eids.txt)   BEHAVIORS ("wheel reward licks")
#   FEAT ("speed pos tongue conf")   STEPS (final 30000, sweep 6000)   LR (3e-4)   WD (final 0.05, sweep 0)   ES_PATIENCE (8)
#   WANDB_MODE (disabled)   TRAIN_BASH (/opt/homebrew/bin/bash if it exists, else bash; train.sh needs bash >= 4)
#   EXTRA ("")   extra Hydra overrides for train and eval        DRY=1   print the commands, run nothing
#   NCOMPS ("3 6 9"), L2S ("75 200 600")   the sweep grid
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export HOME_DIR="${HOME_DIR:-$(cd "$HERE/../../.." && pwd)}"
: "${BRAINWIDE_DATA:?set BRAINWIDE_DATA to the Allen data root}"; export BRAINWIDE_DATA
export BRAINWIDE_MM_KEYPOINTS_JSON="${BRAINWIDE_MM_KEYPOINTS_JSON:-$BRAINWIDE_DATA/mm_keypoints.allen.json}"
export BRAINWIDE_VOCAB_DIR="${BRAINWIDE_VOCAB_DIR:-$BRAINWIDE_DATA/vocab}"
export PYTHONPATH="$HOME_DIR" WANDB_MODE="${WANDB_MODE:-disabled}" ACCELERATE_USE_CPU=true PYTHONUNBUFFERED=1   # CPU: MPS has no float64
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-3}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-3}"

CK=$BRAINWIDE_DATA/checkpoints
LOGS=${LOGS:-$BRAINWIDE_DATA/local_rrr_logs}
EIDS_FILE=${EIDS_FILE:-$BRAINWIDE_DATA/eids.txt}
BEHAVIORS=${BEHAVIORS:-"wheel reward licks"}
EYE_BEHAVIORS=${EYE_BEHAVIORS:-"wheel reward licks pupil-pos pupil-speed eye-pos eye-speed pupil-flag"}   # arms eye, denseeye (Allen pupil + eye streams)
FEAT=${FEAT:-"speed pos tongue conf"}
LR=${LR:-3e-4}
ES_PATIENCE=${ES_PATIENCE:-8}
EXTRA=${EXTRA:-}
if [[ -n "${TRAIN_BASH:-}" ]]; then :; elif [[ -x /opt/homebrew/bin/bash ]]; then TRAIN_BASH=/opt/homebrew/bin/bash; else TRAIN_BASH=bash; fi

usage() { sed -n 2,14p "${BASH_SOURCE[0]}" >&2; exit 1; }
[[ $# -ge 3 ]] || usage
stage=$1; arm=$2; shift 2
# TAG_ARM / TAG_SUF build the final tag mm_<TAG_ARM>_rrr_trial<TAG_SUF>.<eid>, the same name run_sessions.sh gives the TCN.
case "$arm" in
  none)     FLAGS=(--mm_keypoints none);                     BEH=$BEHAVIORS;     TAG_ARM=none;  TAG_SUF=_interp_conf ;;
  dense)    FLAGS=(--mm_keypoints dense --mm_feat $FEAT);    BEH=$BEHAVIORS;     TAG_ARM=dense; TAG_SUF=_interp_conf ;;
  eye)      FLAGS=(--mm_keypoints none);                     BEH=$EYE_BEHAVIORS; TAG_ARM=eye;   TAG_SUF=_interp_conf_eye ;;
  denseeye) FLAGS=(--mm_keypoints dense --mm_feat $FEAT);    BEH=$EYE_BEHAVIORS; TAG_ARM=dense; TAG_SUF=_interp_conf_eye ;;
  *) echo "arm must be none, dense, eye or denseeye, got '$arm'" >&2; exit 1 ;;
esac
FLAGS+=(--behaviors $BEH)                # the list ends at the next --flag or key=value
STOP=0; trap 'STOP=1' INT TERM

if [[ "${DRY:-0}" != 1 ]]; then
  [[ "${CONDA_DEFAULT_ENV:-}" == brainwide ]] || { echo "run 'conda activate brainwide' first" >&2; exit 1; }
  [[ -f $BRAINWIDE_MM_KEYPOINTS_JSON ]] || { echo "missing $BRAINWIDE_MM_KEYPOINTS_JSON (the Allen keypoint layout)" >&2; exit 1; }
  [[ -d $BRAINWIDE_DATA/neural/processed ]] || { echo "missing $BRAINWIDE_DATA/neural/processed" >&2; exit 1; }
  mkdir -p "$LOGS"
fi

# run_step <log> <cmd...>: output goes to the log; Ctrl-C ends the script (exit 130)
run_step() {
  local log=$1 rc; shift
  "$@" >>"$log" 2>&1; rc=$?
  if (( STOP || rc >= 128 )); then echo "[local_rrr_allen] $(date +%T) stopped (exit $rc)"; exit 130; fi
  return $rc
}
tag_running() { pgrep -f "(run_name=$1( |\$)|checkpoints/$1/best)" >/dev/null 2>&1; }
set_aside() {
  local dest=$BRAINWIDE_DATA/checkpoints_incomplete/$(basename "$1").$(date +%Y%m%d_%H%M%S)
  mkdir -p "$(dirname "$dest")" && mv "$1" "$dest" && echo "[local_rrr_allen] half-finished run moved to $dest"
}

# train_cmd / eval_cmd <eid> <tag> <n_comp> <l2> <steps> <wd>
train_cmd() {
  echo "$TRAIN_BASH" "$HOME_DIR/scripts/train.sh" --arch rrr --mode encoding --sessions "$1" "${FLAGS[@]}"
  echo trainer.data.row_filter=trial "trainer.max_steps=$5" "trainer.early_stop_patience=$ES_PATIENCE" trainer.data.num_workers=0
  echo "model.rrr.n_comp=$3" "model.rrr.l2=$4" model.rrr.smooth_sigma=2 "trainer.optimizer.lr=$LR" "trainer.scheduler.max_lr=$LR"
  echo "trainer.optimizer.weight_decay=$6" $EXTRA --tag "$2"
}
eval_cmd() {
  echo "$TRAIN_BASH" "$HOME_DIR/scripts/inference/eval.sh" --arch rrr --mode encoding --sessions "$1" "${FLAGS[@]}"
  echo trainer.data.row_filter=trial "model.rrr.n_comp=$3" "model.rrr.l2=$4" model.rrr.smooth_sigma=2 $EXTRA --checkpoint_path "$CK/$2/best"
}

case "$stage" in
  sweep)
    eid=$1; steps=${STEPS:-6000}; wd=${WD:-0}; failed=0
    for k in ${NCOMPS:-3 6 9}; do for l2 in ${L2S:-75 200 600}; do      # NCOMPS / L2S override the grid
      tag=allen_${arm}_rrr_nc${k}_l2${l2}_lr${LR}            # <set>_rrr_nc<k>_l2<l>_lr<lr>: what collect_rrr_sweep.py reads
      read -ra T <<<"$(train_cmd "$eid" "$tag" $k $l2 "$steps" "$wd" | tr '\n' ' ')"
      if [[ "${DRY:-0}" == 1 ]]; then echo "${T[*]}"; continue; fi
      if [[ -d $CK/$tag/best ]]; then echo "[sweep] skip $tag (done)"; continue; fi
      [[ -d $CK/$tag ]] && set_aside "$CK/$tag"
      echo "[sweep] $(date +%T) $tag"
      run_step "$LOGS/$tag.train.log" "${T[@]}" && [[ -d $CK/$tag/best ]] || { echo "[sweep] FAILED $tag, see $LOGS/$tag.train.log"; failed=$((failed+1)); }
    done; done
    echo "[sweep] done, $failed failed. Next: python scripts/analysis/collect_rrr_sweep.py --ckpt_root $CK"
    (( failed == 0 )) ;;
  final)
    [[ $# -ge 2 ]] || usage
    k=$1; l2=$2; shift 2; steps=${STEPS:-30000}; wd=${WD:-0.05}; hp="$k $l2 $wd"; failed=0
    if [[ $# -gt 0 ]]; then eids=("$@"); else mapfile -t eids < <(grep -vE '^\s*(#|$)' "$EIDS_FILE"); fi
    for eid in "${eids[@]}"; do
      tag=mm_${TAG_ARM}_rrr_trial${TAG_SUF}.${eid}            # the tag run_sessions.sh uses for the TCN: one name per (arm, session)
      dir=$CK/$tag
      read -ra T <<<"$(train_cmd "$eid" "$tag" "$k" "$l2" "$steps" "$wd" | tr '\n' ' ')"
      read -ra E <<<"$(eval_cmd "$eid" "$tag" "$k" "$l2" | tr '\n' ' ')"
      if [[ "${DRY:-0}" == 1 ]]; then echo "${T[*]}"; echo "${E[*]}"; continue; fi
      if [[ -f $dir/train_done && "$(cat "$dir/rrr_hp" 2>/dev/null)" != "$hp" ]]; then
        echo "[final] REFUSED $tag: trained with '$(cat "$dir/rrr_hp" 2>/dev/null)', now asked '$hp' (n_comp l2 wd). Move the folder away to retrain."
        failed=$((failed+1)); continue
      fi
      [[ -f $dir/eval_done ]] && { echo "[final] skip $tag (done)"; continue; }
      tag_running "$tag" && { echo "[final] $tag is already running elsewhere, skipped"; failed=$((failed+1)); continue; }
      if [[ ! -f $dir/train_done ]]; then
        [[ -d $dir ]] && set_aside "$dir"
        echo "[final] $(date +%T) train $tag (n_comp=$k l2=$l2 wd=$wd steps=$steps)"
        if run_step "$LOGS/$tag.train.log" "${T[@]}" && [[ -d $dir/best ]]; then echo "$hp" >"$dir/rrr_hp"; touch "$dir/train_done"
        else echo "[final] FAILED train $tag, see $LOGS/$tag.train.log"; failed=$((failed+1)); continue; fi
      fi
      echo "[final] $(date +%T) eval $tag"
      if run_step "$LOGS/$tag.eval.log" "${E[@]}"; then touch "$dir/eval_done"
      else echo "[final] FAILED eval $tag, see $LOGS/$tag.eval.log"; failed=$((failed+1)); fi
    done
    echo "[final] done, $failed failed. A run needs best/: set STEPS above validate_every (250), or no best/ is written."
    (( failed == 0 )) ;;
  *) usage ;;
esac
