#!/bin/bash
# Sparse vs dense keypoints, one model per session, trial rows only, no video:  TCN or RRR.
# Per (session, arm): one train job, then one eval job chained with --dependency=afterany
# (a train job that hits its wall clock still leaves best/, so the eval must still run).
#
# DRY RUN BY DEFAULT: prints the sbatch lines.  Add SUBMIT=1 to submit.
#
# Required env:
#   BRAINWIDE_DATA   data root (has neural/ video/ vocab/ ; checkpoints/ is written here)
#   EIDS_FILE        one session id per line (# comments allowed)
#   ACCOUNT          slurm account of the GPU partition (TCN) / CPU partition (RRR, DEVICE=cpu)
# Optional env (defaults):
#   ARCH=tcn|rrr (tcn)   DEVICE=gpu|cpu (gpu; cpu is RRR only)   ARMS="sparse dense"
#   FEAT="speed pos tongue conf"   SUFFIX=_nolick_conf   NO_LICKS (1; 0 when BEHAVIORS names licks)
#   BEHAVIORS="wheel reward licks"   replaces the IBL behavior list (train.sh --behaviors; default: the IBL list). Allen VBN: see skills/mighty_mouse_encoding/Allen/SKILL.md
#   ARMS also accepts  none  pupil  eye  = NO keypoints (--mm_keypoints none): only the tag differs, the inputs are exactly BEHAVIORS.
#   Allen VBN (arms A' and C', skills/mighty_mouse_encoding/scripts/align_allen_pupil.py must have run first):
#     BEHAVIORS="wheel reward licks pupil-pos pupil-speed eye-pos eye-speed pupil-flag" SUFFIX=_interp_conf_eye ARMS="eye dense"
#     (A' = behaviors + Allen pupil/eye, C' = A' + all Mighty Mouse keypoints; the same BEHAVIORS and SUFFIX at eval)
#   RRR_ARGS="model.rrr.n_comp=<k> model.rrr.l2=<l2> trainer.optimizer.lr=<lr> trainer.scheduler.max_lr=<lr>"  (required for ARCH=rrr)
#   ROW_EXTRA=""     extra Hydra overrides, handed to train AND eval (e.g. model.tcn.likelihood_gate=true)
#   TRAIN_TIME / TRAIN_MEM / EVAL_TIME / EVAL_MEM / ES_PATIENCE (8) / OUT (eval job ids)
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
cd "$ROOT"
export HOME_DIR=$ROOT                       # train.sh / eval.sh read HOME_DIR
: "${BRAINWIDE_DATA:?set BRAINWIDE_DATA}"; export BRAINWIDE_DATA
: "${EIDS_FILE:?set EIDS_FILE}"
: "${ACCOUNT:?set ACCOUNT}"

ARCH=${ARCH:-tcn}; DEVICE=${DEVICE:-gpu}; ARMS=${ARMS:-"sparse dense"}
FEAT=${FEAT:-"speed pos tongue conf"}
ROW_EXTRA=${ROW_EXTRA:-}
# licks: the IBL list drops them (--no_licks) because IBL licks come from the Lightning Pose tongue labels and duplicate the keypoint tongue flag.
# If BEHAVIORS is given and names licks, keep them unless NO_LICKS=1 is set explicitly (a lick sensor does not duplicate the keypoints).
if [[ -z "${NO_LICKS:-}" ]]; then [[ " ${BEHAVIORS:-} " == *" licks "* ]] && NO_LICKS=0 || NO_LICKS=1; fi
BEH_FLAGS=""; [[ "$NO_LICKS" == 1 ]] && BEH_FLAGS="--no_licks"
echo "[run] licks: $([[ "$NO_LICKS" == 1 ]] && echo 'DROPPED (--no_licks; right for IBL only)' || echo kept)" >&2
SUFFIX=${SUFFIX:-$([[ "$NO_LICKS" == 1 ]] && echo _nolick_conf || echo _conf)}   # the tag says whether licks were fed
CK=$BRAINWIDE_DATA/checkpoints
OUT=${OUT:-$PWD/eval_jobs.$ARCH$SUFFIX.txt}
ES_PATIENCE=${ES_PATIENCE:-8}

case "$DEVICE" in
  gpu) TRAIN_SH=scripts/train.sh;     EVAL_SH=scripts/inference/eval.sh;     EVAL_TIME=${EVAL_TIME:-0-00:29:00} ;;
  cpu) TRAIN_SH=scripts/train_cpu.sh; EVAL_SH=scripts/inference/eval_cpu.sh; EVAL_TIME=${EVAL_TIME:-0-01:00:00}
       [[ "$ARCH" == rrr ]] || { echo "DEVICE=cpu is for ARCH=rrr only" >&2; exit 1; } ;;
  *) echo "DEVICE must be gpu or cpu" >&2; exit 1 ;;
esac
EVAL_MEM=${EVAL_MEM:-10G}

case "$ARCH" in
  tcn) TRAIN_MEM=${TRAIN_MEM:-10G}; TRAIN_TIME=${TRAIN_TIME:-0-00:29:00}; ARCH_ARGS="" ;;
  rrr) [[ -n "${RRR_ARGS:-}" ]] || { echo "ARCH=rrr needs RRR_ARGS (the sweep winner, see SKILL.md)" >&2; exit 1; }
       if [[ "$DEVICE" == cpu ]]; then TRAIN_MEM=${TRAIN_MEM:-8G}; TRAIN_TIME=${TRAIN_TIME:-0-01:30:00}
       else TRAIN_MEM=${TRAIN_MEM:-10G}; TRAIN_TIME=${TRAIN_TIME:-0-00:29:00}; fi
       ARCH_ARGS="trainer.max_steps=${RRR_STEPS:-30000} $RRR_ARGS" ;;
  *) echo "ARCH must be tcn or rrr" >&2; exit 1 ;;
esac

submit() {                                   # sbatch, or echo it in a dry run; prints the job id
  if [[ "${SUBMIT:-0}" == 1 ]]; then sbatch --parsable "$@"; else echo "sbatch $*" >&2; echo DRY; fi
}

: > "$OUT.tmp"
for eid in $(grep -vE '^\s*(#|$)' "$EIDS_FILE"); do
  for arm in $ARMS; do
    tag=mm_${arm}_${ARCH}_trial${SUFFIX}.${eid}      # EID is separated from the rest by '.'
    BEH=${BEHAVIORS:-}
    case "$arm" in
      none|pupil|eye) KP="--mm_keypoints none" ;;      # behaviors only; the name is just a label, the inputs come from BEHAVIORS
      *)          KP="--mm_keypoints $arm --mm_feat $FEAT" ;;
    esac
    [[ -n "${BEH// }" ]] && KP="$KP --behaviors $BEH"      # the flag takes the list up to the next --flag; same list at train and eval
    T=$(submit --account=$ACCOUNT --mem=$TRAIN_MEM --time=$TRAIN_TIME $TRAIN_SH \
          --arch $ARCH --mode encoding --sessions $eid $KP $BEH_FLAGS \
          trainer.data.row_filter=trial $ROW_EXTRA trainer.early_stop_patience=$ES_PATIENCE --tag $tag $ARCH_ARGS)
    E=$(submit --account=$ACCOUNT --dependency=afterany:$T --mem=$EVAL_MEM --time=$EVAL_TIME $EVAL_SH \
          --arch $ARCH --mode encoding --sessions $eid --checkpoint_path $CK/$tag/best \
          $KP $BEH_FLAGS $ROW_EXTRA)
    echo "$E" >> "$OUT.tmp"
    echo "[run] $tag  train=$T eval=$E"
  done
done
mv "$OUT.tmp" "$OUT"; echo "[run] eval job ids -> $OUT"
