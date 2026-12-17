#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --export=ALL
#
# Account / partition / GPU / CPU count / mem / time are NOT set here: the submitter below passes them
# on the sbatch command line, chosen by DEVICE (gpu|cpu).  Submit with `SUBMIT=1 bash scripts/sweep_rrr.sh`.
#
# RRR hyperparameter sweep: LR x n_comp x l2, ONE sbatch job per input set that runs the whole
# grid SEQUENTIALLY on one GPU.  Selected on VALIDATION region-mean BPS.
#
# Same sessions (src/datasets/neural/sessions.txt) and inputs as the current transformer / TCN runs:
#   set sparse -> --legacy_behaviors   (IBL paw/nose speeds)
#   set dense  -> --dense_keypoints    (Lightning Pose wrist/nose-pad + extra keypoint groups)
#
# Resume-safe: a run whose $CK/<tag>/best already exists is skipped, so after a time-out just
# resubmit the same command.  A failed run is logged and the loop moves on.
#
# DRY RUN BY DEFAULT: without SUBMIT=1 it only prints the sbatch commands.
#
# DEVICE=gpu (default) | cpu picks the allocation.  The training code itself needs no switch: src/train.py
# uses CUDA when torch sees a GPU and the CPU otherwise.  The worker checks for a GPU and, on a CPU-only
# node, sets OMP/MKL threads and trims dataloader workers so they don't fight over the cores.
#       DEVICE=cpu SUBMIT=1 bash scripts/sweep_rrr.sh        # cpu partition, <ACCOUNT stem>-cpu, no GPU
#   ACCOUNT=bfsr-delta-gpu is swapped to bfsr-delta-cpu for DEVICE=cpu (and back), so one ACCOUNT works for both.
#   CPUS (default 8), MEM (20G), TIME (12h), CPU_PARTITION (cpu), GPU_PARTITION override the allocation;
#   CPU_WORKERS (default 2) = dataloader workers on a CPU node, the rest of the cores go to torch threads.
#
# HOW TO RUN:
#
#  0. Setup (once per shell).
#       export HOME_DIR=$Your_brainwide_Repo_Path BRAINWIDE_DATA=/work/hdd/bezq/xdai3/brainwide_dense_kpt
#       CK=$BRAINWIDE_DATA/checkpoints
#
#  1. Sweep (2 jobs: sparse, dense; each runs its 36 configs one after another).
#       SUBMIT=1 bash scripts/sweep_rrr.sh                   # submits 2 jobs
#       SETS=dense SUBMIT=1 bash scripts/sweep_rrr.sh        # one set only
#
#  2. Collect (prints one n_comp x l2 table per LR + winners + cleanup report).
#       python scripts/analysis/collect_rrr_sweep.py --ckpt_root $CK
#     Winner on the edge of LRS / NCOMPS / L2S?  Extend that axis and resubmit (finished cells are skipped).
#
#  Mighty Mouse paper (one session, trial rows, dense set; the winner is reused for every session and for the sparse set):
#       export BRAINWIDE_DATA=/work/hdd/bezq/xdai3/mighty_mouse_brainwide
#       ACCOUNT=bfsr-delta-gpu SESSIONS=5ae68c54-2897-4d3a-8120-426150704385 SETS=mmdense TAG_PREFIX=mm_ \
#         EXTRA="trainer.data.row_filter=trial" SUBMIT=1 bash scripts/sweep_rrr.sh
#       python scripts/analysis/collect_rrr_sweep.py --ckpt_root $BRAINWIDE_DATA/checkpoints
#     (the tags are mm_mmdense_rrr_nc<k>_l2<l>_lr<lr>; see skills/mighty_mouse_data_preparation/train/SKILL.md)
#
#  75-latent ResNet AE: SETS=mmresnet75 (raw videos) / mmresnetpre75 (preprocessed), 160 inputs, own sweep; needs align_resnet_latents.sh DIM=75 first.
#  Mighty Mouse paper, ResNet-AE video latents instead of keypoints (SETS=mmresnet; its own sweep, the input is 110 wide with 100 latent columns):
#       ACCOUNT=bkcr-delta-gpu DEVICE=cpu SESSIONS=5ae68c54-2897-4d3a-8120-426150704385 SETS=mmresnet \
#         EXTRA="--no_licks trainer.data.row_filter=trial" SUBMIT=1 bash scripts/sweep_rrr.sh     # tags cpu_mmresnet_rrr_nc<k>_l2<l>_lr<lr>
#
#  CPU instead of GPU (RRR only): just add DEVICE=cpu.  The sweep is auto-split into ONE JOB PER l2 value, and the
#     defaults are set for you: MAX_STEPS=6000, MEM=8G, TAG_PREFIX=cpu_ (so CPU/GPU tags never collide), TIME computed from
#     the config count (3 LRs x 3 n_comp = 9 configs -> 6 h; STEP_MS=230 is the measured ms/step).  Override any of them
#     by setting it; SPLIT_L2=0 = a single job.  Dry run first (no SUBMIT) to see the jobs and times:
#       DEVICE=cpu SESSIONS=<EID> SETS=mmdense EXTRA="trainer.data.row_filter=trial" SUBMIT=1 bash scripts/sweep_rrr.sh
#
#  3. (optional) Final run with the winners (one job per set; NCOMPS / L2S take a single value).  Use MAX_STEPS=30000
#     to match the transformer / TCN budget.
#       STAGE=final LR_sparse=<lr> NCOMPS=<k> L2S=<l2> SETS=sparse MAX_STEPS=30000 SUBMIT=1 bash scripts/sweep_rrr.sh
#       STAGE=final LR_dense=<lr>  NCOMPS=<k> L2S=<l2> SETS=dense  MAX_STEPS=30000 SUBMIT=1 bash scripts/sweep_rrr.sh

set -uo pipefail

if [[ -n "${SWEEP_ROOT:-}" && -f "$SWEEP_ROOT/scripts/train.sh" ]]; then
    ROOT=$SWEEP_ROOT
elif [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "$SLURM_SUBMIT_DIR/scripts/train.sh" ]]; then
    ROOT=$SLURM_SUBMIT_DIR
else
    ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
fi
export HOME_DIR=${HOME_DIR:-$ROOT}
export BRAINWIDE_DATA=${BRAINWIDE_DATA:-/work/hdd/bfsx/$USER/brainwide}
CK=${CK:-$BRAINWIDE_DATA/checkpoints}

STAGE=${STAGE:-sweep}
DEVICE=${DEVICE:-gpu}
if [[ "$DEVICE" == cpu && "$STAGE" == sweep ]]; then MAX_STEPS=${MAX_STEPS:-6000}; else MAX_STEPS=${MAX_STEPS:-10000}; fi
WD=${WD:-0}
EXTRA=${EXTRA:-}            
if [[ "$DEVICE" == cpu ]]; then TAG_PREFIX=${TAG_PREFIX-cpu_}; else TAG_PREFIX=${TAG_PREFIX:-}; fi   # cpu_ keeps CPU/GPU tags apart
SESSIONS=${SESSIONS:-$(grep -vE '^\s*(#|$)' "$ROOT/src/datasets/neural/sessions.txt" | tr '\n' ' ')}

case "$STAGE" in
  sweep)
    LRS=${LRS:-"3e-4 3e-3 1e-2"}
    NCOMPS=${NCOMPS:-"3 9 32"}
    L2S=${L2S:-"25 75 200"}
    ;;
  final)
    NCOMPS=${NCOMPS:?STAGE=final needs the winning NCOMPS (a single value)}
    L2S=${L2S:?STAGE=final needs the winning L2S (a single value)}
    ;;
  *) echo "unknown STAGE=$STAGE (sweep|final)" >&2; exit 1 ;;
esac

set_flag() {
  case "$1" in
    sparse) echo --legacy_behaviors ;;
    dense)  echo --dense_keypoints ;;
    mmsparse) echo "--mm_keypoints sparse" ;;   # Mighty Mouse paper: IBL Lightning Pose lp (speed + pos), no video
    mmdense)  echo "--mm_keypoints dense" ;;    # Mighty Mouse paper: mm 42 keypoints (speed + pos), no video
    mmdenseleft)   echo "--mm_keypoints dense --mm_views left" ;;           # new-keypoints paper: left-camera-only dense baseline (76 inputs with 5 behaviors)
    mmdensenk)     echo "--mm_keypoints dense+newkps --mm_views left" ;;    # ... + new keypoints H1..H8 (100 inputs)
    mmsparseleft)  echo "--mm_keypoints sparse --mm_views left" ;;
    mmsparsenklp)  echo "--mm_keypoints sparse+newkps_lp --mm_views left" ;;
    mmresnet) echo "--mm_keypoints resnet" ;;   # Mighty Mouse paper: ResNet-AE video latents (left + right), no keypoints
    mmsparsespeed) echo "--mm_keypoints sparse --mm_feat speed tongue" ;;   # speed-only (no positions), IBL lp: 24 inputs
    mmdensespeed)  echo "--mm_keypoints dense --mm_feat speed tongue" ;;    # speed-only (no positions), mm: 56 inputs
    mmdenseresnet) echo "--mm_keypoints dense --mm_video" ;;                # dense keypoints + ResNet-AE latents in one model: 244 inputs
    mmdenseconf)   echo "--mm_keypoints dense --mm_feat speed pos tongue conf" ;;    # + raw likelihood (-conf): 188 inputs; for the interpolated keypoints (E) run with BRAINWIDE_DATA=<..._clean root> and TAG_PREFIX=interp_
    mmnone)        echo "--mm_keypoints none" ;;                  # behaviors only, no keypoints (Allen VBN arm A: pass the list with EXTRA="--behaviors wheel reward licks ...")
    mmsparseconf)  echo "--mm_keypoints sparse --mm_feat speed pos tongue conf" ;;   # same for IBL lp: 60 inputs
    mmresnet75)    echo "--mm_keypoints resnet75" ;;                        # 75-latent ResNet AE, raw videos: 10 behaviors + 2 x 75 = 160 inputs
    mmresnetpre75) echo "--mm_keypoints resnetpre75" ;;                     # 75-latent ResNet AE, preprocessed videos: 160 inputs
    *) echo "unknown set '$1' (sparse|dense)" >&2; return 1 ;;
  esac
}

# LRs for a set
lrs_for() {
  if [[ "$STAGE" == sweep ]]; then echo "$LRS"; return; fi
  local v="LR_$1"; v=${!v:-${LR:-}}
  [[ -n "$v" ]] || { echo "STAGE=final needs the winning LR: set LR_$1=<lr> or LR=<lr>" >&2; return 1; }
  echo "$v"
}

tag_for() {   # set lr k l2
  if [[ "$STAGE" == final ]]; then echo "${TAG_PREFIX}$1_rrr_final"; else echo "${TAG_PREFIX}$1_rrr_nc$3_l2$4_lr$2"; fi
}

# ---------------------------------------------------------------- worker: runs inside the allocation
if [[ -n "${RRR_WORKER_SET:-}" ]]; then
  set=$RRR_WORKER_SET
  setflag=$(set_flag "$set") || exit 1
  lrs=$(lrs_for "$set") || exit 1
  n_ok=0; n_skip=0; n_fail=0
  dev_args=()
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
    echo "[sweep] device=gpu ($(nvidia-smi -L | head -1))"
  else
    cpus=${SLURM_CPUS_PER_TASK:-8}; cw=${CPU_WORKERS:-2}
    export OMP_NUM_THREADS=$(( cpus > cw ? cpus - cw : 1 )) MKL_NUM_THREADS=$(( cpus > cw ? cpus - cw : 1 ))
    [[ "$EXTRA" == *num_workers* ]] || dev_args+=("trainer.data.num_workers=$cw")
    echo "[sweep] device=cpu (cpus=$cpus, torch threads=$OMP_NUM_THREADS, loader workers=$cw)"
  fi
  for lr in $lrs; do for k in $NCOMPS; do for l in $L2S; do
    tag=$(tag_for "$set" "$lr" "$k" "$l")
    if [[ -d "$CK/$tag/best" ]]; then
      echo "[sweep] skip $tag (best/ exists)"; n_skip=$((n_skip+1)); continue
    fi
    echo "[sweep] $(date +%T) start $tag"
    if bash "$ROOT/scripts/train.sh" --arch rrr --mode encoding --sessions $SESSIONS $setflag --tag "$tag" \
         "model.rrr.n_comp=$k" "model.rrr.l2=$l" "model.rrr.smooth_sigma=2" \
         "trainer.max_steps=$MAX_STEPS" \
         "trainer.optimizer.lr=$lr" "trainer.scheduler.max_lr=$lr" \
         "trainer.optimizer.weight_decay=$WD" "${dev_args[@]}" $EXTRA; then
      n_ok=$((n_ok+1))
    else
      echo "[sweep] FAILED $tag" >&2; n_fail=$((n_fail+1))
    fi
  done; done; done
  echo "[sweep] set=$set done: ok=$n_ok skipped=$n_skip failed=$n_fail"
  exit 0
fi

# ---------------------------------------------------------------- submitter: one sbatch per set (CPU sweep: per set x l2)
# Wall clock for a CPU job of $1 configs: measured ~0.23 s/optimizer step (STEP_MS) + ~2 min/config of startup,
# GLM-baseline fit and validation, x1.5 margin, rounded up to whole hours (1 h..48 h).  Only used when TIME is unset.
auto_time() {
  local per_min=$(( MAX_STEPS * ${STEP_MS:-230} / 60000 + 2 ))
  local h=$(( (per_min * $1 * 3 / 2 + 59) / 60 ))
  (( h < 1 )) && h=1; (( h > 48 )) && h=48
  printf '%d-%02d:00:00' $((h / 24)) $((h % 24))
}

for set in ${SETS:-sparse dense}; do
  set_flag "$set" >/dev/null || exit 1
  lrs=$(lrs_for "$set") || exit 1
  export STAGE LRS NCOMPS L2S MAX_STEPS WD EXTRA TAG_PREFIX CK SESSIONS LR LR_sparse LR_dense
  export CPU_WORKERS
  # CPU sweep: one job per l2 value (the 3 jobs run in parallel and each fits a short wall clock).  SPLIT_L2=0 = one job.
  if [[ "$DEVICE" == cpu && "$STAGE" == sweep && "${SPLIT_L2:-1}" != 0 ]]; then groups=($L2S); else groups=("$L2S"); fi
  for l2grp in "${groups[@]}"; do
    set -- $lrs; n_lr=$#; set -- $NCOMPS; n_k=$#; set -- $l2grp; n_cfg=$(( n_lr * n_k * $# ))
    jname="rrr_${STAGE}_${set}"; [[ ${#groups[@]} -gt 1 ]] && jname+="_l2${l2grp}"
    if [[ "$DEVICE" == cpu ]]; then mem_def=8G; time_def=$(auto_time "$n_cfg"); else mem_def=20G; time_def=0-12:00:00; fi
    cmd=(env RRR_WORKER_SET="$set" SWEEP_ROOT="$ROOT" L2S="$l2grp" sbatch --job-name="$jname" --mem="${MEM:-$mem_def}" --time="${TIME:-$time_def}"
         --cpus-per-task="${CPUS:-8}" --chdir="$ROOT" --output="$jname.%j.out")
    case "$DEVICE" in
      gpu) cmd+=(--partition="${GPU_PARTITION:-gpuA40x4,gpuA100x4,gpuA100x8}" --gpus-per-task=1); acct_to=gpu ;;
      cpu) cmd+=(--partition="${CPU_PARTITION:-cpu}"); acct_to=cpu ;;
      *) echo "unknown DEVICE=$DEVICE (gpu|cpu)" >&2; exit 1 ;;
    esac
    acct=${ACCOUNT:-bezq-delta-$acct_to}
    acct=${acct%-gpu}; acct=${acct%-cpu}; acct=$acct-$acct_to   # <stem>-gpu / <stem>-cpu follow the device
    cmd+=(-A "$acct")
    cmd+=("$ROOT/scripts/sweep_rrr.sh")
    if [[ "${SUBMIT:-0}" == 1 ]]; then "${cmd[@]}"; else echo "[$n_cfg configs, steps=$MAX_STEPS] ${cmd[*]}" | cut -c1-420; fi
  done
done
