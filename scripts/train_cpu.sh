#!/bin/bash
#SBATCH --account=bezq-delta-cpu
#SBATCH --partition=cpu
#SBATCH --job-name="train-cpu"
#SBATCH --output="train_cpu.%j.out"
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=20G
#SBATCH --time 0-12:00:00
#SBATCH --export=ALL

# CPU-only training for the RRR baseline (--arch rrr).  This wrapper only changes the SLURM
# allocation (a CPU node, no GPU) and hands off to train.sh, exactly like train_multigpu.sh;
# src/train.py picks the device itself (cuda if available, else cpu), and RRR has its own
# dtype so the trainer's bf16 autocast is not involved.  The GPU route (scripts/train.sh) is
# untouched, so the same arguments run on either.
#
# RRR ONLY: the transformer and the TCN are far too slow on CPU, so any other --arch is refused.
#
#   sbatch scripts/train_cpu.sh --arch rrr --mode encoding --sessions <EID> --mm_keypoints dense \
#     trainer.data.row_filter=trial trainer.max_steps=20 trainer.data.num_workers=4 --tag cpu_smoke_rrr.<EID>
#
# Size --cpus-per-task / --mem / --time at submit time (flags override the header above):
#   sbatch --cpus-per-task=8 --mem=10G --time=0-01:00:00 scripts/train_cpu.sh --arch rrr ...
# Keep trainer.data.num_workers below --cpus-per-task (the config default is 8).
# Use a distinct --tag (e.g. a `cpu_` prefix): a CPU run and a GPU run with the same tag would
# share a checkpoint dir.
# Per-user override: sbatch --export=ALL,HOME_DIR=<repo> ...

HOME_DIR="${HOME_DIR:-${SLURM_SUBMIT_DIR:-/u/yzhang39/brainwide}}"
if [[ ! -r "$HOME_DIR/scripts/train.sh" ]]; then
  echo "[train_cpu] cannot read $HOME_DIR/scripts/train.sh -- export HOME_DIR=<your repo> before sbatch" >&2
  exit 1
fi
export HOME_DIR

arch=""
args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
  [[ "${args[i]}" == "--arch" ]] && arch="${args[i+1]:-}"
done
if [[ "$arch" != "rrr" ]]; then
  echo "[train_cpu] CPU jobs are RRR-only: pass --arch rrr (got --arch '${arch:-<none>}'); use scripts/train.sh on a GPU for the transformer / TCN." >&2
  exit 1
fi


cpus=${SLURM_CPUS_PER_TASK:-8}; cw=${CPU_WORKERS:-2}
export OMP_NUM_THREADS=$(( cpus > cw ? cpus - cw : 1 )) MKL_NUM_THREADS=$(( cpus > cw ? cpus - cw : 1 ))
worker_arg=(); [[ "$*" == *trainer.data.num_workers* ]] || worker_arg=("trainer.data.num_workers=$cw")
exec bash "$HOME_DIR/scripts/train.sh" "$@" "${worker_arg[@]}"
