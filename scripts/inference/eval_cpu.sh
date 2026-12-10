#!/bin/bash
#SBATCH --account=bezq-delta-cpu
#SBATCH --partition=cpu
#SBATCH --job-name="eval-cpu"
#SBATCH --output="eval_cpu.%j.out"
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time 0-01:00:00
#SBATCH --export=ALL

# CPU-only eval for the RRR baseline (--arch rrr), the counterpart of scripts/train_cpu.sh: only the SLURM
# allocation differs, every eval.sh flag is forwarded unchanged (and must repeat the training flags).
# RRR ONLY: any other --arch is refused (the transformer / TCN belong on a GPU: scripts/inference/eval.sh).
#
#   sbatch scripts/inference/eval_cpu.sh --arch rrr --mode encoding --sessions <EID> \
#     --checkpoint_path $BRAINWIDE_DATA/checkpoints/<TAG>/best [--dense_keypoints | --legacy_behaviors | --mm_keypoints dense]
#
# Resize at submit time (flags override the header), e.g. sbatch --mem=8G --time=0-00:30:00 ...
# Per-user override: sbatch --export=ALL,HOME_DIR=<repo>,BRAINWIDE_DATA=<data root> ...

HOME_DIR="${HOME_DIR:-${SLURM_SUBMIT_DIR:-/u/yzhang39/brainwide}}"
if [[ ! -r "$HOME_DIR/scripts/inference/eval.sh" ]]; then
  echo "[eval_cpu] cannot read $HOME_DIR/scripts/inference/eval.sh -- export HOME_DIR=<your repo> before sbatch" >&2
  exit 1
fi
export HOME_DIR

arch=""
args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
  [[ "${args[i]}" == "--arch" ]] && arch="${args[i+1]:-}"
done
if [[ "$arch" != "rrr" ]]; then
  echo "[eval_cpu] CPU jobs are RRR-only: pass --arch rrr (got --arch '${arch:-<none>}'); use scripts/inference/eval.sh on a GPU." >&2
  exit 1
fi

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
exec bash "$HOME_DIR/scripts/inference/eval.sh" "$@"
