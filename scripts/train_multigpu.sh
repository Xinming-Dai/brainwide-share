#!/bin/bash
#SBATCH --account=bezq-delta-gpu
#SBATCH --partition=gpuA40x4,gpuA100x4,gpuA100x8
#SBATCH --job-name="train-mgpu"
#SBATCH --output="train.%j.out"
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=200000
# 30000 optimizer steps at the measured ~1.86 steps/s per rank is ~4.5 h, so the
# previous 4 h truncated the run right at the end of the LR anneal (the most
# valuable part). 6 h leaves headroom without asking for so much that the job
# stops backfilling.
#SBATCH --time 0-06:00:00
#SBATCH --export=ALL

# Single-node, multi-GPU (data-parallel) training. This wrapper only changes the
# SLURM allocation (one node, all its GPUs) and then hands off to train.sh, whose
# launch logic spawns one process per GPU:
#     accelerate launch --num_processes $SLURM_GPUS_ON_NODE ...
# accelerate shards the dataloader across GPUs, so each device gets its own slice
# of the data.
#
# The RECIPE DOES change with the GPU count (since 2026-08-08 — this comment used
# to claim the opposite).  Both halves scale with world_size: the effective batch is
# train_batch_size x grad_accum_step x world_size (32 x 2 x N) and the LR is the
# single-GPU value x world_size.  So 1 GPU -> 64 @ 1e-4 and 4 GPUs -> 256 @ 4e-4:
# N GPUs buys wall clock AND a different experiment, and runs are only comparable
# at the SAME GPU count.  Read the startup `Recipe | ...` line.
#
# All train.sh flags work unchanged (they are forwarded verbatim):
#   sbatch scripts/train_multigpu.sh --mode encoding
#   sbatch scripts/train_multigpu.sh --mode encoding resume_state_dir=/work/.../checkpoints/<run>/last
#   sbatch --gpus-per-node=8 --partition=gpuA100x8 scripts/train_multigpu.sh --mode encoding
#
# Override the GPU count at submit time with `sbatch --gpus-per-node=N ...`.
# Per-user override: sbatch --export=ALL,HOME_DIR=<repo> ...
HOME_DIR="${HOME_DIR:-/u/yzhang39/brainwide}"
if [[ ! -r "$HOME_DIR/scripts/train.sh" ]]; then
  echo "[train_multigpu] cannot read $HOME_DIR/scripts/train.sh -- export HOME_DIR=<your repo> before sbatch" >&2
  exit 1
fi
export HOME_DIR
exec bash "$HOME_DIR/scripts/train.sh" "$@"
