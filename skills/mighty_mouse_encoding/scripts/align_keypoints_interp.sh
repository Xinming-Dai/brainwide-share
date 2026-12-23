#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time 0-00:20:00
#SBATCH --job-name="kp_interp"
#SBATCH --output="kp_interp.%A_%a.out"
#SBATCH --export=ALL
#
# Write the keypoint h5s of ONE session per array task: the RAW ones (under $RAW) and the INTERPOLATED ones (under $CLEAN).
# CPU only, no GPU, no network.  The account / partition are not set here: pass them on the sbatch command line.
#
#   export HOME_DIR=$PWD RAW=<raw data root> MM_ROOT=<dir with {left,right}Camera.poses_{mm,lp}/ and timestamps/>
#   N=$(grep -cvE '^\s*(#|$)' $EIDS_FILE)
#   sbatch --account=<cpu account> --partition=<cpu partition> --array=0-$((N-1))%5 skills/mighty_mouse_encoding/scripts/align_keypoints_interp.sh $EIDS_FILE
#
# Env:  RAW (required)  MM_ROOT (required)  CLEAN (default ${RAW}_clean)  THR (default 0.7)  SOURCES (default "mm lp")
#       MODE=both|raw|interp (default both)   OVERWRITE=1 (redo finished h5s)   HOME_DIR (the repo)   CONDA_ENV (activated if set)
# Needs RAW/neural/processed/{train,val,test}_<eid>.h5 already (extracted).  Finished sessions are skipped.
set -euo pipefail
[[ -n "${CONDA_ENV:-}" ]] && { . ~/.bashrc; conda activate "$CONDA_ENV"; }
cd "${HOME_DIR:-$PWD}"

RAW="${RAW:?set RAW (raw data root)}"; MM_ROOT="${MM_ROOT:?set MM_ROOT (raw keypoint tables)}"
CLEAN="${CLEAN:-${RAW}_clean}"; THR="${THR:-0.7}"; MODE="${MODE:-both}"
F="${1:?usage: align_keypoints_interp.sh <eid-list-file>}"
mapfile -t eids < <(grep -vE '^[[:space:]]*(#|$)' "$F")
(( ${#eids[@]} > 0 )) || { echo "no eids in $F" >&2; exit 1; }
idx="${SLURM_ARRAY_TASK_ID:-0}"
if (( idx >= ${#eids[@]} )); then echo "index $idx >= ${#eids[@]} eids in $F" >&2; exit 0; fi
eid="${eids[$idx]}"
echo "[kp_interp] task $idx/${#eids[@]} -> $eid  raw=$RAW  clean=$CLEAN  thr=$THR  mode=$MODE"

overwrite=(); [[ "${OVERWRITE:-0}" == 1 ]] && overwrite=(--overwrite)
PY=skills/mighty_mouse_encoding/scripts/align_keypoints_interp.py

if [[ "$MODE" == both || "$MODE" == raw ]]; then
  python -I "$PY" --eid "$eid" --source ${SOURCES:-mm lp} --mm_root "$MM_ROOT" --data_root "$RAW" "${overwrite[@]}"
fi
if [[ "$MODE" == both || "$MODE" == interp ]]; then
  # second data root: spikes + behaviors and the vocab are shared with the raw root, only the keypoint h5s differ
  mkdir -p "$CLEAN/video"
  ln -sfn "$RAW/neural" "$CLEAN/neural"
  [[ -e "$RAW/vocab" ]] && ln -sfn "$RAW/vocab" "$CLEAN/vocab"
  python -I "$PY" --eid "$eid" --source ${SOURCES:-mm lp} --mm_root "$MM_ROOT" --data_root "$RAW" \
    --likelihood_threshold "$THR" --out_root "$CLEAN" "${overwrite[@]}"
fi
