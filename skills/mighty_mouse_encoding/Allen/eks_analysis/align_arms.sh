#!/usr/bin/env bash
# Align the 4 EKS arms onto the neural grid, one output root per arm.  Usage: align_arms.sh <eid> [<eid> ...]
# Arm roots: $ARMS/<position source>_<thr|raw>/ with neural/ + vocab/ + eids.txt linked from the C' clean root.
set -euo pipefail
D=/Users/dai/Documents/Phd/Research/brainwide_project/code/data
CLEAN=$D/allen_vbn_brainwide_clean            # neural h5 (row grid) + vocab, shared by every arm
TABLES=$D/allen_vbn_mm_eks_tables             # build_eks_arm_tables.py output: <source>/{body10,sessions}
ARMS=$D/allen_vbn_eks_arms
NE=$(cd "$(dirname "$0")/../../scripts" && pwd)
PY=/opt/miniconda3/envs/brainwide/bin/python
for src in ens_median eks_smooth; do
  for mode in thr raw; do
    root=$ARMS/${src}_${mode}; mkdir -p "$root"
    for l in neural vocab eids.txt; do [ -e "$root/$l" ] || ln -s "$CLEAN/$l" "$root/$l"; done
  done
done
for id in "$@"; do
  for src in ens_median eks_smooth; do
    for mode in thr raw; do
      extra=(); [ "$mode" = thr ] && extra=(--likelihood_threshold 0.7)
      echo "=== $id $src $mode"
      $PY -I "$NE/align_allen_keypoints.py" --eid "$id" --allen_root "$TABLES/$src" --data_root "$CLEAN" \
          --source mm --out_root "$ARMS/${src}_${mode}" "${extra[@]}"
    done
  done
done
