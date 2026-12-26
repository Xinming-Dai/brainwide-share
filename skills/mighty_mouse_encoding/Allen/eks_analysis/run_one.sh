#!/usr/bin/env bash
# One (arm, session) C'-recipe RRR run: train + eval, `local_rrr_allen.sh final denseeye 9 600 <eid>` (exactly how the C' runs were launched).
# Usage: run_one.sh <arm> <eid>   arm in {ens_median_thr, ens_median_raw, eks_smooth_thr, eks_smooth_raw}
# The runner's "already running" check matches on the tag, which is the SAME in every arm root (mm_dense_rrr_trial_interp_conf_eye.<eid>),
# so two arms must never train one session at the same time: take a per-session lock first (mkdir is atomic).
set -u
arm=$1; eid=$2
D=/Users/dai/Documents/Phd/Research/brainwide_project/code/data
ARMS=$D/allen_vbn_eks_arms; LOCKS=$ARMS/.locks; mkdir -p "$LOCKS"
source /opt/miniconda3/etc/profile.d/conda.sh && conda activate brainwide
export BRAINWIDE_DATA=$ARMS/$arm                   # own neural/vocab links, own video/mm_keypoints, own checkpoints/ and local_rrr_logs/
export BRAINWIDE_MM_KEYPOINTS_JSON=$BRAINWIDE_DATA/mm_keypoints.allen.json
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; R=$(cd "$HERE/../../scripts" && pwd)/local_rrr_allen.sh
while ! mkdir "$LOCKS/$eid" 2>/dev/null; do sleep 60; done
trap 'rmdir "$LOCKS/$eid"' EXIT
echo "$(date '+%m-%d %T') start $arm $eid"
/opt/homebrew/bin/bash "$R" final denseeye 9 600 "$eid"; rc=$?
echo "$(date '+%m-%d %T') end   $arm $eid rc=$rc"
exit $rc
