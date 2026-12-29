#!/bin/bash
#SBATCH -A bezq-delta-cpu
#SBATCH --job-name="eks_qc_video"
#SBATCH --partition=cpu
#SBATCH -c 4
#SBATCH -t 01:00:00
#SBATCH --mem=8G
#SBATCH --export=ALL
#SBATCH -o /u/xdai3/brainwide_share/skills/mighty_mouse_encoding/Allen/eks_analysis/qc/render_video_%j.log

# QC videos of the Mighty Mouse tracking on Allen VBN: raw draw0 (top) vs EKS (bottom), body + face camera,
# one 8-s mp4 per session. Port of pose2visual's scripts/delta/qc/render_video.sh (python -m pose2visual.qc.video).
#
#   sbatch render_video.sh                                            all 10 sessions of $EIDS_FILE, 8 s each
#   sbatch --export=ALL,SESSIONS="1062755779 1048189115" render_video.sh   some sessions
#   sbatch --export=ALL,DURATION=12,START_TIME=1830,TAG=t1830 render_video.sh   fixed window (START_TIME in session s)
#   sbatch --export=ALL,EXTRA="--conf_threshold 0 --labels on" render_video.sh   any extra flags of the python script
#
# Output: $OUT_DIR/eks_qc.<session>.all.body_face.t<start>s_<duration>s[.<tag>].mp4 + .json (window, frames, keypoints).
# About 1 min per session (reading the 3 parquet tables per camera dominates). Wall clock: 1 h covers 10 sessions.

exec 2>&1
source ~/.bashrc
conda activate brainwide
command -v ffmpeg > /dev/null 2>&1 || module load ffmpeg/7.1

REPO=/u/xdai3/brainwide_share
QC=$REPO/skills/mighty_mouse_encoding/Allen/eks_analysis/qc
EKS_ROOT="${EKS_ROOT:-/projects/beez/xdai3/allen_vbn_mm_eks/eks_default}"
ALLEN_ROOT="${ALLEN_ROOT:-/projects/beez/laharon/allen_vbn}"
OUT_DIR="${OUT_DIR:-$EKS_ROOT/qc/video_qc}"
EIDS_FILE="${EIDS_FILE:-/work/nvme/bezq/xdai3/allen_vbn_brainwide_clean/eids.txt}"
SESSIONS="${SESSIONS:-$(grep -vE '^\s*(#|$)' "$EIDS_FILE" | tr '\n' ' ')}"
DURATION="${DURATION:-8}"
CONF="${CONF:-0.7}"
DRAW="${DRAW:-0}"
ARGS=(--eid $SESSIONS --eks_root "$EKS_ROOT" --allen_root "$ALLEN_ROOT" --out_dir "$OUT_DIR"
      --duration "$DURATION" --conf_threshold "$CONF" --draw "$DRAW")
[ -n "${START_TIME:-}" ] && ARGS+=(--start_time "$START_TIME")
[ -n "${TAG:-}" ] && ARGS+=(--tag "$TAG")
[ -n "${OVERWRITE:-}" ] && ARGS+=(--overwrite)
[ -n "${EXTRA:-}" ] && ARGS+=($EXTRA)

echo "[$(date +'%Y-%m-%d %H:%M:%S')] eks qc video for sessions: $SESSIONS"
echo "eks root: $EKS_ROOT | out: $OUT_DIR | duration ${DURATION}s | gate > $CONF | raw seed draw$DRAW"
echo "=== executing ==="
echo python -I "$QC/render_eks_video_allen.py" "${ARGS[@]}"
STATUS=0
OMP_NUM_THREADS=2 python -I "$QC/render_eks_video_allen.py" "${ARGS[@]}" || STATUS=$?

echo "[$(date +'%Y-%m-%d %H:%M:%S')] Job Done (exit status ${STATUS})."
ls -la "$OUT_DIR"/*.mp4 2> /dev/null
conda deactivate
exit "${STATUS}"
