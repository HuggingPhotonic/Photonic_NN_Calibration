#!/bin/bash
# §11.9 PIN motion — one-shot Nandi deployment helper.
#
# PIN motion depends on Yan 2025 OpticalConvNetwork infrastructure that
# lives OUTSIDE this repo, at /Users/fans/code/PIN_code/pose_generate. For
# §11.8 we worked around this by running locally. §11.9 needs Nandi
# because the 120-task array would take ~55 h of local CPU wall.
#
# This script pushes:
#   1) the clean-methodology repo (current worktree) → ~/clean-methodology
#   2) Yan's PIN_code/pose_generate → ~/PIN_code/pose_generate
#      (selective — only the modules + data the driver actually uses)
#
# Dry-run support: DRY_RUN=1 bash setup_pin_motion.sh
#
# Verified 2026-04-24 against the aston-nandi-remote skill.

set -euo pipefail

REMOTE_HOST=nandi.campus.aston.ac.uk
REMOTE_USER=fengf1
REMOTE_REPO_DIR="~/clean-methodology"
REMOTE_YAN_DIR="~/PIN_code/pose_generate"

LOCAL_REPO="/Users/fans/code/.claude/worktrees/clean-methodology"
LOCAL_YAN="/Users/fans/code/PIN_code/pose_generate"

DRY_RUN="${DRY_RUN:-0}"
RSYNC_FLAGS="-avz --partial --stats"
[[ "$DRY_RUN" == "1" ]] && RSYNC_FLAGS="$RSYNC_FLAGS --dry-run"

echo "[setup] VPN check — resolving nandi.campus.aston.ac.uk ..."
host nandi.campus.aston.ac.uk >/dev/null || {
  echo "[setup] FAIL: DNS does not resolve. Ensure Aston VPN is up." >&2
  exit 1
}

echo "[setup] SSH probe ..."
ssh -o ConnectTimeout=10 -o BatchMode=yes "$REMOTE_USER@$REMOTE_HOST" 'echo OK' \
  || { echo "[setup] FAIL: SSH test." >&2; exit 1; }

# 1) Repo — exclude heavy/irrelevant dirs.
echo "[setup] rsync clean-methodology → $REMOTE_REPO_DIR ..."
rsync $RSYNC_FLAGS \
  --exclude='.git' \
  --exclude='__pycache__' \
  --exclude='.venv' \
  --exclude='logs' \
  --exclude='outputs' \
  --exclude='dataset_tmp' \
  --exclude='experiments/figures/_cache' \
  --exclude='data' \
  --exclude='*.tar.gz' \
  --exclude='z_paper_writing' \
  --exclude='_remote_data' \
  --exclude='fabricated_prior' \
  --exclude='.DS_Store' \
  --exclude='.claude' \
  --exclude='.vscode' \
  --exclude='docs' \
  "$LOCAL_REPO/" "$REMOTE_USER@$REMOTE_HOST:$REMOTE_REPO_DIR/"

# 2) Yan repo — only what the driver + refinement eval actually uses.
#    Trained checkpoint (pt_chkpt/) is the heavy item, ~140 MB. Data
#    (data/processed/*.npy) is lighter (a few MB per action).
echo "[setup] rsync Yan pose_generate → $REMOTE_YAN_DIR ..."
rsync $RSYNC_FLAGS \
  --exclude='__pycache__' \
  --exclude='.git' \
  --exclude='venv' \
  --exclude='result' \
  --exclude='to' \
  --exclude='*.ipynb_checkpoints' \
  --include='*.py' \
  --include='metrics/' --include='metrics/**' \
  --include='model/' --include='model/*.py' \
  --include='data/' --include='data/processed/' --include='data/processed/a0[12456789]*.npy' --include='data/processed/a1[0-9]*.npy' --include='data/processed/a20*.npy' \
  --include='ckpt_classification/' --include='ckpt_classification/199.pt' \
  --include='logs/' \
  --include='logs/ckpt_action1/'  --include='logs/ckpt_action1/99.pt' \
  --include='logs/ckpt_action5/'  --include='logs/ckpt_action5/99.pt' \
  --include='logs/ckpt_action15/' --include='logs/ckpt_action15/99.pt' \
  --exclude='*' \
  "$LOCAL_YAN/" "$REMOTE_USER@$REMOTE_HOST:$REMOTE_YAN_DIR/"

# 3) Sanity check on remote.
echo "[setup] remote sanity ..."
ssh "$REMOTE_USER@$REMOTE_HOST" bash -lc "'
set -e
cd $REMOTE_REPO_DIR
ls experiments/pin_motion_pilot/stage1b_v2_kalman.py >/dev/null
ls scripts/nandi/stage1b_v2_kalman_array.sbatch >/dev/null
cd $REMOTE_YAN_DIR
ls dataset.py dataset_for_classification.py train_classification.py train.py >/dev/null
ls data/processed/a01_s10_e01_skeleton3D.npy >/dev/null
ls ckpt_classification/199.pt >/dev/null
ls logs/ckpt_action1/99.pt >/dev/null
echo \"[remote] ok — repo + Yan + data + action1 ckpt present\"
'"

echo "[setup] done."
echo "[setup] next: ssh $REMOTE_USER@$REMOTE_HOST"
echo "[setup]       cd $REMOTE_REPO_DIR"
echo "[setup]       sbatch scripts/nandi/stage1b_v2_kalman_array.sbatch"
