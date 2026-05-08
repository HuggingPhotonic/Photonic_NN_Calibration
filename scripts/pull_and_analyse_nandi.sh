#!/bin/bash
# Pull Nandi 30w×5seed + drift-scan results, run analyses.
# Idempotent — safe to re-run.
set -euo pipefail
cd /Users/fans/code/.claude/worktrees/clean-methodology

NANDI="nandi.campus.aston.ac.uk"
NANDI_ROOT="/users/fengf1/projects/clean_methodology"

echo "[1/4] Rsync 30w results"
for b in anchor46 identity; do
    mkdir -p "outputs/task_recovery_30w_${b}"
    rsync -avh --progress --no-owner --no-group \
        "${NANDI}:${NANDI_ROOT}/outputs/task_recovery_30w_${b}/" \
        "outputs/task_recovery_30w_${b}/" 2>&1 | tail -10
done

echo "[2/4] Rsync drift-scan results"
for lv in low high; do
    mkdir -p "outputs/task_recovery_drift_${lv}"
    rsync -avh --progress --no-owner --no-group \
        "${NANDI}:${NANDI_ROOT}/outputs/task_recovery_drift_${lv}/" \
        "outputs/task_recovery_drift_${lv}/" 2>&1 | tail -5
done

echo "[3/4] analyse_30w_multiseed"
python -u -m experiments.task_recovery_pilot.analyse_30w_multiseed \
    --anchor-dir  outputs/task_recovery_30w_anchor46 \
    --identity-dir outputs/task_recovery_30w_identity \
    --out-dir outputs/_analysis 2>&1 | tail -10

echo "[4/4] analyse_drift_scan"
python -u -m experiments.task_recovery_pilot.analyse_drift_scan \
    --level-dir low:outputs/task_recovery_drift_low \
                 mid:outputs/task_recovery_30w_anchor46 \
                 high:outputs/task_recovery_drift_high \
    --out-dir outputs/_analysis 2>&1 | tail -10

# Confusion + transfer function figures for main (anchor-46 seed 0)
echo "[extra] per-bank viz for 30w anchor-46"
python -u -m experiments.task_recovery_pilot.viz_confusion_transfer \
    --output-dir outputs/task_recovery_30w_anchor46 \
    --ckpt outputs/task_recovery_hybrid_dr/classifier.pt \
    --seed-file outputs/task_recovery_30w_anchor46/seed_000.json \
    --windows 0 14 29 2>&1 | tail -3

echo "[DONE]"
