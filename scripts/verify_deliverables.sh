#!/bin/bash
# Verify all SUMMARY.md / FIGURE_CAPTIONS.md referenced artefacts exist.
set -u
cd /Users/fans/code/.claude/worktrees/clean-methodology
missing=0
check() {
    if [ ! -e "$1" ]; then
        echo "MISSING: $1"
        missing=$((missing+1))
    else
        size=$(stat -f %z "$1" 2>/dev/null || stat -c %s "$1" 2>/dev/null)
        echo "  OK ($(printf '%7d' ${size:-?}) B): $1"
    fi
}

echo "== Main deliverables =="
check outputs/_analysis/SUMMARY.md
check outputs/_analysis/FIGURE_CAPTIONS.md

echo "== Main figures =="
check outputs/_analysis/bank_comparison_5banks.pdf
check outputs/_analysis/bank_comparison_5banks.png
check outputs/_analysis/summary_bank_comparison_5banks.md
check outputs/_analysis/prior_comparison_10w/bank_comparison.pdf
check outputs/_analysis/prior_comparison_10w/summary_bank_comparison.md
check outputs/_analysis/vi_multistart.pdf

echo "== 30w × 5seed (Nandi) =="
for b in anchor46 identity; do
    check outputs/task_recovery_30w_$b/seed_000.json
    check outputs/task_recovery_30w_$b/seed_001.json
    check outputs/task_recovery_30w_$b/seed_002.json
    check outputs/task_recovery_30w_$b/seed_003.json
    check outputs/task_recovery_30w_$b/seed_004.json
done
check outputs/_analysis/30w_multiseed.pdf

echo "== Drift scan (Nandi) =="
for lv in low high; do
    check outputs/task_recovery_drift_$lv/seed_000.json
    check outputs/task_recovery_drift_$lv/seed_001.json
    check outputs/task_recovery_drift_$lv/seed_002.json
done
check outputs/_analysis/drift_scan.pdf

echo "== FIM spectrum =="
check outputs/task_recovery_hybrid_kscan/fim_spectrum.pdf

echo "== Per-bank viz (local smokes) =="
for bank in random_46 adjacent_46 identity_46 weak_prior; do
    subdir="outputs/task_recovery_ablation_${bank}"
    [ "$bank" = "weak_prior" ] && subdir="outputs/task_recovery_weak_prior"
    check $subdir/recovery_rms_compare.pdf
    check $subdir/confusion_matrix.pdf
    check $subdir/transfer_function.pdf
done

echo "== VI diagnostics =="
check outputs/task_recovery_hybrid_kscan/diag_vi_multistart_offline_w020.json
check outputs/task_recovery_hybrid_k46/diag_vi_multistart_offline_w009.json

echo "== Gauge-corrected fidelity (Supp. Fig. S5) =="
check outputs/_analysis/gauge_fidelity_anchor46.json
check outputs/_analysis/gauge_fidelity_random46.json
check outputs/_analysis/gauge_fidelity_identity16_30w.json
check outputs/_analysis/gauge_fidelity.pdf
check outputs/_analysis/gauge_fidelity.png

echo "== Results-section draft =="
check outputs/_analysis/RESULTS_SECTION_DRAFT.md

echo ""
if [ $missing -eq 0 ]; then
    echo "ALL DELIVERABLES PRESENT"
    exit 0
else
    echo "MISSING: $missing artefact(s)"
    exit 1
fi
