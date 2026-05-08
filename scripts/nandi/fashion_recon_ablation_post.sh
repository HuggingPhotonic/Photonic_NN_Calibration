#!/usr/bin/env bash
# fashion_recon_ablation_post.sh — auto-pipeline invoked when the Fashion
# reconstruction §2.3 ablation array reaches 48/48.
#
# Run from repo root. Emits one line per stage so the Monitor can relay.
#
# Stages:
#   1. rsync 4 remote cells back into outputs/<arch>_s23sidecar_fashion_recon_remote/
#   2. sanity-check merged counts (expect 12 seeds per cell, 50 windows each)
#   3. paired FAB − NO_PRIOR RMSE/PSNR/SSIM stats, Clem + Reck
#   4. window-curve figure (reconstruction analogue of fashion_window_curves.py)
set -u
set -o pipefail

export PATH="/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin:/usr/local/bin:${PATH:-}"

REMOTE=fengf1@nandi.campus.aston.ac.uk
REMOTE_ROOT=scratch/tr_fashion_recon/outputs
REPO=/Users/fans/code/.claude/worktrees/clean-methodology

cd "$REPO" || { echo "post: cd repo failed"; exit 1; }

echo "post:01 rsync start"
for SPEC in \
  "clem:fab:task_recovery_s23sidecar_fashion_recon/fab/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50" \
  "clem:noprior:task_recovery_s23sidecar_fashion_recon/noprior/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50" \
  "reck:fab:task_recovery_reck_s23sidecar_fashion_recon/fab/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50" \
  "reck:noprior:task_recovery_reck_s23sidecar_fashion_recon/noprior/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50"; do
  IFS=: read -r A P SUB <<< "$SPEC"
  if [ "$A" = "clem" ]; then
    LOCAL="outputs/task_recovery_s23sidecar_fashion_recon_remote/$P/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50"
  else
    LOCAL="outputs/task_recovery_reck_s23sidecar_fashion_recon_remote/$P/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50"
  fi
  mkdir -p "$LOCAL"
  if rsync -azq "$REMOTE:$REMOTE_ROOT/$SUB/" "$LOCAL/" 2>/tmp/rsync.err; then
    N=$(ls -1 "$LOCAL"/seed_*.json 2>/dev/null | wc -l | tr -d ' ')
    echo "post:01 rsync $A/$P ok  local_seeds=$N"
  else
    echo "post:01 rsync $A/$P FAILED (see /tmp/rsync.err)"
  fi
done

echo "post:02 sanity-check"
for SPEC in \
  "clem/fab:outputs/task_recovery_s23sidecar_fashion_recon_remote/fab/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50" \
  "clem/noprior:outputs/task_recovery_s23sidecar_fashion_recon_remote/noprior/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50" \
  "reck/fab:outputs/task_recovery_reck_s23sidecar_fashion_recon_remote/fab/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50" \
  "reck/noprior:outputs/task_recovery_reck_s23sidecar_fashion_recon_remote/noprior/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50"; do
  IFS=: read -r TAG D <<< "$SPEC"
  N=$(ls -1 "$D"/seed_*.json 2>/dev/null | wc -l | tr -d ' ')
  echo "post:02 $TAG  $N/12 seeds"
done

# Paired stats for reconstruction.
echo "post:03 recon paired stats"
python3 - <<'PY' > /tmp/post_fashion_recon_stats.log 2>&1
import json, math, os
from pathlib import Path
import numpy as np

CELLS = {
    ("clem","fab"):     "outputs/task_recovery_s23sidecar_fashion_recon_remote/fab/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50",
    ("clem","noprior"): "outputs/task_recovery_s23sidecar_fashion_recon_remote/noprior/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50",
    ("reck","fab"):     "outputs/task_recovery_reck_s23sidecar_fashion_recon_remote/fab/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50",
    ("reck","noprior"): "outputs/task_recovery_reck_s23sidecar_fashion_recon_remote/noprior/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50",
}

def load_cell(path):
    recs = {}
    for f in sorted(Path(path).glob("seed_*.json")):
        try:
            d = json.loads(f.read_text())
            if isinstance(d, list) and len(d) >= 50:
                sid = int(f.stem.split("_")[-1])
                recs[sid] = d[:50]
        except Exception as e:
            print(f"skip {f}: {e}")
    return recs

cells = {k: load_cell(v) for k, v in CELLS.items()}
for k, v in cells.items(): print(f"{k} n={len(v)}")

def finalw_pairing(arch, metric="rmse_cal"):
    fab = cells[(arch,"fab")]
    npr = cells[(arch,"noprior")]
    common = sorted(set(fab) & set(npr))
    vals = np.array([
        [fab[s][-1][metric], npr[s][-1][metric]] for s in common
    ])
    if not len(common):
        return None
    d = vals[:,0] - vals[:,1]
    ci = 1.96 * d.std(ddof=1) / math.sqrt(max(len(d),1)) if len(d) > 1 else float("nan")
    return dict(n=len(common), fab=float(vals[:,0].mean()), npr=float(vals[:,1].mean()),
                delta=float(d.mean()), ci=float(ci))

for metric in ("rmse_cal","psnr_cal","ssim_cal"):
    print(f"\n=== Fashion-MNIST recon paired FAB-NPR @ w=50  ({metric}) ===")
    print(f"{'arch':>6} {'n':>3} {'FAB':>8} {'NPR':>8} {'Δ':>9} {'±CI95':>8}")
    for arch in ("clem","reck"):
        r = finalw_pairing(arch, metric)
        if r:
            print(f"{arch:>6} {r['n']:>3} {r['fab']:>8.3f} {r['npr']:>8.3f} "
                  f"{r['delta']:>+9.3f} {r['ci']:>8.3f}")
PY
[ -f /tmp/post_fashion_recon_stats.log ] && cat /tmp/post_fashion_recon_stats.log
echo "post:03 recon stats ok -> /tmp/post_fashion_recon_stats.log"

# Window-curve figure for reconstruction (if the plotting script exists).
echo "post:04 recon window-curve figure"
if [ -f experiments/figures/fashion_recon_window_curves.py ]; then
  python3 experiments/figures/fashion_recon_window_curves.py > /tmp/post_fashion_recon_fig.log 2>&1 \
    && echo "post:04 recon figure ok" \
    || echo "post:04 recon figure FAILED (see /tmp/post_fashion_recon_fig.log)"
else
  echo "post:04 fashion_recon_window_curves.py missing — skipped"
fi

echo "post:DONE"
