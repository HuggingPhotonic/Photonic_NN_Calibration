#!/bin/bash
# §11.13.1 per-window pull + merge + analyze + figures.
# Idempotent: re-runs are safe.

set -euo pipefail
cd "$(dirname "$0")/../.."  # repo root

REMOTE="fengf1@nandi.campus.aston.ac.uk"
REMOTE_REPO="~/clean-methodology"

echo "=== rsync ε=5 outputs (job 30200) ==="
mkdir -p outputs/pin_motion_v2_perwin
rsync -az "${REMOTE}:${REMOTE_REPO}/outputs/pin_motion_v2_perwin/" \
    outputs/pin_motion_v2_perwin/ 2>&1 | tail -3
n_eps5=$(ls outputs/pin_motion_v2_perwin/ 2>/dev/null | wc -l | tr -d ' ')
echo "  ε=5: ${n_eps5} outputs"

echo ""
echo "=== rsync ε=20 outputs (job 30210) ==="
mkdir -p outputs/pin_motion_v2_perwin_eps20
rsync -az "${REMOTE}:${REMOTE_REPO}/outputs/pin_motion_v2_perwin_eps20/" \
    outputs/pin_motion_v2_perwin_eps20/ 2>&1 | tail -3
n_eps20=$(ls outputs/pin_motion_v2_perwin_eps20/ 2>/dev/null | wc -l | tr -d ' ')
echo "  ε=20: ${n_eps20} outputs"

echo ""
echo "=== rsync npz dumps for animation (sample seed 10835 only) ==="
mkdir -p logs/pin_motion_pilot/_perwin_dumps
for EPS in 5 20; do
  rsync -az "${REMOTE}:${REMOTE_REPO}/logs/pin_motion_pilot/dump_v2_pw_*_s10835_e${EPS}_W10*/" \
      logs/pin_motion_pilot/_perwin_dumps/ 2>&1 | tail -3 || true
done

# Merge into single ladder JSON for analyzer
TOTAL=$((n_eps5 + n_eps20))
if [ "${TOTAL}" -gt 0 ]; then
  echo ""
  echo "=== merge into ladder JSON (combined ε ladder) ==="
  STAMP=$(date +%Y%m%d_%H%M%S)
  MERGED="logs/pin_motion_pilot/stage1b_v2_perwin_combined_${STAMP}.json"

  # Manual merge — the existing merge script does eps × W; here we want both directories
  python3 << PYEOF
import json
from pathlib import Path
import re

PATTERN = re.compile(r"seed_(\d+)_eps_([0-9]+(?:\.[0-9]+)?)_W_(\d+)\.json")
all_files = []
for d in [Path("outputs/pin_motion_v2_perwin"), Path("outputs/pin_motion_v2_perwin_eps20")]:
    if d.exists():
        all_files.extend(sorted(d.glob("seed_*.json")))

by_cond = {}
seeds = set()
meta = None
for fp in all_files:
    m = PATTERN.search(fp.name)
    if not m: continue
    seed, eps, W = int(m.group(1)), float(m.group(2)), int(m.group(3))
    d = json.loads(fp.read_text())
    if meta is None:
        meta = {"tag": "perwin_combined", "action": d["action"], "config": d["config"]}
    if not d.get("ladder"): continue
    sr = d["ladder"][0]["seed_results"][0]
    by_cond.setdefault((eps, W), []).append(sr)
    seeds.add(seed)

new_ladder = []
for (eps, W), srs in sorted(by_cond.items()):
    srs_sorted = sorted(srs, key=lambda s: s["seed"])
    new_ladder.append({
        "eps_scale": eps, "W": W, "n_seeds": len(srs_sorted),
        "seed_results": srs_sorted,
    })
out = {**(meta or {}), "seeds": sorted(seeds), "ladder": new_ladder, "merged_at": "${STAMP}"}
Path("${MERGED}").parent.mkdir(parents=True, exist_ok=True)
Path("${MERGED}").write_text(json.dumps(out, indent=2))
print(f"merged {len(all_files)} files into ${MERGED}")
PYEOF

  echo ""
  echo "=== analyze per-window ==="
  python experiments/pin_motion_pilot/analyse_perwindow.py --in "${MERGED}"

  echo ""
  echo "=== render trajectory figure ==="
  python experiments/figures/pin_motion_section25_perwindow_trajectory.py --in "${MERGED}"
fi

# Render animation if we have a dump
DUMP_E5=$(ls logs/pin_motion_pilot/_perwin_dumps/seed10835_eps5_W10.npz 2>/dev/null | head -1)
if [ -n "${DUMP_E5}" ]; then
  echo ""
  echo "=== render animation (seed=10835 ε=5) ==="
  python experiments/figures/pin_motion_section25_perwindow_anim.py --npz "${DUMP_E5}"
fi
DUMP_E20=$(ls logs/pin_motion_pilot/_perwin_dumps/seed10835_eps20_W10.npz 2>/dev/null | head -1)
if [ -n "${DUMP_E20}" ]; then
  echo ""
  echo "=== render animation (seed=10835 ε=20) ==="
  python experiments/figures/pin_motion_section25_perwindow_anim.py --npz "${DUMP_E20}" \
    --out experiments/figures/pin_motion_section25_perwindow_anim_eps20.gif
fi

echo ""
echo "[DONE] pull+analyse complete (eps5=${n_eps5}, eps20=${n_eps20})"
