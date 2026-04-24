"""Merge §11.9 Nandi per-task outputs into a single ladder JSON the
existing analyse_v2_kalman.py expects.

Array tasks write outputs/pin_motion_v2_kalman/seed_NNN_eps_EE_W_WW.json —
each a full §11.9 driver JSON with a singleton ladder entry. This script
gathers all of them, reassembles the standard ladder structure, and
writes logs/pin_motion_pilot/stage1b_v2_kalman_nandi_<stamp>.json.

Usage:
    python scripts/nandi/merge_pin_v2_kalman.py \
        --in-dir outputs/pin_motion_v2_kalman \
        --out logs/pin_motion_pilot/stage1b_v2_kalman_nandi.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

NAME_RE = re.compile(r"seed_(\d+)_eps_([0-9]+(?:\.[0-9]+)?)_W_(\d+)\.json$")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    in_dir = Path(args.in_dir)
    files = sorted(in_dir.glob("seed_*_eps_*_W_*.json"))
    if not files:
        print(f"[merge] no files in {in_dir}", file=sys.stderr)
        return 1

    seeds: set[int] = set()
    by_cond: dict[tuple[float, int], list[dict]] = {}
    meta: dict | None = None
    for fp in files:
        m = NAME_RE.search(fp.name)
        if not m:
            print(f"[merge] skip (no match): {fp.name}", file=sys.stderr)
            continue
        data = json.loads(fp.read_text())
        if meta is None:
            meta = {
                "tag": "v2_kalman_nandi",
                "action": data["action"],
                "config": data["config"],
            }
        ladder = data["ladder"]
        if len(ladder) != 1:
            print(f"[merge] skip (non-singleton ladder len={len(ladder)}): {fp.name}", file=sys.stderr)
            continue
        row = ladder[0]
        seed_results = row["seed_results"]
        if len(seed_results) != 1:
            print(f"[merge] skip (non-singleton seed_results len={len(seed_results)}): {fp.name}", file=sys.stderr)
            continue
        key = (float(row["eps_scale"]), int(row["W"]))
        by_cond.setdefault(key, []).append(seed_results[0])
        seeds.add(int(seed_results[0]["seed"]))

    # Rebuild ladder.
    new_ladder: list[dict] = []
    for (eps, W), results in sorted(by_cond.items()):
        results_sorted = sorted(results, key=lambda r: r["seed"])
        pg = np.asarray([r["final"]["pred_gain"] for r in results_sorted])
        de = np.asarray([r["final"]["d_eff_proxy"] for r in results_sorted])
        new_ladder.append({
            "eps_scale": eps, "W": W,
            "n_seeds": len(results_sorted),
            "pred_gain": {"mean": float(pg.mean()),
                          "sd": float(pg.std(ddof=1)) if len(pg) > 1 else None},
            "d_eff_proxy": {"mean": float(de.mean()),
                            "sd": float(de.std(ddof=1)) if len(de) > 1 else None},
            "seed_results": results_sorted,
        })

    out = {
        "tag": meta["tag"] if meta else "v2_kalman_nandi",
        "action": meta["action"] if meta else None,
        "seeds": sorted(seeds),
        "config": meta["config"] if meta else {},
        "ladder": new_ladder,
        "wall_seconds": None,
        "merged_from": str(in_dir),
        "merged_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "n_files": len(files),
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"[merge] wrote {out_path}")
    print(f"[merge] conditions: {sorted(by_cond.keys())}")
    print(f"[merge] seeds: {sorted(seeds)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
