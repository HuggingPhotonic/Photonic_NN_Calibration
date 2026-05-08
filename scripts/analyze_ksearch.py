#!/usr/bin/env python3
"""Analyze k-line-search commit results vs binary-floor baseline.

Given two run directories (baseline: PHYSICS_RELAY + binary floor;
experimental: PHYSICS_RELAY + k-line-search), print per-mode paired
stats at w=0, 4, 9 including:
  - acc_cal mean ± SEM
  - paired Δ acc_cal (t-statistic)
  - floor-fire rate
  - k-distribution (experimental only)

Usage:
  python scripts/analyze_ksearch.py \
      --baseline outputs/mrr_pilot_signed_hybrid_hybrid_5seed_physics \
      --ksearch outputs/mrr_pilot_signed_hybrid_hybrid_2seed_physics_ksearch \
      --windows 0,4,9
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def harvest(run_dir: Path):
    per_mode_cal, per_mode_floor, per_mode_k = {}, {}, {}
    oracle = []
    for f in sorted(Path(run_dir).glob("seed_*.json")):
        rec = json.loads(f.read_text())
        oracle.append(rec.get("oracle_acc", float("nan")))
        for k_field, v in rec.items():
            if k_field.startswith("mode_") and isinstance(v, list):
                m = k_field[5:]
                per_mode_cal.setdefault(m, []).append([w["acc_cal"] for w in v])
                per_mode_floor.setdefault(m, []).append([int(w["floor_fired"]) for w in v])
                per_mode_k.setdefault(m, []).append(
                    [float(w.get("commit_k", float("nan"))) for w in v]
                )
    return {
        "cal": {m: np.asarray(v) for m, v in per_mode_cal.items()},
        "floor": {m: np.asarray(v) for m, v in per_mode_floor.items()},
        "k": {m: np.asarray(v) for m, v in per_mode_k.items()},
        "oracle": float(np.nanmean(oracle)) if oracle else float("nan"),
        "n_seeds": len(oracle),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", type=Path, required=True)
    ap.add_argument("--ksearch", type=Path, required=True)
    ap.add_argument("--windows", type=str, default="0,4,9")
    args = ap.parse_args()

    wins = [int(x) for x in args.windows.split(",")]
    A = harvest(args.baseline)
    B = harvest(args.ksearch)
    print(f"BASELINE: {args.baseline}  n_seeds={A['n_seeds']}  oracle={A['oracle']:.4f}")
    print(f"KSEARCH:  {args.ksearch}  n_seeds={B['n_seeds']}  oracle={B['oracle']:.4f}")
    print()
    n = min(A["n_seeds"], B["n_seeds"])
    print(f"Paired comparison on first {n} seeds.\n")
    print(f"{'mode':<18} {'w':>3} {'BASE mean±sem':>20} {'K mean±sem':>20} "
          f"{'Δ mean':>9} {'t_paired':>9} {'floor_base':>10} {'floor_k':>8}")
    print("-" * 110)
    for mode in ["fabrication_scale", "weak_gaussian", "no_prior"]:
        if mode not in A["cal"] or mode not in B["cal"]:
            continue
        aA = A["cal"][mode][:n]
        aB = B["cal"][mode][:n]
        fA = A["floor"][mode][:n]
        fB = B["floor"][mode][:n]
        for w in wins:
            mA, sA = aA[:, w].mean(), aA[:, w].std(ddof=0) / math.sqrt(n)
            mB, sB = aB[:, w].mean(), aB[:, w].std(ddof=0) / math.sqrt(n)
            d = aB[:, w] - aA[:, w]
            md = d.mean()
            sd = d.std(ddof=1) / math.sqrt(n) if n > 1 else float("nan")
            t = md / sd if sd else float("nan")
            fr_a = fA[:, w].mean()
            fr_b = fB[:, w].mean()
            print(f"{mode:<18} {w:>3} {mA:>8.4f}±{sA:<9.4f} {mB:>8.4f}±{sB:<9.4f} "
                  f"{md:>+9.4f} {t:>+9.3f} {fr_a:>10.2f} {fr_b:>8.2f}")
        print()

    # k-distribution
    print("k-distribution in ksearch (fab, all seeds all windows):")
    if "fabrication_scale" in B["k"]:
        ks = B["k"]["fabrication_scale"].flatten()
        vals, counts = np.unique(ks, return_counts=True)
        for v, c in zip(vals, counts):
            print(f"  k={v:.2f}: n={c} ({100*c/len(ks):.0f}%)")


if __name__ == "__main__":
    main()
