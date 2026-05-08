#!/usr/bin/env python3
"""Final cross-architecture + MRR-hybrid synthesis table.

Assembles:
  (A) MRR Signed Hybrid — vi5k / composite_full / fisher / hybrid_full (10w) /
      hybrid_5seed (10w Nandi) / hybrid_5seed_w50 (50w Nandi).
  (B) Clements + Reck w50 cross-arch vanilla shrinkage (rank-ceiling universality).

Per row: mean across (seeds × modes), plus per-mode breakdown for the
paper's primary prior (fabrication_scale).

Usage:  PYTHONPATH=. python scripts/synthesis_table.py
"""
from __future__ import annotations

import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


MODE_LABEL = {
    "mode_fabrication_scale": "fab",
    "mode_weak_gaussian": "weak",
    "mode_no_prior": "none",
    "fabrication_scale": "fab",
    "weak_gaussian": "weak",
    "no_prior": "none",
    "fab": "fab",
    "weak": "weak",
    "noprior": "none",
    "none": "none",
}


def _mrr_harvest(run_dir: str, run_name: str) -> list[dict]:
    """MRR pilot schema: top-level mode_<name> keys with per-window list."""
    rows = []
    for sf in sorted(Path(run_dir).glob("seed_*.json")):
        d = json.loads(sf.read_text())
        seed = d.get("seed", -1)
        for mk in [k for k in d.keys() if k.startswith("mode_")]:
            wins = d[mk]
            if not isinstance(wins, list) or not wins:
                continue
            u = [w["acc_true"] for w in wins]
            c = [w["acc_cal"] for w in wins]
            o = [w.get("acc_oracle", float("nan")) for w in wins]
            n = len(wins)
            rows.append({
                "arch": "MRR", "run": run_name, "seed": seed,
                "mode": MODE_LABEL.get(mk, mk),
                "n_w": n,
                "uncal": sum(u)/n, "cal": sum(c)/n, "oracle": sum(o)/n,
                "delta": (sum(c)-sum(u))/n,
                "late10_cal": sum(c[-10:])/min(10, n),
                "w_last": c[-1],
            })
    return rows


def _clem_reck_harvest(run_dir: str, arch: str) -> list[dict]:
    """Clements/Reck list-of-windows schema — possibly nested by mode."""
    rows = []
    base = Path(run_dir)
    # Both layouts: {mode}/gaingrid_1p0/w50_baseline/seed_XXX.json OR gaingrid_1p0/w50_baseline/seed_XXX.json
    candidates: list[tuple[Path, str]] = []
    for md in base.iterdir():
        if not md.is_dir(): continue
        wd1 = md / "gaingrid_1p0" / "w50_baseline"
        wd2 = md / "w50_baseline"
        if wd1.exists():  candidates.append((wd1, MODE_LABEL.get(md.name, md.name)))
        elif wd2.exists(): candidates.append((wd2, MODE_LABEL.get(md.name, md.name)))
    # Top-level fab-only case
    top = base / "gaingrid_1p0" / "w50_baseline"
    if top.exists():
        candidates.append((top, "fab"))

    for wd, mode in candidates:
        for sf in sorted(wd.glob("seed_*.json")):
            d = json.loads(sf.read_text())
            if not isinstance(d, list) or not d: continue
            u = [w.get("acc_uncal") for w in d if w.get("acc_uncal") is not None]
            c = [w.get("acc_cal")   for w in d if w.get("acc_cal")   is not None]
            o = [w.get("acc_oracle") for w in d if w.get("acc_oracle") is not None]
            if not u or not c: continue
            seed = d[0].get("seed", -1)
            n = len(d)
            rows.append({
                "arch": arch, "run": f"{arch}_w50", "seed": seed, "mode": mode,
                "n_w": n,
                "uncal": sum(u)/len(u), "cal": sum(c)/len(c),
                "oracle": sum(o)/len(o) if o else float("nan"),
                "delta": (sum(c)/len(c) - sum(u)/len(u)),
                "late10_cal": sum(c[-10:])/min(10, n),
                "w_last": c[-1],
            })
    return rows


def _aggregate(rows: list[dict], run_key_getter):
    agg: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        agg[run_key_getter(r)].append(r)
    out = []
    for key, items in sorted(agg.items()):
        if not items: continue
        def _mean(k):
            vals = [x[k] for x in items if x[k] is not None and not (isinstance(x[k], float) and math.isnan(x[k]))]
            return sum(vals)/len(vals) if vals else float("nan")
        def _sem(k):
            vals = [x[k] for x in items if x[k] is not None and not (isinstance(x[k], float) and math.isnan(x[k]))]
            if len(vals) < 2: return 0.0
            return statistics.pstdev(vals) / math.sqrt(len(vals))
        out.append({
            "key": key, "n_seeds": len({x["seed"] for x in items}), "n": len(items),
            "uncal": _mean("uncal"), "cal": _mean("cal"), "oracle": _mean("oracle"),
            "delta": _mean("delta"), "delta_sem": _sem("delta"),
            "late10": _mean("late10_cal"),
            "w_last": _mean("w_last"),
        })
    return out


def main() -> None:
    rows = []
    # MRR — existing
    rows += _mrr_harvest("outputs/mrr_pilot_signed_hybrid_vi5k",          "MRR_vi5k")
    rows += _mrr_harvest("outputs/mrr_pilot_signed_hybrid_composite_full","MRR_composite")
    rows += _mrr_harvest("outputs/mrr_pilot_signed_hybrid_fisher",        "MRR_fisher")
    rows += _mrr_harvest("outputs/mrr_pilot_signed_hybrid_hybrid_sigma",  "MRR_hybrid_1s")
    rows += _mrr_harvest("outputs/mrr_pilot_signed_hybrid_hybrid_full",   "MRR_hybrid_2s")
    # MRR — new on Nandi (sync if exists)
    rows += _mrr_harvest("outputs/mrr_pilot_signed_hybrid_hybrid_5seed",      "MRR_hybrid_5s_10w")
    rows += _mrr_harvest("outputs/mrr_pilot_signed_hybrid_hybrid_5seed_w50",  "MRR_hybrid_5s_50w")
    # Cross-arch w50
    rows += _clem_reck_harvest("outputs/nandi_crossarch/clements_w50_s23", "Clements")
    rows += _clem_reck_harvest("outputs/nandi_crossarch/reck_w50_sidecar", "Reck")

    by_run_mode = _aggregate(rows, lambda r: (r["arch"], r["run"], r["mode"]))
    by_run      = _aggregate(rows, lambda r: (r["arch"], r["run"], "ALL"))

    H1 = f"{'arch':8s} {'run':>22s} {'mode':>5s}  {'ns':>2s} {'n':>3s}  {'u':>5s} {'c':>5s} {'o':>5s}  {'Δ':>8s}(± sem) {'late10':>6s} {'wend':>5s}"
    print("\n=== per mode (seed-averaged) ===")
    print(H1); print("-"*len(H1))
    for r in by_run_mode:
        arch, run, mode = r["key"]
        print(f"{arch:8s} {run:>22s} {mode:>5s}  {r['n_seeds']:>2d} {r['n']:>3d}  "
              f"{r['uncal']:.3f} {r['cal']:.3f} {r['oracle']:.3f}  "
              f"{r['delta']:+.4f}(±{r['delta_sem']:.4f}) {r['late10']:.3f} {r['w_last']:.3f}")

    print("\n=== all modes combined (paper headline) ===")
    print(H1); print("-"*len(H1))
    for r in by_run:
        arch, run, _ = r["key"]
        print(f"{arch:8s} {run:>22s} {'ALL':>5s}  {r['n_seeds']:>2d} {r['n']:>3d}  "
              f"{r['uncal']:.3f} {r['cal']:.3f} {r['oracle']:.3f}  "
              f"{r['delta']:+.4f}(±{r['delta_sem']:.4f}) {r['late10']:.3f} {r['w_last']:.3f}")


if __name__ == "__main__":
    main()
