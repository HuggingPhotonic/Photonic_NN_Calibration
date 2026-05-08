"""Aggregate Nandi 6×5 ablation results into a per-condition table.

For each condition C1..C6 and each prior_mode, computes per-seed cal/unc/oracle
stats then summarizes (mean ± std across seeds).

Usage (run after rsync from Nandi):
    python -u experiments/mrr_pilot/nandi_abl/aggregate.py \
        --root outputs/mrr_nandi_abl_remote
"""
from __future__ import annotations
import argparse, json, glob, statistics as s
from pathlib import Path

CONDITIONS = [
    ("C1_phy_w10_s050",  "PHY  σ=0.05  w=10"),
    ("C2_phy_w30_s050",  "PHY  σ=0.05  w=30"),
    ("C3_froz_w30_s050", "FROZ σ=0.05  w=30"),
    ("C4_phy_w50_s050",  "PHY  σ=0.05  w=50"),
    ("C5_phy_w30_s030",  "PHY  σ=0.030 w=30"),
    ("C6_phy_w30_s080",  "PHY  σ=0.080 w=30"),
    ("D1_phy_w50_s030",  "PHY  σ=0.030 w=50"),
    ("D2_phy_w50_s050",  "PHY  σ=0.05  w=50 (replica)"),
    ("D3_phy_w50_s080",  "PHY  σ=0.080 w=50"),
    ("D4_froz_w50_s030", "FROZ σ=0.030 w=50"),
    ("D5_froz_w50_s050", "FROZ σ=0.05  w=50"),
    ("D6_froz_w50_s080", "FROZ σ=0.080 w=50"),
]
MODES = ("fabrication_scale", "weak_gaussian", "no_prior")

def sd(v): return s.stdev(v) if len(v) > 1 else 0.0

def per_seed_stats(seed_path: Path):
    j = json.loads(seed_path.read_text())
    out = {}
    for mode in MODES:
        recs = j.get(f"mode_{mode}", [])
        if not recs:
            continue
        cal = [r["acc_cal"] for r in recs]
        unc = [r["acc_true"] for r in recs]
        ora = j["oracle_acc"]
        commit = [r["commit_k"] for r in recs]
        floor = sum(1 for r in recs if r.get("floor_fired"))
        out[mode] = {
            "cal_mean": s.mean(cal), "cal_last": cal[-1], "cal_min": min(cal),
            "unc_mean": s.mean(unc), "unc_last": unc[-1],
            "ora": ora,
            "delta": s.mean(cal) - s.mean(unc),
            "pct_ge080": sum(1 for x in cal if x >= 0.80) / len(cal),
            "commit_avg": s.mean(commit),
            "floor_n": floor,
        }
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True,
                    help="Root dir containing mrr_nandi_abl/{C1..C6}/seed_*.json")
    args = ap.parse_args()

    # Header
    print(f"{'condition':25s} {'mode':18s}  cal_mean±sd   cal_last±sd   unc_mean±sd   Δ±sd      %≥0.80  commit  floor")
    print("=" * 130)

    for cond_id, label in CONDITIONS:
        cond_dir = args.root / cond_id
        if not cond_dir.exists():
            print(f"{label:25s} (no data at {cond_dir})")
            continue
        seed_files = sorted(cond_dir.glob("seed_*.json"))
        agg = {mode: {k: [] for k in ("cal_mean","cal_last","unc_mean","unc_last","delta","pct_ge080","commit_avg","floor_n")}
               for mode in MODES}
        for sf in seed_files:
            ps = per_seed_stats(sf)
            for mode, st in ps.items():
                for k in agg[mode]:
                    agg[mode][k].append(st[k])
        for mode in MODES:
            v = agg[mode]
            if not v["cal_mean"]:
                continue
            print(f"{label:25s} {mode:18s}  "
                  f"{s.mean(v['cal_mean']):.3f}±{sd(v['cal_mean']):.3f}  "
                  f"{s.mean(v['cal_last']):.3f}±{sd(v['cal_last']):.3f}  "
                  f"{s.mean(v['unc_mean']):.3f}±{sd(v['unc_mean']):.3f}  "
                  f"{s.mean(v['delta']):+.3f}±{sd(v['delta']):.3f}  "
                  f"{s.mean(v['pct_ge080']):.0%}    "
                  f"{s.mean(v['commit_avg']):.2f}    "
                  f"{s.mean(v['floor_n']):.1f}/30")
        print()

if __name__ == "__main__":
    main()
