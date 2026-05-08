"""Side-by-side summary: open-loop vs closed-loop task-recovery smoke.

Reads `outputs/task_recovery_pilot_smoke_openloop/seed_*.json` (pre-fix)
and `outputs/task_recovery_pilot_smoke/seed_*.json` (closed-loop v2) and
prints per-window means + per-seed recovery stats so we can see whether
closing the loop actually moved the needle.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent.parent
OPEN_DIR = ROOT / "outputs" / "task_recovery_pilot_smoke_openloop"
CLOSED_DIR = ROOT / "outputs" / "task_recovery_pilot_smoke"


def load_seeds(path: Path) -> dict[int, list[dict]]:
    out: dict[int, list[dict]] = {}
    for p in sorted(path.glob("seed_*.json")):
        rows = json.loads(p.read_text())
        seed = rows[0]["seed"] if rows else None
        if seed is not None:
            out[seed] = rows
    return out


def summarize(rows_by_seed: dict[int, list[dict]], label: str) -> None:
    seeds = sorted(rows_by_seed)
    print(f"\n=== {label}  (seeds={seeds}) ===")
    all_rec: list[float] = []
    all_floor: list[bool] = []
    per_seed_rec: dict[int, list[float]] = {}
    for s in seeds:
        recs = [r["recovery_ratio"] for r in rows_by_seed[s] if not math.isnan(r["recovery_ratio"])]
        per_seed_rec[s] = recs
        floors = [r["safety_floor_used"] for r in rows_by_seed[s]]
        if recs:
            print(f"  seed={s}  mean_rec={mean(recs):+.3f}  "
                  f"n={len(recs)}  "
                  f"floor_rate={sum(floors)/len(floors):.2f}")
        all_rec.extend(recs)
        all_floor.extend(floors)
    if all_rec:
        rec_sd = stdev(all_rec) if len(all_rec) > 1 else 0.0
        print(f"  ---")
        print(f"  POOLED  mean_rec={mean(all_rec):+.3f} ± {rec_sd:.3f}  "
              f"n={len(all_rec)}  "
              f"floor_rate={sum(all_floor)/len(all_floor):.2f}")

    print("\n  per-window (uncal / cal / oracle) means across seeds:")
    n_windows = max(len(v) for v in rows_by_seed.values())
    print("  w   uncal   cal     oracle  gap     recov")
    for w in range(n_windows):
        us, cs, os_, recs = [], [], [], []
        for s in seeds:
            if w < len(rows_by_seed[s]):
                r = rows_by_seed[s][w]
                us.append(r["acc_uncal"])
                cs.append(r["acc_cal"])
                os_.append(r["acc_oracle"])
                if not math.isnan(r["recovery_ratio"]):
                    recs.append(r["recovery_ratio"])
        if not us:
            continue
        u = mean(us); c = mean(cs); o = mean(os_)
        r_str = f"{mean(recs):+.3f}" if recs else "  nan "
        print(f"  {w:2d}  {u:.3f}  {c:.3f}  {o:.3f}  {o-u:+.3f}  {r_str}")


def paired_cal_minus_uncal(rows_by_seed: dict[int, list[dict]]) -> None:
    seeds = sorted(rows_by_seed)
    deltas: list[float] = []
    for s in seeds:
        for r in rows_by_seed[s]:
            deltas.append(r["acc_cal"] - r["acc_uncal"])
    if deltas:
        m = mean(deltas)
        sd = stdev(deltas) if len(deltas) > 1 else 0.0
        print(f"  paired (cal - uncal) mean = {m:+.4f}  sd = {sd:.4f}  "
              f"n = {len(deltas)}  "
              f"SE = {sd/math.sqrt(len(deltas)):.4f}")


def main() -> None:
    open_rows = load_seeds(OPEN_DIR)
    closed_rows = load_seeds(CLOSED_DIR)
    summarize(open_rows, "OPEN-LOOP (original report-only)")
    summarize(closed_rows, "CLOSED-LOOP v2 (counterfactual uncal)")

    print("\n=== Paired cal-uncal (per-window) ===")
    print("  OPEN-LOOP:")
    paired_cal_minus_uncal(open_rows)
    print("  CLOSED-LOOP:")
    paired_cal_minus_uncal(closed_rows)


if __name__ == "__main__":
    main()
