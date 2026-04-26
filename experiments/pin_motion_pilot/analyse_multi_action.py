"""§11.11 multi-action analyzer (Yan-aligned protocol).

Reads outputs/pin_motion_v2_multiaction/seed_*_act_A_eps_E_W_W.json files,
groups by (action, eps, W), computes recovered_frac stats per group, and
applies §11.11 PASS criteria per new action.

PASS_a (per PREREG §11.11(e), updated for §11.13 Yan-aligned semantics):
  mpjpe_recovered_frac(W=5, ε=5) ≥ 0.20 AND
  paired-Wilcoxon W=5 vs W=1 across seeds gives p < 0.10.

Decision: PASS at all 3 actions {1,5,15} → "calibration generalises across
motion classes". PARTIAL/FAIL handled per §11.11(e).
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from scipy import stats

NAME_RE = re.compile(r"seed_(\d+)_act_(\d+)_eps_([0-9]+(?:\.[0-9]+)?)_W_(\d+)\.json$")


def _load(in_dir: Path) -> dict:
    by_key: dict[tuple[int, float, int], list[dict]] = {}
    for fp in sorted(in_dir.glob("seed_*_act_*.json")):
        m = NAME_RE.search(fp.name)
        if not m:
            continue
        seed = int(m.group(1))
        act = int(m.group(2))
        eps = float(m.group(3))
        W = int(m.group(4))
        d = json.loads(fp.read_text())
        if not d.get("ladder"):
            continue
        sr = d["ladder"][0]["seed_results"][0]
        sr["_seed"] = seed
        by_key.setdefault((act, eps, W), []).append(sr)
    return by_key


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--threshold-mpjpe-rec", type=float, default=0.20,
                    help="PASS threshold (PREREG §11.11(e))")
    args = ap.parse_args()

    in_dir = Path(args.in_dir)
    if not in_dir.exists():
        raise FileNotFoundError(in_dir)
    by_key = _load(in_dir)
    if not by_key:
        print(f"no files in {in_dir}")
        return 1

    print("=" * 100)
    print(f"§11.11 multi-action analysis — {in_dir}")
    print("=" * 100)
    print(f"{'act':>4} {'eps':>4} {'W':>3} {'N':>3}  "
          f"{'pred_rec':>16} {'mpjpe_rec':>16} "
          f"{'mpjpe_oracle':>14} {'mpjpe_uncal':>13} {'mpjpe_cal':>11}")
    print("-" * 100)

    out: dict = {"by_condition": {}, "PASS_per_action_eps5_W5": {}}

    for (act, eps, W), srs in sorted(by_key.items()):
        n = len(srs)
        prec = np.array([s["final"]["pred_recovered_frac"] for s in srs])
        mrec = np.array([s["final"].get("mpjpe_recovered_frac", np.nan) for s in srs])
        m_orc = np.array([s["final"].get("mpjpe_oracle_vs_gt", np.nan) for s in srs])
        m_unc = np.array([s["final"].get("mpjpe_uncal_vs_gt", np.nan) for s in srs])
        m_cal = np.array([s["final"].get("mpjpe_cal_vs_gt", np.nan) for s in srs])

        sd_p = prec.std(ddof=1) if n > 1 else 0.0
        sd_m = mrec.std(ddof=1) if n > 1 else 0.0

        print(f"{act:>4d} {eps:>4.0f} {W:>3d} {n:>3d}  "
              f"{prec.mean():+7.3f}±{sd_p:5.3f}  "
              f"{mrec.mean():+7.3f}±{sd_m:5.3f}  "
              f"{m_orc.mean():>14.4f} {m_unc.mean():>13.4f} {m_cal.mean():>11.4f}")

        out["by_condition"][f"act{act}_eps{eps:.0f}_W{W}"] = {
            "action": act, "eps": eps, "W": W, "n_seeds": n,
            "pred_rec_mean": float(prec.mean()),
            "mpjpe_rec_mean": float(mrec.mean()),
            "pred_rec_sd": float(sd_p),
            "mpjpe_rec_sd": float(sd_m),
            "seeds": [s["_seed"] for s in srs],
        }

    # PASS per action at ε=5 W=5
    print()
    print(f"§11.11 PASS criterion (mpjpe_rec ≥ {args.threshold_mpjpe_rec} at ε=5 W=5):")
    for act in sorted(set(k[0] for k in by_key)):
        key = (act, 5.0, 5)
        if key not in by_key:
            continue
        srs = by_key[key]
        mrec = np.array([s["final"].get("mpjpe_recovered_frac", np.nan) for s in srs])
        passes = bool(mrec.mean() >= args.threshold_mpjpe_rec) and not np.isnan(mrec.mean())
        out["PASS_per_action_eps5_W5"][int(act)] = passes
        print(f"  action={act}: mean mpjpe_rec={mrec.mean():+.3f}  → {'PASS' if passes else 'FAIL'}")

    # Paired Wilcoxon W=5 vs W=1 per (action, eps)
    print()
    print("Paired Wilcoxon (W=5 vs W=1) per (action, eps):")
    for act in sorted(set(k[0] for k in by_key)):
        for eps in sorted(set(k[1] for k in by_key if k[0] == act)):
            k1 = (act, eps, 1)
            k5 = (act, eps, 5)
            if k1 not in by_key or k5 not in by_key:
                continue
            srs1 = by_key[k1]
            srs5 = by_key[k5]
            seed_to_mrec1 = {s["_seed"]: s["final"].get("mpjpe_recovered_frac", np.nan) for s in srs1}
            seed_to_mrec5 = {s["_seed"]: s["final"].get("mpjpe_recovered_frac", np.nan) for s in srs5}
            common = sorted(set(seed_to_mrec1) & set(seed_to_mrec5))
            if len(common) < 3:
                continue
            d1 = np.array([seed_to_mrec1[s] for s in common])
            d5 = np.array([seed_to_mrec5[s] for s in common])
            diffs = d5 - d1
            try:
                w, p = stats.wilcoxon(diffs, alternative="greater")
            except ValueError:
                w, p = None, None
            print(f"  act={act} eps={eps:.0f}: W5−W1 mean={diffs.mean():+.3f} "
                  f"n={len(common)}  Wilcoxon p={p}")

    out_path = Path(args.out) if args.out else (in_dir / "_analysis_yan.json")
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nwrote: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
