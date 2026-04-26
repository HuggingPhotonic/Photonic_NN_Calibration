"""§11.13.1 per-window analyzer.

Reads merged ladder JSON (each seed_result has per_window list of W entries),
computes per-window mean ± SD across seeds, and reports:
  - oracle constant baseline (mpjpe / fid / kid / diversity)
  - uncal trajectory: mean ± SD per window
  - cal trajectory: mean ± SD per window
  - mpjpe_recovered_frac trajectory per window

Verifies user expectation:
  1. uncal degrades (metrics rise with w)
  2. cal stays near oracle (recovered_frac > 0 in early windows, mild
     decline in later windows)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_path", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    in_path = Path(args.in_path)
    d = json.loads(in_path.read_text())

    print("=" * 110)
    print(f"§11.13.1 per-window analysis — {in_path.name}")
    print("=" * 110)

    out: dict = {"by_condition": {}}

    for row in d["ladder"]:
        eps = float(row["eps_scale"])
        W = int(row["W"])
        srs = row["seed_results"]
        n = len(srs)
        if n == 0 or "per_window" not in srs[0]:
            print(f"skip eps={eps} W={W}: no per_window data")
            continue

        # Stack per-window arrays across seeds
        keys = ["mpjpe_oracle_vs_gt", "mpjpe_uncal_vs_gt", "mpjpe_cal_vs_gt",
                "mpjpe_recovered_frac",
                "fid_oracle", "fid_uncal", "fid_cal",
                "kid_oracle", "kid_uncal", "kid_cal",
                "diversity_oracle", "diversity_uncal", "diversity_cal"]
        stacked: dict[str, np.ndarray] = {}
        for k in keys:
            try:
                arr = np.array([[w[k] for w in s["per_window"]] for s in srs])
                stacked[k] = arr  # shape (N_seeds, W)
            except KeyError:
                stacked[k] = np.full((n, W), np.nan)

        print(f"\n--- ε={eps:.0f} W={W} N={n} ---")
        print(f"{'w':>3} | "
              f"{'MPJPE_orc':>10} {'MPJPE_unc':>10} {'MPJPE_cal':>10} {'rec_frac':>9} | "
              f"{'FID_orc':>9} {'FID_unc':>9} {'FID_cal':>9}")
        print("-" * 110)
        for w in range(W):
            mo = stacked["mpjpe_oracle_vs_gt"][:, w].mean()
            mu = stacked["mpjpe_uncal_vs_gt"][:, w].mean()
            mc = stacked["mpjpe_cal_vs_gt"][:, w].mean()
            mr = stacked["mpjpe_recovered_frac"][:, w].mean()
            fo = stacked["fid_oracle"][:, w].mean()
            fu = stacked["fid_uncal"][:, w].mean()
            fc = stacked["fid_cal"][:, w].mean()
            print(f"{w:>3d} | "
                  f"{mo:>10.4f} {mu:>10.4f} {mc:>10.4f} {mr:>+9.3f} | "
                  f"{fo:>9.3f} {fu:>9.3f} {fc:>9.3f}")

        # Trajectory checks (user's expectation)
        unc_traj = stacked["mpjpe_uncal_vs_gt"].mean(axis=0)
        cal_traj = stacked["mpjpe_cal_vs_gt"].mean(axis=0)
        unc_drift = unc_traj[-1] - unc_traj[0]  # >0 expected (uncal degrades)
        cal_drift = cal_traj[-1] - cal_traj[0]  # mild expected (cal stable)
        rec_traj = stacked["mpjpe_recovered_frac"].mean(axis=0)
        early_rec = rec_traj[:max(1, W // 3)].mean()  # early windows recovery
        late_rec = rec_traj[-max(1, W // 3):].mean()   # late windows recovery

        print(f"\n  uncal trajectory: w=0 → w=W-1 = {unc_traj[0]:.4f} → {unc_traj[-1]:.4f}  "
              f"(Δ={unc_drift:+.4f}, expected positive = degrading) "
              f"{'✓' if unc_drift > 0 else '✗'}")
        print(f"  cal trajectory:   w=0 → w=W-1 = {cal_traj[0]:.4f} → {cal_traj[-1]:.4f}  "
              f"(Δ={cal_drift:+.4f}, expected mild)")
        print(f"  recovered_frac early (w=0..{W//3-1}): mean={early_rec:+.3f}  "
              f"{'✓ stable' if early_rec > 0.30 else '⚠'}")
        print(f"  recovered_frac late  (w={2*W//3}..{W-1}): mean={late_rec:+.3f}")

        cond_summary = {
            "eps": eps, "W": W, "n_seeds": n,
            "uncal_traj_mean": unc_traj.tolist(),
            "cal_traj_mean": cal_traj.tolist(),
            "oracle_traj_mean": stacked["mpjpe_oracle_vs_gt"].mean(axis=0).tolist(),
            "rec_frac_traj_mean": rec_traj.tolist(),
            "uncal_drift_w0_wN": float(unc_drift),
            "cal_drift_w0_wN": float(cal_drift),
            "early_rec_frac": float(early_rec),
            "late_rec_frac": float(late_rec),
            "uncal_degrades": bool(unc_drift > 0),
            "early_window_PASS": bool(early_rec > 0.30),
        }
        out["by_condition"][f"eps{eps:.0f}_W{W}"] = cond_summary

    out_path = Path(args.out) if args.out else in_path.with_suffix(".perwin_analysis.json")
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nwrote: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
