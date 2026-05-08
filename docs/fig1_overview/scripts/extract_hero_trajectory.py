"""Extract the hero deployment-gap trajectory:
Clements Fashion-MNIST at σ=0.020, all 8 seeds — oracle / uncalibrated /
FAB-calibrated / Weak-calibrated / NoPrior-calibrated mean ± 95% CI per
window. Used by Fig. 1 panel (a) gap teaser AND panel (d) hero result.
"""
import json, glob, numpy as np
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
ROOT = REPO / "_remote_data" / "clem_sigma_sweep" / "sig020"
SUFFIX = "gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50"
OUT = REPO / "docs" / "fig1_overview" / "source_data" / "hero_trajectory_clem_fashion_sig020.json"


def load(prior):
    files = sorted((ROOT / prior / SUFFIX).glob("seed_*.json"))
    arr_cal, arr_un, arr_or = [], [], []
    for f in files:
        d = json.loads(f.read_text())
        arr_cal.append([r.get("acc_cal") for r in d])
        arr_un.append([r.get("acc_uncal") for r in d])
        arr_or.append([r.get("acc_oracle") for r in d])
    return (np.array(arr_cal, dtype=float),
            np.array(arr_un, dtype=float),
            np.array(arr_or, dtype=float))


def stats(a):
    n = a.shape[0]
    mean = np.nanmean(a, axis=0).tolist()
    se = (np.nanstd(a, axis=0, ddof=1) / np.sqrt(n)).tolist()
    ci = [1.96 * s for s in se]
    return {"mean": mean, "ci95": ci, "n": int(n)}


def main():
    out = {"meta": {
        "architecture": "Clements 16-mode",
        "task": "classification",
        "dataset": "Fashion-MNIST",
        "sigma_theta_step_rad_per_window": 0.020,
        "P_pool": 500,
        "n_windows": 50,
        "n_seeds_per_prior": 8,
        "purpose": "Fig. 1 panel (a) deployment-gap teaser + panel (d) hero",
    }}
    for prior in ("fab", "weak", "noprior"):
        cal, un, ora = load(prior)
        out[f"{prior}_cal"] = stats(cal)
        out[f"{prior}_uncal"] = stats(un)
        out[f"{prior}_oracle"] = stats(ora)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))
    print(f"Wrote {OUT}")
    # Quick summary
    print(f"Oracle terminal: {out['fab_oracle']['mean'][-1]:.3f}")
    print(f"FAB cal terminal: {out['fab_cal']['mean'][-1]:.3f}")
    print(f"Weak cal terminal: {out['weak_cal']['mean'][-1]:.3f}")
    print(f"Uncal terminal: {out['fab_uncal']['mean'][-1]:.3f}")


if __name__ == "__main__":
    main()
