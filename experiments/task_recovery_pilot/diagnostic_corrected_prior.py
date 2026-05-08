"""Side-by-side diagnostic: baseline physics_relay vs corrected-prior smoke.

Reads `outputs/task_recovery_pilot_smoke/seed_000.json` (baseline) and
`outputs/task_recovery_pilot_smoke_corrected_prior/seed_000.json` (fix).

Prints per-window:
    σ_prior block stds (θ/φ)            — confirm the fix took effect
    rms(μ − z_true)                      — geometry-level VI error
    |μ − z_ref|                          — how far the posterior moved off the prior
    |z_ref − z_true|                     — actual drift magnitude
    acc_cal — accuracy after calibration — Nature-level outcome metric
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

BASE = Path("outputs/task_recovery_pilot_smoke/seed_000.json")
FIX = Path("outputs/task_recovery_pilot_smoke_corrected_prior/seed_000.json")


def _load(p: Path) -> list[dict]:
    return json.loads(p.read_text())


def _block_rms(v: list[float], n_mzi: int, block: str) -> float:
    arr = np.asarray(v, dtype=np.float64)
    if block == "theta":
        return float(np.sqrt((arr[:n_mzi] ** 2).mean()))
    return float(np.sqrt((arr[n_mzi:] ** 2).mean()))


def _effective_prior_std(rec: dict, baseline: bool, n_mzi: int) -> tuple[float, float]:
    """Prior std θ / φ block rms at the record's window.

    * baseline=True: parse the field `posterior_std` (the prior at window
      w+1 is then sqrt(post_std² + step²); we recompute below).
    * baseline=False: read `effective_prior_std` directly (fix writes it).
    """
    if baseline:
        # reconstruct from adjacent windows — handled outside
        return math.nan, math.nan
    ps = rec["effective_prior_std"]
    return _block_rms(ps, n_mzi, "theta"), _block_rms(ps, n_mzi, "phi")


def main() -> None:
    base = _load(BASE)
    fix = _load(FIX)
    n_params = len(base[0]["z_ref"])
    n_mzi = n_params // 2

    # Reconstruct baseline effective_prior_std at window w:
    # w=0 → fab_std (per provenance); w≥1 → sqrt(p[w-1]² + step² + ctrl²).
    import yaml

    with open("experiments/task_recovery_pilot/config_clements_mnist_smoke.yaml") as f:
        cfg = yaml.safe_load(f)
    fab_prov = json.loads(
        (BASE.parent / "fab_std_provenance.json").read_text()
    )
    fab_theta = float(fab_prov["theta_block"]["sample_std"])
    fab_phi = float(fab_prov["phi_block"]["std_rad"])
    step_theta = float(cfg["drift"]["theta_step_std_rad"])
    step_phi = float(cfg["drift"]["phi_step_std_rad"])
    ctrl_theta = float(cfg["control"]["theta_std_rad"])
    ctrl_phi = float(cfg["control"]["phi_std_rad"])

    prev_theta = fab_theta
    prev_phi = fab_phi
    baseline_prior_theta: list[float] = []
    baseline_prior_phi: list[float] = []
    for r in base:
        w = r["window"]
        if w == 0:
            baseline_prior_theta.append(fab_theta)
            baseline_prior_phi.append(fab_phi)
        else:
            baseline_prior_theta.append(
                math.sqrt(prev_theta ** 2 + step_theta ** 2 + ctrl_theta ** 2)
            )
            baseline_prior_phi.append(
                math.sqrt(prev_phi ** 2 + step_phi ** 2 + ctrl_phi ** 2)
            )
        prev_theta = _block_rms(r["posterior_std"], n_mzi, "theta")
        prev_phi = _block_rms(r["posterior_std"], n_mzi, "phi")

    header = (
        f"{'w':>2} | "
        f"{'prior σθ (base/fix)':>20} {'prior σφ (base/fix)':>20} | "
        f"{'rms(μ-zt) (base/fix)':>22} {'|μ-zr| (base/fix)':>18} | "
        f"{'acc_cal (base/fix)':>20}"
    )
    print(header)
    print("-" * len(header))

    for rb, rf in zip(base, fix):
        assert rb["window"] == rf["window"]
        w = rb["window"]
        zr = np.asarray(rb["z_ref"])
        zt_b = np.asarray(rb["z_true"])
        zh_b = np.asarray(rb["posterior_mean"])
        zt_f = np.asarray(rf["z_true"])
        zh_f = np.asarray(rf["posterior_mean"])

        rms_b = float(np.sqrt(((zh_b - zt_b) ** 2).mean()))
        rms_f = float(np.sqrt(((zh_f - zt_f) ** 2).mean()))
        dpr_b = float(np.sqrt(((zh_b - zr) ** 2).mean()))
        dpr_f = float(np.sqrt(((zh_f - zr) ** 2).mean()))

        pr_b_t = baseline_prior_theta[w]
        pr_b_p = baseline_prior_phi[w]
        pr_f_t = rf["prior_std_rms_theta"]
        pr_f_p = rf["prior_std_rms_phi"]

        print(
            f"{w:2d} | "
            f"{pr_b_t:6.3f}/{pr_f_t:6.3f}     {pr_b_p:6.3f}/{pr_f_p:6.3f}    | "
            f"{rms_b:6.3f}/{rms_f:6.3f}        {dpr_b:6.3f}/{dpr_f:6.3f}  | "
            f"{rb['acc_cal']:.3f}/{rf['acc_cal']:.3f}"
        )

    # Summary deltas.
    delta_acc = np.mean([rf["acc_cal"] - rb["acc_cal"] for rb, rf in zip(base, fix)])
    delta_rms = np.mean([
        np.sqrt(((np.asarray(rf["posterior_mean"]) - np.asarray(rf["z_true"])) ** 2).mean())
        - np.sqrt(((np.asarray(rb["posterior_mean"]) - np.asarray(rb["z_true"])) ** 2).mean())
        for rb, rf in zip(base, fix)
    ])
    delta_dprior = np.mean([
        np.sqrt(((np.asarray(rf["posterior_mean"]) - np.asarray(rf["z_ref"])) ** 2).mean())
        - np.sqrt(((np.asarray(rb["posterior_mean"]) - np.asarray(rb["z_ref"])) ** 2).mean())
        for rb, rf in zip(base, fix)
    ])
    print()
    print(f"mean Δacc_cal (fix - base):       {delta_acc:+.4f}")
    print(f"mean Δrms(μ-z_true) (fix - base): {delta_rms:+.4f}")
    print(f"mean Δ|μ-z_ref| (fix - base):     {delta_dprior:+.4f}")


if __name__ == "__main__":
    main()
