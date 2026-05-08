"""Step-1 diagnostic: does VI posterior just reproduce the prior mean?

For each window in an existing seed_*.json we compute
    d_true  = |z_hat - z_true|   (already logged as rms_residual)
    d_prior = |z_hat - z_ref|    (distance from the prior mean)
    d_drift = |z_ref - z_true|   (actual cumulative drift the VI *should* have seen)

If d_prior << d_true, VI has absorbed the likelihood — the posterior
mean has moved off the prior toward z_true.

If d_prior ≈ 0 and d_true ≈ d_drift, VI has NOT absorbed the
likelihood — the posterior mean is sitting on the prior and the
residual is just the unmodelled drift. This is the "VI = prior"
failure mode we suspect.

Brownian theoretical d_drift prediction (used as a cross-check):
    d_drift(w) ≈ σ_step_rms · √(w+1)
    σ_step_rms = sqrt((θ_step²·n_mzi + φ_step²·n_mzi) / n_params)

No new computation, no rerun. Pure parse of seed_000.json.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x * x)))


def main(path: Path) -> None:
    with open(path, "r", encoding="utf-8") as f:
        records = json.load(f)

    # Resolve block sizes from the first record (all records share a mesh).
    first = records[0]
    n_params = len(first["z_ref"])
    n_mzi = n_params // 2  # θ and φ blocks have equal length

    # Brownian prediction constants pulled from the config baked into the
    # run_provenance — for a pilot that's fine, and avoids re-parsing yaml.
    prov_path = path.parent / "run_provenance.json"
    with open(prov_path, "r", encoding="utf-8") as f:
        prov = json.load(f)
    drift_cfg = prov["resolved_config"]["drift"]
    theta_step = float(drift_cfg["theta_step_std_rad"])
    phi_step = float(drift_cfg["phi_step_std_rad"])
    sigma_step = math.sqrt((theta_step**2 * n_mzi + phi_step**2 * n_mzi) / n_params)

    print(f"seed_000.json  path={path}")
    print(f"n_params={n_params}  n_mzi={n_mzi}  σ_step_rms={sigma_step:.4f}")
    print()
    header = (
        f"{'w':>2}  {'d_true':>7}  {'d_prior':>7}  {'d_drift':>7}  "
        f"{'pred_√w':>7}  {'d_prior/d_true':>14}  {'d_hat-ref/drift':>15}"
    )
    print(header)
    print("-" * len(header))

    for rec in records:
        w = rec["window"]
        z_ref = np.asarray(rec["z_ref"], dtype=np.float64)
        z_true = np.asarray(rec["z_true"], dtype=np.float64)
        z_hat = np.asarray(rec["posterior_mean"], dtype=np.float64)

        d_true = rms(z_hat - z_true)
        d_prior = rms(z_hat - z_ref)
        d_drift = rms(z_ref - z_true)
        pred = sigma_step * math.sqrt(max(w + 1, 1))  # cum drift theoretical

        ratio_prior_true = d_prior / max(d_true, 1e-12)
        ratio_delta_drift = d_prior / max(d_drift, 1e-12)

        # The decisive column: d_prior/d_true. If << 1, VI absorbed the
        # likelihood. If ≈ 1 or higher, VI sits on prior.
        # d_prior/d_drift: if ≈ 0, z_hat ≈ z_ref exactly. If ≈ 1, z_hat
        # moved but toward z_true by about the drift magnitude.
        print(
            f"{w:2d}  {d_true:7.4f}  {d_prior:7.4f}  {d_drift:7.4f}  "
            f"{pred:7.4f}  {ratio_prior_true:14.3f}  {ratio_delta_drift:15.3f}"
        )


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
        "outputs/task_recovery_pilot_smoke/seed_000.json"
    )
    main(path)
