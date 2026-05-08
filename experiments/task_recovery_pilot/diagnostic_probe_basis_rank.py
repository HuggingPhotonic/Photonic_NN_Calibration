"""Method F(probe-basis): Jacobian-rank test at the near-identity Clements
operating point under alternative probe bases.

Question
--------
``outputs/method_e_report.md`` locked in ``rank(J) = 43/240`` at
``z_ref`` under the identity probe basis, with ``z_ref`` taken from
``outputs/task_recovery_pilot_smoke/seed_000.json``. The theoretical
intensity-only ceiling is ``n_params - 2N = 208`` (N=16 out-phase
gauge + N input-side gauge from one-hot probes). The observed 43
leaves a 165-dim gap to the ceiling — either probe choice closes it
or the rank is structurally pinned by intensity-only gauge (or the
near-identity parameterization) irrespective of probes.

This script evaluates ``rank(J)`` under six probe bases at the exact
``z_ref`` used in ``seed_000.json``. A key bookkeeping distinction
throughout: identity-probe gauge null = 2N (both input- and output-
side phases commute with one-hot probes); non-identity-probe gauge
null = N (only output-side remains). So the theoretical ceilings
differ by probe family.

Outputs
-------
``outputs/method_probe_basis/diagnostic.log`` — full text report.
``outputs/method_probe_basis/rank_table.json`` — machine-readable
rank / SVD / block-rank table per basis.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from src.calibrator.clements import build_clements_mesh, clements_unitary
from src.calibrator.observation.probe_basis import (
    hadamard_basis,
    haar_unitary_basis,
    identity_basis,
    make_intensity_forward,
    modulated_phase_identity,
    random_complex_gaussian_basis,
)


def _svd_block_ranks(J: torch.Tensor, n_mzi: int):
    """Return (block_theta_rank, block_phi_rank) at rtol=1e-6 on sub-Jacobians."""
    J_theta = J[:, :n_mzi]
    J_phi = J[:, n_mzi:]
    r_theta = int(torch.linalg.matrix_rank(J_theta, rtol=1e-6).item())
    r_phi = int(torch.linalg.matrix_rank(J_phi, rtol=1e-6).item())
    return r_theta, r_phi


def rank_report(
    label: str,
    z_ref: torch.Tensor,
    mesh,
    basis: torch.Tensor,
    n_params: int,
    intensity_ceiling_if_nonid: bool,
) -> dict:
    """Compute Jacobian + rank + SVD spectrum under a given basis."""
    fwd = make_intensity_forward(lambda z: clements_unitary(mesh, z), basis)
    zr = z_ref.clone().to(torch.float64).requires_grad_(True)
    # Jacobian wants f: R^n -> R^m returning the flat measurement vector.
    J = torch.autograd.functional.jacobian(lambda zz: fwd(zz).to(torch.float64), zr)
    sigma = torch.linalg.svdvals(J)
    sigma_max = float(sigma[0].item())
    rank_1e6 = int((sigma > sigma_max * 1e-6).sum().item())
    rank_1e4 = int((sigma > sigma_max * 1e-4).sum().item())

    def sigma_at(i: int):
        return float(sigma[i].item()) if i < sigma.shape[0] else None

    spectrum_idx = [0, 10, 50, 100, 150, 200]
    spectrum = {f"sigma_{i}": sigma_at(i) for i in spectrum_idx}
    # σ[rank-1] = last retained; σ[rank] = first dropped
    sigma_last = sigma_at(max(rank_1e6 - 1, 0))
    sigma_first_dropped = sigma_at(rank_1e6) if rank_1e6 < sigma.shape[0] else None

    r_theta, r_phi = _svd_block_ranks(J, mesh.n_mzi)

    # Identity-basis gauge null = 2N (both phase gauges). Non-identity (mixing
    # rows) break input-side gauge so null = N only.
    gauge_null = 2 * mesh.n_modes if not intensity_ceiling_if_nonid else mesh.n_modes
    ceiling = n_params - gauge_null
    # `intensity_ceiling_if_nonid=True` means "this basis breaks input-side
    # gauge, so its ceiling is n_params - N rather than n_params - 2N". For
    # the baseline identity (and modulated-phase identity, which still only
    # excites one port per probe) the ceiling is n_params - 2N = 208.

    rec = {
        "label": label,
        "K": int(basis.shape[0]),
        "meas_dim": int(J.shape[0]),
        "J_shape": list(J.shape),
        "sigma_max": sigma_max,
        "rank_rtol_1e-6": rank_1e6,
        "rank_rtol_1e-4": rank_1e4,
        "sigma_spectrum": spectrum,
        "sigma_rank_minus_1": sigma_last,
        "sigma_first_dropped": sigma_first_dropped,
        "block_rank_theta_[0:n_mzi]": r_theta,
        "block_rank_phi_[n_mzi:]": r_phi,
        "gauge_null_this_family": gauge_null,
        "intensity_ceiling_this_family": ceiling,
        "gap_to_ceiling": ceiling - rank_1e6,
        "gap_to_fullrank": n_params - rank_1e6,
    }
    return rec


def fmt_table(recs, n_params: int) -> str:
    header = (
        "| Basis | K | meas | rank@1e-6 | rank@1e-4 | "
        "σ[0] | σ[10] | σ[50] | σ[100] | σ[150] | σ[200] | "
        "σ[rk−1] | σ[rk] | rk(θ)/120 | rk(φ)/120 | ceiling | gap→ceiling |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n"
    )
    rows = []
    for r in recs:
        sp = r["sigma_spectrum"]
        def f(x):
            if x is None:
                return "—"
            if x == 0.0:
                return "0"
            return f"{x:.2e}"
        rows.append(
            f"| {r['label']} | {r['K']} | {r['meas_dim']} | "
            f"{r['rank_rtol_1e-6']} | {r['rank_rtol_1e-4']} | "
            f"{f(sp['sigma_0'])} | {f(sp['sigma_10'])} | {f(sp['sigma_50'])} | "
            f"{f(sp['sigma_100'])} | {f(sp['sigma_150'])} | {f(sp['sigma_200'])} | "
            f"{f(r['sigma_rank_minus_1'])} | {f(r['sigma_first_dropped'])} | "
            f"{r['block_rank_theta_[0:n_mzi]']} | {r['block_rank_phi_[n_mzi:]']} | "
            f"{r['intensity_ceiling_this_family']} | {r['gap_to_ceiling']} |"
        )
    return header + "\n".join(rows) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--baseline-json",
        default="outputs/task_recovery_pilot_smoke/seed_000.json",
        help="Path to seed_000.json providing z_ref.",
    )
    ap.add_argument(
        "--out-dir",
        default="outputs/method_probe_basis",
    )
    ap.add_argument("--seed", type=int, default=20260420)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_lines: list[str] = []

    def say(msg: str = ""):
        print(msg)
        log_lines.append(msg)

    # Pull z_ref from seed_000.json.
    baseline = json.load(open(args.baseline_json))
    rec0 = baseline[0]
    z_ref = torch.tensor(rec0["z_ref"], dtype=torch.float64)
    n_params = z_ref.numel()
    n_modes = int(round((1 + (1 + 8 * n_params // 2) ** 0.5) / 2))  # solve N(N-1)=n_params
    # The safer deterministic computation: n_params = N*(N-1) so
    # N^2 - N - n_params = 0 -> N = (1 + sqrt(1 + 4 n_params)) / 2.
    import math as _math
    n_modes = int(round((1 + _math.sqrt(1 + 4 * n_params)) / 2))
    assert n_modes * (n_modes - 1) == n_params, (n_modes, n_params)

    mesh = build_clements_mesh(n_modes)
    assert mesh.n_params == n_params

    say(f"=== probe-basis rank test at z_ref (near-identity Clements, N={n_modes}) ===")
    say(f"z_ref |θ| std = {z_ref[:mesh.n_mzi].std().item():.4f}  "
        f"|φ| std = {z_ref[mesh.n_mzi:].std().item():.4f}")
    say(f"n_params = {n_params}, full-rank goal = {n_params}")
    say(f"intensity-only output-phase gauge null = N = {n_modes}")
    say(f"identity-probe input-phase gauge null  = N = {n_modes}")
    say(f"identity-probe ceiling = n_params - 2N = {n_params - 2 * n_modes}")
    say(f"non-identity-probe ceiling = n_params - N = {n_params - n_modes}")
    say("")

    g = torch.Generator().manual_seed(args.seed)

    configs = []
    # Identity (baseline): retains full 2N-dim gauge.
    configs.append(("identity (baseline)", identity_basis(n_modes), False))
    # Haar unitary: breaks input-side gauge; ceiling = n_params - N = 224.
    configs.append(("Haar K=N", haar_unitary_basis(n_modes, g), True))
    # Hadamard: deterministic; breaks input-side gauge; ceiling = 224.
    configs.append(("Hadamard K=N", hadamard_basis(n_modes), True))
    # Random complex Gaussian: breaks input-side gauge; ceiling = 224.
    configs.append(("complex Gaussian K=N", random_complex_gaussian_basis(n_modes, n_modes, g), True))
    # Oversampled Haar: more probes doesn't change gauge; ceiling = 224.
    configs.append(("Haar K=2N (oversampled)", haar_unitary_basis(2 * n_modes, g) if False
                    else torch.cat([haar_unitary_basis(n_modes, g), haar_unitary_basis(n_modes, g)], dim=0),
                    True))
    configs.append(("Haar K=4N (oversampled)",
                    torch.cat([haar_unitary_basis(n_modes, g) for _ in range(4)], dim=0),
                    True))
    # Hadamard with random row phases: Hadamard mixes ports (breaks input
    # gauge), row phases add further variety but do NOT affect the gauge
    # count. Still ceiling = n_params - N = 224.
    H = hadamard_basis(n_modes)
    row_phase = torch.rand(n_modes, generator=g, dtype=torch.float32) * 2 * 3.141592653589793
    H_rp = (H * torch.exp(1j * row_phase.to(torch.complex64)).unsqueeze(1))
    configs.append(("Hadamard + row phase", H_rp, True))
    # Modulated-phase identity: magnitudes one-hot so still only excites one
    # port per probe → input gauge intact → ceiling = n_params - 2N = 208.
    configs.append(("modulated-phase I (control)", modulated_phase_identity(n_modes, g), False))

    records = []
    for (label, basis, breaks_input_gauge) in configs:
        rec = rank_report(label, z_ref, mesh, basis, n_params, breaks_input_gauge)
        records.append(rec)
        say(f"--- {label} ---")
        say(f"  K={rec['K']}  meas={rec['meas_dim']}  J_shape={rec['J_shape']}")
        say(f"  rank(rtol=1e-6) = {rec['rank_rtol_1e-6']}  "
            f"rank(rtol=1e-4) = {rec['rank_rtol_1e-4']}")
        sp = rec["sigma_spectrum"]
        say(f"  σ[0,10,50,100,150,200] = "
            f"[{sp['sigma_0']:.2e}, "
            f"{'—' if sp['sigma_10'] is None else f'{sp['sigma_10']:.2e}'}, "
            f"{'—' if sp['sigma_50'] is None else f'{sp['sigma_50']:.2e}'}, "
            f"{'—' if sp['sigma_100'] is None else f'{sp['sigma_100']:.2e}'}, "
            f"{'—' if sp['sigma_150'] is None else f'{sp['sigma_150']:.2e}'}, "
            f"{'—' if sp['sigma_200'] is None else f'{sp['sigma_200']:.2e}'}]")
        say(f"  σ[rank-1] = {rec['sigma_rank_minus_1']:.2e}   "
            f"σ[rank] = "
            f"{'—' if rec['sigma_first_dropped'] is None else f'{rec['sigma_first_dropped']:.2e}'}")
        say(f"  block ranks: θ {rec['block_rank_theta_[0:n_mzi]']}/{mesh.n_mzi}   "
            f"φ {rec['block_rank_phi_[n_mzi:]']}/{mesh.n_mzi}")
        say(f"  gauge-null for this family = {rec['gauge_null_this_family']}  "
            f"→ ceiling = {rec['intensity_ceiling_this_family']}  "
            f"→ gap_to_ceiling = {rec['gap_to_ceiling']}  "
            f"gap_to_fullrank = {rec['gap_to_fullrank']}")
        say("")

    # Final summary table
    say("=== summary table ===")
    say(fmt_table(records, n_params))

    # Persist artefacts
    (out_dir / "diagnostic.log").write_text("\n".join(log_lines))
    out_dir_json = out_dir / "rank_table.json"
    out_dir_json.write_text(json.dumps({
        "z_ref_source": args.baseline_json,
        "seed": args.seed,
        "n_params": n_params,
        "n_modes": n_modes,
        "identity_probe_ceiling": n_params - 2 * n_modes,
        "nonid_probe_ceiling": n_params - n_modes,
        "records": records,
    }, indent=2))
    say(f"(wrote {out_dir/'diagnostic.log'} and {out_dir_json})")


if __name__ == "__main__":
    main()
