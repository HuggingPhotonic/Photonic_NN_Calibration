"""Diagnostic: Jacobian rank for phase-sensitive (heterodyne) vs
intensity-only observation channels, at matched z points.

Companion to `diagnostic_jacobian_rank.py` — same mesh, same probe
basis (identity), same tolerance sweep, swaps only the observation
channel. The two scripts are intentionally decoupled so the paper's
intensity-only rank claim continues to reproduce byte-for-byte under
diagnostic_jacobian_rank.py, while this file supplies the phase-
sensitive counterpart for the §2.3 phase-sensitive sub-section.

Usage
-----
    python -m experiments.task_recovery_pilot.diagnostic_phase_sensitive_rank
"""
from __future__ import annotations

import torch

from src.calibrator import build_clements_mesh, clements_unitary
from src.calibrator.observation import PhaseSensitiveObservation


def _rank_report(label: str, J: torch.Tensor, n_params: int) -> None:
    sv = torch.linalg.svdvals(J)
    s0 = float(sv[0].item())
    rank_tol = s0 * 1e-6
    rank = int((sv > rank_tol).sum().item())
    print(f"--- {label} ---")
    print(f"  J shape       = {tuple(J.shape)}")
    print(f"  σ_max         = {s0:.4e}")
    print(f"  σ_min         = {float(sv[-1].item()):.4e}")
    print(f"  rank(rtol=1e-6) = {rank}  deficit={n_params - rank}")
    print(
        f"  rank(rtol=1e-4) = "
        f"{int((sv > s0 * 1e-4).sum().item())}"
    )
    print(
        f"  rank(rtol=1e-8) = "
        f"{int((sv > s0 * 1e-8).sum().item())}"
    )
    idxs = (0, 1, 10, 50, 100, 150, 200, sv.shape[0] - 1)
    print(
        f"  σ[0,1,10,50,100,150,200,-1] = "
        f"{[float(sv[i].item()) for i in idxs if i < sv.shape[0]]}"
    )


def main() -> None:
    torch.manual_seed(0)
    n_modes = 16
    mesh = build_clements_mesh(n_modes)
    n_params = mesh.n_params

    def mesh_fn(z):
        return clements_unitary(mesh, z)

    probe_basis = torch.eye(n_modes, dtype=torch.complex64)
    po = PhaseSensitiveObservation(mesh_fn, probe_basis, sigma_het=0.02)

    # Same two test points as diagnostic_jacobian_rank.py.
    z_zero = torch.randn(n_params, dtype=torch.float64) * 0.05

    torch.manual_seed(1)
    theta_ = torch.randn(mesh.n_mzi, dtype=torch.float64) * 0.2 + (torch.pi / 2.0)
    phi_ = torch.rand(mesh.n_mzi, dtype=torch.float64) * 2 * torch.pi
    z_real = torch.cat([theta_, phi_])

    print(
        f"=== N={n_modes}, n_params={n_params}  "
        f"intensity meas dim={n_modes * n_modes}  "
        f"phase-sensitive meas dim={2 * n_modes * n_modes} ==="
    )
    print(
        f"n_mzi = {mesh.n_mzi}  "
        f"(θ block [0:{mesh.n_mzi}], φ block [{mesh.n_mzi}:])"
    )

    def intensity_forward(zz: torch.Tensor) -> torch.Tensor:
        U = clements_unitary(mesh, zz)
        return (U.real.pow(2) + U.imag.pow(2)).flatten()

    for label, z in (
        ("near-identity z (std=0.05)", z_zero),
        ("realistic z (θ≈π/2, φ∈[0,2π))", z_real),
    ):
        print()
        zr1 = z.clone().requires_grad_(True)
        J_int = torch.autograd.functional.jacobian(intensity_forward, zr1)
        _rank_report(f"INTENSITY @ {label}", J_int, n_params)

        zr2 = z.clone().requires_grad_(True)
        J_ps = torch.autograd.functional.jacobian(po.forward_flat, zr2)
        _rank_report(f"PHASE-SENSITIVE @ {label}", J_ps, n_params)

    # Block-rank stratification at realistic z — confirms that PS gains
    # concentrate on the φ block (the one with the most gauge deficit
    # under intensity).
    print()
    print("--- block ranks @ realistic z (rtol=1e-6) ---")
    zr3 = z_real.clone().requires_grad_(True)
    J_ps_full = torch.autograd.functional.jacobian(po.forward_flat, zr3)
    J_ps_theta = J_ps_full[:, : mesh.n_mzi]
    J_ps_phi = J_ps_full[:, mesh.n_mzi:]
    print(
        f"  rank(J_theta_PS) = "
        f"{torch.linalg.matrix_rank(J_ps_theta, rtol=1e-6).item()} / {mesh.n_mzi}"
    )
    print(
        f"  rank(J_phi_PS)   = "
        f"{torch.linalg.matrix_rank(J_ps_phi, rtol=1e-6).item()} / {mesh.n_mzi}"
    )


if __name__ == "__main__":
    main()
