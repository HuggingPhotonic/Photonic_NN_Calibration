"""Diagnostic A: intensity-forward Jacobian rank at random z.

Question: for N=16 Clements, is ∂(identity-probe intensities)/∂z full-rank
(= n_params = 240), or does gauge invariance cap it below?

If rank < 240, the blind calibration posterior CANNOT be tighter than
the prior in the missing directions — a hard information-theoretic
ceiling on σ_post that VI, more probes, or more MC samples cannot
lift. This decides whether "posterior is weak" is an algorithmic
problem (fixable) or a structural one (not fixable without phase-
sensitive measurements).

Convention here matches clements_pilot / task_recovery_pilot:
  - identity probe basis: input E_k = e_k (k = 0..N-1), K = N probes
  - measurement vector: stack([|U·e_k|² for k in 0..N-1], axis=0) ∈ R^{N·N}
  - Jacobian J ∈ R^{N·N × n_params} at a random z
"""
from __future__ import annotations

import torch

from src.calibrator.clements import build_clements_mesh, clements_unitary


def intensity_forward(mesh, z: torch.Tensor) -> torch.Tensor:
    U = clements_unitary(mesh, z)  # (N, N) complex
    # Identity probes: column k of intensity is |U e_k|². Stack and flatten.
    # U is already U @ I, so |U[:, k]|² = |U·e_k|². Take column-major flatten.
    probe_intensity = U.real.pow(2) + U.imag.pow(2)  # (N, N) real
    return probe_intensity.flatten()


def _rank_report(label: str, J: torch.Tensor, n_params: int) -> None:
    sv = torch.linalg.svdvals(J)
    rank_tol = float(sv[0].item()) * 1e-6
    rank = int((sv > rank_tol).sum().item())
    print(f"--- {label} ---")
    print(f"  J shape       = {tuple(J.shape)}")
    print(f"  σ_max         = {sv[0].item():.4e}")
    print(f"  rank(rtol=1e-6) = {rank}  deficit={n_params - rank}")
    print(f"  rank(rtol=1e-4) = {int((sv > float(sv[0].item()) * 1e-4).sum().item())}")
    print(f"  σ[rank-1]     = {sv[rank - 1].item():.4e}")
    if rank < min(J.shape):
        print(f"  σ[rank]       = {sv[rank].item():.4e}  (first dropped)")
    # Show the SVD "shoulder" — where the cliff happens, if any.
    print(f"  σ[0,1,10,50,100,150,200,-1] = "
          f"{[float(sv[i]) for i in (0, 1, 10, 50, 100, 150, 200, sv.shape[0] - 1) if i < sv.shape[0]]}")


def main() -> None:
    torch.manual_seed(0)
    n_modes = 16
    mesh = build_clements_mesh(n_modes)
    n_params = mesh.n_params

    # Pathological near-zero reference — low-coupling regime. Reported so
    # we can *see* the "bad point" effect and confirm that the realistic
    # regime rank is NOT driven by starting near identity.
    z_zero = torch.randn(n_params, dtype=torch.float64) * 0.05

    # Realistic deployment point: θ centred near π/2 (50:50 coupling, the
    # trained-mesh operating region given fab prior mean θ≈π/2); φ uniform
    # in (0, 2π). Matches the actual z_true seen during §2.3 deployment.
    torch.manual_seed(1)
    theta_ = torch.randn(mesh.n_mzi, dtype=torch.float64) * 0.2 + (torch.pi / 2.0)
    phi_ = torch.rand(mesh.n_mzi, dtype=torch.float64) * 2 * torch.pi
    z_real = torch.cat([theta_, phi_])

    print(f"=== N={n_modes}, n_params={n_params}, meas dim={n_modes * n_modes} ===")
    print(f"n_mzi = {mesh.n_mzi}  (θ block [0:{mesh.n_mzi}], φ block [{mesh.n_mzi}:])")

    for label, z in (("near-identity z (std=0.05)", z_zero), ("realistic z (θ≈π/2, φ∈[0,2π))", z_real)):
        zr = z.clone().requires_grad_(True)
        J = torch.autograd.functional.jacobian(lambda zz: intensity_forward(mesh, zz), zr)
        _rank_report(label, J, n_params)

    # Also report the θ-only and φ-only subspace ranks so we know which
    # block is the one losing rank. This directly informs the paper
    # claim "θ is recoverable but φ is not" (if that's what we see).
    zr = z_real.clone().requires_grad_(True)
    J_full = torch.autograd.functional.jacobian(lambda zz: intensity_forward(mesh, zz), zr)
    J_theta = J_full[:, : mesh.n_mzi]
    J_phi = J_full[:, mesh.n_mzi :]
    print("--- block ranks at realistic z ---")
    print(f"  rank(J_theta) = {torch.linalg.matrix_rank(J_theta, rtol=1e-6).item()} / {mesh.n_mzi}")
    print(f"  rank(J_phi)   = {torch.linalg.matrix_rank(J_phi, rtol=1e-6).item()} / {mesh.n_mzi}")


if __name__ == "__main__":
    main()
