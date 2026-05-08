"""Adaptive probe selection for PCNN (Method B).

Builds a probe bank X ∈ R^{P × N} of per-kernel input patches (N = Cin·K·K).
Each probe p produces an observed response vector y_p(z) = W(z) · x_p ∈ R^{Cout}
where W = `pcnn_conv_weight_matrix(topology, z)`. Stacking P probes gives
(P, Cout) joint observation — richer than the eye-basis (one scalar per MRR).

Selection uses greedy orthogonalisation in the response space: pick candidates
whose y_p(z_ref) is most linearly independent from already-selected responses.
This approximates D-optimal design when information is dominated by tr(J J^T)
at z_ref. Since rank is bounded by min(P, N, Cout)·(N, Cout structure), we
cap at P_cand candidates and let the user request any P; redundant probes
beyond rank still aid SNR via averaging.

Design ref: plan agent spec (2026-04-23) + MRR probe bank pattern.
"""
from __future__ import annotations

from typing import Any

import torch

from .pcnn import PCNNConvTopology, pcnn_conv_weight_matrix


def build_candidate_patches(
    source_x: torch.Tensor,
    *,
    kernel_size: int,
    n_candidates: int,
    rng: torch.Generator,
    include_random_frac: float = 0.25,
) -> torch.Tensor:
    """Return (n_candidates, Cin*K*K) candidate probes.

    * Most candidates come from random K×K crops of MNIST images in
      `source_x` of shape (N, Cin, H, W). Crops preserve the statistics
      the classifier consumes at inference time — the probe and the
      inference path use the same patch distribution.
    * A fraction `include_random_frac` is replaced by unit-norm Gaussian
      patches to ensure coverage of directions absent from real images.
    """
    if source_x.dim() != 4:
        raise ValueError(f"expected 4D source_x, got {source_x.shape}")
    N_imgs, Cin, H, W = source_x.shape
    K = int(kernel_size)
    patch_dim = Cin * K * K
    if K > min(H, W):
        raise ValueError(f"kernel_size {K} exceeds image dims {H}x{W}")

    n_random = int(round(include_random_frac * n_candidates))
    n_crops = n_candidates - n_random

    # Random image-crop patches
    idx_img = torch.randint(0, N_imgs, (n_crops,), generator=rng)
    idx_r = torch.randint(0, H - K + 1, (n_crops,), generator=rng)
    idx_c = torch.randint(0, W - K + 1, (n_crops,), generator=rng)
    crops = torch.empty(n_crops, patch_dim, dtype=source_x.dtype)
    for i in range(n_crops):
        patch = source_x[idx_img[i], :, idx_r[i]:idx_r[i] + K, idx_c[i]:idx_c[i] + K]
        crops[i] = patch.reshape(-1)

    # Random Gaussian patches (unit L2)
    rand = torch.randn(n_random, patch_dim, generator=rng)
    rand = rand / rand.norm(dim=-1, keepdim=True).clamp_min(1e-12)

    patches = torch.cat([crops, rand], dim=0)
    # Normalize to unit L2 so probe energy is comparable across candidates.
    patches = patches / patches.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return patches


def greedy_select_probes(
    candidates: torch.Tensor,
    topology: PCNNConvTopology,
    z_ref: torch.Tensor,
    *,
    n_select: int,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Greedy-select `n_select` probes maximising response diversity.

    Works in the (P × Cout) response space: at each step, pick the
    candidate whose response vector y_p = W(z_ref) · x_p is most
    orthogonal to the span of already-selected responses (highest
    residual L2 norm after Gram-Schmidt projection).

    Returns selected probes (n_select, N), plus diagnostics dict with
    cumulative response energy per selection and the final rank proxy.
    """
    n_cand = int(candidates.shape[0])
    n_select = int(min(n_select, n_cand))
    with torch.no_grad():
        W = pcnn_conv_weight_matrix(topology, z_ref.detach())  # (Cout, N)
        responses = candidates @ W.T  # (n_cand, Cout)
    # Response norms drive the initial pick.
    norms = responses.norm(dim=-1)
    first_idx = int(torch.argmax(norms).item())

    selected_idx = [first_idx]
    # Track the orthogonalised response basis of selected probes.
    basis = responses[first_idx : first_idx + 1].clone()  # (1, Cout)
    basis = basis / basis.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    residual_norms = norms.clone()
    residual_norms[first_idx] = -1.0  # mask selected
    energy_trace = [float(norms[first_idx].item())]

    for _ in range(n_select - 1):
        # Project all responses onto current basis, take residuals.
        proj_coeffs = responses @ basis.T  # (n_cand, k)
        proj = proj_coeffs @ basis  # (n_cand, Cout)
        residual = responses - proj
        r_norm = residual.norm(dim=-1)
        # Mask already-selected by setting to -inf
        for j in selected_idx:
            r_norm[j] = -1.0
        next_idx = int(torch.argmax(r_norm).item())
        if r_norm[next_idx] <= 1e-9:
            break
        selected_idx.append(next_idx)
        # Extend the orthonormal basis with the new residual direction.
        new_dir = residual[next_idx]
        new_dir = new_dir / new_dir.norm().clamp_min(1e-12)
        basis = torch.cat([basis, new_dir.unsqueeze(0)], dim=0)
        energy_trace.append(float(r_norm[next_idx].item()))

    sel_idx_t = torch.tensor(selected_idx, dtype=torch.long)
    probes = candidates[sel_idx_t].contiguous()
    info = {
        "n_selected": int(probes.shape[0]),
        "response_rank_proxy": int(basis.shape[0]),
        "cumulative_energy_trace_first10": energy_trace[:10],
        "final_residual_norm": float(energy_trace[-1]) if energy_trace else 0.0,
    }
    return probes, info


def pcnn_conv_probe_response(
    topology: PCNNConvTopology,
    params: torch.Tensor,
    probes: torch.Tensor,
) -> torch.Tensor:
    """y[p, c] = Σ_i probes[p, i] · W(z)[c, i], returning (P, Cout).

    Differentiable in `params`. Use inside VI elbo_fn for Method B.
    """
    W = pcnn_conv_weight_matrix(topology, params)  # (Cout, N)
    return probes @ W.T  # (P, Cout)


__all__ = [
    "build_candidate_patches",
    "greedy_select_probes",
    "pcnn_conv_probe_response",
]
