"""Per-window adaptive probe-bank selector.

Motivation:
    α_cross(P_T(z_true(w=9)), P_T(z_ref)) = 0.37 (from 0.85 at w=0).
    A fixed bank like `anchor_46` — optimised for P_T(z_ref) — no
    longer spans the drifted task subspace, so probes become
    information-starved for what matters at test time.

Algorithm:
    1. Build a pool of N_pool random unit-norm complex probe fields
       (shape (n_modes, N_pool)), seeded for reproducibility.
    2. At each window, compute P_T(z_hat_proxy) via gradient covariance
       on a small val subsample (caller does this — we consume P_T).
    3. For each pool probe j, compute the intensity-sensitivity
       Jacobian ∂I_j(z)/∂z at z = z_hat_proxy — a (n_modes, n_params)
       real matrix.
    4. Project onto the task subspace: M_j = J_j @ P_T — shape
       (n_modes, k_task). Its Frobenius norm is the probe's
       "task-information energy" score.
    5. Greedy-QR column pivoting on the stacked task-projected
       Jacobian to pick k_select probes whose projected sensitivities
       are jointly orthogonal in R^{n_modes · k_task}.

Interface:
    select_probes(pool, z_hat_proxy, mesh, P_T, n_select, method)
      -> (selected_probe_fields, selected_indices, diag_dict)

    The diag_dict reports the alignment score
        alpha_cross(selected_sensitivities_in_PT, P_T) ∈ [0,1]
    so the runner can log whether adaptation actually improved task
    coverage window over window.

Compute cost: the per-probe Jacobian is (n_modes × n_params). For
N=16 modes, n_params=240, N_pool=500 → 500 × 16 × 240 ≈ 1.9 M floats
per window. Each Jacobian needs 1 forward + 16 reverse-mode passes,
but we can use a single joint autograd call that batches over probes
(below), keeping wall-time per window to seconds.
"""
from __future__ import annotations

from typing import Any, Callable

import torch

from pnn_bayes.calibrator.clements import ClementsMesh, clements_unitary

# Topology-agnostic alias: any `(mesh, params) -> U` callable. The caller is
# responsible for providing a `unitary_fn` that matches the mesh type. Default
# stays `clements_unitary` so legacy callers who don't pass `unitary_fn` keep
# the Clements behaviour unchanged; the Reck path (§2.3 architecture-parity)
# passes `reck_unitary` explicitly via run.py's `_TOPOLOGY_REGISTRY`.
UnitaryFn = Callable[[Any, torch.Tensor], torch.Tensor]


# ----------------------------- pool builder -----------------------------


def build_probe_pool(
    n_modes: int,
    n_pool: int,
    *,
    seed: int = 1234,
    dtype: torch.dtype = torch.complex64,
) -> torch.Tensor:
    """Random unit-norm complex probe pool.

    Returns (n_modes, n_pool) complex tensor — columns are probe
    fields with ‖·‖_2 = 1. Seed flows through a `torch.Generator` so
    pool contents are fully reproducible across runs (and independent
    of seed-level RNG that drives drift trajectories).
    """
    if n_pool <= 0:
        raise ValueError(f"n_pool must be positive, got {n_pool}")
    gen = torch.Generator().manual_seed(int(seed))
    real = torch.randn(n_modes, n_pool, generator=gen)
    imag = torch.randn(n_modes, n_pool, generator=gen)
    probes = (real + 1j * imag).to(dtype)
    norms = probes.abs().pow(2).sum(dim=0, keepdim=True).sqrt().clamp_min(1e-12)
    return probes / norms


# --------------------- sensitivity Jacobians & projection ---------------------


def probe_sensitivity_jacobian(
    mesh: Any,
    z: torch.Tensor,
    probe_fields: torch.Tensor,
    *,
    unitary_fn: UnitaryFn = clements_unitary,
) -> torch.Tensor:
    """∂I_j/∂z at z, where I_j = |U(z) @ probe_fields[:, j]|² ∈ R^{n_modes}.

    Returns (n_pool, n_modes, n_params) real64 — row j is the
    n_modes × n_params Jacobian for probe j.

    Analytic composition: computes ∂U/∂z ONCE via autograd on
    stacked (Re U, Im U), then composes per-probe via einsum. This
    avoids paying N_pool × n_modes separate autograd passes and
    brings wall-time from ~90s to ~6s for N_pool=500, n_modes=16,
    n_params=240 (CPU float64). Numerical match vs
    `torch.autograd.functional.jacobian` on the full intensity
    tensor is to ~1e-8.

    Derivation:
        I_j[m]        = |(U @ e_j)[m]|²       = |o_{m,j}|²
        ∂I_j[m]/∂z_k  = 2 · Re( conj(o_{m,j}) · sum_n (∂U_{m,n}/∂z_k) · e_{j,n} )
    """
    n_modes = mesh.n_modes
    n_params = mesh.n_params
    n_pool = probe_fields.shape[1]
    z_req = z.detach().to(torch.float64).clone().requires_grad_(True)

    def fwd_real_imag(zz: torch.Tensor) -> torch.Tensor:
        U = unitary_fn(mesh, zz.to(torch.float32)).to(torch.complex128)
        return torch.stack([U.real, U.imag], dim=0)  # (2, n, n) real64

    JU_ri = torch.autograd.functional.jacobian(fwd_real_imag, z_req).detach()
    # JU_ri: (2, n_modes, n_modes, n_params) real64
    dU = (JU_ri[0] + 1j * JU_ri[1]).to(torch.complex128)  # (n, n, n_params)

    # Forward field at z for each probe — o = U @ E.
    with torch.no_grad():
        U = unitary_fn(mesh, z).to(torch.complex128)
    probe_d = probe_fields.to(torch.complex128)  # (n_modes, n_pool)
    out = U @ probe_d  # (n_modes, n_pool) complex

    # dout[m, j, k] = sum_n dU[m, n, k] · E[n, j]
    dout = torch.einsum("mnk,nj->mjk", dU, probe_d)
    # dI[m, j, k] = 2 · Re( conj(out[m, j]) · dout[m, j, k] )
    dI = 2.0 * (out.conj().unsqueeze(-1) * dout).real  # (n_modes, n_pool, n_params)
    J = dI.permute(1, 0, 2).contiguous()  # (n_pool, n_modes, n_params)
    assert J.shape == (n_pool, n_modes, n_params), f"unexpected {J.shape}"
    return J


def project_onto_task_basis(
    J: torch.Tensor, P_T: torch.Tensor
) -> torch.Tensor:
    """Project per-probe Jacobian rows onto P_T.

    J     : (n_pool, n_modes, n_params)
    P_T   : (n_params, k_task)
    Returns (n_pool, n_modes, k_task).
    """
    P_T64 = P_T.to(torch.float64)
    return torch.einsum("pmn,nk->pmk", J, P_T64)


# ----------------------------- selectors -----------------------------


def _greedy_qr_column_selection(
    A: torch.Tensor, n_select: int
) -> torch.Tensor:
    """Greedy column-pivoted QR on (d, n_pool) matrix A.

    Picks n_select columns of A that greedily maximise the volume of
    the selected sub-matrix (proxy for principal-angle coverage).
    Equivalent to QR with column pivoting, but implemented as an
    explicit Gram-Schmidt loop so it runs on CPU without extra deps.
    """
    d, n_pool = A.shape
    n_select = min(int(n_select), n_pool)
    if n_select <= 0:
        return torch.empty(0, dtype=torch.long)
    col_norms_sq = (A * A).sum(dim=0)  # (n_pool,)
    selected: list[int] = []
    basis: list[torch.Tensor] = []
    available = torch.ones(n_pool, dtype=torch.bool)

    for _ in range(n_select):
        # Pick column with largest residual norm squared.
        residual_norms = col_norms_sq.clone()
        residual_norms[~available] = -torch.inf
        j = int(torch.argmax(residual_norms).item())
        if residual_norms[j] <= 0 or not torch.isfinite(residual_norms[j]):
            break
        col = A[:, j]
        # Re-orthogonalise against previously selected directions.
        for u in basis:
            col = col - (u @ col) * u
        nrm = float(col.norm().item())
        if nrm < 1e-12:
            # Degenerate — mark as unavailable and try next best.
            available[j] = False
            continue
        u = col / nrm
        basis.append(u)
        selected.append(j)
        available[j] = False
        # Update all remaining column norms: n' = n - (u^T a)^2.
        proj = u @ A  # (n_pool,)
        col_norms_sq = (col_norms_sq - proj * proj).clamp_min(0.0)

    return torch.tensor(selected, dtype=torch.long)


def select_probes_greedy_qr(
    J_proj: torch.Tensor, n_select: int
) -> torch.Tensor:
    """Greedy column-pivoted QR on (n_modes·k_task, n_pool) flattened J_proj.

    J_proj : (n_pool, n_modes, k_task). Columns are flattened probe
             sensitivities in the task subspace.
    Returns sorted indices of the selected probes (long tensor).
    """
    n_pool, n_modes, k_task = J_proj.shape
    A = J_proj.permute(1, 2, 0).reshape(n_modes * k_task, n_pool)
    idx = _greedy_qr_column_selection(A.to(torch.float64), n_select)
    return idx.sort().values


def select_probes_svd(
    J_proj: torch.Tensor, n_select: int
) -> torch.Tensor:
    """Score-based top-k by Frobenius norm of J_proj[j].

    Faster, non-greedy alternative. Useful as a sanity-check baseline
    that doesn't explicitly enforce orthogonality.
    """
    scores = J_proj.pow(2).sum(dim=(1, 2)).sqrt()
    k = min(int(n_select), scores.shape[0])
    idx = torch.topk(scores, k=k).indices
    return idx.sort().values


def alpha_cross(A: torch.Tensor, B: torch.Tensor) -> float:
    """Mean squared cosine between subspaces spanned by columns of A,B.

    α ∈ [0,1]. 1 iff col(A) ⊆ col(B). Used to report how well the
    selected probe Jacobian's task-projected range covers the target
    basis P_T.
    """
    A64 = A.to(torch.float64)
    B64 = B.to(torch.float64)
    # Orthonormalise each side via QR (thin).
    Qa, _ = torch.linalg.qr(A64, mode="reduced")
    Qb, _ = torch.linalg.qr(B64, mode="reduced")
    M = Qa.T @ Qb
    # α_cross = (1/k_a) · sum sigma_i(M)².
    sv = torch.linalg.svdvals(M)
    if Qa.shape[1] == 0:
        return 0.0
    return float((sv.pow(2).sum() / Qa.shape[1]).item())


# ----------------------------- top-level API -----------------------------


def select_probes(
    pool: torch.Tensor,
    z_hat_proxy: torch.Tensor,
    mesh: Any,
    P_T: torch.Tensor,
    *,
    n_select: int = 46,
    method: str = "greedy",
    unitary_fn: UnitaryFn = clements_unitary,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Pick n_select probes from `pool` that best span P_T at z_hat_proxy.

    Returns
    -------
    selected_fields : (n_modes, n_select) complex — for use as
        `input_field` in ClementsCalibrator.
    selected_indices : (n_select,) long — indices into pool columns.
    info : dict with keys
        - alpha_cross_selected : α_cross of selected flattened
            sensitivities vs P_T basis (higher = better task coverage).
        - alpha_cross_pool : same but over the entire pool (reference).
        - score_max, score_mean_selected : Frobenius energy summary.
        - method : repeated for logging.
    """
    if pool.dim() != 2 or pool.shape[0] != mesh.n_modes:
        raise ValueError(
            f"pool must be ({mesh.n_modes}, n_pool), got {tuple(pool.shape)}"
        )
    if P_T.dim() != 2 or P_T.shape[0] != mesh.n_params:
        raise ValueError(
            f"P_T must be ({mesh.n_params}, k_task), got {tuple(P_T.shape)}"
        )
    J = probe_sensitivity_jacobian(mesh, z_hat_proxy, pool, unitary_fn=unitary_fn)
    J_proj = project_onto_task_basis(J, P_T)  # (n_pool, n_modes, k_task)

    if method == "greedy":
        idx = select_probes_greedy_qr(J_proj, n_select)
    elif method == "svd":
        idx = select_probes_svd(J_proj, n_select)
    else:
        raise ValueError(f"unknown method: {method!r}")

    # Frobenius-norm scores per probe (before selection)
    scores = J_proj.pow(2).sum(dim=(1, 2)).sqrt()
    n_pool = pool.shape[1]
    k_task = P_T.shape[1]

    # α_cross of the SELECTED task-projected sensitivity range vs P_T's
    # identity-matrix-in-its-own-basis. Binary-ish (≈1 whenever the
    # selected bank's projected range fills R^k_task) — useful only as
    # a failure-mode sentinel.
    stacked_selected = J_proj[idx].reshape(-1, k_task)
    target = torch.eye(k_task, dtype=torch.float64)
    alpha_sel = alpha_cross(stacked_selected.T, target)
    stacked_pool = J_proj.reshape(-1, k_task)
    alpha_pool = alpha_cross(stacked_pool.T, target)

    # Sharper observability metric: the smallest singular value of the
    # SELECTED task-projected Jacobian stacked as (n_select·n_modes, k_task).
    # σ_min captures the worst-case task-direction that the bank sees —
    # σ_min >> 0 means all k_task directions are well-observed, σ_min ≈ 0
    # means the bank is blind to at least one. The ratio σ_min / σ_max
    # is the observability condition number in the task basis — identity
    # bank at z_ref typically has σ_min/σ_max ~ 1e-2, whereas a bank
    # aligned with a drifted P_T can push this to ~0.1+.
    sv_sel = torch.linalg.svdvals(stacked_selected)
    sv_pool = torch.linalg.svdvals(stacked_pool)
    sigma_min_sel = float(sv_sel[-1].item()) if sv_sel.numel() > 0 else 0.0
    sigma_max_sel = float(sv_sel[0].item()) if sv_sel.numel() > 0 else 0.0
    sigma_min_pool = float(sv_pool[-1].item()) if sv_pool.numel() > 0 else 0.0
    sigma_max_pool = float(sv_pool[0].item()) if sv_pool.numel() > 0 else 0.0
    cond_sel = sigma_min_sel / max(sigma_max_sel, 1e-30)
    cond_pool = sigma_min_pool / max(sigma_max_pool, 1e-30)

    selected_fields = pool[:, idx].contiguous()
    info = {
        "alpha_cross_selected": float(alpha_sel),
        "alpha_cross_pool": float(alpha_pool),
        "sigma_min_selected": float(sigma_min_sel),
        "sigma_max_selected": float(sigma_max_sel),
        "sigma_min_pool": float(sigma_min_pool),
        "sigma_max_pool": float(sigma_max_pool),
        "task_cond_selected": float(cond_sel),
        "task_cond_pool": float(cond_pool),
        "score_max": float(scores.max().item()),
        "score_min": float(scores.min().item()),
        "score_mean_selected": float(scores[idx].mean().item()),
        "score_mean_pool": float(scores.mean().item()),
        "n_pool": int(n_pool),
        "n_select": int(n_select),
        "k_task": int(k_task),
        "method": str(method),
    }
    return selected_fields, idx, info
