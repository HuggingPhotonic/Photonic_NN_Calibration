"""§2.5 closed-loop active correction with motion-task likelihood.

Cross-domain inspiration (panel review 2026-04-27):
  - Adaptive optics focal-plane sharpening (Codona/SPHERE): close the loop on
    image-plane Strehl rather than wavefront slopes when the WFS null space
    contains modes the science cares about.
  - Quantum gate ORBIT (Kelly 2014): use task-defined cost (RB error)
    optimised over pulse parameters; auto-projects updates onto task-relevant
    directions.
  - Norm-optimal ILC with output projection (Bristow-Alleyne 2006): project
    the update onto the controllable+observable intersection.

Method: replace probe-likelihood-only IEKF with a combined likelihood
    log p(y | z) = log p(y_probe | z)  +  λ · log p(y_motion | z)
where y_motion is the deployed device's actual motion output (observed at
z_drifted), and the second term provides direct V_motion-relevant signal
that single-shot probes cannot.

Implementation strategy (memory-tractable):
  - Run a SHORTENED version of refinement (length=50, iter=1) with autograd
    on, to make the motion-likelihood gradient computable per Adam step.
  - Use torch.utils.checkpoint to cap activation memory.
"""
from __future__ import annotations
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

WORKTREE = Path("/Users/fans/code/.claude/worktrees/clean-methodology")
if str(WORKTREE) not in sys.path:
    sys.path.insert(0, str(WORKTREE))

from src.tasks.generation.pin_motion_forward import pin_motion_flat_forward  # noqa


def differentiable_refinement_short(
    model, z: torch.Tensor, spec, *,
    action_num: int, refine_length: int, refine_iter: int, refine_frames: int,
    seed: int, device: str,
) -> torch.Tensor:
    """Mirror of run_refinement_and_eval's inner loop, WITH autograd enabled.

    Uses torch.cat to avoid in-place updates that break gradient tracking.
    Returns generated motion sequence (refine_length, 20, 3) with grad path
    back to z.

    Cost: refine_length × refine_iter forward passes per call. Each backward
    requires recomputing/storing all activations. Use small refine_length
    (e.g. 50) and refine_iter=1 for tractability on CPU.
    """
    yan_repo = Path(os.environ.get("YAN_REPO", "/Users/fans/code/PIN_code/pose_generate"))
    if action_num < 10:
        seq_path = yan_repo / f"data/processed/a0{action_num}_s10_e01_skeleton3D.npy"
    else:
        seq_path = yan_repo / f"data/processed/a{action_num}_s10_e01_skeleton3D.npy"
    seq_np = np.load(str(seq_path))
    reps = (refine_length + refine_frames) // seq_np.shape[0] + 1
    seq_np = np.repeat(seq_np, repeats=reps, axis=0)[:refine_length + refine_frames]

    # Reproduce noise pattern from Yan's loop
    np.random.seed(seed)
    torch.manual_seed(seed)
    noise = 0.1 * np.random.randn(*seq_np.shape)
    noise[: refine_frames // 2] = 0
    noise[-(refine_frames // 2):] = 0
    seq = torch.from_numpy(seq_np + noise).to(device).double()

    half = refine_frames // 2
    for iter_idx in range(refine_iter):
        index = np.arange(half, refine_length + half)
        np.random.shuffle(index)
        for j in range(refine_length):
            i = int(index[j])
            input1 = seq[i - half : i].permute([1, 0, 2]).flatten(1)
            input2 = seq[i + 1 : i + 1 + half].permute([1, 0, 2]).flatten(1)
            inp = torch.cat([input1, input2], dim=-1).unsqueeze(0).float()
            out = pin_motion_flat_forward(model, z, inp, spec).to(seq.dtype)
            # Non-in-place update via torch.cat
            seq = torch.cat([seq[:i], out[0:1], seq[i + 1:]], dim=0)

    return seq[half : refine_length + half]  # (refine_length, 20, 3)


def closed_loop_mu_finder(
    *, model, spec, z_init: torch.Tensor,
    x_probe: torch.Tensor, y_probe: torch.Tensor,
    y_motion_obs: torch.Tensor,
    sigma_obs: float, sigma_motion: float,
    sigma_prior_per_dim: torch.Tensor,
    action_num: int,
    motion_seed: int,
    refine_length: int = 50, refine_iter: int = 1, refine_frames: int = 8,
    lambda_motion: float = 1.0,
    K: int = 100, lr: float = 1e-3,
    verbose: bool = True,
):
    """Adam-based μ-finder using probe + motion sensor fusion.

    Loss:
        L(z) = (1/2σ_o²)‖y_probe − h(z, x_probe)‖²
             + λ · (1/2σ_m²)‖y_motion_obs − R(z, s_0)‖²
             + (1/2σ_p²)‖z − z_init‖²

    where R is differentiable_refinement_short (limited length to keep memory
    tractable). The Adam optimiser balances the three terms.
    """
    device = z_init.device
    z_anchor = z_init.detach().clone().to(torch.float64)
    z = z_init.detach().clone().to(torch.float64).requires_grad_(True)
    opt = torch.optim.Adam([z], lr=lr)
    sigma_p_vec = sigma_prior_per_dim.to(torch.float64)
    inv_2so2 = 1.0 / (2.0 * sigma_obs * sigma_obs)
    inv_2sm2 = 1.0 / (2.0 * sigma_motion * sigma_motion)

    history = []
    z_traj: list[torch.Tensor] = []
    for k in range(K):
        opt.zero_grad()
        # Probe likelihood
        y_pred_probe = pin_motion_flat_forward(
            model, z, x_probe, spec
        ).to(torch.float64)
        L_probe = (y_pred_probe - y_probe.to(torch.float64)).pow(2).sum() * inv_2so2
        # Motion likelihood — autograd through reduced refinement
        y_pred_motion = differentiable_refinement_short(
            model, z, spec, action_num=action_num,
            refine_length=refine_length, refine_iter=refine_iter,
            refine_frames=refine_frames,
            seed=motion_seed, device=str(device),
        )
        L_motion = (y_pred_motion - y_motion_obs.to(torch.float64)).pow(2).sum() * inv_2sm2
        # Prior anchor (treat z_init as anchor for IEKF-style trust region)
        L_prior = ((z - z_anchor).pow(2) / (2.0 * sigma_p_vec.pow(2))).sum()
        # Combined
        L_total = L_probe + lambda_motion * L_motion + L_prior
        L_total.backward()
        opt.step()
        z_traj.append(z.detach().clone().to(z_init.dtype))

        if verbose and (k % max(K // 10, 1) == 0 or k == K - 1):
            print(f"  closed-loop iter {k+1}/{K}: "
                  f"L_probe={float(L_probe):.3g} L_motion={float(L_motion):.3g} "
                  f"L_prior={float(L_prior):.3g} ‖z-z_ref‖={float((z.detach()-z_anchor).norm()):.4f}",
                  flush=True)
        history.append({
            "iter": k, "L_probe": float(L_probe), "L_motion": float(L_motion),
            "L_prior": float(L_prior),
            "z_minus_anchor_norm": float((z.detach() - z_anchor).norm()),
        })

    return z.detach().to(z_init.dtype), history, z_traj
