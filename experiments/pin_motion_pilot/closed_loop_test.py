"""§2.5 v5 prototype: closed-loop motion likelihood ("focal-plane sharpening" idea).

Borrowed from adaptive optics (Codona/SPHERE focal-plane sharpening) and
quantum gate calibration (Kelly et al. ORBIT): when the calibration sensor's
null space contains directions the task cares about, add a TASK-LOSS term to
the cost function.

Concretely:
  L_combined(z) = (1-α) · ||y_probe - h(z, x_probe)||² / σ_obs²
                + α · ||R_short(z, s_0) - R_short(z_ref, s_0)||²

where R_short is a SHORTENED differentiable version of Yan's refinement
(reduced length and iter to keep autograd memory tractable), and
R_short(z_ref, s_0) is computed once as the "task target".

Optimize z from z_ref via Adam, then compare resulting z to:
  - z_drifted (uncal baseline)
  - identity_W shrinkage of probe-only IEKF (current best)
  - identity_full (z_cal := z_ref oracle)

If closed-loop optimization recovers a z that's close to z_ref but informed
by drift observation, mpjpe_rec should approach 1.0 with wave preserved.
"""
from __future__ import annotations
import sys, time
from pathlib import Path

import numpy as np
import torch

WORKTREE = Path("/Users/fans/code/.claude/worktrees/clean-methodology")
if str(WORKTREE) not in sys.path:
    sys.path.insert(0, str(WORKTREE))

from src.tasks.generation.pin_motion_forward import (  # noqa
    build_pin_motion_spec, load_yan_motion_model,
    pin_motion_flat_forward, pin_motion_pack,
)
from experiments.pin_motion_pilot.stage1b_single_window import (  # noqa
    load_probe_batch, sample_ar1_one_step,
)
from experiments.pin_motion_pilot.stage1b_v2_full_metrics import (  # noqa
    run_refinement_and_eval,
)


def diff_refinement(model, z, spec, *, action_num, length, frames, iter_, seed, device):
    """Differentiable version of Yan's refinement (no torch.no_grad).

    Returns the generated sequence (length, 20, 3) as a tensor with autograd
    enabled w.r.t. z. Use shorter length / iter to keep memory bounded.
    """
    import os as _os
    yan_repo = Path(_os.environ.get("YAN_REPO", "/Users/fans/code/PIN_code/pose_generate"))
    if action_num < 10:
        seq_path = yan_repo / f"data/processed/a0{action_num}_s10_e01_skeleton3D.npy"
    else:
        seq_path = yan_repo / f"data/processed/a{action_num}_s10_e01_skeleton3D.npy"
    seq_np = np.load(str(seq_path))
    reps = (length + frames) // seq_np.shape[0] + 1
    seq_np = np.repeat(seq_np, repeats=reps, axis=0)[: length + frames]

    torch.manual_seed(seed)
    np.random.seed(seed)
    noise = 0.1 * np.random.randn(*seq_np.shape)
    noise[: frames // 2] = 0
    noise[-(frames // 2):] = 0
    seq = torch.from_numpy(seq_np + noise).to(device).double()

    for it in range(iter_):
        index = np.arange(frames // 2, length + frames // 2)
        np.random.shuffle(index)
        new_seq = seq.clone()
        for j in range(length):
            i = int(index[j])
            input1 = new_seq[i - frames // 2 : i].permute([1, 0, 2]).flatten(1)
            input2 = new_seq[i + 1 : i + 1 + frames // 2].permute([1, 0, 2]).flatten(1)
            inp = torch.cat([input1, input2], dim=-1).unsqueeze(0).float()
            out = pin_motion_flat_forward(model, z, inp, spec)
            tmp = new_seq.clone()
            tmp[i] = out[0].to(tmp.dtype)
            new_seq = tmp
        seq = new_seq

    return seq[frames // 2 : length + frames // 2]  # (length, 20, 3)


def main():
    action = 1
    seed = 10835
    eps_scale = 20.0
    sigma_d = 0.01
    sigma_obs = 0.01
    rho_mzi, rho_nl = 0.9917, 0.9048
    probe_batch = 16
    diff_length = 30  # shorter for autograd memory
    diff_iter = 1     # 1-iter sufficient for V_motion gradient signal
    diff_frames = 8
    diff_seed = seed

    # Hyperparameters: closed-loop optimization
    K = 30           # Adam steps
    lr = 1e-3        # Adam lr
    alpha_grid = [0.0, 0.5, 0.9, 1.0]  # weight on task loss (0=probe-only, 1=task-only)

    print("[closed-loop] loading model + sampling drift ...", flush=True)
    model = load_yan_motion_model(action_num=action, device="cpu")
    spec = build_pin_motion_spec(model)
    z_ref = pin_motion_pack(model, spec).to(torch.float64)

    rng = np.random.default_rng(seed)
    z_drifted = sample_ar1_one_step(
        z_ref, n_mzi=spec.n_mzi,
        sigma_drift_mzi=sigma_d, sigma_drift_nl=sigma_d,
        rho_mzi=rho_mzi, rho_nl=rho_nl,
        eps_scale=eps_scale, rng=rng,
    ).to(torch.float64)
    print(f"  ||drift||={float((z_drifted-z_ref).norm()):.4f}", flush=True)

    # Calibration probes
    x_probe = load_probe_batch(action, probe_batch, seed=10001).to("cpu")
    with torch.no_grad():
        y_probe_clean = pin_motion_flat_forward(model, z_drifted, x_probe, spec).to(torch.float64)
    y_probe = (y_probe_clean + sigma_obs * torch.randn_like(y_probe_clean)).detach()

    # Task target: short refinement at z_ref (computed once, used as ground truth)
    print(f"  computing task target R_short(z_ref) at length={diff_length}, iter={diff_iter} ...", flush=True)
    t0 = time.time()
    with torch.no_grad():
        r_target = diff_refinement(
            model, z_ref, spec,
            action_num=action, length=diff_length, frames=diff_frames,
            iter_=diff_iter, seed=diff_seed, device="cpu",
        ).detach()
    print(f"    target shape {tuple(r_target.shape)} ({time.time()-t0:.0f}s)", flush=True)

    print(f"\nClosed-loop optimization sweep over α (probe vs task balance):", flush=True)
    print(f"  α=0 → probe-only (= legacy MLE), α=1 → task-only (= focal-plane sharpening), α∈(0,1) → fused")
    print()

    results = []
    for alpha in alpha_grid:
        print(f"=== α = {alpha:.2f} ===", flush=True)
        z = z_drifted.detach().clone().requires_grad_(True)
        opt = torch.optim.Adam([z], lr=lr)

        for k in range(K):
            opt.zero_grad()
            # Probe likelihood
            y_pred = pin_motion_flat_forward(model, z, x_probe, spec).to(torch.float64)
            loss_probe = ((y_pred - y_probe).pow(2).sum() / (2 * sigma_obs**2)).sum() / y_probe.numel()

            # Task likelihood (differentiable refinement)
            if alpha > 0:
                r_now = diff_refinement(
                    model, z, spec,
                    action_num=action, length=diff_length, frames=diff_frames,
                    iter_=diff_iter, seed=diff_seed, device="cpu",
                )
                loss_task = (r_now - r_target).pow(2).mean()
            else:
                loss_task = torch.tensor(0.0, dtype=torch.float64)

            loss = (1 - alpha) * loss_probe + alpha * loss_task
            loss.backward()
            opt.step()

            if k == 0 or (k+1) % 10 == 0:
                with torch.no_grad():
                    dz_ref = float((z - z_ref).norm())
                    dz_drift = float((z - z_drifted).norm())
                print(f"  k={k+1:>3} loss={float(loss):.4g} (probe {float(loss_probe):.4g}, task {float(loss_task):.4g}) "
                      f"||z-z_ref||={dz_ref:.3f} ||z-z_drifted||={dz_drift:.3f}",
                      flush=True)

        z_cal = z.detach().to(torch.float64)
        # Final motion eval (full-length: 200, iter=3)
        ev = run_refinement_and_eval(
            model, z_cal, spec, action_num=action,
            iter_=3, length=200, frames=8, seed=seed, device="cpu",
        )
        results.append({"alpha": alpha, "z_cal": z_cal,
                         "dz_ref": float((z_cal - z_ref).norm()),
                         "dz_drift": float((z_cal - z_drifted).norm()),
                         "mpjpe": ev["mpjpe_vs_gt"], "fid": ev["fid"],
                         "kid": ev["kid_mean"], "div": ev["diversity"]})

    # Reference
    ev_o = run_refinement_and_eval(model, z_ref, spec, action_num=action,
                                     iter_=3, length=200, frames=8, seed=seed, device="cpu")
    ev_u = run_refinement_and_eval(model, z_drifted, spec, action_num=action,
                                     iter_=3, length=200, frames=8, seed=seed, device="cpu")
    print()
    print("=" * 90)
    print(f"{'α':>5} {'||z-z_ref||':>11} {'||z-z_drift||':>14} {'MPJPE':>8} {'rec_frac':>9} "
          f"{'FID':>7} {'Div':>7}")
    print("-" * 90)
    print(f"{'orcl':>5} {0.0:>11.3f} {float((z_ref-z_drifted).norm()):>14.3f} "
          f"{ev_o['mpjpe_vs_gt']:>8.4f} {1.0:>+9.3f} {ev_o['fid']:>7.2f} {ev_o['diversity']:>7.3f}")
    print(f"{'unc':>5} {float((z_drifted-z_ref).norm()):>11.3f} {0.0:>14.3f} "
          f"{ev_u['mpjpe_vs_gt']:>8.4f} {0.0:>+9.3f} {ev_u['fid']:>7.2f} {ev_u['diversity']:>7.3f}")
    o_mp = ev_o['mpjpe_vs_gt']; u_mp = ev_u['mpjpe_vs_gt']
    for r in results:
        rec = (u_mp - r['mpjpe']) / max(u_mp - o_mp, 1e-9)
        print(f"{r['alpha']:>5.2f} {r['dz_ref']:>11.3f} {r['dz_drift']:>14.3f} "
              f"{r['mpjpe']:>8.4f} {rec:>+9.3f} {r['fid']:>7.2f} {r['div']:>7.3f}")


if __name__ == "__main__":
    main()
