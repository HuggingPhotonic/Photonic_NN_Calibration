"""Stage 1b — single-window VI under 1×σ AR(1) drift.

Frozen configuration (from expert-panel decision, 2026-04-23):
  - Latent: full 11088 dims (MZI + NL), mean-field diagonal Gaussian.
  - Observation: per-joint heteroscedastic Gaussian on (B, 20, 3), σ_j shared
    across x/y/z within a joint.
  - Drift: AR(1) with ρ_MZI=0.9917 (τ≈120 s), ρ_MRR=0.9048 (τ≈10 s);
    one window = 10 s (covers MRR τ, MZI 1/12 τ).
  - Gate (frozen, PRE-run): PASS if MPJPE_cal < MPJPE_uncal (paired t,
    p<0.05, ≥5 seeds) AND FID_cal ≤ 1.2 × FID_uncal.
  - Diagnostics: posterior_KL/prior_entropy, drifted-J rank & κ,
    α_cross(P_T@z_drifted, P_T@z_ref).

Three evaluation conditions per seed:
  - oracle : Yan's refinement with z = z_drifted (upper bound)
  - uncal  : Yan's refinement with z = z_ref (ignore drift)
  - cal    : Yan's refinement with z = posterior.mean (Bayesian calibration)

Output: logs/pin_motion_pilot/stage1b_action{A}_{timestamp}.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

WORKTREE = Path("/Users/fans/code/.claude/worktrees/clean-methodology")
if str(WORKTREE) not in sys.path:
    sys.path.insert(0, str(WORKTREE))

from src.calibrator.base import ELBOTolerance  # noqa: E402
from src.priors.modes import PriorMode  # noqa: E402
from src.tasks.generation.pin_motion_calibrator import (  # noqa: E402
    MotionObservation,
    PINMotionCalibrator,
    PoseNoiseModel,
)
from src.tasks.generation.pin_motion_forward import (  # noqa: E402
    build_pin_motion_spec,
    load_yan_motion_model,
    pin_motion_flat_forward,
    pin_motion_pack,
)

import os as _os
_yan_env = _os.environ.get("YAN_REPO")
YAN_REPO = Path(_yan_env).expanduser() if _yan_env else Path("/Users/fans/code/PIN_code/pose_generate")


# ---------------------------------------------------------------------------
# AR(1) one-step drift
# ---------------------------------------------------------------------------


def sample_ar1_one_step(
    z_ref: torch.Tensor,
    *,
    n_mzi: int,
    sigma_drift_mzi: float,
    sigma_drift_nl: float,
    rho_mzi: float,
    rho_nl: float,
    eps_scale: float,
    rng: np.random.Generator,
) -> torch.Tensor:
    """z[1] = z_ref + √(1-ρ²) · σ_drift · ε, ε ~ N(0, I).

    Per-dim innovation std so the two blocks carry architecture-appropriate
    ρ and σ (PIN hybrid convention — MZI is slow, NL/MRR is faster).
    """
    innov_mzi = eps_scale * math.sqrt(1.0 - rho_mzi ** 2) * sigma_drift_mzi
    innov_nl = eps_scale * math.sqrt(1.0 - rho_nl ** 2) * sigma_drift_nl
    innov_std = np.empty(z_ref.numel(), dtype=np.float64)
    innov_std[:n_mzi] = innov_mzi
    innov_std[n_mzi:] = innov_nl
    eps = rng.standard_normal(z_ref.numel())
    delta = torch.from_numpy(innov_std * eps).to(z_ref.dtype).to(z_ref.device)
    return z_ref + delta


# ---------------------------------------------------------------------------
# Probe batch loader
# ---------------------------------------------------------------------------


def load_probe_batch(action_num: int, batch_size: int, seed: int) -> torch.Tensor:
    """Draw `batch_size` (past+future) context pairs from the action's dataset."""
    from dataset import Pose  # type: ignore

    ds = Pose(action_num=action_num, input_frames=8)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(ds), size=min(batch_size, len(ds)), replace=False)
    samples = [ds[int(i)][0] for i in idx]
    return torch.stack(samples, dim=0).float()


def load_motion_aligned_probe_batch(
    action_num: int,
    batch_size: int,
    seed: int,
    *,
    frames: int = 8,
    noise_sigma: float = 0.1,
) -> torch.Tensor:
    """Probes drawn from the SAME s10_e01 sequence used by `run_refinement_and_eval`,
    formatted exactly as motion gen's per-frame inputs (4 past + 4 future, packed
    via permute([1,0,2]).flatten(1)).

    Crucial detail: 0.1-σ Gaussian noise is added to match iteration-1 conditions
    inside Yan's refinement loop (`seq = seq_np + 0.1*randn`). At iter > 1 the noise
    pattern is replaced by partial reconstructions, but iter-1 sets the dominant
    likelihood signal that VI should fit — using clean GT here would create a
    distribution shift between probe and motion-task input.

    Returned shape: (B, 20, 24) float32.
    """
    if action_num < 10:
        seq_path = YAN_REPO / f"data/processed/a0{action_num}_s10_e01_skeleton3D.npy"
    else:
        seq_path = YAN_REPO / f"data/processed/a{action_num}_s10_e01_skeleton3D.npy"
    seq_np = np.load(str(seq_path))  # (T, 20, 3)
    half = frames // 2
    if seq_np.shape[0] < frames + 1:
        # Replicate the sequence enough times to span the probe window
        reps = (frames + 1) // seq_np.shape[0] + 1
        seq_np = np.tile(seq_np, (reps, 1, 1))

    rng = np.random.default_rng(seed)
    valid_indices = np.arange(half, seq_np.shape[0] - half)
    if batch_size > valid_indices.size:
        idx = rng.choice(valid_indices, size=batch_size, replace=True)
    else:
        idx = rng.choice(valid_indices, size=batch_size, replace=False)

    seq_noisy = seq_np + noise_sigma * rng.standard_normal(seq_np.shape)
    samples: list[torch.Tensor] = []
    for i in idx:
        past = torch.from_numpy(seq_noisy[i - half : i]).double()
        future = torch.from_numpy(seq_noisy[i + 1 : i + 1 + half]).double()
        # Match Yan's run_refinement_and_eval inner loop:
        #   input1 = seq[i - half : i].permute([1, 0, 2]).flatten(1)  → (20, half*3)
        #   input2 = seq[i+1 : i+1+half].permute([1, 0, 2]).flatten(1)
        #   inp = cat([input1, input2], dim=-1)  → (20, frames*3) = (20, 24)
        input1 = past.permute(1, 0, 2).flatten(1)  # (20, 12)
        input2 = future.permute(1, 0, 2).flatten(1)  # (20, 12)
        sample = torch.cat([input1, input2], dim=-1)  # (20, 24)
        samples.append(sample)
    return torch.stack(samples, dim=0).float()


# ---------------------------------------------------------------------------
# Yan's refinement + metrics (mirrors stage0b_parity)
# ---------------------------------------------------------------------------


def _torch_cov(X: torch.Tensor) -> torch.Tensor:
    D = X.shape[0]
    m = X.mean(dim=0, keepdim=True)
    X0 = X - m
    return (1.0 / (D - 1)) * X0.transpose(-1, -2) @ X0


def run_refinement_and_eval(
    model, z, spec,
    *,
    action_num: int,
    iter_: int,
    length: int,
    frames: int,
    seed: int,
    device: str,
):
    """Run Yan's iterative-refinement pipeline with param override z and
    return (mpjpe, fid, kid_mean, diversity).
    """
    # Keep random state reproducible PER condition (same init noise).
    torch.manual_seed(seed)
    np.random.seed(seed)

    from dataset_for_classification import Pose_one_action  # type: ignore
    from metrics.diversity import calculate_diversity  # type: ignore
    from metrics.fid import calculate_fid  # type: ignore
    from metrics.kid import calculate_kid  # type: ignore
    from train_classification import Network  # type: ignore

    if action_num < 10:
        seq_path = YAN_REPO / f"data/processed/a0{action_num}_s10_e01_skeleton3D.npy"
    else:
        seq_path = YAN_REPO / f"data/processed/a{action_num}_s10_e01_skeleton3D.npy"
    seq_np = np.load(str(seq_path))
    reps = (length + frames) // seq_np.shape[0] + 1
    seq_np = np.repeat(seq_np, repeats=reps, axis=0)[: length + frames]

    noise = 0.1 * np.random.randn(*seq_np.shape)
    noise[: frames // 2] = 0
    noise[-(frames // 2):] = 0
    seq = torch.from_numpy(seq_np + noise).to(device).double()
    gt = torch.from_numpy(seq_np[frames // 2 : length + frames // 2]).to(device).double()

    with torch.no_grad():
        if iter_ > 0:
            for _ in range(iter_):
                index = np.arange(frames // 2, length + frames // 2)
                np.random.shuffle(index)
                for j in range(length):
                    i = int(index[j])
                    input1 = seq[i - frames // 2 : i].permute([1, 0, 2]).flatten(1)
                    input2 = seq[i + 1 : i + 1 + frames // 2].permute([1, 0, 2]).flatten(1)
                    inp = torch.cat([input1, input2], dim=-1).unsqueeze(0).float()
                    out = pin_motion_flat_forward(model, z, inp, spec)
                    seq[i] = out[0]

    generated = seq[frames // 2 : length + frames // 2].abs().double()
    # MPJPE: mean Euclidean per-joint error, averaged over frames and joints.
    mpjpe = float(((generated - gt).pow(2).sum(dim=-1).sqrt()).mean().item())

    # FID / KID via Yan's pose-embedding classifier.
    test_vec = []
    for j in range(generated.shape[0] - 16 + 1):
        test_vec.append(generated[j : j + 16].permute([1, 0, 2]).flatten(1))
    test_vec = torch.stack(test_vec, 0)

    val_model = Network(20)
    val_model.load_state_dict(
        torch.load(str(YAN_REPO / "ckpt_classification/199.pt"), map_location="cpu")
    )
    val_model.to(device)
    val_model.eval()

    with torch.no_grad():
        out_vec = val_model.conv(test_vec)
        real_ds = Pose_one_action(action_num=action_num)
        real_loader = DataLoader(real_ds, batch_size=64)
        real_features = []
        for data, _ in real_loader:
            real_features.append(val_model.conv(data.double().to(device)))
        real_features = torch.cat(real_features, 0)
    real_features = real_features.repeat([10, 1])

    kid_mean, kid_std = calculate_kid(real_features.cpu(), out_vec.cpu())
    mu1 = out_vec.mean(0).cpu().numpy()
    mu2 = real_features.mean(0).cpu().numpy()
    sigma1 = _torch_cov(out_vec).cpu().numpy()
    sigma2 = _torch_cov(real_features).cpu().numpy()
    fid = float(calculate_fid((mu1, sigma1), (mu2, sigma2)))
    div = float(calculate_diversity(out_vec).item())
    return {
        "mpjpe": mpjpe,
        "fid": fid,
        "kid_mean": float(kid_mean),
        "diversity": div,
    }


# ---------------------------------------------------------------------------
# One seed = one drift realization + three evaluations
# ---------------------------------------------------------------------------


def run_one_seed(
    *,
    model, spec, z_ref,
    seed: int,
    action_num: int,
    probe_batch: int,
    drift_sigma_mzi: float,
    drift_sigma_nl: float,
    rho_mzi: float,
    rho_nl: float,
    eps_scale: float,
    obs_noise_sigma: float,
    vi_steps: int,
    lr: float,
    iter_: int,
    length: int,
    frames: int,
    device: str,
) -> dict:
    rng = np.random.default_rng(seed)
    n_mzi = spec.n_mzi

    # 1) Sample drifted latent.
    z_drifted = sample_ar1_one_step(
        z_ref,
        n_mzi=n_mzi,
        sigma_drift_mzi=drift_sigma_mzi,
        sigma_drift_nl=drift_sigma_nl,
        rho_mzi=rho_mzi,
        rho_nl=rho_nl,
        eps_scale=eps_scale,
        rng=rng,
    )
    delta_rms_mzi = float((z_drifted - z_ref)[:n_mzi].pow(2).mean().sqrt().item())
    delta_rms_nl = float((z_drifted - z_ref)[n_mzi:].pow(2).mean().sqrt().item())

    # 2) Generate observed probe targets (drifted output + iid Gaussian noise).
    pose_input = load_probe_batch(action_num, probe_batch, seed=seed + 1).to(device)
    with torch.no_grad():
        pose_target_clean = pin_motion_flat_forward(model, z_drifted, pose_input, spec)
    noise = obs_noise_sigma * torch.randn_like(pose_target_clean)
    pose_target = (pose_target_clean + noise).detach()

    # 3) VI fit.
    noise_model = PoseNoiseModel(
        sigma_j=torch.full((20,), obs_noise_sigma, dtype=torch.float64)
    )
    cal = PINMotionCalibrator(
        model=model,
        spec=spec,
        noise=noise_model,
        z_ref=z_ref,
        sigma_mzi=0.05,
        sigma_nl=0.05,
        init_log_std_offset=-1.0,
    )
    prior = cal.physics_prior(PriorMode.FABRICATION_SCALE)
    obs = MotionObservation(pose_input=pose_input, pose_target=pose_target).as_joint()

    tol = ELBOTolerance(
        rel_tol=1e-4,
        patience_steps=20,
        min_steps=max(vi_steps // 4, 100),
        max_steps=vi_steps,
        smoothing=10,
    )
    t_vi = time.time()
    posterior = cal.fit_window(obs, prior, tol, lr=lr, n_mc=1, verbose_every=100)
    t_vi = time.time() - t_vi
    diags = cal.posterior_diagnostics(posterior)

    # 4) Three evaluations.
    t_eval = time.time()
    ev_oracle = run_refinement_and_eval(
        model, z_drifted, spec,
        action_num=action_num, iter_=iter_, length=length, frames=frames,
        seed=seed, device=device,
    )
    ev_uncal = run_refinement_and_eval(
        model, z_ref, spec,
        action_num=action_num, iter_=iter_, length=length, frames=frames,
        seed=seed, device=device,
    )
    ev_cal = run_refinement_and_eval(
        model, posterior.mean, spec,
        action_num=action_num, iter_=iter_, length=length, frames=frames,
        seed=seed, device=device,
    )
    t_eval = time.time() - t_eval

    return {
        "seed": seed,
        "delta_rms_mzi": delta_rms_mzi,
        "delta_rms_nl": delta_rms_nl,
        "vi_seconds": t_vi,
        "eval_seconds": t_eval,
        "vi_steps": posterior.convergence.steps_taken,
        "vi_converged": posterior.convergence.converged,
        "vi_reason": posterior.convergence.reason,
        "vi_final_elbo": posterior.convergence.final_elbo,
        "posterior_kl_q_p": diags["kl_q_p"],
        "posterior_effective_dim": diags["effective_dim"],
        "block_shrink_mzi": diags["block_shrink_mzi"],
        "block_shrink_nl": diags["block_shrink_nl"],
        "post_mean_delta_mzi": float(
            (posterior.mean - z_ref)[:n_mzi].pow(2).mean().sqrt().item()
        ),
        "post_mean_delta_nl": float(
            (posterior.mean - z_ref)[n_mzi:].pow(2).mean().sqrt().item()
        ),
        "oracle": ev_oracle,
        "uncal": ev_uncal,
        "cal": ev_cal,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _paired_stats(a: list[float], b: list[float]) -> dict:
    """Paired t-stat for (a-b). One-sided alternative: a < b."""
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    d = arr_a - arr_b
    n = len(d)
    mean_d = float(d.mean())
    if n < 2:
        return {"n": n, "mean_diff": mean_d, "t": None, "p_one_sided": None}
    sd = float(d.std(ddof=1))
    if sd == 0.0:
        return {"n": n, "mean_diff": mean_d, "t": float("inf"), "p_one_sided": 0.0}
    t = mean_d / (sd / math.sqrt(n))
    # Survival fn of Student's t via scipy if available; else normal approx.
    try:
        from scipy import stats  # type: ignore
        p_one = float(stats.t.cdf(t, df=n - 1))  # P(T <= t); a<b ⇒ mean_d<0 ⇒ small p
    except Exception:
        from math import erf
        p_one = 0.5 * (1.0 + erf(t / math.sqrt(2.0)))
    return {"n": n, "mean_diff": mean_d, "t": t, "p_one_sided": p_one}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--action", type=int, default=1)
    ap.add_argument("--seeds", type=int, nargs="+",
                    default=[10835, 10836, 10837, 10838, 10839])
    ap.add_argument("--probe-batch", type=int, default=16)
    ap.add_argument("--drift-sigma-mzi", type=float, default=0.05)
    ap.add_argument("--drift-sigma-nl", type=float, default=0.05)
    ap.add_argument("--rho-mzi", type=float, default=0.9917)
    ap.add_argument("--rho-nl", type=float, default=0.9048)
    ap.add_argument("--eps-scales", type=float, nargs="+", default=[1.0],
                    help="List of AR(1) innovation scales to sweep. "
                    "1.0 = 1×σ one-step innovation. Each eps runs all seeds.")
    ap.add_argument("--obs-noise-sigma", type=float, default=0.01)
    ap.add_argument("--vi-steps", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument("--iter", type=int, default=3)
    ap.add_argument("--length", type=int, default=200)
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--device", type=str, default="cpu")
    args = ap.parse_args()

    t_all = time.time()
    model = load_yan_motion_model(action_num=args.action, device=args.device)
    spec = build_pin_motion_spec(model)
    z_ref = pin_motion_pack(model, spec).to(args.device)
    print(f"[stage1b] spec: {spec}")
    print(f"[stage1b] drift ρ_mzi={args.rho_mzi} ρ_nl={args.rho_nl} "
          f"σ_mzi={args.drift_sigma_mzi} σ_nl={args.drift_sigma_nl}")
    print(f"[stage1b] eps ladder: {args.eps_scales}")

    ladder_summary: list[dict] = []
    for eps_scale in args.eps_scales:
        print(f"\n[stage1b] ========== eps_scale = {eps_scale} ==========")
        per_step_mzi = eps_scale * math.sqrt(1 - args.rho_mzi ** 2) * args.drift_sigma_mzi
        per_step_nl = eps_scale * math.sqrt(1 - args.rho_nl ** 2) * args.drift_sigma_nl
        print(f"[stage1b] 1-step innov std: MZI={per_step_mzi:.4f} NL={per_step_nl:.4f}")

        seed_results: list[dict] = []
        for i, seed in enumerate(args.seeds, start=1):
            print(f"\n[stage1b] --- eps={eps_scale} seed {i}/{len(args.seeds)} ({seed}) ---")
            res = run_one_seed(
                model=model, spec=spec, z_ref=z_ref,
                seed=seed,
                action_num=args.action,
                probe_batch=args.probe_batch,
                drift_sigma_mzi=args.drift_sigma_mzi,
                drift_sigma_nl=args.drift_sigma_nl,
                rho_mzi=args.rho_mzi,
                rho_nl=args.rho_nl,
                eps_scale=eps_scale,
                obs_noise_sigma=args.obs_noise_sigma,
                vi_steps=args.vi_steps,
                lr=args.lr,
                iter_=args.iter,
                length=args.length,
                frames=args.frames,
                device=args.device,
            )
            print(f"  drift rms MZI={res['delta_rms_mzi']:.4f} NL={res['delta_rms_nl']:.4f}")
            print(f"  VI {res['vi_steps']}steps in {res['vi_seconds']:.1f}s "
                  f"(converged={res['vi_converged']})")
            print(f"  MPJPE  oracle={res['oracle']['mpjpe']:.4f} "
                  f"uncal={res['uncal']['mpjpe']:.4f} "
                  f"cal={res['cal']['mpjpe']:.4f}")
            print(f"  FID    oracle={res['oracle']['fid']:.3f} "
                  f"uncal={res['uncal']['fid']:.3f} "
                  f"cal={res['cal']['fid']:.3f}")
            seed_results.append(res)

        mpjpe_cal = [r["cal"]["mpjpe"] for r in seed_results]
        mpjpe_uncal = [r["uncal"]["mpjpe"] for r in seed_results]
        mpjpe_oracle = [r["oracle"]["mpjpe"] for r in seed_results]
        fid_cal = [r["cal"]["fid"] for r in seed_results]
        fid_uncal = [r["uncal"]["fid"] for r in seed_results]
        mpjpe_test = _paired_stats(mpjpe_cal, mpjpe_uncal)
        fid_ratio = float(np.mean(fid_cal) / max(np.mean(fid_uncal), 1e-12))
        oracle_gap = float(np.mean(mpjpe_oracle) - np.mean(mpjpe_uncal))
        mpjpe_gate = (mpjpe_test["p_one_sided"] is not None
                      and mpjpe_test["p_one_sided"] < 0.05
                      and mpjpe_test["mean_diff"] < 0)
        fid_gate = fid_ratio <= 1.2
        signal_gate = oracle_gap > 0.02  # Oracle-Uncal gap resolvable

        print(f"\n[stage1b] eps={eps_scale} AGG: "
              f"oracle={np.mean(mpjpe_oracle):.4f} "
              f"uncal={np.mean(mpjpe_uncal):.4f} "
              f"cal={np.mean(mpjpe_cal):.4f}  "
              f"sig_gap={oracle_gap:+.4f} "
              f"cal<uncal p={mpjpe_test['p_one_sided']!r}")

        ladder_summary.append({
            "eps_scale": eps_scale,
            "seed_results": seed_results,
            "mpjpe": {
                "oracle_mean": float(np.mean(mpjpe_oracle)),
                "uncal_mean": float(np.mean(mpjpe_uncal)),
                "cal_mean": float(np.mean(mpjpe_cal)),
                "oracle_gap": oracle_gap,
                "paired_test_cal_lt_uncal": mpjpe_test,
            },
            "fid": {
                "oracle_mean": float(np.mean([r["oracle"]["fid"] for r in seed_results])),
                "uncal_mean": float(np.mean(fid_uncal)),
                "cal_mean": float(np.mean(fid_cal)),
                "ratio_cal_over_uncal": fid_ratio,
            },
            "gate": {
                "signal_gate_pass": signal_gate,
                "mpjpe_gate_pass": mpjpe_gate,
                "fid_gate_pass": fid_gate,
                "overall_pass": bool(signal_gate and mpjpe_gate and fid_gate),
            },
        })

    summary = {
        "action": args.action,
        "seeds": list(args.seeds),
        "n_seeds": len(args.seeds),
        "config": {
            "probe_batch": args.probe_batch,
            "drift_sigma_mzi": args.drift_sigma_mzi,
            "drift_sigma_nl": args.drift_sigma_nl,
            "rho_mzi": args.rho_mzi,
            "rho_nl": args.rho_nl,
            "eps_scales": list(args.eps_scales),
            "obs_noise_sigma": args.obs_noise_sigma,
            "vi_steps": args.vi_steps,
            "lr": args.lr,
            "iter": args.iter,
            "length": args.length,
            "frames": args.frames,
            "prior_sigma_mzi": 0.05,
            "prior_sigma_nl": 0.05,
        },
        "ladder": ladder_summary,
        "wall_seconds": time.time() - t_all,
    }

    passing_eps = [r["eps_scale"] for r in ladder_summary if r["gate"]["overall_pass"]]
    summary["passing_eps"] = passing_eps
    summary["overall_gate"] = "PASS" if passing_eps else "FAIL"

    log_dir = WORKTREE / "logs" / "pin_motion_pilot"
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_path = log_dir / f"stage1b_ladder_action{args.action}_{stamp}.json"
    with open(out_path, "w") as fh:
        json.dump(summary, fh, indent=2)

    print("\n[stage1b] ======== LADDER SUMMARY ========")
    print(f"{'eps':>6} {'oracle':>8} {'uncal':>8} {'cal':>8} {'gap':>8} "
          f"{'cal<u p':>10} {'FID_r':>6} {'gate':>5}")
    for row in ladder_summary:
        eps = row["eps_scale"]
        m = row["mpjpe"]
        f = row["fid"]
        p = m["paired_test_cal_lt_uncal"]["p_one_sided"]
        p_s = f"{p:.3f}" if p is not None else "n/a"
        g = "PASS" if row["gate"]["overall_pass"] else "fail"
        print(f"{eps:>6.1f} {m['oracle_mean']:>8.4f} {m['uncal_mean']:>8.4f} "
              f"{m['cal_mean']:>8.4f} {m['oracle_gap']:>+8.4f} "
              f"{p_s:>10} {f['ratio_cal_over_uncal']:>6.2f} {g:>5}")
    print(f"\n[stage1b] passing eps = {passing_eps}  ==>  overall {summary['overall_gate']}")
    print(f"[stage1b] report: {out_path}")
    print(f"[stage1b] wall: {summary['wall_seconds']:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
