"""Stage 1b v2 — full-metric driver.

Replaces the MPJPE-vs-ground-truth gate (which was ill-posed: z_ref is the
MPJPE local minimum of the pristine model, so 'uncal=z_ref' trivially beats
'oracle=z_drifted' on a drift-free simulation — see analysis 2026-04-24).

Adds three metric families, each answering a different question:

(1) Parameter-space recovery  (does posterior.mean track z_drifted?)
    eta_{mzi,nl}   = 1 - ||μ-z_drifted||²/||z_ref-z_drifted||²     (0..1)
    cos_{mzi,nl}   = cos(μ-z_ref, z_drifted-z_ref)                 (-1..1)

(2) Output prediction on held-out inputs  (does the calibrated forward
    predict hardware output?)
    pred_mse_cal   = mean((f(x_test, μ) - f(x_test, z_drifted))²)
    pred_mse_uncal = mean((f(x_test, z_ref) - f(x_test, z_drifted))²)
    pred_gain      = 1 - pred_mse_cal / pred_mse_uncal             (0 = no gain)

(3) Downstream refinement  (does the Yan pipeline improve?)
    Same triple (oracle|uncal|cal) MPJPE/FID/KID as v1, PLUS:
    output-match MPJPE(cal  vs oracle) vs MPJPE(uncal vs oracle).

Per-seed npz dump: posterior tensors, drift vectors, refinement outputs.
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

from stage1b_single_window import (  # noqa: E402
    sample_ar1_one_step, load_probe_batch, _paired_stats,
)

def _resolve_yan_repo() -> Path:
    """Mirror src/tasks/generation/pin_motion_forward._default_yan_repo()."""
    import os
    override = os.environ.get("YAN_REPO")
    if override:
        return Path(override).expanduser()
    home_guess = Path.home() / "PIN_code" / "pose_generate"
    if home_guess.exists():
        return home_guess
    return Path("/Users/fans/code/PIN_code/pose_generate")


YAN_REPO = _resolve_yan_repo()


# ---------------------------------------------------------------------------
# Refinement eval — same as v1 but also returns the generated tensor so we
# can compute output-matching distances pairwise.
# ---------------------------------------------------------------------------


def _torch_cov(X: torch.Tensor) -> torch.Tensor:
    D = X.shape[0]
    m = X.mean(dim=0, keepdim=True)
    X0 = X - m
    return (1.0 / (D - 1)) * X0.transpose(-1, -2) @ X0


def run_refinement_and_eval(
    model, z, spec,
    *,
    action_num: int, iter_: int, length: int, frames: int,
    seed: int, device: str,
):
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
    mpjpe_vs_gt = float(((generated - gt).pow(2).sum(dim=-1).sqrt()).mean().item())

    # FID / KID via Yan's classifier embedding.
    test_vec = []
    for j in range(generated.shape[0] - 16 + 1):
        test_vec.append(generated[j : j + 16].permute([1, 0, 2]).flatten(1))
    test_vec = torch.stack(test_vec, 0)

    val_model = Network(20)
    val_model.load_state_dict(
        torch.load(str(YAN_REPO / "ckpt_classification/199.pt"), map_location="cpu")
    )
    val_model.to(device); val_model.eval()

    with torch.no_grad():
        out_vec = val_model.conv(test_vec)
        real_ds = Pose_one_action(action_num=action_num)
        real_loader = DataLoader(real_ds, batch_size=64)
        real_features = []
        for data, _ in real_loader:
            real_features.append(val_model.conv(data.double().to(device)))
        real_features = torch.cat(real_features, 0)
    # Yan's polynomial_mmd_averages defaults subset_size=1000 and samples
    # with-replacement only when subset_size < len(codes_g). For short-data
    # actions (e.g. action=5, 15 in MSR-Action3D), 10× is insufficient and
    # KID raises ValueError. Auto-bump repeat to keep n_real ≥ 1500.
    target_n_real = 1500
    repeat_count = max(10, (target_n_real // max(real_features.shape[0], 1)) + 1)
    real_features = real_features.repeat([repeat_count, 1])

    kid_mean, _ = calculate_kid(real_features.cpu(), out_vec.cpu())
    mu1 = out_vec.mean(0).cpu().numpy()
    mu2 = real_features.mean(0).cpu().numpy()
    sigma1 = _torch_cov(out_vec).cpu().numpy()
    sigma2 = _torch_cov(real_features).cpu().numpy()
    fid = float(calculate_fid((mu1, sigma1), (mu2, sigma2)))
    div = float(calculate_diversity(out_vec).item())
    return {
        "mpjpe_vs_gt": mpjpe_vs_gt,
        "fid": fid,
        "kid_mean": float(kid_mean),
        "diversity": div,
        "generated": generated.cpu().numpy(),  # (length, 20, 3)
    }


# ---------------------------------------------------------------------------
# Output-prediction on held-out inputs — direct test of the calibrated
# forward model (no refinement involved).
# ---------------------------------------------------------------------------


def output_prediction_mse(
    model, spec, z_belief, z_drifted, x_test: torch.Tensor,
) -> float:
    with torch.no_grad():
        y_belief = pin_motion_flat_forward(model, z_belief, x_test, spec)
        y_hw = pin_motion_flat_forward(model, z_drifted, x_test, spec)
    return float((y_belief - y_hw).pow(2).mean().item())


# ---------------------------------------------------------------------------
# Parameter-space recovery metrics.
# ---------------------------------------------------------------------------


def _block_stats(v_mzi: torch.Tensor, v_nl: torch.Tensor) -> dict:
    return {
        "mzi_rms": float(v_mzi.pow(2).mean().sqrt().item()),
        "nl_rms": float(v_nl.pow(2).mean().sqrt().item()),
    }


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    na = a.norm(); nb = b.norm()
    if na <= 1e-30 or nb <= 1e-30:
        return 0.0
    return float((a.dot(b) / (na * nb)).item())


def parameter_recovery(mu: torch.Tensor, z_ref: torch.Tensor,
                       z_drifted: torch.Tensor, n_mzi: int) -> dict:
    mu = mu.to(torch.float64)
    z_ref = z_ref.to(torch.float64)
    z_drifted = z_drifted.to(torch.float64)
    d_drift = z_drifted - z_ref
    d_post = mu - z_ref
    resid = mu - z_drifted
    eta_mzi = 1.0 - float(
        (resid[:n_mzi].pow(2).sum() / d_drift[:n_mzi].pow(2).sum().clamp_min(1e-30)).item()
    )
    eta_nl = 1.0 - float(
        (resid[n_mzi:].pow(2).sum() / d_drift[n_mzi:].pow(2).sum().clamp_min(1e-30)).item()
    )
    return {
        "drift": _block_stats(d_drift[:n_mzi], d_drift[n_mzi:]),
        "post_move": _block_stats(d_post[:n_mzi], d_post[n_mzi:]),
        "residual": _block_stats(resid[:n_mzi], resid[n_mzi:]),
        "cos_mzi": _cos(d_post[:n_mzi], d_drift[:n_mzi]),
        "cos_nl": _cos(d_post[n_mzi:], d_drift[n_mzi:]),
        "eta_mzi": eta_mzi,
        "eta_nl": eta_nl,
    }


# ---------------------------------------------------------------------------
# One seed
# ---------------------------------------------------------------------------


def _output_match_mpjpe(a: np.ndarray, b: np.ndarray) -> float:
    """Per-joint Euclidean distance averaged over frames & joints."""
    d = a - b
    return float(np.sqrt((d ** 2).sum(axis=-1)).mean())


def run_one_seed(
    *,
    model, spec, z_ref,
    seed: int, action_num: int,
    probe_batch: int, test_batch: int,
    drift_sigma_mzi: float, drift_sigma_nl: float,
    rho_mzi: float, rho_nl: float,
    eps_scale: float, obs_noise_sigma: float,
    vi_steps: int, lr: float, n_mc: int,
    iter_: int, length: int, frames: int,
    save_dir: Path | None, device: str,
) -> dict:
    rng = np.random.default_rng(seed)
    n_mzi = spec.n_mzi

    # 1) Drift sample.
    z_drifted = sample_ar1_one_step(
        z_ref, n_mzi=n_mzi,
        sigma_drift_mzi=drift_sigma_mzi, sigma_drift_nl=drift_sigma_nl,
        rho_mzi=rho_mzi, rho_nl=rho_nl, eps_scale=eps_scale, rng=rng,
    )

    # 2) Probe observation.
    pose_input = load_probe_batch(action_num, probe_batch, seed=seed + 1).to(device)
    with torch.no_grad():
        y_clean = pin_motion_flat_forward(model, z_drifted, pose_input, spec)
    pose_target = (y_clean + obs_noise_sigma * torch.randn_like(y_clean)).detach()

    # 3) VI.
    noise_model = PoseNoiseModel(
        sigma_j=torch.full((20,), obs_noise_sigma, dtype=torch.float64)
    )
    # Fabrication prior σ uses the calibrator's physics-aligned default
    # (σ_θ = 0.0953 rad, Clements/Reck FDTD MC pushforward). Earlier code
    # hardcoded sigma_mzi=sigma_nl=0.05 with no physics derivation — fixed
    # 2026-04-25 to align with §2.1/§2.2 architectures.
    cal = PINMotionCalibrator(
        model=model, spec=spec, noise=noise_model, z_ref=z_ref,
        init_log_std_offset=-1.0,
    )
    prior = cal.physics_prior(PriorMode.FABRICATION_SCALE)
    obs = MotionObservation(pose_input=pose_input, pose_target=pose_target).as_joint()
    tol = ELBOTolerance(
        rel_tol=1e-4, patience_steps=20,
        min_steps=max(vi_steps // 4, 100), max_steps=vi_steps, smoothing=10,
    )
    t_vi = time.time()
    posterior = cal.fit_window(obs, prior, tol, lr=lr, n_mc=n_mc, verbose_every=200)
    t_vi = time.time() - t_vi
    diags = cal.posterior_diagnostics(posterior)
    mu = posterior.mean.detach()

    # 4) Parameter-space recovery.
    recov = parameter_recovery(mu, z_ref, z_drifted, n_mzi)

    # 5) Output prediction on held-out inputs.
    x_test = load_probe_batch(action_num, test_batch, seed=seed + 9991).to(device)
    pred_mse_uncal = output_prediction_mse(model, spec, z_ref, z_drifted, x_test)
    pred_mse_cal = output_prediction_mse(model, spec, mu, z_drifted, x_test)
    pred_gain = 1.0 - pred_mse_cal / max(pred_mse_uncal, 1e-30)

    # 6) Refinement triple (oracle, uncal, cal).
    t_eval = time.time()
    ev_oracle = run_refinement_and_eval(
        model, z_drifted, spec, action_num=action_num,
        iter_=iter_, length=length, frames=frames, seed=seed, device=device,
    )
    ev_uncal = run_refinement_and_eval(
        model, z_ref, spec, action_num=action_num,
        iter_=iter_, length=length, frames=frames, seed=seed, device=device,
    )
    ev_cal = run_refinement_and_eval(
        model, mu, spec, action_num=action_num,
        iter_=iter_, length=length, frames=frames, seed=seed, device=device,
    )
    t_eval = time.time() - t_eval

    # 7) Output-match MPJPE: how close does refinement with z_belief come to
    # refinement with z_drifted (the true hardware trajectory)?
    gen_oracle = ev_oracle["generated"]
    om_cal = _output_match_mpjpe(ev_cal["generated"], gen_oracle)
    om_uncal = _output_match_mpjpe(ev_uncal["generated"], gen_oracle)
    om_gain = 1.0 - om_cal / max(om_uncal, 1e-30)

    # 8) npz dump.
    npz_rel = None
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        npz_path = save_dir / f"seed{seed}_eps{eps_scale:g}.npz"
        np.savez(
            npz_path,
            mu=mu.cpu().numpy(),
            sigma=posterior.std.detach().cpu().numpy(),
            z_ref=z_ref.cpu().numpy(),
            z_drifted=z_drifted.cpu().numpy(),
            pose_input=pose_input.cpu().numpy(),
            pose_target=pose_target.cpu().numpy(),
            x_test=x_test.cpu().numpy(),
            gen_oracle=gen_oracle,
            gen_uncal=ev_uncal["generated"],
            gen_cal=ev_cal["generated"],
            n_mzi=np.array(n_mzi, dtype=np.int64),
        )
        npz_rel = str(npz_path)

    # Strip generated tensor from ev_* before JSON serialization.
    def _strip(d):
        return {k: v for k, v in d.items() if k != "generated"}

    return {
        "seed": seed,
        "eps_scale": eps_scale,
        "vi_seconds": t_vi,
        "eval_seconds": t_eval,
        "vi_steps": posterior.convergence.steps_taken,
        "vi_converged": bool(posterior.convergence.converged),
        "vi_reason": posterior.convergence.reason,
        "vi_final_elbo": posterior.convergence.final_elbo,
        "posterior_kl_q_p": diags["kl_q_p"],
        "posterior_effective_dim": diags["effective_dim"],
        "block_shrink_mzi": diags["block_shrink_mzi"],
        "block_shrink_nl": diags["block_shrink_nl"],
        "recovery": recov,
        "prediction": {
            "mse_uncal": pred_mse_uncal,
            "mse_cal": pred_mse_cal,
            "gain": pred_gain,
        },
        "output_match": {
            "mpjpe_uncal_vs_oracle": om_uncal,
            "mpjpe_cal_vs_oracle": om_cal,
            "gain": om_gain,
        },
        "oracle_vs_gt": _strip(ev_oracle),
        "uncal_vs_gt": _strip(ev_uncal),
        "cal_vs_gt": _strip(ev_cal),
        "npz_path": npz_rel,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--action", type=int, default=1)
    ap.add_argument("--seeds", type=int, nargs="+",
                    default=[10835, 10836, 10837, 10838, 10839])
    ap.add_argument("--eps-scales", type=float, nargs="+", default=[1.0])
    ap.add_argument("--probe-batch", type=int, default=16)
    ap.add_argument("--test-batch", type=int, default=32)
    # σ_drift_block default 0.01 (motion-detection scale, 6.7× PIN MNIST stationary);
    # see stage1b_v2_kalman.py header comment for rationale (motion gen needs larger
    # absolute drift than classification to overcome attractor stability).
    ap.add_argument("--drift-sigma-mzi", type=float, default=0.01)
    ap.add_argument("--drift-sigma-nl", type=float, default=0.01)
    ap.add_argument("--rho-mzi", type=float, default=0.9917)
    ap.add_argument("--rho-nl", type=float, default=0.9048)
    ap.add_argument("--obs-noise-sigma", type=float, default=0.01)
    ap.add_argument("--vi-steps", type=int, default=1000)
    ap.add_argument("--n-mc", type=int, default=1)
    ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument("--iter", type=int, default=3)
    ap.add_argument("--length", type=int, default=200)
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--no-dump", action="store_true",
                    help="Disable npz tensor dump (saves disk; default saves).")
    ap.add_argument("--tag", type=str, default="v2")
    args = ap.parse_args()

    t_all = time.time()
    model = load_yan_motion_model(action_num=args.action, device=args.device)
    spec = build_pin_motion_spec(model)
    z_ref = pin_motion_pack(model, spec).to(args.device)
    print(f"[v2] spec: {spec}")

    stamp = time.strftime("%Y%m%d_%H%M%S")
    log_dir = WORKTREE / "logs" / "pin_motion_pilot"
    log_dir.mkdir(parents=True, exist_ok=True)
    dump_dir = None if args.no_dump else (log_dir / f"dump_{args.tag}_{stamp}")

    ladder_summary: list[dict] = []
    for eps_scale in args.eps_scales:
        print(f"\n[v2] ========== eps = {eps_scale} ==========")
        seed_results: list[dict] = []
        for i, seed in enumerate(args.seeds, start=1):
            print(f"\n[v2] --- eps={eps_scale} seed {i}/{len(args.seeds)} ({seed}) ---")
            res = run_one_seed(
                model=model, spec=spec, z_ref=z_ref,
                seed=seed, action_num=args.action,
                probe_batch=args.probe_batch, test_batch=args.test_batch,
                drift_sigma_mzi=args.drift_sigma_mzi,
                drift_sigma_nl=args.drift_sigma_nl,
                rho_mzi=args.rho_mzi, rho_nl=args.rho_nl,
                eps_scale=eps_scale, obs_noise_sigma=args.obs_noise_sigma,
                vi_steps=args.vi_steps, lr=args.lr, n_mc=args.n_mc,
                iter_=args.iter, length=args.length, frames=args.frames,
                save_dir=dump_dir, device=args.device,
            )
            r = res["recovery"]
            p = res["prediction"]
            om = res["output_match"]
            print(
                f"  drift_mzi={r['drift']['mzi_rms']:.4f} nl={r['drift']['nl_rms']:.4f} | "
                f"VI {res['vi_steps']}steps in {res['vi_seconds']:.0f}s "
                f"(converged={res['vi_converged']})"
            )
            print(
                f"  RECOV: eta_mzi={r['eta_mzi']:+.3f} eta_nl={r['eta_nl']:+.3f} | "
                f"cos_mzi={r['cos_mzi']:+.3f} cos_nl={r['cos_nl']:+.3f}"
            )
            print(
                f"  PRED : mse_uncal={p['mse_uncal']:.2e} mse_cal={p['mse_cal']:.2e} "
                f"gain={p['gain']:+.3f}"
            )
            print(
                f"  OMPJ : oracle-uncal={om['mpjpe_uncal_vs_oracle']:.4f} "
                f"oracle-cal={om['mpjpe_cal_vs_oracle']:.4f} gain={om['gain']:+.3f}"
            )
            print(
                f"  GT   : oracle={res['oracle_vs_gt']['mpjpe_vs_gt']:.4f} "
                f"uncal={res['uncal_vs_gt']['mpjpe_vs_gt']:.4f} "
                f"cal={res['cal_vs_gt']['mpjpe_vs_gt']:.4f}"
            )
            seed_results.append(res)

        # Aggregate per eps.
        def _arr(key_path):
            out = []
            for r in seed_results:
                v = r
                for k in key_path:
                    v = v[k]
                out.append(v)
            return np.asarray(out, dtype=np.float64)

        eta_mzi = _arr(["recovery", "eta_mzi"])
        eta_nl = _arr(["recovery", "eta_nl"])
        cos_mzi = _arr(["recovery", "cos_mzi"])
        cos_nl = _arr(["recovery", "cos_nl"])
        pred_gain = _arr(["prediction", "gain"])
        pred_test = _paired_stats(
            _arr(["prediction", "mse_cal"]).tolist(),
            _arr(["prediction", "mse_uncal"]).tolist(),
        )  # cal < uncal ⇒ good
        om_cal = _arr(["output_match", "mpjpe_cal_vs_oracle"])
        om_uncal = _arr(["output_match", "mpjpe_uncal_vs_oracle"])
        om_test = _paired_stats(om_cal.tolist(), om_uncal.tolist())

        agg = {
            "eps_scale": eps_scale,
            "n_seeds": len(seed_results),
            "recovery_mean": {
                "eta_mzi": float(eta_mzi.mean()), "eta_nl": float(eta_nl.mean()),
                "cos_mzi": float(cos_mzi.mean()), "cos_nl": float(cos_nl.mean()),
            },
            "prediction": {
                "gain_mean": float(pred_gain.mean()),
                "paired_cal_lt_uncal": pred_test,
            },
            "output_match": {
                "cal_mean": float(om_cal.mean()),
                "uncal_mean": float(om_uncal.mean()),
                "gain_mean": 1.0 - float(om_cal.mean()) / max(float(om_uncal.mean()), 1e-30),
                "paired_cal_lt_uncal": om_test,
            },
            "mpjpe_vs_gt": {
                "oracle": float(_arr(["oracle_vs_gt", "mpjpe_vs_gt"]).mean()),
                "uncal": float(_arr(["uncal_vs_gt", "mpjpe_vs_gt"]).mean()),
                "cal": float(_arr(["cal_vs_gt", "mpjpe_vs_gt"]).mean()),
            },
            "seed_results": seed_results,
        }
        ladder_summary.append(agg)

        print(
            f"\n[v2] eps={eps_scale} AGG: "
            f"eta_mzi={agg['recovery_mean']['eta_mzi']:+.3f} "
            f"eta_nl={agg['recovery_mean']['eta_nl']:+.3f} | "
            f"pred_gain={agg['prediction']['gain_mean']:+.3f} "
            f"(p={pred_test['p_one_sided']}) | "
            f"om_gain={agg['output_match']['gain_mean']:+.3f} "
            f"(p={om_test['p_one_sided']})"
        )

    # Final ladder table.
    summary = {
        "tag": args.tag,
        "action": args.action,
        "seeds": list(args.seeds),
        "config": {k: getattr(args, k) for k in vars(args) if k not in ("seeds",)},
        "ladder": ladder_summary,
        "wall_seconds": time.time() - t_all,
    }
    out_path = log_dir / f"stage1b_{args.tag}_action{args.action}_{stamp}.json"
    with open(out_path, "w") as fh:
        json.dump(summary, fh, indent=2)

    print("\n[v2] ======== LADDER SUMMARY ========")
    print(
        f"{'eps':>5} {'eta_mzi':>8} {'eta_nl':>8} "
        f"{'pred_gain':>10} {'pred_p':>8} "
        f"{'om_gain':>8} {'om_p':>8} "
        f"{'gt_ora':>7} {'gt_u':>7} {'gt_cal':>7}"
    )
    for row in ladder_summary:
        r = row["recovery_mean"]
        p = row["prediction"]
        om = row["output_match"]
        g = row["mpjpe_vs_gt"]
        pp = p["paired_cal_lt_uncal"]["p_one_sided"]
        pp = f"{pp:.3f}" if pp is not None else "n/a"
        op = om["paired_cal_lt_uncal"]["p_one_sided"]
        op = f"{op:.3f}" if op is not None else "n/a"
        print(
            f"{row['eps_scale']:>5.1f} "
            f"{r['eta_mzi']:>+8.3f} {r['eta_nl']:>+8.3f} "
            f"{p['gain_mean']:>+10.3f} {pp:>8} "
            f"{om['gain_mean']:>+8.3f} {op:>8} "
            f"{g['oracle']:>7.4f} {g['uncal']:>7.4f} {g['cal']:>7.4f}"
        )
    print(f"[v2] report: {out_path}")
    if dump_dir is not None:
        print(f"[v2] dumps: {dump_dir}")
    print(f"[v2] wall: {summary['wall_seconds']:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
