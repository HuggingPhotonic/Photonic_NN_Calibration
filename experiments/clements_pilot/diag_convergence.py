"""Convergence-criterion diagnostic for the 5-seed pilot.

Pilot smoke at A1-c (rel_tol=5e-3, patience=10, smoothing=50,
min_steps=300, max_steps=1500, n_mc=4) produced converged_fraction
~= 2.7% — gate-failing. Before proposing A1-e we need to know WHY:

  (D1) Is the ELBO plateauing at all (trend check)?
  (D2) What is the residual stochastic noise on smoothed window means
       at the putative plateau, σ_w / |ELBO_w|?
  (D3) What does the existing MAX-relative-change criterion actually
       measure — i.e. how often does a single noisy window blow up
       the max even when the trend is flat?

Runs ONE cell each for three cases:
    c1: FAB  × FROZEN × hi_snr × seed=41 × w=0  (should be easy)
    c2: WEAK × FROZEN × hi_snr × seed=41 × w=0  (mid)
    c3: NOPR × FROZEN × hi_snr × seed=41 × w=0  (hardest: no prior)

For each cell prints:
    per-step ELBO every 50 steps
    list of smoothed window means (50-step non-overlapping)
    σ_w (std over last 11 windows) and cv = σ_w/|mean|
    MAX rel-change across last 11 windows (what the criterion sees)
    a linear-fit slope across last 11 windows scaled by |mean|
so we can pick a principled A1-e.

Self-contained, no side effects on outputs/.
"""
from __future__ import annotations

import argparse
import math
import statistics
import sys
from pathlib import Path

import torch
import yaml

# Resolve imports — this file lives under experiments/clements_pilot/ and
# the pilot worktree is expected to be cwd. Mirror run.py's import style.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.calibrator import (
    ClementsCalibrator,
    ELBOTolerance,
    JointObservation,
    build_clements_mesh,
    clements_unitary,
    intensity_from_unitary,
)
from src.likelihood.joint import NoiseModel
from src.priors.modes import PriorMode

from experiments.clements_pilot.run import build_fab_std, build_block_std  # noqa: E402


def _linfit_slope(values: list[float]) -> float:
    """Slope of y=a+bx fit by OLS; x=0..n-1. Cheap, no numpy dep."""
    n = len(values)
    xs = list(range(n))
    xm = sum(xs) / n
    ym = sum(values) / n
    num = sum((x - xm) * (y - ym) for x, y in zip(xs, values))
    den = sum((x - xm) ** 2 for x in xs) or 1e-12
    return num / den


def run_one(
    *,
    cfg: dict,
    label: str,
    prior_mode: PriorMode,
    seed: int = 41,
    snr_idx: int = 0,  # hi_snr
    window: int = 0,
) -> dict:
    n_modes = cfg["mesh"]["n_modes"]
    mesh = build_clements_mesh(n_modes)
    input_field = torch.eye(n_modes, dtype=torch.complex64)

    fab_std, _ = build_fab_std(mesh, cfg["prior"])
    drift_std = build_block_std(mesh, cfg["drift"])
    control_std = build_block_std(mesh, cfg["control"])

    # Reconstruct w=0 state — mirror run.py's generator streams exactly so
    # the diagnostic measures the same ELBO landscape the pilot saw.
    gen = torch.Generator().manual_seed(seed)
    z_ref = 0.3 * torch.randn(mesh.n_params, generator=gen)
    # drift_traj, control_traj for w=0:
    # drift is AR(1) — at w=0 this is innov_scale * eps, i.e. σ * eps
    rho = math.exp(-1.0 / max(cfg["drift"]["correlation_length"], 1e-9))
    innov_scale = math.sqrt(max(1.0 - rho * rho, 1e-12))
    eps_d = torch.randn(mesh.n_params, generator=gen)
    drift_w0 = drift_std * (innov_scale * eps_d)

    control_prime = int(cfg.get("rng", {}).get("control_prime", 7919))
    control_gen = torch.Generator().manual_seed(seed * control_prime)
    eps_c = torch.randn(mesh.n_params, generator=control_gen)
    control_w0 = control_std * eps_c

    snr_cfg = cfg["noise"]["snr_conditions"][snr_idx]
    m = float(snr_cfg["sigma_multiplier"])
    sigma_read = cfg["noise"]["intensity_sigma"] * m
    shot_coeff = cfg["noise"]["shot_coeff"] * m * m

    z_true = z_ref + drift_w0 + control_w0
    U = clements_unitary(mesh, z_true)
    I_clean = intensity_from_unitary(U, input_field)
    shot_var = shot_coeff * I_clean.clamp_min(0.0)
    sigma_obs = torch.sqrt(sigma_read * sigma_read + shot_var)
    obs_gen = torch.Generator().manual_seed(seed * int(cfg["rng"]["obs_prime"]) + window)
    I_obs = I_clean + sigma_obs * torch.randn(I_clean.shape, generator=obs_gen)

    cal = ClementsCalibrator(
        mesh=mesh,
        input_field=input_field,
        noise=NoiseModel(
            intensity_sigma=torch.tensor(sigma_read, dtype=torch.float32),
            shot_coeff=torch.tensor(shot_coeff, dtype=torch.float32),
        ),
        prior_mean_fab=z_ref.clone(),
        prior_std_fab=fab_std,
    )
    prior = cal.physics_prior(prior_mode)

    # Match pilot vi_seed derivation.
    rng_cfg = cfg["rng"]
    vi_seed = (
        int(rng_cfg["vi_prime_offset"])
        + seed * int(rng_cfg["vi_prime_seed"])
        + snr_idx * int(rng_cfg["vi_prime_snr"])
        + window
    )
    vi_gen = torch.Generator().manual_seed(vi_seed)

    tol = ELBOTolerance(
        rel_tol=float(cfg["vi"]["rel_tol"]),
        patience_steps=int(cfg["vi"]["patience_steps"]),
        min_steps=int(cfg["vi"]["min_steps"]),
        max_steps=int(cfg["vi"]["max_steps"]),
        smoothing=int(cfg["vi"]["smoothing"]),
    )
    post = cal.fit_window(
        JointObservation(intensity_mean=I_obs),
        prior,
        tol,
        lr=float(cfg["vi"]["lr"]),
        n_mc=int(cfg["vi"]["n_mc"]),
        vi_generator=vi_gen,
    )

    trace = post.convergence.elbo_trace
    smoothing = tol.smoothing
    win_means: list[float] = []
    for w in range(smoothing, len(trace) + 1, smoothing):
        win_means.append(sum(trace[w - smoothing : w]) / smoothing)

    # Summary stats on the last 11 windows (patience+1).
    K = tol.patience_steps + 1
    last = win_means[-K:] if len(win_means) >= K else win_means[:]
    mu = statistics.fmean(last)
    sd = statistics.pstdev(last) if len(last) > 1 else 0.0
    cv = sd / max(abs(mu), 1e-12)
    max_rel = 0.0
    for a, b in zip(last[:-1], last[1:]):
        denom = max(abs(a), 1e-12)
        max_rel = max(max_rel, abs(b - a) / denom)
    slope = _linfit_slope(last) if len(last) >= 2 else 0.0
    slope_rel = abs(slope) / max(abs(mu), 1e-12)

    # Separately: early vs late trend — did the ELBO move substantially
    # between the first and last smoothed window?
    drift_total = (win_means[-1] - win_means[0]) if win_means else 0.0
    drift_rel = abs(drift_total) / max(abs(win_means[-1]), 1e-12) if win_means else 0.0

    return {
        "label": label,
        "converged": post.convergence.converged,
        "reason": post.convergence.reason,
        "steps": post.convergence.steps_taken,
        "final_elbo": post.convergence.final_elbo,
        "trace": trace,
        "win_means": win_means,
        "last_window_stats": {
            "n": len(last),
            "mean": mu,
            "std": sd,
            "cv": cv,
            "max_rel_change": max_rel,
            "slope": slope,
            "slope_rel": slope_rel,
        },
        "drift_total": drift_total,
        "drift_rel": drift_rel,
    }


def _print_report(r: dict, tol_rel: float, patience: int, smoothing: int) -> None:
    print(f"\n=== {r['label']} ===")
    print(
        f"converged={r['converged']}  reason={r['reason']}  "
        f"steps={r['steps']}  final_elbo={r['final_elbo']:+.3f}"
    )
    trace = r["trace"]
    if trace:
        print(f"per-step ELBO sampled every {smoothing} steps (of {len(trace)} total):")
        for s in range(smoothing, len(trace) + 1, smoothing * 4):
            idx = s - 1
            print(f"  step {s:4d}: ELBO = {trace[idx]:+.4f}")
        print(f"  step {len(trace):4d}: ELBO = {trace[-1]:+.4f}  (last)")

    wm = r["win_means"]
    print(f"\nsmoothed window means (n={len(wm)}, window={smoothing}):")
    # Print last 12 if available
    tail = wm[-(patience + 2):]
    for i, v in enumerate(tail):
        idx = len(wm) - len(tail) + i
        print(f"  w[{idx:2d}] = {v:+.4f}")

    s = r["last_window_stats"]
    print(f"\nlast {s['n']} smoothed windows:")
    print(f"  mean              = {s['mean']:+.4f}")
    print(f"  std               = {s['std']:.4f}")
    print(f"  cv (std/|mean|)   = {s['cv']:.2e}")
    print(f"  max_rel_change    = {s['max_rel_change']:.2e}    "
          f"(criterion uses this; threshold {tol_rel:.1e})")
    print(f"  OLS slope         = {s['slope']:+.4e}")
    print(f"  |slope|/|mean|    = {s['slope_rel']:.2e}")
    print(f"  drift window[0→-1]= {r['drift_total']:+.4f}   "
          f"rel={r['drift_rel']:.2e}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config",
        type=Path,
        default=Path("experiments/clements_pilot/config_pilot5.yaml"),
    )
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    tol_rel = float(cfg["vi"]["rel_tol"])
    patience = int(cfg["vi"]["patience_steps"])
    smoothing = int(cfg["vi"]["smoothing"])
    print(
        f"CONFIG: rel_tol={tol_rel:.1e}  patience={patience}  "
        f"smoothing={smoothing}  min_steps={cfg['vi']['min_steps']}  "
        f"max_steps={cfg['vi']['max_steps']}  n_mc={cfg['vi']['n_mc']}"
    )

    cells = [
        ("FAB   × FROZEN × hi_snr × seed=41 × w=0", PriorMode.FABRICATION_SCALE),
        ("WEAK  × FROZEN × hi_snr × seed=41 × w=0", PriorMode.WEAK_GAUSSIAN),
        ("NOPR  × FROZEN × hi_snr × seed=41 × w=0", PriorMode.NO_PRIOR),
    ]
    reports = []
    for label, mode in cells:
        r = run_one(cfg=cfg, label=label, prior_mode=mode)
        _print_report(r, tol_rel, patience, smoothing)
        reports.append(r)

    print("\n==== summary across cells ====")
    print(
        f"{'cell':<48}  {'converged':>9}  {'steps':>5}  "
        f"{'cv':>9}  {'max_rel':>9}  {'|slope|/|μ|':>11}  {'drift_rel':>9}"
    )
    for r in reports:
        s = r["last_window_stats"]
        print(
            f"{r['label']:<48}  {str(r['converged']):>9}  "
            f"{r['steps']:>5d}  {s['cv']:>9.2e}  "
            f"{s['max_rel_change']:>9.2e}  {s['slope_rel']:>11.2e}  "
            f"{r['drift_rel']:>9.2e}"
        )

    print("\n==== verdict logic ====")
    print(
        "- If drift_rel is LARGE (≥1e-2) on all cells: ELBO hasn't plateaued — "
        "max_steps genuinely too small; raise max_steps or lr, not tol."
    )
    print(
        "- If drift_rel small but max_rel >> cv: criterion dominated by single "
        "noisy windows; switch to CV-based criterion (or raise patience, raise "
        "smoothing, or raise n_mc to shrink cv)."
    )
    print(
        "- If both cv and max_rel ~ rel_tol: true noise floor above threshold; "
        "relax rel_tol to ~3–5× the observed cv."
    )
    print(
        "- If FAB cv ≪ NOPR cv: harder cells need MORE steps (or more n_mc); "
        "max_steps should be expressed in per-cell budget, not globally."
    )


if __name__ == "__main__":
    main()
