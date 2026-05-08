"""Full-rank C.4 runner — CUDA-aware standalone entry point for remote servers.

This is a drop-in CUDA-capable variant of run_fullrank.py. Core VI math is
identical (same warm-start from diag optimum, same Cholesky-parametrized
ELBO, same JSON output schema) — the only change is device placement: all
VI tensors live on the chosen device, and MC-sample generation happens
on-device when running on CUDA.

INDEPENDENCE FROM DIAG C.4
  The full-rank warm-start draws its initialization from a DIAGONAL fit
  performed inline per cell. There is no data dependency on local
  outputs/clements_c4_n60/ seed files. This file can run on a separate
  machine while the local diag C.4 runs — the two produce independent
  (diag, fullrank) pairs at the SAME 60 seeds (100-159), enabling paired
  per-seed comparisons AFTER both complete.

DEPLOYMENT
  1. Sync the repo (src/, data/lumerical_fdtd/, experiments/) to the server.
     The coupler LUT .mat file must travel with it:
        rsync -avz --exclude='outputs/' --exclude='.git/' \\
          clean-methodology/ user@host:/path/to/work/

  2. Install Python deps (match versions to local if you want bitwise
     reproducibility; otherwise latest CUDA-enabled torch is fine):
        pip install 'torch>=2.0' scipy pyyaml numpy

  3. Single-GPU run:
        cd /path/to/work
        python -m experiments.clements_pilot.run_fullrank_cuda \\
            --config experiments/clements_pilot/config_c4_n60_fullrank.yaml

  4. Multi-GPU sharding — 2 GPUs split 60 seeds:
        CUDA_VISIBLE_DEVICES=0 python -m experiments.clements_pilot.run_fullrank_cuda \\
            --config experiments/clements_pilot/config_c4_n60_fullrank.yaml \\
            --seed-start 100 --seed-end 129 \\
            > logs/gpu0.log 2>&1 &
        CUDA_VISIBLE_DEVICES=1 python -m experiments.clements_pilot.run_fullrank_cuda \\
            --config experiments/clements_pilot/config_c4_n60_fullrank.yaml \\
            --seed-start 130 --seed-end 159 \\
            > logs/gpu1.log 2>&1 &
        wait

  5. CPU fallback (matches local run_fullrank.py bit-for-bit):
        python -m experiments.clements_pilot.run_fullrank_cuda \\
            --config ... --device cpu

PERFORMANCE NOTE
  The pilot mesh is small (N=8, 56 params, 8×8 unitary). Kernel-launch
  overhead partly offsets CUDA's matmul throughput for single-cell fits;
  expected end-to-end speedup over a CPU core is 1.5-3×, not an order of
  magnitude. The real win from remote deployment is running concurrent
  with the local CPU diag C.4 without sharing cores — wall-clock for
  fullrank drops from ~24-28h serial to whatever the remote completes.
  For N≥16 meshes the per-op CUDA advantage grows (O(N³) matmul).

REPRODUCIBILITY NOTE
  Drift, control, and observation RNGs stay on CPU (seed-driven primes
  from the config) so the OBSERVATION SEQUENCE seen by a cell is
  bit-identical between the local run_fullrank.py and this CUDA runner.
  Only the VI MC-sample eps stream differs between CPU and CUDA, because
  each device has its own RNG state machine. This is deliberate: forward
  observations are a scientific input (must match across machines); VI
  MC noise is an optimizer-internal detail (device-local is fine).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch

from src.calibrator import (
    ClementsCalibrator,
    ELBOTolerance,
    JointObservation,
    build_clements_mesh,
    clements_unitary,
    intensity_from_unitary,
)
from src.calibrator.clements import ClementsMesh
from src.calibrator.full_rank import (
    entropy_mvn,
    fit_vi_full_rank,
    kl_full_to_diag_prior,
)
from src.likelihood.joint import NoiseModel
from src.priors.modes import PriorMode, TransitionMode, kalman_ar1_predict

from experiments.clements_pilot.f3_fullrank import (
    build_fullrank_elbo_fn,
    entropy_theta_full_rank,
)
from experiments.clements_pilot.run import (
    build_block_std,
    build_fab_std,
    load_config,
    sample_control_trajectory,
    sample_drift_trajectory,
    write_run_provenance,
)


def _pick_device(requested: str) -> torch.device:
    """Resolve 'auto' → CUDA > MPS > CPU; else parse as a torch.device string."""
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(requested)


def _make_vi_generator(vi_seed: int, device: torch.device) -> torch.Generator:
    """CUDA generators are separate from CPU; pick the right one for the device.

    A CPU tensor cannot be produced by a CUDA generator (and vice versa),
    so the device of the generator must match the device of the VI state
    tensors we pass into fit_vi_full_rank / cal.fit_window.
    """
    if device.type == "cuda":
        g = torch.Generator(device=device)
    else:
        g = torch.Generator()
    g.manual_seed(vi_seed)
    return g


def _effective_dim_from_L(L: torch.Tensor) -> float:
    """Participation ratio of eig(LL^T). Matches run_fullrank.py exactly."""
    Sigma = L @ L.T
    eig = torch.linalg.eigvalsh(Sigma).clamp_min(0.0)
    s1 = float(eig.sum().item())
    s2 = float(eig.pow(2).sum().item())
    return 0.0 if s2 <= 0.0 else s1 * s1 / s2


def run_single_cell_fullrank(
    *,
    mesh: ClementsMesh,
    input_field: torch.Tensor,
    z_ref: torch.Tensor,
    drift: torch.Tensor,
    control: torch.Tensor,
    sigma_read: float,
    shot_coeff: float,
    prior_mode: PriorMode,
    prior_mean: torch.Tensor,
    fab_std: torch.Tensor,
    vi_cfg: dict,
    obs_rng: torch.Generator,
    vi_seed: int,
    device: torch.device,
) -> tuple[dict[str, float], torch.Tensor, torch.Tensor]:
    """Device-aware cell runner. Mirrors run_fullrank.run_single_cell_fullrank.

    Returns (record, posterior_mean [CPU], posterior_marginal_std [CPU]).
    The latter two are handed back to the outer loop's relay machinery on
    CPU so transition dynamics stay device-independent.
    """
    z_true_cpu = z_ref + drift + control

    # Forward pass: move everything to device for the likelihood eval.
    z_true_dev = z_true_cpu.to(device)
    input_field_dev = input_field.to(device)

    U = clements_unitary(mesh, z_true_dev)
    I_clean = intensity_from_unitary(U, input_field_dev)
    shot_var = shot_coeff * I_clean.clamp_min(0.0)
    sigma_obs = torch.sqrt(sigma_read * sigma_read + shot_var)

    # Observation noise: sample on CPU with obs_rng (seed-reproducible
    # across machines), then transport to device. This is the ONE piece
    # of randomness we keep on CPU for cross-machine determinism.
    noise_draw = torch.randn(I_clean.shape, generator=obs_rng).to(device)
    I_obs = I_clean + sigma_obs * noise_draw

    noise = NoiseModel(
        intensity_sigma=torch.tensor(sigma_read, dtype=torch.float32, device=device),
        shot_coeff=torch.tensor(shot_coeff, dtype=torch.float32, device=device),
    )
    obs = JointObservation(intensity_mean=I_obs)
    cal = ClementsCalibrator(
        mesh=mesh,
        input_field=input_field_dev,
        noise=noise,
        prior_mean_fab=prior_mean.to(device).clone(),
        prior_std_fab=fab_std.to(device),
    )
    prior = cal.physics_prior(prior_mode)
    tol = ELBOTolerance(
        rel_tol=vi_cfg["rel_tol"],
        patience_steps=vi_cfg["patience_steps"],
        min_steps=vi_cfg["min_steps"],
        max_steps=vi_cfg["max_steps"],
        smoothing=vi_cfg["smoothing"],
    )

    # ---- Diagonal warm-start fit ----
    vi_gen_diag = _make_vi_generator(vi_seed, device)
    post_diag = cal.fit_window(
        obs, prior, tol, lr=vi_cfg["lr"], n_mc=vi_cfg["n_mc"], vi_generator=vi_gen_diag
    )

    # ---- Full-rank refinement warm-started from diag optimum ----
    d = mesh.n_params
    n_off = d * (d - 1) // 2
    init_mean = post_diag.mean.detach().clone()
    init_log_diag = post_diag.std.detach().clamp_min(1e-6).log().clone()
    init_off_tril = torch.zeros(n_off, device=device, dtype=init_mean.dtype)

    n_mc_full = int(vi_cfg.get("n_mc_full", vi_cfg["n_mc"]))
    max_steps_full = int(vi_cfg.get("max_steps_full", vi_cfg["max_steps"]))
    tol_full = ELBOTolerance(
        rel_tol=vi_cfg["rel_tol"],
        patience_steps=vi_cfg["patience_steps"],
        min_steps=vi_cfg["min_steps"],
        max_steps=max_steps_full,
        smoothing=vi_cfg["smoothing"],
    )

    vi_gen_full = _make_vi_generator(vi_seed, device)
    elbo_fn = build_fullrank_elbo_fn(
        mesh=mesh,
        input_field=input_field_dev,
        noise=noise,
        obs=obs,
        prior_mean=prior.mean,
        prior_std=prior.std,
        n_mc=n_mc_full,
        vi_generator=vi_gen_full,
    )
    mean, L, report = fit_vi_full_rank(
        init_mean,
        init_log_diag,
        init_off_tril,
        elbo_fn,
        tol_full,
        lr=vi_cfg["lr"],
        device=device,
    )

    # ---- Diagnostics (all on device; .item()/.tolist() lands on CPU) ----
    n_mzi = mesh.n_mzi
    H_theta, H_theta_pd = entropy_theta_full_rank(L, n_mzi)
    H_phi, H_phi_pd = entropy_theta_full_rank(L[n_mzi:, :], d - n_mzi)
    H_all = float(entropy_mvn(L).item())
    H_all_pd = H_all / d

    kl_qp = float(kl_full_to_diag_prior(mean, L, prior.mean, prior.std).item())
    eff_dim = _effective_dim_from_L(L)

    marginal_std = L.pow(2).sum(dim=-1).clamp_min(0.0).sqrt()

    residual = (mean - z_true_dev).detach()
    rms_residual = float(torch.sqrt(torch.mean(residual.pow(2))).item())
    theta_resid, phi_resid = mesh.split_params(residual)
    rms_residual_theta = float(torch.sqrt(torch.mean(theta_resid.pow(2))).item())
    rms_residual_phi = float(torch.sqrt(torch.mean(phi_resid.pow(2))).item())

    rec = {
        "entropy_theta": H_theta,
        "entropy_theta_per_dim": H_theta_pd,
        "entropy_phi": H_phi,
        "entropy_phi_per_dim": H_phi_pd,
        "entropy_nats": H_all,
        "entropy_per_dim": H_all_pd,
        "kl_q_p": kl_qp,
        "effective_dim": eff_dim,
        "bimodality": None,
        "rms_residual": rms_residual,
        "rms_residual_theta": rms_residual_theta,
        "rms_residual_phi": rms_residual_phi,
        "converged": bool(report.converged),
        "steps": int(report.steps_taken),
        "final_elbo": float(report.final_elbo),
        "vi_family": "fullrank",
        "vi_device": str(device),
        "z_ref": z_ref.detach().cpu().tolist(),
        "z_true": z_true_cpu.detach().cpu().tolist(),
        "posterior_mean": mean.detach().cpu().tolist(),
        "posterior_std": marginal_std.detach().cpu().tolist(),
    }
    # Return on CPU so the relay machinery stays host-side.
    return rec, mean.detach().cpu(), marginal_std.detach().cpu()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Full-rank C.4 runner, CUDA-aware.",
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed-start", type=int, default=None)
    parser.add_argument("--seed-end", type=int, default=None)
    parser.add_argument(
        "--device",
        default="auto",
        help="auto | cuda | cuda:N | mps | cpu  (default: auto → CUDA if available)",
    )
    args = parser.parse_args()

    device = _pick_device(args.device)
    print(f"device={device}")
    if device.type == "cuda":
        try:
            print(f"cuda_device_name={torch.cuda.get_device_name(device)}")
            print(f"cuda_capability={torch.cuda.get_device_capability(device)}")
            print(f"cuda_mem_total_MB={torch.cuda.get_device_properties(device).total_memory / 1e6:.0f}")
        except Exception as e:
            print(f"cuda_info_warning: {e}")

    cfg = load_config(args.config)
    if args.seed_start is not None:
        cfg["seeds"]["start"] = int(args.seed_start)
    if args.seed_end is not None:
        cfg["seeds"]["end"] = int(args.seed_end)

    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    n_modes = cfg["mesh"]["n_modes"]
    mesh = build_clements_mesh(n_modes)
    E_bank = torch.eye(n_modes, dtype=torch.complex64)
    input_mode = cfg["mesh"].get("input_field_mode", "eye")
    if input_mode == "eye":
        input_field = E_bank
    elif input_mode == "single_port":
        input_field = E_bank[:, 0]
    else:
        raise ValueError(f"Unknown mesh.input_field_mode: {input_mode!r}")

    run_prov = write_run_provenance(out_dir, args.config, cfg)
    print(
        f"run_provenance git={run_prov['git_sha']} "
        f"cfg_sha={run_prov['config_sha256'][:12]} "
        f"torch={run_prov['torch_version']} family=fullrank device={device}"
    )

    fab_std, fab_provenance = build_fab_std(mesh, cfg["prior"])
    prov_path = out_dir / "fab_std_provenance.json"
    with open(prov_path, "w", encoding="utf-8") as f:
        json.dump(fab_provenance, f, indent=2)
    drift_std_vec = build_block_std(mesh, cfg["drift"])
    control_std_vec = build_block_std(mesh, cfg["control"])
    print(
        f"fab_std source={fab_provenance['source']} "
        f"θ_std={float(fab_std[0]):.4f} φ_std={float(fab_std[-1]):.4f} "
        f"n_mzi={mesh.n_mzi} wrote={prov_path}"
    )

    transition_names = cfg["transition_modes"]
    n_windows = cfg["drift"]["n_windows"]
    for seed in range(cfg["seeds"]["start"], cfg["seeds"]["end"] + 1):
        final_path = out_dir / f"seed_{seed:03d}.json"
        partial_path = out_dir / f"seed_{seed:03d}.partial.jsonl"
        if final_path.exists():
            print(f"seed={seed} already done ({final_path.name} exists) — skipping")
            continue

        gen = torch.Generator().manual_seed(seed)
        z_ref = 0.3 * torch.randn(mesh.n_params, generator=gen)
        drift_traj = sample_drift_trajectory(
            drift_std=drift_std_vec,
            n_windows=n_windows,
            corr_length=cfg["drift"]["correlation_length"],
            rng=gen,
        )
        control_prime = int(cfg.get("rng", {}).get("control_prime", 7919))
        control_gen = torch.Generator().manual_seed(seed * control_prime)
        control_traj = sample_control_trajectory(
            control_std=control_std_vec,
            n_windows=n_windows,
            rng=control_gen,
        )

        # Resume from partial checkpoint. Sequence granularity = (snr, trans, mode)
        # because relay state (relay_mean, relay_std) is stateful across windows
        # within a sequence — redoing the whole 12-window sequence on resume
        # reconstructs relay state identically (RNGs are seed-derived, not
        # stateful across cells).
        records: list[dict[str, Any]] = []
        done_sequences: set[tuple[str, str, str]] = set()
        if partial_path.exists():
            seq_cells: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
            with open(partial_path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    key = (rec["snr_condition"], rec["transition"], rec["mode"])
                    seq_cells.setdefault(key, []).append(rec)
            for key, cells in seq_cells.items():
                if len(cells) == n_windows and {c["window"] for c in cells} == set(range(n_windows)):
                    cells.sort(key=lambda r: r["window"])
                    records.extend(cells)
                    done_sequences.add(key)
            print(
                f"seed={seed} resume: {len(done_sequences)} sequences × "
                f"{n_windows} windows loaded from partial "
                f"({len(records)}/{2 * len(transition_names) * len(cfg['prior_modes']) * n_windows} cells)"
            )

        # Truncate partial file and rewrite only the completed sequences — this
        # discards any half-done sequences so we can append cleanly.
        with open(partial_path, "w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec) + "\n")

        rho = math.exp(-1.0 / max(cfg["drift"]["correlation_length"], 1e-9))
        for snr_idx, snr_cfg in enumerate(cfg["noise"]["snr_conditions"]):
            m = float(snr_cfg["sigma_multiplier"])
            sigma_read = cfg["noise"]["intensity_sigma"] * m
            shot_coeff = cfg["noise"]["shot_coeff"] * m * m
            for transition_name in transition_names:
                transition = TransitionMode(transition_name)
                for mode_name in cfg["prior_modes"]:
                    mode = PriorMode(mode_name)
                    seq_key = (snr_cfg["name"], transition_name, mode_name)
                    if seq_key in done_sequences:
                        print(
                            f"seed={seed} skip-seq snr={snr_cfg['name']} "
                            f"trans={transition_name} mode={mode_name} "
                            f"({n_windows} windows already in partial)"
                        )
                        continue
                    seq_records: list[dict[str, Any]] = []
                    relay_mean = z_ref.clone()
                    relay_std = fab_std.clone()
                    for w in range(n_windows):
                        rng_cfg = cfg.get("rng", {})
                        obs_prime = int(rng_cfg.get("obs_prime", 1000))
                        vi_prime_offset = int(rng_cfg.get("vi_prime_offset", 10_000_000))
                        vi_prime_seed = int(rng_cfg.get("vi_prime_seed", 10_000))
                        vi_prime_snr = int(rng_cfg.get("vi_prime_snr", 100))
                        obs_gen = torch.Generator().manual_seed(seed * obs_prime + w)
                        vi_seed = (
                            vi_prime_offset
                            + seed * vi_prime_seed
                            + snr_idx * vi_prime_snr
                            + w
                        )

                        is_first_window = (w == 0)
                        if transition is TransitionMode.FROZEN or is_first_window:
                            effective_prior_mean = z_ref
                            effective_prior_std = fab_std
                        elif transition is TransitionMode.POSTERIOR_RELAY:
                            effective_prior_mean = relay_mean
                            effective_prior_std = fab_std
                        elif transition is TransitionMode.PHYSICS_RELAY:
                            effective_prior_mean, effective_prior_std = kalman_ar1_predict(
                                relay_mean=relay_mean,
                                relay_std=relay_std,
                                z_ref=z_ref,
                                drift_std=drift_std_vec,
                                control_std=control_std_vec,
                                rho=rho,
                            )
                        else:
                            raise ValueError(f"Unknown TransitionMode: {transition}")

                        rec, post_mean, post_marginal_std = run_single_cell_fullrank(
                            mesh=mesh,
                            input_field=input_field,
                            z_ref=z_ref,
                            drift=drift_traj[w],
                            control=control_traj[w],
                            sigma_read=sigma_read,
                            shot_coeff=shot_coeff,
                            prior_mode=mode,
                            prior_mean=effective_prior_mean,
                            fab_std=effective_prior_std,
                            vi_cfg=cfg["vi"],
                            obs_rng=obs_gen,
                            vi_seed=vi_seed,
                            device=device,
                        )
                        if transition in (
                            TransitionMode.POSTERIOR_RELAY,
                            TransitionMode.PHYSICS_RELAY,
                        ):
                            relay_mean = post_mean
                        if transition is TransitionMode.PHYSICS_RELAY:
                            relay_std = post_marginal_std
                        rec.update({
                            "seed": seed,
                            "mode": mode_name,
                            "transition": transition_name,
                            "snr_condition": snr_cfg["name"],
                            "window": w,
                        })
                        seq_records.append(rec)
                        # Append this cell to partial file immediately so a
                        # crash mid-sequence preserves all prior cells. On
                        # resume, incomplete-sequence cells are discarded (the
                        # sequence is rerun from w=0 to reconstruct relay state).
                        with open(partial_path, "a", encoding="utf-8") as f:
                            f.write(json.dumps(rec) + "\n")
                            f.flush()
                        print(
                            f"seed={seed} trans={transition_name:>16} "
                            f"mode={mode_name:>18} snr={snr_cfg['name']:>8} "
                            f"w={w:2d} Hθ={rec['entropy_theta']:+6.2f} "
                            f"Hφ={rec['entropy_phi']:+6.2f} "
                            f"rmsθ={rec['rms_residual_theta']:.4f} "
                            f"rmsφ={rec['rms_residual_phi']:.4f} "
                            f"conv={rec['converged']} steps={rec['steps']:4d}"
                        )
                    records.extend(seq_records)
                    done_sequences.add(seq_key)

        tmp_path = final_path.with_suffix(".json.tmp")
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2)
        tmp_path.replace(final_path)
        partial_path.unlink(missing_ok=True)
        print(f"wrote {final_path} ({len(records)} cells)")


if __name__ == "__main__":
    main()
