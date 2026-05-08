"""Multi-snapshot (K-dither) variant of the PIN 10-window smoke.

Goal
----
Lift the effective rank of the observed Jacobian by evaluating the
task-aware classification likelihood at K dithered latent offsets
`{z + ξ_1, …, z + ξ_K}` per window, with the dithers fixed throughout
VI and the posterior `q(z)` fit to the JOINT log-likelihood:

    ELBO(q) = E_{z~q} [ Σ_k log p(y | val_x, z + ξ_k) ]  −  KL(q || p)

where `ξ_1 = 0` (nominal) and `ξ_{2..K}` are i.i.d. Gaussian with
per-block scale equal to the AR(1) stationary σ (MZI rad / MRR norm-I).

Why this (vs. `smoke_10w_cal.py`)
---------------------------------
`smoke_10w_cal.py` computes the likelihood at a single linearization
point `z = q_mean + q_std·ε`, so the posterior sees only J(z). PIN's
Jacobian is rank-deficient (eff-rank 106/1024 @ 90% energy) and 86% of
drift energy lies in the info-null subspace (`frac_energy_in_T = 0.14`
measured in the 2×2 adapt/relay A/B). Information missing from a
single snapshot cannot be recovered by reshaping the posterior
(adapt/relay both failed to move cal toward oracle).

Multi-snapshot is the one lever with a mechanism to *add information*:
{J(z+ξ_k)}_k stack to a block Jacobian whose effective rank can exceed
rank(J(z)) — the posterior Fisher info becomes
E_ξ[J(z+ξ)^T Λ J(z+ξ)] ≻ J(z)^T Λ J(z), broadening the Fisher spectrum.

Design
------
* VI is standalone (uses `src.inference.vi.fit_vi` directly, not
  `PINHybridCalibrator.fit_window`) so the joint-ELBO per-step pass
  over K dithers is explicit and K is a plain CLI knob.
* FROZEN transition mode only. Relay was the catastrophic failure mode
  in the 2×2 A/B and would confound the K-effect measurement.
* Element-wise Gaussian-Gaussian shrinkage (no adapt). Adapt was a
  no-op for PIN (frac_energy_in_T = 14%).
* K=1 with ξ_1 = 0 reduces to the baseline in `smoke_10w_cal.py` up to
  RNG reseeding; this is the designed boot-check.

CLI
---
    PYTHONPATH=. python -m experiments.pin_pilot.smoke_multi_snapshot \
        --regime transient --n-windows 10 --n-seeds 3 \
        --probe-dither-k 16 --output-dir artifacts/smoke_ms_K16

See also: notes on rank-lifting in §2 memo "Hybrid-MRR signed probe
Jacobian / multi-probe rank ceiling is intrinsic (2026-04-23)" —
there we showed *spatial* probes at a fixed z cannot lift rank; the
present code lifts rank via *temporal/stochastic* dithering around z.
"""
from __future__ import annotations

import argparse
import codecs
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchvision import transforms


# --------------------------------------------------------------------------
# External artefacts (paper checkpoint + MNIST raw).
# --------------------------------------------------------------------------

PAPER_ROOT = Path(
    "/Users/fans/code/Photonic neural network deployment reliability/"
    "baseline_architectures/pin_source_code/mnist_recognition"
)
MNIST_ROOT = PAPER_ROOT / "data_mnist" / "MNIST" / "raw"
CKPT_PATH = PAPER_ROOT / "ckpt_4" / "2_nl_layer.pt"
COEFF_PATH = Path(__file__).resolve().parents[2] / "data" / "pin" / "coefficient.mat"

WORKTREE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKTREE_ROOT))

from src.calibrator.base import ELBOTolerance, _kl_diag_gaussian  # noqa: E402
from src.calibrator.pin_hybrid import (  # noqa: E402
    PaperDevicePINChipConfig,
    PaperPINMNIST4,
    make_pin_latent_spec,
    pin_flat_forward,
    pin_pack_params,
)
from src.inference.vi import fit_vi  # noqa: E402
from src.priors.pin_hybrid_scales import (  # noqa: E402
    MRR_DETUNE_DRIFT,
    MZI_PHASE_DRIFT,
    PIN_TRANSIENT_MRR_DRIFT,
    PIN_TRANSIENT_PHASE_DRIFT,
    build_pin_drift_tensors,
    scales_as_dict,
)

REGIME_SCALES = {
    "steady": (MZI_PHASE_DRIFT, MRR_DETUNE_DRIFT),
    "transient": (PIN_TRANSIENT_PHASE_DRIFT, PIN_TRANSIENT_MRR_DRIFT),
}


# --------------------------------------------------------------------------
# MNIST loader (identical to smoke_10w_cal.py).
# --------------------------------------------------------------------------

SN3_TYPEMAP = {8: torch.uint8, 9: torch.int8, 11: torch.int16, 12: torch.int32, 13: torch.float32, 14: torch.float64}


def _get_int(b: bytes) -> int:
    return int(codecs.encode(b, "hex"), 16)


def _read_sn3(path: Path) -> torch.Tensor:
    with open(path, "rb") as f:
        blob = f.read()
    magic = _get_int(blob[0:4])
    nd = magic % 256
    ty = magic // 256
    torch_type = SN3_TYPEMAP[ty]
    shape = [_get_int(blob[4 * (i + 1) : 4 * (i + 2)]) for i in range(nd)]
    parsed = torch.frombuffer(bytearray(blob), dtype=torch_type, offset=4 * (nd + 1))
    return parsed.view(*shape)


class FourClassMNIST(Dataset):
    def __init__(self, root: Path, train: bool = False, transform=None):
        super().__init__()
        self.transform = transform
        img_name = "train-images-idx3-ubyte" if train else "t10k-images-idx3-ubyte"
        lbl_name = "train-labels-idx1-ubyte" if train else "t10k-labels-idx1-ubyte"
        data = _read_sn3(root / img_name)
        targets = _read_sn3(root / lbl_name).long()
        keep_map = {0: 0, 2: 1, 4: 2, 6: 3}
        mask = (targets == 0) | (targets == 2) | (targets == 4) | (targets == 6)
        self.data = data[mask]
        self.targets = torch.tensor(
            [keep_map[int(t)] for t in targets[mask].tolist()], dtype=torch.long
        )

    def __len__(self) -> int:
        return int(self.data.shape[0])

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        from PIL import Image

        img = self.data[idx]
        img = Image.fromarray(img.numpy())
        if self.transform is not None:
            img = self.transform(img)
        return img, int(self.targets[idx])


def data_process(x: torch.Tensor) -> torch.Tensor:
    b, c, h, w = x.shape
    assert h == 4 and w == 4, f"Expected 4x4 input, got {(h, w)}"
    x1 = x[:, :, 0:2, 0:2]
    x2 = x[:, :, 0:2, 2:4]
    x3 = x[:, :, 2:4, 0:2]
    x4 = x[:, :, 2:4, 2:4]
    return torch.cat([x1, x2, x3, x4], dim=1).flatten(2)


def _materialise(dataset: FourClassMNIST) -> tuple[torch.Tensor, torch.Tensor]:
    xs = []
    ys = []
    for i in range(len(dataset)):
        img, y = dataset[i]
        xs.append(img)
        ys.append(int(y))
    x_raw = torch.stack(xs)
    y = torch.tensor(ys, dtype=torch.long)
    x = data_process(x_raw).to(torch.complex128)
    return x, y


# --------------------------------------------------------------------------
# Drift sampler (identical to smoke_10w_cal.py).
# --------------------------------------------------------------------------


def sample_ar1_drift(
    *,
    rho_vec: torch.Tensor,
    step_std: torch.Tensor,
    n_windows: int,
    rng: torch.Generator,
) -> torch.Tensor:
    n = rho_vec.numel()
    traj = torch.empty(n_windows, n, dtype=rho_vec.dtype)
    z = torch.zeros(n, dtype=rho_vec.dtype)
    innov_scale = torch.sqrt(1.0 - rho_vec.pow(2)) * step_std
    for w in range(n_windows):
        eps = torch.randn(n, generator=rng, dtype=rho_vec.dtype)
        z = rho_vec * z + innov_scale * eps
        traj[w] = z
    return traj


def _build_prior_with_inflation(
    *,
    fab_std: torch.Tensor,
    window_index: int,
    rho_vec: torch.Tensor,
    step_std: torch.Tensor,
) -> torch.Tensor:
    rho2w = rho_vec.pow(2 * (window_index + 1))
    sigma_cum = step_std * torch.sqrt((1.0 - rho2w).clamp_min(0.0))
    return torch.sqrt(sigma_cum.pow(2) + fab_std.pow(2))


# --------------------------------------------------------------------------
# Dither sampler: ξ_1 = 0 (nominal); ξ_{2..K} ~ N(0, diag(σ_ξ²)) per-block.
# --------------------------------------------------------------------------


def sample_dithers(
    *,
    k: int,
    n_mzi: int,
    n_mrr: int,
    sigma_xi_mzi: float,
    sigma_xi_mrr: float,
    rng: torch.Generator,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Stack K dither vectors as rows of shape (K, n_total).

    Convention:
      * ξ_0 = 0 (nominal) so K=1 reproduces `smoke_10w_cal.py` up to
        VI-RNG reseeding.
      * ξ_{1..K-1} are i.i.d. with per-block Gaussian scale equal to
        the AR(1) stationary σ. Scale choice rationale: probes the
        posterior's local-Fisher neighborhood at roughly the same
        magnitude as a single-window drift innovation.
    """
    n_total = n_mzi + n_mrr
    out = torch.zeros(k, n_total, dtype=dtype)
    if k <= 1:
        return out
    for j in range(1, k):
        if n_mzi > 0:
            out[j, :n_mzi] = (
                torch.randn(n_mzi, generator=rng, dtype=dtype) * sigma_xi_mzi
            )
        if n_mrr > 0:
            out[j, n_mzi:] = (
                torch.randn(n_mrr, generator=rng, dtype=dtype) * sigma_xi_mrr
            )
    return out


# --------------------------------------------------------------------------
# Eval helpers (identical to smoke_10w_cal.py).
# --------------------------------------------------------------------------


def evaluate_accuracy(
    model: torch.nn.Module,
    z: torch.Tensor,
    spec,
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    batch_size: int = 256,
) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for i in range(0, x.shape[0], batch_size):
            xb = x[i : i + batch_size]
            yb = y[i : i + batch_size]
            logits = pin_flat_forward(model, z, xb, spec)
            pred = logits.argmax(dim=-1)
            correct += int((pred == yb).sum().item())
            total += int(yb.numel())
    return correct / max(total, 1)


def shrinkage_correction(
    z_true: torch.Tensor,
    z_ref: torch.Tensor,
    z_hat: torch.Tensor,
    post_std: torch.Tensor,
    effective_prior_std: torch.Tensor,
    *,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor]:
    prior_var = effective_prior_std.pow(2)
    post_var = post_std.pow(2)
    w = prior_var / (prior_var + post_var + eps)
    z_cal = z_true + w * (z_ref - z_hat)
    return z_cal, w


# --------------------------------------------------------------------------
# Main.
# --------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-windows", type=int, default=10)
    parser.add_argument("--test-n-max", type=int, default=None)
    parser.add_argument("--val-n", type=int, default=256)
    parser.add_argument("--n-seeds", type=int, default=1)
    parser.add_argument("--drift-seed-base", type=int, default=4242)
    parser.add_argument("--val-seed-base", type=int, default=1717)
    parser.add_argument("--vi-seed-base", type=int, default=7777)
    parser.add_argument("--dither-seed-base", type=int, default=3131)
    parser.add_argument("--vi-lr", type=float, default=3e-3)
    parser.add_argument("--vi-nmc", type=int, default=2)
    parser.add_argument("--vi-max-steps", type=int, default=300)
    parser.add_argument("--vi-init-log-std", type=float, default=-2.3,
                        help="Initial posterior log σ (matches PINHybridCalibrator default).")
    parser.add_argument("--fab-std-mzi", type=float, default=5e-3)
    parser.add_argument("--fab-std-mrr", type=float, default=5e-3)
    parser.add_argument("--regime", choices=list(REGIME_SCALES.keys()), default="transient")
    parser.add_argument("--probe-dither-k", type=int, default=1,
                        help="Number of dithers per window. K=1 collapses to baseline (ξ=0).")
    parser.add_argument("--probe-dither-scale", type=float, default=1.0,
                        help="Dither σ scaled by this factor relative to AR(1) stationary σ "
                             "(per block). Default 1.0 → σ_ξ = step_std.")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    if not CKPT_PATH.exists():
        raise SystemExit(f"Checkpoint not found: {CKPT_PATH}")
    if not MNIST_ROOT.exists():
        raise SystemExit(f"MNIST raw dir not found: {MNIST_ROOT}")
    if not COEFF_PATH.exists():
        raise SystemExit(f"coefficient.mat not found: {COEFF_PATH}")

    torch.random.manual_seed(110834)

    cfg = PaperDevicePINChipConfig(coeff_path=str(COEFF_PATH))
    model = PaperPINMNIST4(num_layer=2, nl_bool=True, cfg=cfg, real_dtype=torch.float64)
    model.load_paper_checkpoint(CKPT_PATH, strict=True)
    model.eval().double()

    z_ref, spec = pin_pack_params(model)
    n_mzi = spec.n_mzi_total
    n_mrr = spec.n_mrr
    n_total = spec.n_total
    print(f"Latent spec: MZI={n_mzi} dims | MRR={n_mrr} dims | total={n_total}")

    mzi_scale, mrr_scale = REGIME_SCALES[args.regime]
    drift = build_pin_drift_tensors(
        n_mzi=n_mzi,
        n_mrr=n_mrr,
        mzi_scale=mzi_scale,
        mrr_scale=mrr_scale,
        dtype=torch.float64,
    )
    fab_std = torch.cat(
        [
            torch.full((n_mzi,), float(args.fab_std_mzi), dtype=torch.float64),
            torch.full((n_mrr,), float(args.fab_std_mrr), dtype=torch.float64),
        ]
    )

    sigma_xi_mzi = float(args.probe_dither_scale) * mzi_scale.step_std
    sigma_xi_mrr = float(args.probe_dither_scale) * mrr_scale.step_std

    print(
        f"Drift scales (regime={args.regime}):\n"
        f"  MZI block: ρ={mzi_scale.rho:.4f}, σ_stat={mzi_scale.step_std:.4e} "
        f"({mzi_scale.units}), σ_innov={mzi_scale.innovation_std:.4e}\n"
        f"  MRR block: ρ={mrr_scale.rho:.4f}, σ_stat={mrr_scale.step_std:.4e} "
        f"({mrr_scale.units}), σ_innov={mrr_scale.innovation_std:.4e}\n"
        f"Dither: K={args.probe_dither_k}, scale={args.probe_dither_scale:.2f} → "
        f"σ_ξ(MZI)={sigma_xi_mzi:.4e}, σ_ξ(MRR)={sigma_xi_mrr:.4e}\n"
        f"Fab prior std: MZI={args.fab_std_mzi:.2e}, MRR={args.fab_std_mrr:.2e}"
    )

    transform = transforms.Compose(
        [
            transforms.CenterCrop(24),
            transforms.Resize([4, 4]),
            transforms.ToTensor(),
            transforms.Normalize([0], [0.1]),
        ]
    )
    test_set = FourClassMNIST(MNIST_ROOT, train=False, transform=transform)
    x_all, y_all = _materialise(test_set)
    if args.test_n_max is not None and args.test_n_max < x_all.shape[0]:
        x_all = x_all[: args.test_n_max]
        y_all = y_all[: args.test_n_max]
    print(f"Test-set size: {x_all.shape[0]} samples across 4 classes")

    acc_oracle = evaluate_accuracy(model, z_ref, spec, x_all, y_all)
    print(f"oracle acc (z_ref, mrr_detune=0) = {acc_oracle:.4f}")

    results: dict = {
        "architecture": "PaperPINMNIST4",
        "num_layer": 2,
        "nl_bool": True,
        "n_mzi": int(n_mzi),
        "n_mrr": int(n_mrr),
        "n_total": int(n_total),
        "accuracy_oracle": float(acc_oracle),
        "n_windows": int(args.n_windows),
        "fab_std_mzi": float(args.fab_std_mzi),
        "fab_std_mrr": float(args.fab_std_mrr),
        "regime": args.regime,
        "drift_scales": scales_as_dict(mzi_scale, mrr_scale),
        "probe_dither_k": int(args.probe_dither_k),
        "probe_dither_scale": float(args.probe_dither_scale),
        "sigma_xi_mzi": float(sigma_xi_mzi),
        "sigma_xi_mrr": float(sigma_xi_mrr),
        "transition_mode": "frozen",
        "adapt_enabled": False,
        "vi_lr": float(args.vi_lr),
        "vi_nmc": int(args.vi_nmc),
        "vi_max_steps": int(args.vi_max_steps),
        "vi_init_log_std": float(args.vi_init_log_std),
        "val_n": int(args.val_n),
        "n_seeds": int(args.n_seeds),
        "seeds": [],
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }

    K = int(args.probe_dither_k)

    for sid in range(args.n_seeds):
        drift_rng = torch.Generator().manual_seed(args.drift_seed_base + sid)
        val_rng = torch.Generator().manual_seed(args.val_seed_base + sid)
        vi_gen = torch.Generator().manual_seed(args.vi_seed_base + sid)
        dither_rng = torch.Generator().manual_seed(args.dither_seed_base + sid)

        val_idx = torch.randperm(x_all.shape[0], generator=val_rng)[: args.val_n]
        val_x = x_all[val_idx]
        val_y = y_all[val_idx]

        traj = sample_ar1_drift(
            rho_vec=drift.rho,
            step_std=drift.drift_std,
            n_windows=args.n_windows,
            rng=drift_rng,
        )

        per_window = []
        for w in range(args.n_windows):
            z_true = z_ref + traj[w]
            # FROZEN: always recentre at z_ref with cumulative-inflation prior.
            prior_mean = z_ref.clone()
            prior_std = _build_prior_with_inflation(
                fab_std=fab_std,
                window_index=w,
                rho_vec=drift.rho,
                step_std=drift.drift_std,
            )

            # Sample K dithers once, fixed throughout this window's VI.
            xi_stack = sample_dithers(
                k=K,
                n_mzi=n_mzi,
                n_mrr=n_mrr,
                sigma_xi_mzi=sigma_xi_mzi,
                sigma_xi_mrr=sigma_xi_mrr,
                rng=dither_rng,
                dtype=torch.float64,
            )
            xi_mean_l2 = float(xi_stack.norm(dim=1).mean().item())

            init_mean = prior_mean.clone()
            init_log_std = torch.full_like(
                prior_std, float(args.vi_init_log_std)
            )

            # Multi-snapshot joint ELBO. Sums log-lik over K dithers for each
            # reparameterised z sample; mean over n_mc. KL is unchanged
            # (single q against prior), so Fisher info effectively scales with K.
            n_mc = int(args.vi_nmc)

            def elbo_fn(q_mean: torch.Tensor, q_std: torch.Tensor) -> torch.Tensor:
                eps = torch.randn(
                    (n_mc,) + q_mean.shape,
                    dtype=q_mean.dtype,
                    device=q_mean.device,
                    generator=vi_gen,
                )
                ll_total = q_mean.new_zeros(())
                for i in range(n_mc):
                    z_i = q_mean + q_std * eps[i]
                    for kdx in range(K):
                        z_probed = z_i + xi_stack[kdx]
                        logits = pin_flat_forward(model, z_probed, val_x, spec)
                        ll_total = ll_total + (
                            -F.cross_entropy(logits, val_y, reduction="sum")
                        )
                ell = ll_total / float(n_mc)
                kl = _kl_diag_gaussian(q_mean, q_std, prior_mean, prior_std)
                return ell - kl

            tolerance = ELBOTolerance(
                rel_tol=1e-3,
                patience_steps=10,
                min_steps=30,
                max_steps=int(args.vi_max_steps),
                smoothing=10,
            )
            mean_fit, std_fit, report = fit_vi(
                init_mean,
                init_log_std,
                elbo_fn,
                tolerance,
                lr=float(args.vi_lr),
            )
            z_hat = mean_fit.detach()
            post_std = std_fit.detach()

            z_cal, shrink_w = shrinkage_correction(
                z_true=z_true,
                z_ref=prior_mean,
                z_hat=z_hat,
                post_std=post_std,
                effective_prior_std=prior_std,
            )

            acc_u = evaluate_accuracy(model, z_true, spec, x_all, y_all)
            acc_c = evaluate_accuracy(model, z_cal, spec, x_all, y_all)

            rec = {
                "window": int(w),
                "K": int(K),
                "drift_l2": float(traj[w].norm().item()),
                "drift_mzi_l2": float(traj[w][:n_mzi].norm().item()),
                "drift_mrr_l2": float(traj[w][n_mzi:].norm().item()) if n_mrr > 0 else 0.0,
                "xi_mean_l2": float(xi_mean_l2),
                "prior_std_mzi_mean": float(prior_std[:n_mzi].mean().item()),
                "prior_std_mrr_mean": (
                    float(prior_std[n_mzi:].mean().item()) if n_mrr > 0 else float("nan")
                ),
                "post_std_mzi_mean": float(post_std[:n_mzi].mean().item()),
                "post_std_mrr_mean": (
                    float(post_std[n_mzi:].mean().item()) if n_mrr > 0 else float("nan")
                ),
                "shrink_w_mzi_mean": float(shrink_w[:n_mzi].mean().item()),
                "shrink_w_mrr_mean": (
                    float(shrink_w[n_mzi:].mean().item()) if n_mrr > 0 else float("nan")
                ),
                "accuracy_oracle": float(acc_oracle),
                "accuracy_uncal": float(acc_u),
                "accuracy_cal": float(acc_c),
                "delta_cal_vs_uncal": float(acc_c - acc_u),
                "delta_cal_vs_oracle": float(acc_c - acc_oracle),
                "vi_converged": bool(report.converged),
                "vi_steps": int(report.steps_taken),
                "vi_final_elbo": float(report.final_elbo),
                "vi_reason": str(report.reason),
            }
            per_window.append(rec)
            print(
                f"  seed={sid} w={w:2d} K={K:2d} | "
                f"drift(mzi={rec['drift_mzi_l2']:.3f}, mrr={rec['drift_mrr_l2']:.3f}) "
                f"ξ̄_l2={xi_mean_l2:.3f} | "
                f"uncal={acc_u:.4f} cal={acc_c:.4f} oracle={acc_oracle:.4f} | "
                f"Δc-u={acc_c - acc_u:+.4f} | "
                f"w̄(mzi/mrr)={rec['shrink_w_mzi_mean']:.2f}/"
                f"{rec['shrink_w_mrr_mean']:.2f} | vi_steps={rec['vi_steps']}"
            )

        results["seeds"].append(
            {"seed": int(args.drift_seed_base + sid), "windows": per_window}
        )

    summary = []
    for w in range(args.n_windows):
        us = [s["windows"][w]["accuracy_uncal"] for s in results["seeds"]]
        cs = [s["windows"][w]["accuracy_cal"] for s in results["seeds"]]
        u_mean = sum(us) / len(us)
        c_mean = sum(cs) / len(cs)
        denom = acc_oracle - u_mean
        rec_frac = (c_mean - u_mean) / denom if abs(denom) > 1e-9 else 0.0
        summary.append(
            {
                "window": int(w),
                "uncal_mean": float(u_mean),
                "uncal_min": float(min(us)),
                "uncal_max": float(max(us)),
                "cal_mean": float(c_mean),
                "cal_min": float(min(cs)),
                "cal_max": float(max(cs)),
                "delta_cal_vs_uncal_mean": float(c_mean - u_mean),
                "recovered_frac_of_uncal_oracle_gap": float(rec_frac),
            }
        )
    results["summary"] = summary

    out_json = args.output_dir / "smoke_multi_snapshot.json"
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nwrote {out_json}")

    print(f"\nwindow  uncal    cal      oracle   Δ(c-u)   rec%   (K={K})")
    for r in summary:
        print(
            f"  w{r['window']:2d}   {r['uncal_mean']:.4f}  {r['cal_mean']:.4f}  "
            f"{acc_oracle:.4f}  {r['delta_cal_vs_uncal_mean']:+.4f}  "
            f"{r['recovered_frac_of_uncal_oracle_gap']*100:5.1f}%"
        )


if __name__ == "__main__":
    main()
