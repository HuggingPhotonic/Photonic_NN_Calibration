"""10-window AR(1)-drift smoke for the PIN Reconstructor (§2.3 generality test).

Mirror of `experiments/pin_pilot/smoke_10w_cal.py` for the regression task.
Three-line contract is the same:

  * oracle[w] = RMSE at z_ref (no drift) — lower bound (oracle is "best")
  * uncal[w]  = RMSE at z_true = z_ref + cum_drift (no correction) — upper bound
  * cal[w]    = RMSE at z_cal = z_true + w̄ · (z_ref − ẑ), where ẑ is the
                task-aware VI posterior mean and w̄ is the per-coord
                Gaussian-Gaussian shrinkage σ_pri² / (σ_pri² + σ_post²)

Note the **inverted polarity** vs classification: lower RMSE = better. The
calibration story is "cal RMSE between uncal RMSE and oracle RMSE", with
recovery_frac = (uncal_rmse − cal_rmse) / (uncal_rmse − oracle_rmse).

Drift, prior, transition modes, and shrinkage are byte-identical to
`smoke_10w_cal.py` (which uses `pin_hybrid_scales.py` and
`build_prior_spec`). The only differences:

  1. **Model**: `PaperPINMNIST4Reconstructor` loaded from a `state_dict`
     checkpoint (not paper format — head must be loaded too).
  2. **Label likelihood**: Gaussian on pixel residuals (instead of
     Categorical on logits).  σ_label = `--label-sigma` (default 0.1).
  3. **Probe likelihood**: Gaussian on pixel residuals at synthetic
     CN(0,I) probes (instead of Gaussian on logits residuals). σ_probe
     = `--probe-sigma` (default 1e-2).
  4. **Task basis**: MSE-pixel gradient covariance via
     `compute_pin_recon_task_basis`.
  5. **Metric**: RMSE / PSNR / SSIM via `evaluate_pin_reconstruction`.

Usage (same flag surface as `smoke_10w_cal.py`):

    PYTHONPATH=. python -m experiments.pin_pilot.smoke_10w_recon \
        --output-dir outputs/pin_pilot/smoke_10w_recon \
        --regime transient --enable-composite \
        --val-n 1024 --vi-max-steps 2000 --init-log-std -3.5
"""
from __future__ import annotations

import argparse
import codecs
import dataclasses
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchvision import transforms


# --------------------------------------------------------------------------
# Paths.
# --------------------------------------------------------------------------

_WORKTREE_ROOT = Path(__file__).resolve().parents[2]

# Reconstruction checkpoint default (Fashion-MNIST 4-class).
RECON_CKPT_PATH = Path(os.environ.get(
    "PIN_RECON_CKPT_PATH",
    str(_WORKTREE_ROOT / "data" / "pin" / "ckpt_fashion_mnist4_recon"
        / "fashion_mnist4_recon_best.pt"),
))
PIN_FASHION_ROOT = Path(os.environ.get(
    "PIN_FASHION_ROOT",
    "/Users/fans/code/Photonic neural network deployment reliability/datasets/FashionMNIST/raw",
))
PIN_MNIST_ROOT = Path(os.environ.get(
    "PIN_MNIST_ROOT",
    "/Users/fans/code/Photonic neural network deployment reliability/"
    "baseline_architectures/pin_source_code/mnist_recognition/data_mnist/MNIST/raw",
))
COEFF_PATH = Path(os.environ.get(
    "PIN_COEFF_PATH",
    str(_WORKTREE_ROOT / "data" / "pin" / "coefficient.mat"),
))

sys.path.insert(0, str(_WORKTREE_ROOT))

from src.calibrator.base import ELBOTolerance, Posterior, _kl_diag_gaussian  # noqa: E402
from src.calibrator.pin_hybrid import (  # noqa: E402
    PaperDevicePINChipConfig,
    make_pin_latent_spec,
    pin_pack_params,
)
from src.inference.vi import fit_vi  # noqa: E402
from src.priors.modes import (  # noqa: E402
    PriorMode,
    PriorSpec,
    TransitionMode,
    build_prior_spec,
    kalman_ar1_predict,
)
from src.priors.pin_hybrid_scales import (  # noqa: E402
    MRR_DETUNE_DRIFT,
    MZI_PHASE_DRIFT,
    PIN_TRANSIENT_MRR_DRIFT,
    PIN_TRANSIENT_PHASE_DRIFT,
    build_pin_drift_tensors,
    scales_as_dict,
)
from src.tasks.mnist_classification import (  # noqa: E402
    basis_aware_shrinkage_correction,
)
from src.tasks.pin_reconstruction import (  # noqa: E402
    PaperPINMNIST4Reconstructor,
    compute_pin_recon_task_basis,
    evaluate_pin_reconstruction,
    pin_recon_flat_forward,
)


# --------------------------------------------------------------------------
# CLI maps.
# --------------------------------------------------------------------------

PRIOR_MODE_MAP = {
    "fab": PriorMode.FABRICATION_SCALE,
    "weak": PriorMode.WEAK_GAUSSIAN,
    "no_prior": PriorMode.NO_PRIOR,
}
REGIME_SCALES = {
    "steady": (MZI_PHASE_DRIFT, MRR_DETUNE_DRIFT),
    "transient": (PIN_TRANSIENT_PHASE_DRIFT, PIN_TRANSIENT_MRR_DRIFT),
}
DATASET_KEEP_MAPS = {
    "mnist": {0: 0, 2: 1, 4: 2, 6: 3},
    "fashion_mnist": {0: 0, 1: 1, 5: 2, 9: 3},
}


# --------------------------------------------------------------------------
# SN3 reader + dataset (autoencoder semantics: emits input + target).
# --------------------------------------------------------------------------

SN3_TYPEMAP = {
    8: torch.uint8, 9: torch.int8, 11: torch.int16,
    12: torch.int32, 13: torch.float32, 14: torch.float64,
}


def _get_int(b: bytes) -> int:
    return int(codecs.encode(b, "hex"), 16)


def _read_sn3(path: Path) -> torch.Tensor:
    with open(path, "rb") as f:
        blob = f.read()
    magic = _get_int(blob[0:4])
    nd = magic % 256
    ty = magic // 256
    shape = [_get_int(blob[4 * (i + 1) : 4 * (i + 2)]) for i in range(nd)]
    parsed = torch.frombuffer(bytearray(blob), dtype=SN3_TYPEMAP[ty],
                              offset=4 * (nd + 1))
    return parsed.view(*shape)


class FourClassReconDataset(Dataset):
    """4-class subset of MNIST/Fashion-MNIST returning (x_input, x_target).

    `x_input`  = `data_process(Normalize(ToTensor(...)))` cast to complex128.
    `x_target` = `ToTensor(...)` (no Normalize), cast to float64 in [0, 1].
    """

    def __init__(self, root: Path, train: bool,
                 keep_map: dict[int, int], image_size: int = 4) -> None:
        super().__init__()
        img_name = "train-images-idx3-ubyte" if train else "t10k-images-idx3-ubyte"
        lbl_name = "train-labels-idx1-ubyte" if train else "t10k-labels-idx1-ubyte"
        data = _read_sn3(root / img_name)
        targets = _read_sn3(root / lbl_name).long()
        mask = torch.zeros_like(targets, dtype=torch.bool)
        for c in keep_map:
            mask |= targets == c
        self.data = data[mask]
        self.targets = torch.tensor(
            [keep_map[int(t)] for t in targets[mask].tolist()], dtype=torch.long
        )
        # Input always 4×4 (paper data path); target resolution = image_size.
        self.t_input = transforms.Compose([
            transforms.CenterCrop(24),
            transforms.Resize([4, 4]),
            transforms.ToTensor(),
            transforms.Normalize([0], [0.1]),
        ])
        target_steps = [transforms.CenterCrop(24)]
        if image_size != 24:
            target_steps.append(transforms.Resize([image_size, image_size]))
        target_steps.append(transforms.ToTensor())
        self.t_target = transforms.Compose(target_steps)

    def __len__(self) -> int:
        return int(self.data.shape[0])

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        from PIL import Image
        img = Image.fromarray(self.data[idx].numpy(), mode="L")
        return self.t_input(img), self.t_target(img).double(), int(self.targets[idx])


def data_process(x: torch.Tensor) -> torch.Tensor:
    """4×4 → 4 quadrants of 2×2 → [B, 4, 4]. Same as classification."""
    _, _, h, w = x.shape
    assert h == 4 and w == 4, f"Expected 4x4 input, got {(h, w)}"
    x1 = x[:, :, 0:2, 0:2]
    x2 = x[:, :, 0:2, 2:4]
    x3 = x[:, :, 2:4, 0:2]
    x4 = x[:, :, 2:4, 2:4]
    return torch.cat([x1, x2, x3, x4], dim=1).flatten(2)


def _materialise(ds: FourClassReconDataset) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    xs_in, xs_tgt, ys = [], [], []
    for i in range(len(ds)):
        x_in_real, x_tgt, y = ds[i]
        xs_in.append(x_in_real)
        xs_tgt.append(x_tgt)
        ys.append(int(y))
    x_in = torch.stack(xs_in)               # [N, 1, 4, 4] float32
    x_tgt = torch.stack(xs_tgt)             # [N, 1, 4, 4] float64
    y = torch.tensor(ys, dtype=torch.long)
    x_in_c = data_process(x_in).to(torch.complex128)  # [N, 4, 4] complex128
    return x_in_c, x_tgt, y


# --------------------------------------------------------------------------
# Drift sampler — bit-identical to smoke_10w_cal.py.
# --------------------------------------------------------------------------


def sample_ar1_drift(
    *, rho_vec: torch.Tensor, step_std: torch.Tensor, n_windows: int,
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


def sample_probe_batch(
    *, n_probes: int, probe_seed: int,
    dtype: torch.dtype = torch.complex128, target_scale: float = 1.0,
) -> torch.Tensor:
    """Structured 4×4 complex probes. CN(0, I) Frobenius-rescaled to `target_scale`.

    Same as `smoke_10w_cal.sample_probe_batch` — kept verbatim so the
    classification and reconstruction smokes use identical probe statistics.
    """
    gen = torch.Generator().manual_seed(int(probe_seed))
    real = torch.randn(n_probes, 4, 4, generator=gen, dtype=torch.float64)
    imag = torch.randn(n_probes, 4, 4, generator=gen, dtype=torch.float64)
    probe = (real + 1j * imag) / math.sqrt(2.0)
    probe = probe.to(dtype)
    norms = probe.reshape(n_probes, -1).abs().pow(2).sum(-1).sqrt()
    probe = probe * (target_scale / norms.reshape(-1, 1, 1))
    return probe


def shrinkage_correction(
    z_true: torch.Tensor, z_ref: torch.Tensor, z_hat: torch.Tensor,
    post_std: torch.Tensor, effective_prior_std: torch.Tensor,
    *, eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor]:
    prior_var = effective_prior_std.pow(2)
    post_var = post_std.pow(2)
    w = prior_var / (prior_var + post_var + eps)
    z_cal = z_true + w * (z_ref - z_hat)
    return z_cal, w


def _build_prior_with_inflation(
    *, prior_mean, fab_std, window_index, rho_vec, step_std,
) -> torch.Tensor:
    rho2w = rho_vec.pow(2 * (window_index + 1))
    sigma_cum = step_std * torch.sqrt((1.0 - rho2w).clamp_min(0.0))
    return torch.sqrt(sigma_cum.pow(2) + fab_std.pow(2))


# --------------------------------------------------------------------------
# Composite VI for reconstruction: Gaussian label + Gaussian probe channel.
# --------------------------------------------------------------------------


def run_vi_recon_composite(
    *, model, spec, prior: PriorSpec,
    val_x: torch.Tensor, val_target: torch.Tensor,
    label_sigma: float,
    probe_x: torch.Tensor | None,
    probe_obs: torch.Tensor | None,
    probe_sigma: float,
    tolerance: ELBOTolerance,
    init_log_std: float = -2.3, lr: float = 3e-3, n_mc: int = 2,
    vi_generator: torch.Generator | None = None,
) -> Posterior:
    """Composite VI for the Reconstructor.

    Label channel: Gaussian on pixel residuals (val_x → reconstruction).
        log p(target | val_x, z) ≈ −0.5 / σ_label² · ‖recon − target‖²

    Probe channel (optional): Gaussian on pixel residuals at synthetic probes.
        log p(probe_obs | probe_x, z) ≈ −0.5 / σ_probe² · ‖recon_probe − obs‖²

    The probe observation is `recon(probe_x; z_true) + ε` drawn once per
    window — i.e. the calibrator observes the CURRENT-STATE reconstruction
    of the synthetic probes, with σ_probe Gaussian noise.
    """
    init_mean = prior.mean.clone()
    init_log_std_t = torch.full_like(prior.std, float(init_log_std))

    label_inv_var = 1.0 / float(label_sigma) ** 2
    use_probe = probe_x is not None and probe_obs is not None
    probe_inv_var = 1.0 / float(probe_sigma) ** 2 if use_probe else 0.0

    def elbo_fn(q_mean: torch.Tensor, q_std: torch.Tensor) -> torch.Tensor:
        eps = torch.randn(
            (n_mc,) + q_mean.shape,
            device=q_mean.device, dtype=q_mean.dtype,
            generator=vi_generator,
        )
        lls: list[torch.Tensor] = []
        for i in range(n_mc):
            z = q_mean + q_std * eps[i]
            # Label channel: pixel reconstruction of held-out val batch.
            recon_val = pin_recon_flat_forward(model, z, val_x, spec)
            mse_label = (recon_val - val_target).pow(2).sum()
            ll_label = -0.5 * label_inv_var * mse_label
            if use_probe:
                recon_probe = pin_recon_flat_forward(model, z, probe_x, spec)
                mse_probe = (recon_probe - probe_obs).pow(2).sum()
                ll_probe = -0.5 * probe_inv_var * mse_probe
                lls.append(ll_label + ll_probe)
            else:
                lls.append(ll_label)
        ell = torch.stack(lls).mean()
        kl = _kl_diag_gaussian(q_mean, q_std, prior.mean, prior.std)
        return ell - kl

    mean, std, report = fit_vi(init_mean, init_log_std_t, elbo_fn, tolerance, lr=lr)
    return Posterior(mean=mean, std=std, prior=prior, convergence=report)


# --------------------------------------------------------------------------
# Main.
# --------------------------------------------------------------------------


def _load_recon_model(ckpt_path: Path,
                      cfg: PaperDevicePINChipConfig) -> PaperPINMNIST4Reconstructor:
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "state_dict" in state:
        sd = state["state_dict"]
        num_layer = int(state.get("num_layer", 2))
        nl_bool = bool(state.get("nl_bool", True))
        image_size = int(state.get("image_size", 4))
        bottleneck_dim = int(state.get("bottleneck_dim", 16))
    else:
        # Bare state_dict without metadata — assume defaults.
        sd = state
        num_layer, nl_bool, image_size, bottleneck_dim = 2, True, 4, 16
    model = PaperPINMNIST4Reconstructor(
        num_layer=num_layer, nl_bool=nl_bool, cfg=cfg,
        real_dtype=torch.float64,
        image_size=image_size, bottleneck_dim=bottleneck_dim,
    ).double()
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        # MeasuredPiecewiseNL is a buffer-only module rebuilt from cfg, so
        # `nl_core.*` keys may not be present in older ckpts. Ignore those
        # for warmth; fail on actual structural mismatches.
        hard_missing = [k for k in missing if "nl_core" not in k]
        hard_unexpected = [k for k in unexpected if "nl_core" not in k]
        if hard_missing or hard_unexpected:
            raise RuntimeError(
                f"state_dict mismatch: missing={hard_missing}  "
                f"unexpected={hard_unexpected}"
            )
    model.eval()
    return model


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
    parser.add_argument("--vi-lr", type=float, default=3e-3)
    parser.add_argument("--vi-nmc", type=int, default=2)
    parser.add_argument("--vi-max-steps", type=int, default=300)
    parser.add_argument("--fab-std-mzi", type=float, default=5e-3)
    parser.add_argument("--fab-std-mrr", type=float, default=5e-3)
    parser.add_argument("--regime", choices=list(REGIME_SCALES.keys()), default="steady")
    parser.add_argument("--mzi-sigma-override", type=float, default=None)
    parser.add_argument("--mrr-sigma-override", type=float, default=None)
    parser.add_argument("--transition-mode",
                        choices=["frozen", "posterior_relay", "physics_relay"],
                        default="frozen")
    parser.add_argument("--enable-adapt", action="store_true")
    parser.add_argument("--task-basis-tau", type=float, default=0.95)
    parser.add_argument("--task-basis-n", type=int, default=64)
    parser.add_argument("--enable-composite", action="store_true")
    parser.add_argument("--label-sigma", type=float, default=0.1,
                        help="σ on pixel residuals for the LABEL channel "
                             "(Gaussian likelihood on val recon). Default 0.1 "
                             "(a bit looser than oracle RMSE 0.064).")
    parser.add_argument("--probe-n", type=int, default=64)
    parser.add_argument("--probe-sigma", type=float, default=1e-2,
                        help="σ on pixel residuals for the PROBE channel "
                             "(Gaussian likelihood on probe recon). High-SNR limit.")
    parser.add_argument("--probe-seed-base", type=int, default=3131)
    parser.add_argument("--probe-obs-seed-base", type=int, default=5151)
    parser.add_argument("--init-log-std", type=float, default=-2.3)
    parser.add_argument("--dataset", choices=("mnist", "fashion_mnist"),
                        default="fashion_mnist")
    parser.add_argument("--ckpt-path", type=Path, default=None)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--prior-mode", choices=("fab", "weak", "no_prior"), default="fab")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Path resolution.
    ckpt_path = Path(args.ckpt_path) if args.ckpt_path is not None else RECON_CKPT_PATH
    if args.data_root is not None:
        data_root = Path(args.data_root)
    else:
        data_root = (PIN_FASHION_ROOT if args.dataset == "fashion_mnist"
                     else PIN_MNIST_ROOT)
    keep_map = DATASET_KEEP_MAPS[args.dataset]
    print(f"§Dataset: {args.dataset} | classes={list(keep_map.keys())} → 0..3")
    print(f"  ckpt={ckpt_path}")
    print(f"  data_root={data_root}")

    if not ckpt_path.exists():
        raise SystemExit(f"Checkpoint not found: {ckpt_path}")
    if not data_root.exists():
        raise SystemExit(f"Raw-dataset dir not found: {data_root}")
    if not COEFF_PATH.exists():
        raise SystemExit(f"coefficient.mat not found: {COEFF_PATH}")

    torch.random.manual_seed(110834)

    cfg = PaperDevicePINChipConfig(coeff_path=str(COEFF_PATH))
    model = _load_recon_model(ckpt_path, cfg)
    z_ref, spec = pin_pack_params(model)
    n_mzi, n_mrr, n_total = spec.n_mzi_total, spec.n_mrr, spec.n_total
    print(f"Latent spec: MZI={n_mzi} | MRR={n_mrr} | total={n_total}")

    # Drift scales.
    mzi_scale, mrr_scale = REGIME_SCALES[args.regime]
    if args.mzi_sigma_override is not None:
        mzi_scale = dataclasses.replace(mzi_scale, step_std=float(args.mzi_sigma_override))
    if args.mrr_sigma_override is not None:
        mrr_scale = dataclasses.replace(mrr_scale, step_std=float(args.mrr_sigma_override))
    drift = build_pin_drift_tensors(
        n_mzi=n_mzi, n_mrr=n_mrr, mzi_scale=mzi_scale, mrr_scale=mrr_scale,
        dtype=torch.float64,
    )
    fab_std = torch.cat([
        torch.full((n_mzi,), float(args.fab_std_mzi), dtype=torch.float64),
        torch.full((n_mrr,), float(args.fab_std_mrr), dtype=torch.float64),
    ])
    print(
        f"Drift (regime={args.regime}):\n"
        f"  MZI: ρ={mzi_scale.rho:.4f}, σ={mzi_scale.step_std:.4e} ({mzi_scale.units})\n"
        f"  MRR: ρ={mrr_scale.rho:.4f}, σ={mrr_scale.step_std:.4e} ({mrr_scale.units})\n"
        f"  Fab std: MZI={args.fab_std_mzi:.2e} MRR={args.fab_std_mrr:.2e}\n"
        f"  PriorMode: {args.prior_mode} | label_σ={args.label_sigma}"
        + (f" | probe_σ={args.probe_sigma} (composite ON)" if args.enable_composite else " (composite OFF)")
    )

    # Test set.
    test_set = FourClassReconDataset(
        data_root, train=False, keep_map=keep_map, image_size=int(model.image_size),
    )
    test_x_in, test_x_tgt, test_y = _materialise(test_set)
    if args.test_n_max is not None and args.test_n_max < test_x_in.shape[0]:
        test_x_in = test_x_in[: args.test_n_max]
        test_x_tgt = test_x_tgt[: args.test_n_max]
        test_y = test_y[: args.test_n_max]
    print(f"Test-set size: {test_x_in.shape[0]} samples")

    # Oracle metrics.
    m_oracle = evaluate_pin_reconstruction(
        model, test_x_in, test_x_tgt, z=z_ref, spec=spec,
    )
    print(f"oracle: rmse={m_oracle['rmse']:.4f}  psnr={m_oracle['psnr']:.2f}  "
          f"ssim={m_oracle['ssim']:.4f}")

    results: dict = {
        "architecture": "PaperPINMNIST4Reconstructor",
        "task": "reconstruction",
        "dataset": args.dataset,
        "keep_map": {str(k): int(v) for k, v in keep_map.items()},
        "ckpt_path": str(ckpt_path),
        "data_root": str(data_root),
        "num_layer": model.num_layer,
        "nl_bool": model.nl_bool,
        "image_size": model.image_size,
        "bottleneck_dim": model.bottleneck_dim,
        "n_mzi": int(n_mzi), "n_mrr": int(n_mrr), "n_total": int(n_total),
        "rmse_oracle": float(m_oracle["rmse"]),
        "psnr_oracle": float(m_oracle["psnr"]),
        "ssim_oracle": float(m_oracle["ssim"]),
        "n_windows": int(args.n_windows),
        "fab_std_mzi": float(args.fab_std_mzi),
        "fab_std_mrr": float(args.fab_std_mrr),
        "label_sigma": float(args.label_sigma),
        "prior_mode": args.prior_mode,
        "regime": args.regime,
        "drift_scales": scales_as_dict(mzi_scale, mrr_scale),
        "transition_mode": args.transition_mode,
        "adapt_enabled": bool(args.enable_adapt),
        "composite_enabled": bool(args.enable_composite),
        "probe_n": int(args.probe_n) if args.enable_composite else 0,
        "probe_sigma": float(args.probe_sigma) if args.enable_composite else None,
        "task_basis_tau": float(args.task_basis_tau),
        "task_basis_n": int(args.task_basis_n),
        "vi_lr": float(args.vi_lr), "vi_nmc": int(args.vi_nmc),
        "vi_max_steps": int(args.vi_max_steps),
        "val_n": int(args.val_n), "n_seeds": int(args.n_seeds),
        "init_log_std": float(args.init_log_std),
        "seeds": [],
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }

    for sid in range(args.n_seeds):
        drift_rng = torch.Generator().manual_seed(args.drift_seed_base + sid)
        val_rng = torch.Generator().manual_seed(args.val_seed_base + sid)
        vi_gen = torch.Generator().manual_seed(args.vi_seed_base + sid)

        val_idx = torch.randperm(test_x_in.shape[0], generator=val_rng)[: args.val_n]
        val_x = test_x_in[val_idx]
        val_target = test_x_tgt[val_idx]

        probe_x = None
        probe_obs_rng = None
        if args.enable_composite:
            val_scale = float(
                val_x.reshape(val_x.shape[0], -1).abs().pow(2).sum(-1).sqrt().mean().item()
            )
            probe_x = sample_probe_batch(
                n_probes=int(args.probe_n),
                probe_seed=int(args.probe_seed_base + sid),
                dtype=torch.complex128, target_scale=val_scale,
            )
            probe_obs_rng = torch.Generator().manual_seed(args.probe_obs_seed_base + sid)

        traj = sample_ar1_drift(
            rho_vec=drift.rho, step_std=drift.drift_std,
            n_windows=args.n_windows, rng=drift_rng,
        )
        transition = TransitionMode(args.transition_mode)
        prior_mode_enum = PRIOR_MODE_MAP[args.prior_mode]
        relay_mean = z_ref.clone()
        relay_std = fab_std.clone()
        per_window = []
        for w in range(args.n_windows):
            z_true = z_ref + traj[w]
            is_first = (w == 0)
            if transition is TransitionMode.FROZEN or is_first:
                prior_mean = z_ref.clone()
                prior_std = _build_prior_with_inflation(
                    prior_mean=z_ref, fab_std=fab_std, window_index=w,
                    rho_vec=drift.rho, step_std=drift.drift_std,
                )
            elif transition is TransitionMode.POSTERIOR_RELAY:
                prior_mean = relay_mean.clone()
                prior_std = _build_prior_with_inflation(
                    prior_mean=relay_mean, fab_std=fab_std, window_index=w,
                    rho_vec=drift.rho, step_std=drift.drift_std,
                )
            elif transition is TransitionMode.PHYSICS_RELAY:
                prior_mean, predictive_std = kalman_ar1_predict(
                    relay_mean=relay_mean, relay_std=relay_std,
                    z_ref=z_ref, drift_std=drift.drift_std,
                    control_std=drift.control_std, rho=drift.rho,
                )
                prior_std = torch.sqrt(predictive_std.pow(2) + fab_std.pow(2))
            else:
                raise ValueError(f"Unknown TransitionMode: {transition}")

            prior = build_prior_spec(
                prior_std.clone(), mode=prior_mode_enum, mean=prior_mean.clone(),
            )
            tolerance = ELBOTolerance(
                rel_tol=1e-3, patience_steps=10, min_steps=30,
                max_steps=int(args.vi_max_steps), smoothing=10,
            )

            # Sample probe observation at z_true if composite enabled.
            probe_obs = None
            if args.enable_composite:
                with torch.no_grad():
                    probe_recon_true = pin_recon_flat_forward(
                        model, z_true, probe_x, spec
                    )
                noise = torch.randn(
                    probe_recon_true.shape, generator=probe_obs_rng,
                    dtype=probe_recon_true.dtype,
                )
                probe_obs = probe_recon_true + float(args.probe_sigma) * noise

            posterior = run_vi_recon_composite(
                model=model, spec=spec, prior=prior,
                val_x=val_x, val_target=val_target,
                label_sigma=float(args.label_sigma),
                probe_x=probe_x if args.enable_composite else None,
                probe_obs=probe_obs,
                probe_sigma=float(args.probe_sigma),
                tolerance=tolerance,
                init_log_std=float(args.init_log_std),
                lr=float(args.vi_lr),
                n_mc=int(args.vi_nmc),
                vi_generator=vi_gen,
            )
            z_hat = posterior.mean.detach()
            post_std = posterior.std.detach()

            k_task_w = -1
            frac_energy_in_T_w = float("nan")
            # Shrinkage must use the MODE-SPECIFIC prior std (`prior.std` from
            # build_prior_spec), not the pre-mode `prior_std` input. Using the
            # latter silently equalises shrinkage_w across modes — fab/weak/
            # no_prior end up with the same w_mzi/w_mrr even though their
            # priors differ by orders of magnitude (esp. no_prior @ 0.25).
            effective_prior_std = prior.std
            if args.enable_adapt:
                P_T, pt_info = compute_pin_recon_task_basis(
                    model=model, spec=spec, z_lin=z_hat,
                    val_x=val_x, val_target=val_target,
                    n_samples=int(args.task_basis_n),
                    tau=float(args.task_basis_tau),
                )
                z_cal, adapt_info = basis_aware_shrinkage_correction(
                    z_true=z_true, z_ref=z_ref, z_hat=z_hat,
                    post_std=post_std, effective_prior_std=effective_prior_std,
                    P_T=P_T, ortho_mode="zero",
                )
                shrink_w = effective_prior_std.pow(2) / (
                    effective_prior_std.pow(2) + post_std.pow(2) + 1e-12
                )
                k_task_w = int(pt_info["k_task"])
                frac_energy_in_T_w = float(adapt_info.get("frac_energy_in_T", float("nan")))
            else:
                z_cal, shrink_w = shrinkage_correction(
                    z_true=z_true, z_ref=z_ref, z_hat=z_hat,
                    post_std=post_std, effective_prior_std=effective_prior_std,
                )

            if transition in (TransitionMode.POSTERIOR_RELAY, TransitionMode.PHYSICS_RELAY):
                relay_mean = z_hat.clone()
            if transition is TransitionMode.PHYSICS_RELAY:
                relay_std = post_std.clone()

            m_u = evaluate_pin_reconstruction(model, test_x_in, test_x_tgt, z=z_true, spec=spec)
            m_c = evaluate_pin_reconstruction(model, test_x_in, test_x_tgt, z=z_cal, spec=spec)

            rec = {
                "window": int(w),
                "drift_l2": float(traj[w].norm().item()),
                "drift_mzi_l2": float(traj[w][:n_mzi].norm().item()),
                "drift_mrr_l2": (float(traj[w][n_mzi:].norm().item()) if n_mrr > 0 else 0.0),
                "prior_std_mzi_mean": float(effective_prior_std[:n_mzi].mean().item()),
                "prior_std_mrr_mean": float(effective_prior_std[n_mzi:].mean().item()) if n_mrr > 0 else float("nan"),
                "prior_std_input_mzi_mean": float(prior_std[:n_mzi].mean().item()),
                "prior_std_input_mrr_mean": float(prior_std[n_mzi:].mean().item()) if n_mrr > 0 else float("nan"),
                "post_std_mzi_mean": float(post_std[:n_mzi].mean().item()),
                "post_std_mrr_mean": float(post_std[n_mzi:].mean().item()) if n_mrr > 0 else float("nan"),
                "shrink_w_mzi_mean": float(shrink_w[:n_mzi].mean().item()),
                "shrink_w_mrr_mean": float(shrink_w[n_mzi:].mean().item()) if n_mrr > 0 else float("nan"),
                "rmse_oracle": float(m_oracle["rmse"]),
                "psnr_oracle": float(m_oracle["psnr"]),
                "ssim_oracle": float(m_oracle["ssim"]),
                "rmse_uncal": float(m_u["rmse"]),
                "rmse_cal": float(m_c["rmse"]),
                "psnr_uncal": float(m_u["psnr"]),
                "psnr_cal": float(m_c["psnr"]),
                "ssim_uncal": float(m_u["ssim"]),
                "ssim_cal": float(m_c["ssim"]),
                # Sign convention: positive = improvement (cal closer to oracle).
                "delta_rmse_uncal_minus_cal": float(m_u["rmse"] - m_c["rmse"]),
                "delta_psnr_cal_minus_uncal": float(m_c["psnr"] - m_u["psnr"]),
                "vi_converged": bool(getattr(posterior.convergence, "converged", False)),
                "vi_steps": int(getattr(posterior.convergence, "steps_taken", -1)),
                "vi_final_elbo": float(getattr(posterior.convergence, "final_elbo", float("nan"))),
                "transition_mode": args.transition_mode,
                "adapt_enabled": bool(args.enable_adapt),
                "k_task": int(k_task_w),
                "frac_energy_in_T": float(frac_energy_in_T_w),
                "prior_mean_l2": float(prior_mean.norm().item()),
            }
            per_window.append(rec)
            print(
                f"  seed={sid} w={w:2d} | drift(mzi={rec['drift_mzi_l2']:.3f}, "
                f"mrr={rec['drift_mrr_l2']:.3f}) | rmse: uncal={rec['rmse_uncal']:.4f} "
                f"cal={rec['rmse_cal']:.4f} oracle={rec['rmse_oracle']:.4f} | "
                f"Δ(u−c)={rec['delta_rmse_uncal_minus_cal']:+.4f} | "
                f"w̄(mzi/mrr)={rec['shrink_w_mzi_mean']:.2f}/"
                f"{rec['shrink_w_mrr_mean']:.2f} | vi_steps={rec['vi_steps']}"
            )

        results["seeds"].append(
            {"seed": int(args.drift_seed_base + sid), "windows": per_window}
        )

    # Per-window summary.
    summary = []
    for w in range(args.n_windows):
        us = [s["windows"][w]["rmse_uncal"] for s in results["seeds"]]
        cs = [s["windows"][w]["rmse_cal"] for s in results["seeds"]]
        u_mean = sum(us) / len(us)
        c_mean = sum(cs) / len(cs)
        denom = u_mean - m_oracle["rmse"]
        rec_frac = (u_mean - c_mean) / denom if abs(denom) > 1e-9 else 0.0
        summary.append({
            "window": int(w),
            "uncal_rmse_mean": float(u_mean),
            "uncal_rmse_min": float(min(us)),
            "uncal_rmse_max": float(max(us)),
            "cal_rmse_mean": float(c_mean),
            "cal_rmse_min": float(min(cs)),
            "cal_rmse_max": float(max(cs)),
            "delta_uncal_minus_cal_mean": float(u_mean - c_mean),
            "recovered_frac_of_uncal_oracle_gap": float(rec_frac),
        })
    results["summary"] = summary

    out_json = args.output_dir / "smoke_10w_recon.json"
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nwrote {out_json}")

    print("\nwindow  uncal_rmse  cal_rmse  oracle_rmse  Δ(u−c)   rec%")
    for r in summary:
        print(
            f"  w{r['window']:2d}    {r['uncal_rmse_mean']:.4f}    "
            f"{r['cal_rmse_mean']:.4f}    {m_oracle['rmse']:.4f}     "
            f"{r['delta_uncal_minus_cal_mean']:+.4f}  "
            f"{r['recovered_frac_of_uncal_oracle_gap']*100:5.1f}%"
        )


if __name__ == "__main__":
    main()
