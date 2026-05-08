"""10-window AR(1)-drift smoke for the PIN hybrid architecture.

Mirrors `experiments/pcnn_pilot/smoke_10w_cal.py` at the three-line
contract level:

  * oracle[w] = acc at z_ref (no drift) — upper bound
  * uncal[w]  = acc at z_true = z_ref + cum_drift (no correction) — lower bound
  * cal[w]    = acc at z_cal = z_true + w̄ · (z_ref − ẑ), where ẑ is the
                task-aware VI posterior mean and w̄ is the per-coord
                Gaussian-Gaussian shrinkage σ_pri² / (σ_pri² + σ_post²)

Drift model
-----------
AR(1) with per-block (ρ, σ_drift) drawn from `src/priors/pin_hybrid_scales.py`:

  * MZI/MZM block : ρ_MZI = 0.9917 (τ≈120 s), σ_drift = 1.5 mrad/window.
    Source: Bogaerts 2020, Pérez-López 2020, Yan 2025.
  * MRR block     : ρ_MRR = 0.9048 (τ≈10 s),  σ_drift = 0.002 norm-I/window.
    Source: Zhao 2024, Yan 2025.

Both blocks run under the same AR(1) filter (`kalman_ar1_predict` now
accepts per-dim ρ as a tensor, so the 2-block partition is expressed
*through the prior*, not the posterior family). PriorMode is the §2.3
axis:
  * FABRICATION_SCALE keeps the per-block σ as loaded (physics-derived).
  * TransitionMode is FROZEN for this smoke (std reset to the cumulative
    prior every window). A PHYSICS_RELAY run is a one-line config change
    but kept out of scope so the first artefact matches the PCNN smoke
    convention exactly.

Observation model
-----------------
Task-aware categorical likelihood on a held-out MNIST val batch. The
calibrator's `pin_flat_forward(model, z, val_x, spec)` threads `z` into
the paper-faithful forward via `functional_call`, so the paper
checkpoint's 0.9006 upper-bound accuracy is preserved under zero drift.

Usage
-----
    PYTHONPATH=. python -m experiments.pin_pilot.smoke_10w_cal \
        --output-dir outputs/pin_pilot/smoke_10w_cal

The checkpoint + MNIST raw files are pinned to Yan-2025's legacy repo
path inside this script (same convention as `scripts/check_pin_ckpt_parity.py`).
"""
from __future__ import annotations

import argparse
import codecs
import dataclasses
import json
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
# External artefacts (paper checkpoint + MNIST raw) — live in the legacy
# Yan-2025 repo, not in this worktree.
# --------------------------------------------------------------------------

_WORKTREE_ROOT = Path(__file__).resolve().parents[2]

# Paths can be overridden by environment variables (for remote runs on Nandi)
# or by CLI flags (for local runs that point at a different checkout).
PAPER_ROOT = Path(os.environ.get(
    "PIN_PAPER_ROOT",
    "/Users/fans/code/Photonic neural network deployment reliability/"
    "baseline_architectures/pin_source_code/mnist_recognition",
))
MNIST_ROOT = Path(os.environ.get("PIN_MNIST_ROOT", str(PAPER_ROOT / "data_mnist" / "MNIST" / "raw")))
CKPT_PATH = Path(os.environ.get("PIN_CKPT_PATH", str(PAPER_ROOT / "ckpt_4" / "2_nl_layer.pt")))
COEFF_PATH = Path(os.environ.get("PIN_COEFF_PATH", str(_WORKTREE_ROOT / "data" / "pin" / "coefficient.mat")))

# Ensure worktree's `src/` is importable.
WORKTREE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKTREE_ROOT))

from src.calibrator.base import ELBOTolerance, JointObservation, Posterior, _kl_diag_gaussian  # noqa: E402
from src.inference.vi import fit_vi  # noqa: E402
import math  # noqa: E402
from src.calibrator.pin_hybrid import (  # noqa: E402
    PaperDevicePINChipConfig,
    PaperPINMNIST4,
    PINHybridCalibrator,
    make_pin_latent_spec,
    pin_flat_forward,
    pin_pack_params,
)
from src.priors.modes import (  # noqa: E402
    PriorMode,
    PriorSpec,
    TransitionMode,
    build_prior_spec,
    kalman_ar1_predict,
)

# CLI --prior-mode string → PriorMode enum (matches PCNN smoke_50w_methods.py).
PRIOR_MODE_MAP = {
    "fab": PriorMode.FABRICATION_SCALE,
    "weak": PriorMode.WEAK_GAUSSIAN,
    "no_prior": PriorMode.NO_PRIOR,
}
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

REGIME_SCALES = {
    "steady": (MZI_PHASE_DRIFT, MRR_DETUNE_DRIFT),
    "transient": (PIN_TRANSIENT_PHASE_DRIFT, PIN_TRANSIENT_MRR_DRIFT),
}


# --------------------------------------------------------------------------
# Minimal MNIST loader — duplicate of `scripts/check_pin_ckpt_parity.py` so
# this smoke is self-contained. Paper preprocessing = CenterCrop(24) →
# Resize([4,4]) → ToTensor → Normalize([0],[0.1]) → 4-quadrant split.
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


# Class subsets per dataset (paper-faithful 4-class restriction).
#   mnist          → digits {0, 2, 4, 6}      (paper convention)
#   fashion_mnist  → labels {0, 1, 5, 9}      = T-shirt / Trouser / Sandal / Ankle-boot
#                    Picked for silhouette separability at 4×4 resolution
#                    (vs the {T-shirt, Pullover, Coat, Shirt} subset which all
#                    collapse into the same 4×4 binary blob).
DATASET_KEEP_MAPS = {
    "mnist": {0: 0, 2: 1, 4: 2, 6: 3},
    "fashion_mnist": {0: 0, 1: 1, 5: 2, 9: 3},
}


class FourClassMNIST(Dataset):
    """Read SN3-format MNIST/Fashion-MNIST raw and restrict to a 4-class subset.

    `keep_map` maps original label → new label in {0..3}. Pass the map for
    the desired dataset (see `DATASET_KEEP_MAPS`).
    """

    def __init__(
        self,
        root: Path,
        train: bool = False,
        transform=None,
        keep_map: dict[int, int] | None = None,
    ):
        super().__init__()
        self.transform = transform
        img_name = "train-images-idx3-ubyte" if train else "t10k-images-idx3-ubyte"
        lbl_name = "train-labels-idx1-ubyte" if train else "t10k-labels-idx1-ubyte"
        data = _read_sn3(root / img_name)
        targets = _read_sn3(root / lbl_name).long()
        if keep_map is None:
            keep_map = DATASET_KEEP_MAPS["mnist"]
        mask = torch.zeros_like(targets, dtype=torch.bool)
        for c in keep_map:
            mask |= targets == c
        self.data = data[mask]
        self.targets = torch.tensor(
            [keep_map[int(t)] for t in targets[mask].tolist()], dtype=torch.long
        )

    def __len__(self) -> int:
        return int(self.data.shape[0])

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        from PIL import Image

        img = self.data[idx]
        img = Image.fromarray(img.numpy(), mode="L")
        if self.transform is not None:
            img = self.transform(img)
        return img, int(self.targets[idx])


def data_process(x: torch.Tensor) -> torch.Tensor:
    """Paper's Data_process: split 4×4 → 4 quadrants of 2×2 → [B, 4, 4]."""
    b, c, h, w = x.shape
    assert h == 4 and w == 4, f"Expected 4x4 input, got {(h, w)}"
    x1 = x[:, :, 0:2, 0:2]
    x2 = x[:, :, 0:2, 2:4]
    x3 = x[:, :, 2:4, 0:2]
    x4 = x[:, :, 2:4, 2:4]
    return torch.cat([x1, x2, x3, x4], dim=1).flatten(2)  # [B, 4, 4]


def _materialise(dataset: FourClassMNIST) -> tuple[torch.Tensor, torch.Tensor]:
    """Stack (transformed) MNIST quadrant tensors + labels for fast eval."""
    xs = []
    ys = []
    for i in range(len(dataset)):
        img, y = dataset[i]
        xs.append(img)
        ys.append(int(y))
    x_raw = torch.stack(xs)  # [N, 1, 4, 4] float
    y = torch.tensor(ys, dtype=torch.long)
    x = data_process(x_raw).to(torch.complex128)  # [N, 4, 4]
    return x, y


# --------------------------------------------------------------------------
# Core helpers.
# --------------------------------------------------------------------------


def sample_ar1_drift(
    *,
    rho_vec: torch.Tensor,
    step_std: torch.Tensor,
    n_windows: int,
    rng: torch.Generator,
) -> torch.Tensor:
    """Sample an AR(1) latent trajectory centred at 0.

    z[w] = ρ · z[w-1] + √(1-ρ²) · σ_drift · ε_w  with ε ~ N(0, I).

    This matches `kalman_ar1_predict`'s process model with
    `control_std = 0` and `relay_mean = 0`. Initial state `z[-1] = 0`.

    Returns a `(n_windows, n_params)` real tensor.
    """
    n = rho_vec.numel()
    traj = torch.empty(n_windows, n, dtype=rho_vec.dtype)
    z = torch.zeros(n, dtype=rho_vec.dtype)
    innov_scale = torch.sqrt(1.0 - rho_vec.pow(2)) * step_std
    for w in range(n_windows):
        eps = torch.randn(n, generator=rng, dtype=rho_vec.dtype)
        z = rho_vec * z + innov_scale * eps
        traj[w] = z
    return traj


def compute_pin_task_basis(
    *,
    model: torch.nn.Module,
    spec,
    z_lin: torch.Tensor,
    val_x: torch.Tensor,
    val_y: torch.Tensor,
    n_samples: int,
    tau: float,
) -> tuple[torch.Tensor, dict[str, float | int]]:
    """P_T(z_lin) = top-k eigenvectors of gradient-covariance G_T.

    PIN-adapted mirror of `experiments/pcnn_pilot/smoke_10w_cal_v2.py::
    compute_task_basis`. Uses per-sample CE-loss gradients through
    `pin_flat_forward(model, z, x, spec)` (PIN threads z into nn.Parameters
    via functional_call; the backward path through z is first-class).

    Returns (P_T, info) where P_T has orthonormal columns (n_total, k),
    k = first count at which cumulative eigenvalue fraction ≥ tau.
    """
    n = min(int(n_samples), int(val_x.shape[0]))
    xs = val_x[:n]
    ys = val_y[:n]
    n_params = int(z_lin.numel())
    dtype64 = torch.float64
    G = torch.zeros(n_params, n_params, dtype=dtype64)
    for j in range(n):
        z = z_lin.detach().clone().to(dtype64).requires_grad_(True)
        logits = pin_flat_forward(model, z, xs[j : j + 1], spec)
        loss = F.cross_entropy(logits, ys[j : j + 1])
        (g,) = torch.autograd.grad(loss, z)
        g64 = g.detach().to(dtype64).view(-1, 1)
        G += g64 @ g64.T
    G = G / max(n, 1)
    eigvals, eigvecs = torch.linalg.eigh(G)
    order = torch.argsort(eigvals, descending=True)
    eigvals_desc = eigvals[order].clamp_min(0.0)
    eigvecs_desc = eigvecs[:, order]
    total = float(eigvals_desc.sum().item())
    if total <= 0.0:
        k = 1
    else:
        cum = torch.cumsum(eigvals_desc, dim=0) / total
        k = int((cum < float(tau)).sum().item()) + 1
    k = max(k, 1)
    P_T = eigvecs_desc[:, :k].contiguous().to(z_lin.dtype)
    info = {
        "k_task": int(k),
        "eig_top": [float(v) for v in eigvals_desc[: min(k, 8)].tolist()],
        "total_energy": float(total),
    }
    return P_T, info


def evaluate_accuracy(
    model: torch.nn.Module,
    z: torch.Tensor,
    spec,
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    batch_size: int = 256,
) -> float:
    """Classification accuracy at flat latent z on the full test set."""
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


def sample_probe_batch(
    *,
    n_probes: int,
    probe_seed: int,
    dtype: torch.dtype = torch.complex128,
    target_scale: float = 1.0,
) -> torch.Tensor:
    """Generate a structured 4×4 complex probe batch for the PIN intensity
    channel.

    Probes are drawn i.i.d. from CN(0, I) then rescaled so each probe's
    Frobenius norm matches `target_scale`. Acts as the "hardware probe"
    stimulus in the composite likelihood: the calibrator observes
    logits(probe_x; z_true) + Gaussian noise, independently of val_x.

    Shape: (n_probes, 4, 4) complex.
    """
    gen = torch.Generator().manual_seed(int(probe_seed))
    # CN(0, I): real + i*imag, each N(0, 1/2)
    real = torch.randn(n_probes, 4, 4, generator=gen, dtype=torch.float64)
    imag = torch.randn(n_probes, 4, 4, generator=gen, dtype=torch.float64)
    probe = (real + 1j * imag) / math.sqrt(2.0)
    probe = probe.to(dtype)
    # Rescale so Frobenius norm per-sample = target_scale.
    norms = probe.reshape(n_probes, -1).abs().pow(2).sum(-1).sqrt()
    probe = probe * (target_scale / norms.reshape(-1, 1, 1))
    return probe


def run_vi_pin_composite(
    *,
    model: torch.nn.Module,
    spec,
    prior: PriorSpec,
    val_x: torch.Tensor,
    val_y: torch.Tensor,
    probe_x: torch.Tensor | None,
    probe_logits_obs: torch.Tensor | None,
    probe_sigma: float,
    tolerance: ELBOTolerance,
    init_log_std: float = -2.3,
    lr: float = 3e-3,
    n_mc: int = 2,
    vi_generator: torch.Generator | None = None,
) -> Posterior:
    """Composite VI for PIN: label (CE on val) + optional probe-logit
    Gaussian channel.

    When `probe_x` is None, degenerates to pure task-aware CE (identical
    to `PINHybridCalibrator.fit_window`). When `probe_x` and
    `probe_logits_obs` are given, we add a Gaussian observation model on
    logits(probe_x; z) with per-element σ = `probe_sigma`. Noise scale
    chosen small (high-SNR limit): we're modelling the "perfect-probe"
    idealisation; the value tested is rank coverage, not SNR regime.
    """
    init_mean = prior.mean.clone()
    init_log_std_t = torch.full_like(prior.std, float(init_log_std))

    use_probe = probe_x is not None and probe_logits_obs is not None
    probe_inv_var = 0.0
    if use_probe:
        probe_inv_var = 1.0 / (probe_sigma ** 2)

    def elbo_fn(q_mean: torch.Tensor, q_std: torch.Tensor) -> torch.Tensor:
        eps = torch.randn(
            (n_mc,) + q_mean.shape,
            device=q_mean.device,
            dtype=q_mean.dtype,
            generator=vi_generator,
        )
        lls: list[torch.Tensor] = []
        for i in range(n_mc):
            z = q_mean + q_std * eps[i]
            # --- label channel (CE on val) ---
            logits_val = pin_flat_forward(model, z, val_x, spec)
            ll_label = -F.cross_entropy(logits_val, val_y, reduction="sum")
            # --- probe channel (Gaussian on logits(probe_x)) ---
            if use_probe:
                logits_probe = pin_flat_forward(model, z, probe_x, spec)
                resid = logits_probe - probe_logits_obs
                # Per-element 1/(2σ²) · resid². Sign + real dtype since logits
                # are real even if inputs are complex.
                ll_probe = -0.5 * probe_inv_var * resid.pow(2).sum()
                lls.append(ll_label + ll_probe)
            else:
                lls.append(ll_label)
        ell = torch.stack(lls).mean()
        kl = _kl_diag_gaussian(q_mean, q_std, prior.mean, prior.std)
        return ell - kl

    mean, std, report = fit_vi(init_mean, init_log_std_t, elbo_fn, tolerance, lr=lr)
    return Posterior(mean=mean, std=std, prior=prior, convergence=report)


def shrinkage_correction(
    z_true: torch.Tensor,
    z_ref: torch.Tensor,
    z_hat: torch.Tensor,
    post_std: torch.Tensor,
    effective_prior_std: torch.Tensor,
    *,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Same Gaussian-Gaussian shrinkage as `tasks.mnist_classification`.

    w = σ_pri² / (σ_pri² + σ_post²)   (per-coord)
    z_cal = z_true + w · (z_ref − z_hat)
    """
    prior_var = effective_prior_std.pow(2)
    post_var = post_std.pow(2)
    w = prior_var / (prior_var + post_var + eps)
    z_cal = z_true + w * (z_ref - z_hat)
    return z_cal, w


# --------------------------------------------------------------------------
# Main: one-seed or multi-seed 10-window loop.
# --------------------------------------------------------------------------


def _build_prior_with_inflation(
    *,
    prior_mean: torch.Tensor,
    fab_std: torch.Tensor,
    window_index: int,
    rho_vec: torch.Tensor,
    step_std: torch.Tensor,
) -> torch.Tensor:
    """Cumulative AR(1) stationary std after `window_index` steps.

    Closed-form for the stationary AR(1) process
        z[w] = ρ·z[w-1] + √(1-ρ²)·σ·ε_w
    starting at z[-1] = 0 (so Var[z[-1]] = 0 and the build-up is transient):
        Var[z[w]] = σ² · (1 - ρ^(2(w+1)))
    → std = σ · sqrt(1 - ρ^(2(w+1))).

    This is the FROZEN TransitionMode variant: each window re-centres
    at z_ref and inflates std by the cumulative drift budget. Posterior
    history is ignored. Matches the PCNN smoke's `σ_cum(w) = step_std · √(w+1)`
    in the large-τ (ρ→1) limit, but respects the faster ρ_MRR = 0.9 curve
    so the MRR block's prior is not falsely inflated.
    """
    rho2w = rho_vec.pow(2 * (window_index + 1))
    sigma_cum = step_std * torch.sqrt((1.0 - rho2w).clamp_min(0.0))
    # Fold the fabrication prior into the prior std in quadrature so that
    # at w=0 the prior reproduces the physics-derived fab_std.
    return torch.sqrt(sigma_cum.pow(2) + fab_std.pow(2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-windows", type=int, default=10)
    parser.add_argument("--test-n-max", type=int, default=None,
                        help="Cap on the number of MNIST test samples (default: full 3952).")
    parser.add_argument("--val-n", type=int, default=256,
                        help="Size of the held-out probe batch used by the task-aware likelihood.")
    parser.add_argument("--n-seeds", type=int, default=1)
    parser.add_argument("--drift-seed-base", type=int, default=4242)
    parser.add_argument("--val-seed-base", type=int, default=1717)
    parser.add_argument("--vi-seed-base", type=int, default=7777)
    parser.add_argument("--vi-lr", type=float, default=3e-3)
    parser.add_argument("--vi-nmc", type=int, default=2)
    parser.add_argument("--vi-max-steps", type=int, default=300)
    parser.add_argument("--fab-std-mzi", type=float, default=5e-3,
                        help="Static fabrication std on MZI/MZM phase (rad). Default ≈ 5 mrad.")
    parser.add_argument("--fab-std-mrr", type=float, default=5e-3,
                        help="Static fabrication std on MRR detune (norm intensity).")
    parser.add_argument("--regime", choices=list(REGIME_SCALES.keys()), default="steady",
                        help="Drift regime: 'steady' (TEC-stabilized, Milanizadeh2019) "
                             "or 'transient' (first-minute-after-power-on, ~10-100× faster).")
    parser.add_argument("--mzi-sigma-override", type=float, default=None,
                        help="Override MZI stationary σ (rad). Keeps ρ/regime unchanged. "
                             "E.g. 1e-2 = 10 mrad (Milanizadeh2019 upper band).")
    parser.add_argument("--mrr-sigma-override", type=float, default=None,
                        help="Override MRR stationary σ (norm intensity). Keeps ρ/regime unchanged.")
    parser.add_argument("--transition-mode",
                        choices=["frozen", "posterior_relay", "physics_relay"],
                        default="frozen",
                        help="Cross-window prior propagation. 'frozen' resets to z_ref every "
                             "window (current default). 'posterior_relay' carries posterior mean "
                             "forward with inflated std. 'physics_relay' applies Kalman AR(1) predict.")
    parser.add_argument("--enable-adapt", action="store_true",
                        help="Use task-basis-aware matrix shrinkage (mirrors PCNN/Clements adapt). "
                             "Default: element-wise Gaussian-Gaussian shrinkage.")
    parser.add_argument("--task-basis-tau", type=float, default=0.95,
                        help="Cumulative eigenvalue fraction for selecting k_task (adapt only).")
    parser.add_argument("--task-basis-n", type=int, default=64,
                        help="Val subsample size for computing gradient-covariance (adapt only).")
    parser.add_argument("--enable-composite", action="store_true",
                        help="Enable PCNN-style composite likelihood: label (CE on val) + "
                             "Gaussian on logits(probe_x; z). Requires --probe-n > 0.")
    parser.add_argument("--probe-n", type=int, default=64,
                        help="Number of structured complex probes for the intensity channel "
                             "(composite only).")
    parser.add_argument("--probe-sigma", type=float, default=1e-2,
                        help="Observation σ on probe logits. Small → high-SNR limit.")
    parser.add_argument("--probe-seed-base", type=int, default=3131,
                        help="Base seed for probe batch construction (per seed).")
    parser.add_argument("--probe-obs-seed-base", type=int, default=5151,
                        help="Base seed for per-window probe-logit observation noise.")
    parser.add_argument("--init-log-std", type=float, default=-2.3,
                        help="Initial log-std for VI q(z). Default -2.3 (σ≈0.1). "
                             "Use -3.5 (σ≈0.03) for numerical-hardening sweep.")
    parser.add_argument("--dataset", choices=("mnist", "fashion_mnist"),
                        default="mnist",
                        help="Image dataset (4-class subset). 'mnist' uses digits "
                             "{0,2,4,6}; 'fashion_mnist' uses labels {0,1,5,9} = "
                             "T-shirt/Trouser/Sandal/Ankle-boot.")
    parser.add_argument("--ckpt-path", type=Path, default=None,
                        help="Override checkpoint path. If unset, uses PIN_CKPT_PATH "
                             "env var (default: ckpt_4/2_nl_layer.pt for MNIST). "
                             "For fashion_mnist, defaults to "
                             "data/pin/ckpt_fashion_mnist4/fashion_mnist4_paper_best.pt "
                             "in the worktree.")
    parser.add_argument("--data-root", type=Path, default=None,
                        help="Override raw-dataset directory. If unset, uses "
                             "PIN_MNIST_ROOT env var for mnist, or "
                             "PIN_FASHION_ROOT env var for fashion_mnist.")
    parser.add_argument("--prior-mode", choices=("fab", "weak", "no_prior"),
                        default="fab",
                        help="Within-window prior std on z (PREREG §2.3 PriorMode axis — "
                             "matches src/priors/modes.py and PCNN/MRR/Clements convention): "
                             "'fab' = FABRICATION_SCALE (per-block fab_std_mzi/fab_std_mrr); "
                             "'weak' = WEAK_GAUSSIAN (RMS-matched isotropic, same DoF as fab "
                             "with directional info removed); "
                             "'no_prior' = NO_PRIOR (4×RMS wide, floor 0.25). "
                             "Transition across windows is set independently by --transition-mode.")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Dataset-aware path resolution. CLI flags > env vars > defaults.
    if args.dataset == "mnist":
        ckpt_path = Path(args.ckpt_path) if args.ckpt_path is not None else CKPT_PATH
        data_root = Path(args.data_root) if args.data_root is not None else MNIST_ROOT
    else:  # fashion_mnist
        if args.ckpt_path is not None:
            ckpt_path = Path(args.ckpt_path)
        else:
            env_ckpt = os.environ.get("PIN_FASHION_CKPT_PATH")
            ckpt_path = Path(env_ckpt) if env_ckpt else (
                _WORKTREE_ROOT / "data" / "pin" / "ckpt_fashion_mnist4"
                / "fashion_mnist4_paper_best.pt"
            )
        if args.data_root is not None:
            data_root = Path(args.data_root)
        else:
            env_root = os.environ.get("PIN_FASHION_ROOT")
            if env_root:
                data_root = Path(env_root)
            else:
                raise SystemExit(
                    "fashion_mnist: pass --data-root or set PIN_FASHION_ROOT env var "
                    "(should point at .../FashionMNIST/raw with t10k-*-ubyte files)."
                )
    keep_map = DATASET_KEEP_MAPS[args.dataset]
    print(f"§Dataset: {args.dataset} | classes={list(keep_map.keys())} → 0..3 | "
          f"ckpt={ckpt_path} | data_root={data_root}")

    if not ckpt_path.exists():
        raise SystemExit(f"Checkpoint not found: {ckpt_path}")
    if not data_root.exists():
        raise SystemExit(f"Raw-dataset dir not found: {data_root}")
    if not COEFF_PATH.exists():
        raise SystemExit(f"coefficient.mat not found: {COEFF_PATH}")

    torch.random.manual_seed(110834)

    cfg = PaperDevicePINChipConfig(coeff_path=str(COEFF_PATH))
    model = PaperPINMNIST4(num_layer=2, nl_bool=True, cfg=cfg, real_dtype=torch.float64)
    model.load_paper_checkpoint(ckpt_path, strict=True)
    model.eval().double()

    z_ref, spec = pin_pack_params(model)  # z_ref = paper checkpoint phases, mrr_detune=0
    n_mzi = spec.n_mzi_total
    n_mrr = spec.n_mrr
    n_total = spec.n_total
    print(f"Latent spec: MZI={n_mzi} dims | MRR={n_mrr} dims | total={n_total}")

    # Build per-block AR(1) tensors from the literature scales.
    mzi_scale, mrr_scale = REGIME_SCALES[args.regime]
    if args.mzi_sigma_override is not None:
        mzi_scale = dataclasses.replace(mzi_scale, step_std=float(args.mzi_sigma_override))
    if args.mrr_sigma_override is not None:
        mrr_scale = dataclasses.replace(mrr_scale, step_std=float(args.mrr_sigma_override))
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
    print(
        f"Drift scales (regime={args.regime}):\n"
        f"  MZI block: ρ={mzi_scale.rho:.4f}, σ_stat={mzi_scale.step_std:.4e} "
        f"({mzi_scale.units}), σ_innov={mzi_scale.innovation_std:.4e}, "
        f"cite={mzi_scale.citation} [{mzi_scale.regime}]\n"
        f"  MRR block: ρ={mrr_scale.rho:.4f}, σ_stat={mrr_scale.step_std:.4e} "
        f"({mrr_scale.units}), σ_innov={mrr_scale.innovation_std:.4e}, "
        f"cite={mrr_scale.citation} [{mrr_scale.regime}]\n"
        f"  Fab prior std: MZI={args.fab_std_mzi:.2e}, MRR={args.fab_std_mrr:.2e}\n"
        f"  §2.3 PriorMode: {args.prior_mode} → {PRIOR_MODE_MAP[args.prior_mode].value}"
    )

    # MNIST data.
    transform = transforms.Compose(
        [
            transforms.CenterCrop(24),
            transforms.Resize([4, 4]),
            transforms.ToTensor(),
            transforms.Normalize([0], [0.1]),
        ]
    )
    test_set = FourClassMNIST(data_root, train=False, transform=transform, keep_map=keep_map)
    x_all, y_all = _materialise(test_set)
    if args.test_n_max is not None and args.test_n_max < x_all.shape[0]:
        x_all = x_all[: args.test_n_max]
        y_all = y_all[: args.test_n_max]
    print(f"Test-set size: {x_all.shape[0]} samples across 4 classes")

    # Oracle acc (baseline).
    acc_oracle = evaluate_accuracy(model, z_ref, spec, x_all, y_all)
    print(f"oracle acc (z_ref, mrr_detune=0) = {acc_oracle:.4f}")

    results: dict = {
        "architecture": "PaperPINMNIST4",
        "dataset": args.dataset,
        "keep_map": {str(k): int(v) for k, v in keep_map.items()},
        "ckpt_path": str(ckpt_path),
        "data_root": str(data_root),
        "num_layer": 2,
        "nl_bool": True,
        "n_mzi": int(n_mzi),
        "n_mrr": int(n_mrr),
        "n_total": int(n_total),
        "accuracy_oracle": float(acc_oracle),
        "n_windows": int(args.n_windows),
        "fab_std_mzi": float(args.fab_std_mzi),
        "fab_std_mrr": float(args.fab_std_mrr),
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
        "vi_lr": float(args.vi_lr),
        "vi_nmc": int(args.vi_nmc),
        "vi_max_steps": int(args.vi_max_steps),
        "val_n": int(args.val_n),
        "n_seeds": int(args.n_seeds),
        "seeds": [],
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }

    for sid in range(args.n_seeds):
        drift_rng = torch.Generator().manual_seed(args.drift_seed_base + sid)
        val_rng = torch.Generator().manual_seed(args.val_seed_base + sid)
        vi_gen = torch.Generator().manual_seed(args.vi_seed_base + sid)

        # Draw a held-out val batch (task-aware likelihood input).
        val_idx = torch.randperm(x_all.shape[0], generator=val_rng)[: args.val_n]
        val_x = x_all[val_idx]
        val_y = y_all[val_idx]

        # Composite probe batch (fixed per seed; drawn once at deployment).
        # Scale matched to val_x mean Frobenius norm so probe SNR is consistent
        # with MNIST post-process magnitude.
        probe_x = None
        probe_obs_rng = None
        if args.enable_composite:
            val_scale = float(
                val_x.reshape(val_x.shape[0], -1).abs().pow(2).sum(-1).sqrt().mean().item()
            )
            probe_x = sample_probe_batch(
                n_probes=int(args.probe_n),
                probe_seed=int(args.probe_seed_base + sid),
                dtype=torch.complex128,
                target_scale=val_scale,
            )
            probe_obs_rng = torch.Generator().manual_seed(args.probe_obs_seed_base + sid)

        traj = sample_ar1_drift(
            rho_vec=drift.rho,
            step_std=drift.drift_std,
            n_windows=args.n_windows,
            rng=drift_rng,
        )
        # Cross-window relay state (only consumed by posterior_relay / physics_relay).
        # At w=0 all three modes collapse to FROZEN = (z_ref, fab_std).
        transition = TransitionMode(args.transition_mode)
        prior_mode_enum = PRIOR_MODE_MAP[args.prior_mode]
        relay_mean = z_ref.clone()
        relay_std = fab_std.clone()
        per_window = []
        for w in range(args.n_windows):
            z_true = z_ref + traj[w]
            is_first_window = (w == 0)
            if transition is TransitionMode.FROZEN or is_first_window:
                # FROZEN (or w=0): prior = (z_ref, cum_std).
                prior_mean = z_ref.clone()
                prior_std = _build_prior_with_inflation(
                    prior_mean=z_ref,
                    fab_std=fab_std,
                    window_index=w,
                    rho_vec=drift.rho,
                    step_std=drift.drift_std,
                )
            elif transition is TransitionMode.POSTERIOR_RELAY:
                # Mean forward, std = cumulative fab+drift inflation (NOT posterior std).
                prior_mean = relay_mean.clone()
                prior_std = _build_prior_with_inflation(
                    prior_mean=relay_mean,
                    fab_std=fab_std,
                    window_index=w,
                    rho_vec=drift.rho,
                    step_std=drift.drift_std,
                )
            elif transition is TransitionMode.PHYSICS_RELAY:
                # Kalman AR(1) one-step predict: mean reverts geometrically
                # toward z_ref, variance folds in posterior + drift innovation.
                prior_mean, predictive_std = kalman_ar1_predict(
                    relay_mean=relay_mean,
                    relay_std=relay_std,
                    z_ref=z_ref,
                    drift_std=drift.drift_std,
                    control_std=drift.control_std,
                    rho=drift.rho,
                )
                # Fold in static fab_std so the prior width never drops below
                # the fabrication floor — matches the FROZEN prior at w=0.
                prior_std = torch.sqrt(predictive_std.pow(2) + fab_std.pow(2))
            else:
                raise ValueError(f"Unknown TransitionMode: {transition}")

            # §2.3 PriorMode axis: fab keeps the per-block std (drift-inflated);
            # weak replaces with RMS-matched isotropic; no_prior goes 4×RMS wide.
            # build_prior_spec preserves the drift propagation done above (the
            # RMS operates on the post-propagation prior_std tensor).
            prior = build_prior_spec(
                prior_std.clone(),
                mode=prior_mode_enum,
                mean=prior_mean.clone(),
            )

            tolerance = ELBOTolerance(
                rel_tol=1e-3,
                patience_steps=10,
                min_steps=30,
                max_steps=int(args.vi_max_steps),
                smoothing=10,
            )

            if args.enable_composite:
                # Draw this window's probe observation: logits(probe_x; z_true) + ε.
                # z_true is the drifted state the "hardware" actually is in.
                with torch.no_grad():
                    probe_logits_true = pin_flat_forward(
                        model, z_true, probe_x, spec
                    )
                probe_noise = torch.randn(
                    probe_logits_true.shape,
                    generator=probe_obs_rng,
                    dtype=probe_logits_true.dtype,
                )
                probe_logits_obs = probe_logits_true + float(args.probe_sigma) * probe_noise
                posterior = run_vi_pin_composite(
                    model=model,
                    spec=spec,
                    prior=prior,
                    val_x=val_x,
                    val_y=val_y,
                    probe_x=probe_x,
                    probe_logits_obs=probe_logits_obs,
                    probe_sigma=float(args.probe_sigma),
                    tolerance=tolerance,
                    init_log_std=float(args.init_log_std),
                    lr=float(args.vi_lr),
                    n_mc=int(args.vi_nmc),
                    vi_generator=vi_gen,
                )
            else:
                calibrator = PINHybridCalibrator(
                    model=model,
                    spec=spec,
                    prior_mean_fab=prior_mean.clone(),
                    prior_std_fab=prior_std.clone(),
                    val_x=val_x,
                    val_y=val_y,
                    init_log_std=float(args.init_log_std),
                )
                posterior = calibrator.fit_window(
                    JointObservation(),
                    prior,
                    tolerance,
                    lr=float(args.vi_lr),
                    n_mc=int(args.vi_nmc),
                    vi_generator=vi_gen,
                )
            z_hat = posterior.mean.detach()
            post_std = posterior.std.detach()

            # Shrinkage correction: element-wise or task-basis-aware.
            k_task_w = -1
            frac_energy_in_T_w = float("nan")
            if args.enable_adapt:
                P_T, pt_info = compute_pin_task_basis(
                    model=model,
                    spec=spec,
                    z_lin=z_hat,              # basis at current state estimate
                    val_x=val_x,
                    val_y=val_y,
                    n_samples=int(args.task_basis_n),
                    tau=float(args.task_basis_tau),
                )
                z_cal, adapt_info = basis_aware_shrinkage_correction(
                    z_true=z_true,
                    z_ref=z_ref,  # factory calibration target (matches PCNN smoke); retune
                                  # toward z_ref regardless of transition_mode so PHYSICS_RELAY
                                  # doesn't retune toward the drifted Kalman-predicted mean.
                    z_hat=z_hat,
                    post_std=post_std,
                    effective_prior_std=prior_std,
                    P_T=P_T,
                    ortho_mode="zero",
                )
                # For reporting parity with element-wise branch, compute a
                # diagonal w̄ as a diagnostic (not used in the correction).
                shrink_w = prior_std.pow(2) / (prior_std.pow(2) + post_std.pow(2) + 1e-12)
                k_task_w = int(pt_info["k_task"])
                frac_energy_in_T_w = float(adapt_info.get("frac_energy_in_T", float("nan")))
            else:
                z_cal, shrink_w = shrinkage_correction(
                    z_true=z_true,
                    z_ref=z_ref,  # factory calibration target (matches PCNN smoke). Using
                                  # prior_mean here caused PHYSICS_RELAY to retune toward the
                                  # drifted Kalman-predicted mean; see diagnosis 2026-04-23.
                    z_hat=z_hat,
                    post_std=post_std,
                    effective_prior_std=prior_std,
                )

            # Update relay state AFTER the shrinkage step (uses this window's posterior).
            if transition in (TransitionMode.POSTERIOR_RELAY, TransitionMode.PHYSICS_RELAY):
                relay_mean = z_hat.clone()
            if transition is TransitionMode.PHYSICS_RELAY:
                relay_std = post_std.clone()

            acc_u = evaluate_accuracy(model, z_true, spec, x_all, y_all)
            acc_c = evaluate_accuracy(model, z_cal, spec, x_all, y_all)

            rec = {
                "window": int(w),
                "drift_l2": float(traj[w].norm().item()),
                "drift_mzi_l2": float(traj[w][:n_mzi].norm().item()),
                "drift_mrr_l2": float(traj[w][n_mzi:].norm().item()) if n_mrr > 0 else 0.0,
                "prior_std_mzi_mean": float(prior_std[:n_mzi].mean().item()),
                "prior_std_mrr_mean": float(prior_std[n_mzi:].mean().item()) if n_mrr > 0 else float("nan"),
                "post_std_mzi_mean": float(post_std[:n_mzi].mean().item()),
                "post_std_mrr_mean": float(post_std[n_mzi:].mean().item()) if n_mrr > 0 else float("nan"),
                "shrink_w_mzi_mean": float(shrink_w[:n_mzi].mean().item()),
                "shrink_w_mrr_mean": float(shrink_w[n_mzi:].mean().item()) if n_mrr > 0 else float("nan"),
                "accuracy_oracle": float(acc_oracle),
                "accuracy_uncal": float(acc_u),
                "accuracy_cal": float(acc_c),
                "delta_cal_vs_uncal": float(acc_c - acc_u),
                "delta_cal_vs_oracle": float(acc_c - acc_oracle),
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
                f"  seed={sid} w={w:2d} | "
                f"drift(mzi={rec['drift_mzi_l2']:.3f}, mrr={rec['drift_mrr_l2']:.3f}) | "
                f"uncal={acc_u:.4f} cal={acc_c:.4f} oracle={acc_oracle:.4f} | "
                f"Δc-u={acc_c - acc_u:+.4f} | "
                f"w̄(mzi/mrr)={rec['shrink_w_mzi_mean']:.2f}/"
                f"{rec['shrink_w_mrr_mean']:.2f} | vi_steps={rec['vi_steps']}"
            )

        results["seeds"].append(
            {"seed": int(args.drift_seed_base + sid), "windows": per_window}
        )

    # Per-window summary across seeds.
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

    out_json = args.output_dir / "smoke_10w_cal.json"
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nwrote {out_json}")

    print("\nwindow  uncal    cal      oracle   Δ(c-u)   rec%")
    for r in summary:
        print(
            f"  w{r['window']:2d}   {r['uncal_mean']:.4f}  {r['cal_mean']:.4f}  "
            f"{acc_oracle:.4f}  {r['delta_cal_vs_uncal_mean']:+.4f}  "
            f"{r['recovered_frac_of_uncal_oracle_gap']*100:5.1f}%"
        )


if __name__ == "__main__":
    main()
