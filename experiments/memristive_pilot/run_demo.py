"""Cross-domain demo (P1): mechanism-transfer of FAB calibration to a
memristive crossbar with realistic non-linearity and anisotropic drift.

Why this version supersedes the earlier linear-classifier demo
--------------------------------------------------------------
The earlier 784->10 linear classifier on PCM produced a near-zero deployment
gap (0.28 pp at w=49) because:
  (i) drift in conductance is multiplicative scalar on weights;
  (ii) the argmax decision rule is scale-invariant under multiplicative
       perturbation;
so the substrate happens to be insensitive to drift on this task.  The result
correctly *predicted* that FAB ~ WEAK on isotropic-tolerance substrates --
which is exactly the rank-anisotropy mechanism of the main paper -- but it
did not test mechanism transfer in the regime where the mechanism actually
fires.  This script fixes both issues:

  1. **Two-layer MLP**: input -> AnalogLinear(784, 64, drift) -> ReLU
                     -> Linear(64, 10, frozen) -> y.
     Drift on W1 propagates through a ReLU non-linearity before reaching
     the classification head, so a small conductance perturbation can flip
     the active-unit set and produce a non-trivial deployment gap.
  2. **Anisotropic FAB prior**: per-cell drift std-dev scales with the
     absolute target conductance, mirroring PCM's empirical observation
     that drift exponent ``nu`` and its variance scale with G_max.  Cells
     near zero are tightly held; high-conductance cells carry wider
     uncertainty.  This produces the analogue of the ``sigma_theta <<
     sigma_phi`` block contrast in the photonic case.
  3. **IEKS-style closed-form update**: at each window, fix the ReLU
     activation mask at the current iterate, build the Jacobian of y in
     vec(W1), and apply the Woodbury-form Gaussian posterior update;
     iterate the linearisation 3 times.  This is the same Gauss-Newton
     inner loop used in the photonic motion-generation experiment, here
     reduced to its closed-form per-step variant because there is no
     temporal coupling beyond the per-window update.

Pipeline
--------
1. Pretrain the MLP digitally to obtain (W1_ref, W2_ref).
2. Programme W1_ref on five independent analog tiles (one per protocol).
3. Loop W deployment windows:
     a. apply aihwkit's PCM drift kernel up to t_inference = (w+1)*delta_t
     b. probe each tile with K random MNIST inputs
     c. iterated closed-form update on W1, given the prior, the linearised
        forward map and the noisy probe outputs
     d. reprogramme posterior mean back to the tile
4. Report per-window MNIST accuracy under five protocols:
     ORACLE, DRIFTED, FAB (anisotropic), WEAK (isotropic at FAB RMS width),
     NO_PRI (improper-flat prior).

The headline test is FAB > WEAK at the terminal window, which would confirm
mechanism transfer (rank-anisotropy carries the structured-prior advantage
on a non-photonic substrate).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.data import DataLoader


# ---------------------------------------------------------------------------
# 1. aihwkit substrate: PCM-noise inference tile.  Imports are lazy so this
#    file is syntax-checkable on platforms without aihwkit.
# ---------------------------------------------------------------------------
def make_inference_rpu_config(
    out_noise: float = 0.06,
    drift_scale: float = 3.0,
    prog_noise_scale: float = 5.0,
    read_noise_scale: float = 2.0,
):
    """Configure inference-time analog tile with aggressive PCM non-idealities.

    Default aihwkit PCM is conservative for inference deployment ('almost
    perfect' calibrated readout); real production memristors face more
    aggressive deployment drift than the defaults capture.  The scale
    factors here amplify the three primary sources of deployment loss:

    * ``drift_scale``       multiplies the per-cell drift exponent ``nu``,
                            so cumulative conductance loss after t_inference
                            grows correspondingly faster.
    * ``prog_noise_scale``  multiplies the additive programming-noise
                            polynomial; this is the *non-uniform*, non-
                            proportional component that breaks the
                            multiplicative-drift scale invariance which
                            otherwise hides drift from a ReLU classifier.
    * ``read_noise_scale``  multiplies the per-readout Gaussian noise on
                            the integrated current; adds non-uniformity
                            window-to-window.
    """
    from aihwkit.simulator.configs import InferenceRPUConfig
    from aihwkit.simulator.configs.utils import WeightNoiseType
    from aihwkit.inference.noise.pcm import PCMLikeNoiseModel

    cfg = InferenceRPUConfig()
    cfg.noise_model = PCMLikeNoiseModel(
        g_max=25.0,
        drift_scale=drift_scale,
        prog_noise_scale=prog_noise_scale,
        read_noise_scale=read_noise_scale,
    )
    cfg.forward.out_noise = out_noise
    cfg.forward.w_noise_type = WeightNoiseType.NONE
    cfg.forward.w_noise = 0.0
    return cfg


def build_analog_tile(W_ref: Tensor, device: str = "cuda",
                      drift_scale: float = 3.0,
                      prog_noise_scale: float = 5.0,
                      read_noise_scale: float = 2.0,
                      out_noise: float = 0.06):
    """Analog tile pre-programmed with W_ref, locked into eval mode.

    Default scales (3x/5x/2x) = stress-test regime (extended uncalibrated
    deployment).  Setting all three to 1.0 reproduces aihwkit's
    Joshi-2020 calibrated-inference characterisation.
    """
    from aihwkit.nn import AnalogLinear

    n_out, n_in = W_ref.shape
    cfg = make_inference_rpu_config(
        out_noise=out_noise,
        drift_scale=drift_scale,
        prog_noise_scale=prog_noise_scale,
        read_noise_scale=read_noise_scale,
    )
    layer = AnalogLinear(n_in, n_out, bias=False, rpu_config=cfg)
    layer.to(device).eval()
    layer.set_weights(W_ref.to(device))
    return layer


def drift_tile(layer, t_inference: float) -> None:
    layer.drift_analog_weights(t_inference=t_inference)


def probe_tile(layer, x_probe: Tensor) -> Tensor:
    with torch.no_grad():
        return layer(x_probe).detach().cpu()


# ---------------------------------------------------------------------------
# 2. Two-layer MLP and digital pretrain.
# ---------------------------------------------------------------------------
class MLP(nn.Module):
    def __init__(self, n_in: int = 784, n_hidden: int = 64, n_out: int = 10):
        super().__init__()
        self.fc1 = nn.Linear(n_in, n_hidden, bias=False)
        self.fc2 = nn.Linear(n_hidden, n_out, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(F.relu(self.fc1(x)))


def pretrain_mlp(train_loader: DataLoader, device: str, epochs: int = 5,
                 n_hidden: int = 64) -> tuple[Tensor, Tensor]:
    """Train a 2-layer MLP digitally; return (W1, W2)."""
    model = MLP(n_hidden=n_hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    for _ in range(epochs):
        for x, y in train_loader:
            x = x.view(x.shape[0], -1).to(device)
            y = y.to(device)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return (model.fc1.weight.detach().cpu(), model.fc2.weight.detach().cpu())


# ---------------------------------------------------------------------------
# 3. Anisotropic FAB prior.
# ---------------------------------------------------------------------------
@dataclass
class PriorSpec:
    name: str
    sigma: Tensor                                            # (n_hidden, n_in)


def build_fab_prior(W_ref: Tensor, t_inference: float,
                    rel_drift: float = 0.04, sigma_floor: float = 0.005,
                    t0: float = 20.0) -> PriorSpec:
    """Per-cell anisotropic FAB prior.

    For PCM cells the conductance evolves as G(t) = G(0) (t/t0)^{-nu}
    where nu varies cell-to-cell.  A first-order expansion gives an
    uncertainty in G(t) of approximately

        sigma_G(t) ~= |G(0)| * |log(t/t0)| * sigma_nu .

    Combining with the constant programming spread gives

        sigma_W(t) = rel_drift * |W_ref| * (1 + |log(t/t0)|) + sigma_floor .

    Cells with large absolute target conductance carry large drift
    uncertainty; near-zero cells are nearly fixed by the programming step.
    This is the analogue of the splitting-angle vs external-phase block
    contrast in the photonic case, and it is what gives FAB its advantage
    over an isotropic moment-matched (WEAK) prior.
    """
    log_t = max(math.log(max(t_inference, t0) / t0), 0.0)
    sigma = rel_drift * W_ref.abs() * (1.0 + log_t) + sigma_floor
    return PriorSpec(name="FAB", sigma=sigma)


def build_weak_prior(W_ref: Tensor, t_inference: float,
                     rel_drift: float = 0.04, sigma_floor: float = 0.005,
                     t0: float = 20.0) -> PriorSpec:
    """Isotropic prior with the same RMS width as the matched FAB prior."""
    fab = build_fab_prior(W_ref, t_inference,
                          rel_drift=rel_drift, sigma_floor=sigma_floor, t0=t0)
    rms = float(fab.sigma.pow(2).mean().sqrt())
    return PriorSpec(name="WEAK", sigma=torch.full_like(W_ref, rms))


def build_no_prior(W_ref: Tensor) -> PriorSpec:
    return PriorSpec(name="NO_PRI", sigma=torch.full_like(W_ref, 100.0))


# ---------------------------------------------------------------------------
# 4. Iterated closed-form update for W1 given (x_probe, y_probe, W2 frozen).
#
#  Forward (per probe k):
#     z_k = W1 @ x_k                  (n_hidden,)
#     a_k = ReLU(z_k)                  (n_hidden,)
#     y_k = W2 @ a_k                   (n_out,)
#
#  Linearisation at W1^(j):  fix mask M_k^(j) = (W1^(j) @ x_k > 0).
#  Then a_k = M_k^(j) * z_k = M_k^(j) * (W1 @ x_k), linear in W1.
#  The Jacobian dy_k / d vec(W1) has the (i, (h, p))-entry
#     J[k*n_out + i, h*n_in + p] = W2[i, h] * M_k^(j)[h] * x_k[p].
#
#  Closed-form Gaussian posterior using Woodbury:
#     S_post = (Lambda_prior + J^T R^-1 J)^-1
#            = Sigma_prior - Sigma_prior J^T (R + J Sigma_prior J^T)^-1 J Sigma_prior
#  where Sigma_prior = diag(sigma_prior^2), R = sigma_y^2 I.
# ---------------------------------------------------------------------------
def iterated_linear_update(
    W1_ref: Tensor,
    W1_prior_sigma: Tensor,
    W2: Tensor,
    probe_inputs: Tensor,
    probe_outputs: Tensor,
    sigma_y: float,
    n_iters: int = 3,
) -> Tensor:
    """IEKS-style update for W1.  Returns posterior mean (n_hidden, n_in)."""
    n_hidden, n_in = W1_ref.shape
    n_out = W2.shape[0]
    K = probe_inputs.shape[0]
    sigma_y2 = sigma_y ** 2

    sigma_p = W1_prior_sigma.flatten()                       # (D,)
    var_p = sigma_p.pow(2)                                   # diag of Sigma_prior
    mu = W1_ref.clone()                                      # initial estimate

    y_flat = probe_outputs.reshape(-1)                       # (K*n_out,)

    for _ in range(n_iters):
        # 1. Activation mask at current iterate.
        z = probe_inputs @ mu.T                              # (K, n_hidden)
        mask = (z > 0).float()                               # (K, n_hidden)

        # 2. Build Jacobian J of y_flat w.r.t. vec(mu): shape (K*n_out, D).
        # J[k*n_out+i, h*n_in+p] = W2[i,h] * mask[k,h] * x[k,p]
        # We construct it row-by-row over (k, i).
        # Vectorised: for each k, J_k = (W2 * mask[k]) outer x[k]  [n_out, n_hidden, n_in]
        # then reshape to (n_out, n_hidden*n_in).
        # Stack over k -> (K*n_out, D).
        # Memory check: K=16, n_out=10, D=50,176 -> 160*50K = 8M floats = 32MB.
        masked_W2 = W2.unsqueeze(0) * mask.unsqueeze(1)      # (K, n_out, n_hidden)
        # outer with x: per-(k,i,h,p)  J = masked_W2[k,i,h] * x[k,p]
        # build (K, n_out, n_hidden, n_in) tensor then flatten last two dims
        J_full = (masked_W2.unsqueeze(-1)                    # (K, n_out, n_hidden, 1)
                  * probe_inputs.unsqueeze(1).unsqueeze(1))  # (K, 1, 1, n_in)
        J = J_full.reshape(K * n_out, n_hidden * n_in)       # (M, D)

        # 3. Predicted output at current mu (using fixed mask = first-order).
        a = mask * z                                         # (K, n_hidden)
        y_pred = (a @ W2.T).reshape(-1)                      # (K*n_out,)

        # 4. Innovation and Woodbury update.
        innovation = y_flat - y_pred + (J @ mu.flatten())    # measurement-prior gap
        # Equivalent to "y - J(mu - mu_prior)" in standard EKF form.

        # K_gain = Sigma_prior J^T (R + J Sigma_prior J^T)^-1
        # Compute S = J Sigma_prior J^T  (M, M) by scaling columns of J by var_p
        J_var = J * var_p.unsqueeze(0)                       # (M, D)
        S = J_var @ J.T                                      # (M, M)
        S = S + sigma_y2 * torch.eye(S.shape[0])
        # Solve  S @ alpha = innovation
        alpha = torch.linalg.solve(S, innovation - J @ W1_ref.flatten())

        # Posterior mean: mu_post = mu_prior + Sigma_prior J^T alpha
        mu_post_flat = W1_ref.flatten() + var_p * (J.T @ alpha)
        mu = mu_post_flat.reshape(n_hidden, n_in)

    return mu


# ---------------------------------------------------------------------------
# 5. Deployment loop.
# ---------------------------------------------------------------------------
PROTOCOLS = ("ORACLE", "DRIFTED", "FAB", "WEAK", "NO_PRI")


@dataclass
class WindowResult:
    window: int
    accuracy: dict[str, float]
    rmse_W1: dict[str, float]


def evaluate_digital_mlp(W1: Tensor, W2: Tensor,
                         x_test: Tensor, y_test: Tensor) -> float:
    a = F.relu(x_test @ W1.T)
    logits = a @ W2.T
    return float((logits.argmax(dim=-1) == y_test).float().mean())


def evaluate_analog_mlp(layer, W2: Tensor,
                        x_test: Tensor, y_test: Tensor,
                        batch: int = 1000, device: str = "cpu") -> float:
    """Run x through the analog tile (drifted W1) then digital W2."""
    correct = 0
    total = 0
    with torch.no_grad():
        for i in range(0, x_test.shape[0], batch):
            xb = x_test[i:i + batch].to(device)
            yb = y_test[i:i + batch]
            a = F.relu(layer(xb)).cpu()
            logits = a @ W2.T
            correct += int((logits.argmax(dim=-1) == yb).sum())
            total += xb.shape[0]
    return correct / total


def run_one_seed(
    W1_ref: Tensor, W2: Tensor,
    x_test: Tensor, y_test: Tensor,
    n_windows: int, K: int,
    sigma_y: float, delta_t: float,
    device: str, seed: int,
    n_iters: int = 3,
    drift_scale: float = 3.0,
    prog_noise_scale: float = 5.0,
    read_noise_scale: float = 2.0,
) -> list[WindowResult]:
    """One drift seed across all five protocols.

    Two analog tiles are kept side-by-side per seed:

    * ``drifted_tile`` --- the substrate --- never reprogrammed, drifts
      continuously across windows.  Its post-drift readback is the
      DRIFTED accuracy and is also where the probe outputs come from.
    * ``eval_tile`` --- a scratch tile that is *reprogrammed* once per
      protocol per window.  It receives the post-control target
      ``W_target = W_drifted_now + (W_ref - mu_post)`` and is then
      evaluated by forwarding the test set through it.  The set-weights
      step adds aihwkit's programming noise, so the post-control
      accuracy reported here includes the realistic write-back penalty
      that an idealised digital evaluation would miss.

    The substrate readback ``W_drifted_now`` is needed only to construct
    the absolute set-weights target (aihwkit does not expose an
    increment-weights API); the inference itself never touches it.
    """
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    # Substrate: drift accumulates across windows.
    drifted_tile = build_analog_tile(W1_ref, device=device,
                                     drift_scale=drift_scale,
                                     prog_noise_scale=prog_noise_scale,
                                     read_noise_scale=read_noise_scale)
    # Scratch tile reused across protocols/windows for post-control eval.
    eval_tile = build_analog_tile(W1_ref, device=device,
                                  drift_scale=drift_scale,
                                  prog_noise_scale=prog_noise_scale,
                                  read_noise_scale=read_noise_scale)

    W1_est: dict[str, Tensor] = {p: W1_ref.clone() for p in
                                 ("FAB", "WEAK", "NO_PRI")}

    results: list[WindowResult] = []
    for w in range(n_windows):
        t_inference = (w + 1) * delta_t
        drift_tile(drifted_tile, t_inference)

        priors = {
            "FAB": build_fab_prior(W1_ref, t_inference),
            "WEAK": build_weak_prior(W1_ref, t_inference),
            "NO_PRI": build_no_prior(W1_ref),
        }

        probe_idx = rng.choice(x_test.shape[0], size=K, replace=False)
        x_probe = x_test[probe_idx].to(device)
        x_probe_cpu = x_probe.cpu()
        z_probe = probe_tile(drifted_tile, x_probe)
        y_full = F.relu(z_probe) @ W2.T

        # Per-protocol Bayesian update on W1.  Inference uses only the
        # prior, the probe inputs and the probe outputs --- W_drifted_now
        # never enters here.
        for name in ("FAB", "WEAK", "NO_PRI"):
            W1_est[name] = iterated_linear_update(
                W1_ref=W1_ref,
                W1_prior_sigma=priors[name].sigma,
                W2=W2,
                probe_inputs=x_probe_cpu,
                probe_outputs=y_full,
                sigma_y=sigma_y,
                n_iters=n_iters,
            )

        # Substrate readback used only to construct the absolute set-weights
        # target; aihwkit lacks an increment-weights API.
        W_drift_now, _ = drifted_tile.get_weights()
        W_drift_now = W_drift_now.detach().cpu()

        acc = {"ORACLE": evaluate_digital_mlp(W1_ref, W2, x_test, y_test)}
        acc["DRIFTED"] = evaluate_analog_mlp(drifted_tile, W2, x_test, y_test,
                                              device=device)

        # Realistic post-control eval: write the target back to the eval tile
        # (programming noise applies) and forward the test set through it
        # (read noise applies).
        for name in ("FAB", "WEAK", "NO_PRI"):
            W_target = W1_ref + (W_drift_now - W1_est[name])
            eval_tile.set_weights(W_target.to(device))
            acc[name] = evaluate_analog_mlp(eval_tile, W2, x_test, y_test,
                                             device=device)

        # RMSE: inference residual ||mu_post - W_drifted||.
        rmse = {"ORACLE": 0.0,
                "DRIFTED": float((W_drift_now - W1_ref).pow(2).mean().sqrt())}
        for name in ("FAB", "WEAK", "NO_PRI"):
            rmse[name] = float(
                (W1_est[name] - W_drift_now).pow(2).mean().sqrt())

        results.append(WindowResult(window=w, accuracy=acc, rmse_W1=rmse))

        if w == 0 or (w + 1) % 10 == 0:
            tags = " ".join(f"{p[:6]}={acc[p]:.3f}" for p in PROTOCOLS)
            print(f"  [seed {seed}] w={w:2d}  {tags}")

    return results


# ---------------------------------------------------------------------------
# 6. Driver.
# ---------------------------------------------------------------------------
def load_dataset(device: str, dataset: str = "mnist"
                 ) -> tuple[DataLoader, Tensor, Tensor]:
    """Load MNIST or Fashion-MNIST.  Both are 28x28 / 10-class so the same
    784->n_hidden->10 architecture and probe budget transfer."""
    from torchvision import datasets, transforms

    tfm = transforms.Compose([transforms.ToTensor()])
    root = os.environ.get("MNIST_ROOT", "./data")
    cls_map = {"mnist": datasets.MNIST, "fmnist": datasets.FashionMNIST}
    if dataset not in cls_map:
        raise ValueError(f"unknown dataset {dataset!r}; use 'mnist' or 'fmnist'")
    cls = cls_map[dataset]
    tr = cls(root, train=True, transform=tfm, download=True)
    te = cls(root, train=False, transform=tfm, download=True)
    train_loader = DataLoader(tr, batch_size=256, shuffle=True, num_workers=2)
    x_test = te.data.float().div(255.0).view(-1, 784)
    y_test = te.targets
    return train_loader, x_test, y_test


# Backward compat for older sweep scripts that import `load_mnist`.
def load_mnist(device: str) -> tuple[DataLoader, Tensor, Tensor]:
    return load_dataset(device, dataset="mnist")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_windows", type=int, default=50)
    parser.add_argument("--n_seeds", type=int, default=5)
    parser.add_argument("--K", type=int, default=16)
    parser.add_argument("--n_hidden", type=int, default=64)
    parser.add_argument("--sigma_y", type=float, default=0.04)
    parser.add_argument("--delta_t", type=float, default=1_000_000.0,
                        help="seconds per deployment window for PCM drift kernel")
    parser.add_argument("--n_iters", type=int, default=3,
                        help="IEKS Gauss-Newton iterations per window")
    parser.add_argument("--drift_scale", type=float, default=3.0,
                        help="aihwkit PCM drift_scale (1.0 = Joshi 2020 default)")
    parser.add_argument("--prog_noise_scale", type=float, default=5.0,
                        help="aihwkit PCM prog_noise_scale (1.0 = Joshi 2020 default)")
    parser.add_argument("--read_noise_scale", type=float, default=2.0,
                        help="aihwkit PCM read_noise_scale (1.0 = Joshi 2020 default)")
    parser.add_argument("--out", type=Path, default=Path("outputs/memristive_pilot_p1"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--dataset", default="mnist", choices=["mnist", "fmnist"],
                        help="task: MNIST or Fashion-MNIST (both 784->10 classes)")
    parser.add_argument("--device",
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--pretrained_ckpt", type=str, default=None,
                        help="path to .pt with {W1, W2}; if set, skip pretrain and load")
    parser.add_argument("--save_ckpt", type=str, default=None,
                        help="if set (and --pretrained_ckpt not given), save {W1, W2} here after pretrain")
    parser.add_argument("--pretrain_seed", type=int, default=None,
                        help="seed torch+numpy before pretrain for repeatable W_ref")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    print(f"[memristive_pilot/P1] device={args.device} dataset={args.dataset} "
          f"n_seeds={args.n_seeds} n_windows={args.n_windows} K={args.K} "
          f"n_hidden={args.n_hidden} delta_t={args.delta_t}s n_iters={args.n_iters} "
          f"noise=(d={args.drift_scale},p={args.prog_noise_scale},r={args.read_noise_scale})")

    train_loader, x_test, y_test = load_dataset(args.device, args.dataset)
    if args.pretrained_ckpt:
        ckpt = torch.load(args.pretrained_ckpt, map_location="cpu")
        W1_ref, W2 = ckpt["W1"], ckpt["W2"]
        if W1_ref.shape[0] != args.n_hidden:
            raise ValueError(f"checkpoint n_hidden={W1_ref.shape[0]} != args.n_hidden={args.n_hidden}")
        print(f"[memristive_pilot/P1] loaded checkpoint from {args.pretrained_ckpt}")
    else:
        print("[memristive_pilot/P1] training digital reference MLP ...")
        if args.pretrain_seed is not None:
            torch.manual_seed(args.pretrain_seed)
            np.random.seed(args.pretrain_seed)
        W1_ref, W2 = pretrain_mlp(train_loader, device=args.device,
                                  epochs=args.epochs, n_hidden=args.n_hidden)
        if args.save_ckpt:
            Path(args.save_ckpt).parent.mkdir(parents=True, exist_ok=True)
            torch.save({"W1": W1_ref, "W2": W2}, args.save_ckpt)
            print(f"[memristive_pilot/P1] saved checkpoint to {args.save_ckpt}")
    digital_acc = evaluate_digital_mlp(W1_ref, W2, x_test, y_test)
    print(f"[memristive_pilot/P1] digital reference accuracy = {digital_acc:.4f}")

    all_results: list[dict] = []
    t0 = time.time()
    for seed in range(args.n_seeds):
        traj = run_one_seed(
            W1_ref=W1_ref, W2=W2,
            x_test=x_test, y_test=y_test,
            n_windows=args.n_windows, K=args.K,
            sigma_y=args.sigma_y, delta_t=args.delta_t,
            device=args.device, seed=seed,
            n_iters=args.n_iters,
            drift_scale=args.drift_scale,
            prog_noise_scale=args.prog_noise_scale,
            read_noise_scale=args.read_noise_scale,
        )
        all_results.append({
            "seed": seed,
            "trajectory": [
                {"window": r.window, "accuracy": r.accuracy,
                 "posterior_rmse": r.rmse_W1}
                for r in traj
            ],
        })
    elapsed = time.time() - t0
    print(f"[memristive_pilot/P1] {args.n_seeds} seeds completed in {elapsed:.1f}s")

    out_path = args.out / "trajectories.json"
    payload = {
        "config": {**vars(args), "out": str(args.out), "digital_acc": digital_acc},
        "seeds": all_results,
    }
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2, default=str)
    print(f"[memristive_pilot/P1] wrote {out_path}")


if __name__ == "__main__":
    main()
