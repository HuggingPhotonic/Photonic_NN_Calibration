"""W2.2: 3-layer MLP cross-domain demo on memristive PCM.

Same FAB framework as run_demo.py (the 2-layer version), but the digital
classifier is now a 3-layer MLP::

    x (784) -> AnalogLinear(W1, drift) -> ReLU -> Linear(W2, frozen) -> ReLU -> Linear(W3, frozen) -> y (10)

Only the first layer (W1) lives on the analog tile and drifts; the inner
layer (W2) and the output layer (W3) are kept digital and frozen.  Drift
in W1 propagates through *two* ReLU non-linearities before reaching the
classification head, which (i) breaks the multiplicative scale invariance
that hides drift on a single linear classifier and (ii) tests whether the
rank-anisotropy mechanism transfers under a deeper compounding map.

The Bayesian update is the same iterated linearisation as the 2-layer case
but with two ReLU masks fixed at the current iterate.  Closed-form
posterior on W1 from probe outputs::

    y_k[i] = sum_p W3[i, p] * M2_k[p] * sum_q W2[p, q] * M1_k[q] * sum_r W1[q, r] * x_k[r]

Define A_k = (W3 * M2_k) @ W2  with shape (n_out, n_hidden_1).  Then::

    dy_k[i] / dW1[q, r] = A_k[i, q] * M1_k[q] * x_k[r]

which is the 3-layer analogue of the 2-layer ``W2[i, q] * M1_k[q] * x_k[r]``
Jacobian -- the only change is the dependence of ``A_k`` on the second-layer
mask ``M2_k``.  Iterated 3 times with the masks updated at each iterate, this
gives the same Gauss-Newton inner loop used in the 2-layer case.

Usage::

    python experiments/memristive_pilot/run_demo_3layer.py \
        --n_windows 50 --n_seeds 5 --K 64 --n_hidden_1 16 --n_hidden_2 8

For the same K=64 / n_hidden_1=16 budget, the additional ReLU non-linearity
is expected to (i) lower DRIFTED accuracy and (ii) widen the FAB-vs-weak
gap if the rank-anisotropy mechanism continues to operate on the deeper
forward map.  This is the core W2.2 test.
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

# Re-use the 2-layer functions where possible.
from run_demo import (  # type: ignore[import-not-found]
    make_inference_rpu_config,
    build_analog_tile,
    drift_tile,
    probe_tile,
    PriorSpec,
    build_fab_prior,
    build_weak_prior,
    build_no_prior,
    load_dataset,
)


# ---------------------------------------------------------------------------
# 1. 3-layer MLP and digital pretrain.
# ---------------------------------------------------------------------------
class MLP3(nn.Module):
    def __init__(self, n_in: int = 784, n_hidden_1: int = 16,
                 n_hidden_2: int = 8, n_out: int = 10):
        super().__init__()
        self.fc1 = nn.Linear(n_in, n_hidden_1, bias=False)
        self.fc2 = nn.Linear(n_hidden_1, n_hidden_2, bias=False)
        self.fc3 = nn.Linear(n_hidden_2, n_out, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc3(F.relu(self.fc2(F.relu(self.fc1(x)))))


def pretrain_mlp3(train_loader: DataLoader, device: str, epochs: int = 5,
                  n_hidden_1: int = 16, n_hidden_2: int = 8
                  ) -> tuple[Tensor, Tensor, Tensor]:
    model = MLP3(n_hidden_1=n_hidden_1, n_hidden_2=n_hidden_2).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    for _ in range(epochs):
        for x, y in train_loader:
            x = x.view(x.shape[0], -1).to(device)
            y = y.to(device)
            loss = F.cross_entropy(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return (model.fc1.weight.detach().cpu(),
            model.fc2.weight.detach().cpu(),
            model.fc3.weight.detach().cpu())


# ---------------------------------------------------------------------------
# 2. Iterated closed-form Bayesian update for W1 with two-ReLU forward map.
# ---------------------------------------------------------------------------
def iterated_linear_update_3layer(
    W1_ref: Tensor,
    W1_prior_sigma: Tensor,
    W2: Tensor, W3: Tensor,
    probe_inputs: Tensor,
    probe_outputs: Tensor,
    sigma_y: float,
    n_iters: int = 3,
) -> Tensor:
    """3-layer IEKS update for W1 (W2, W3 frozen)."""
    n_hidden_1, n_in = W1_ref.shape
    n_out = W3.shape[0]
    K = probe_inputs.shape[0]
    sigma_y2 = sigma_y ** 2

    sigma_p = W1_prior_sigma.flatten()
    var_p = sigma_p.pow(2)
    mu = W1_ref.clone()
    y_flat = probe_outputs.reshape(-1)                         # (K*n_out,)

    for _ in range(n_iters):
        # 1. Forward at current iterate to fix both ReLU masks.
        z1 = probe_inputs @ mu.T                               # (K, n_h1)
        M1 = (z1 > 0).float()
        a1 = M1 * z1
        z2 = a1 @ W2.T                                         # (K, n_h2)
        M2 = (z2 > 0).float()
        a2 = M2 * z2
        y_pred = (a2 @ W3.T).reshape(-1)                       # (K*n_out,)

        # 2. Build Jacobian J[k, i, q, r] = A_k[i, q] * M1_k[q] * x_k[r]
        #    A_k[i, q] = (W3 * M2_k) @ W2  ->  shape (n_out, n_h1)
        masked_W3 = W3.unsqueeze(0) * M2.unsqueeze(1)          # (K, n_out, n_h2)
        A = masked_W3 @ W2                                     # (K, n_out, n_h1)
        AM1 = A * M1.unsqueeze(1)                              # (K, n_out, n_h1)
        J_full = AM1.unsqueeze(-1) * probe_inputs.unsqueeze(1).unsqueeze(1)
        J = J_full.reshape(K * n_out, n_hidden_1 * n_in)

        # 3. Woodbury Gaussian update (same form as 2-layer).
        innovation = y_flat - y_pred + (J @ mu.flatten())
        J_var = J * var_p.unsqueeze(0)
        S = J_var @ J.T + sigma_y2 * torch.eye(J.shape[0])
        alpha = torch.linalg.solve(S, innovation - J @ W1_ref.flatten())
        mu_post_flat = W1_ref.flatten() + var_p * (J.T @ alpha)
        mu = mu_post_flat.reshape(n_hidden_1, n_in)

    return mu


# ---------------------------------------------------------------------------
# 3. Evaluators for 3-layer MLP.
# ---------------------------------------------------------------------------
def evaluate_digital_mlp3(W1: Tensor, W2: Tensor, W3: Tensor,
                          x_test: Tensor, y_test: Tensor) -> float:
    a1 = F.relu(x_test @ W1.T)
    a2 = F.relu(a1 @ W2.T)
    pred = (a2 @ W3.T).argmax(dim=-1)
    return float((pred == y_test).float().mean())


def evaluate_analog_mlp3(layer, W2: Tensor, W3: Tensor,
                         x_test: Tensor, y_test: Tensor,
                         batch: int = 1000, device: str = "cpu") -> float:
    """Forward through analog W1 tile + digital W2,W3."""
    correct = total = 0
    with torch.no_grad():
        for i in range(0, x_test.shape[0], batch):
            xb = x_test[i:i + batch].to(device)
            yb = y_test[i:i + batch]
            a1 = F.relu(layer(xb)).cpu()
            a2 = F.relu(a1 @ W2.T)
            logits = a2 @ W3.T
            correct += int((logits.argmax(dim=-1) == yb).sum())
            total += xb.shape[0]
    return correct / total


# ---------------------------------------------------------------------------
# 4. Deployment loop (same structure as 2-layer).
# ---------------------------------------------------------------------------
PROTOCOLS = ("ORACLE", "DRIFTED", "FAB", "WEAK", "NO_PRI")


@dataclass
class WindowResult:
    window: int
    accuracy: dict[str, float]
    rmse_W1: dict[str, float]


def run_one_seed_3layer(
    W1_ref: Tensor, W2: Tensor, W3: Tensor,
    x_test: Tensor, y_test: Tensor,
    n_windows: int, K: int,
    sigma_y: float, delta_t: float,
    device: str, seed: int,
    n_iters: int = 3,
    drift_scale: float = 3.0,
    prog_noise_scale: float = 5.0,
    read_noise_scale: float = 2.0,
) -> list[WindowResult]:
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    drifted_tile = build_analog_tile(W1_ref, device=device,
                                     drift_scale=drift_scale,
                                     prog_noise_scale=prog_noise_scale,
                                     read_noise_scale=read_noise_scale)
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
        z1_probe = probe_tile(drifted_tile, x_probe)            # (K, n_h1)
        a1_probe = F.relu(z1_probe)
        a2_probe = F.relu(a1_probe @ W2.T)                      # (K, n_h2)
        y_full = a2_probe @ W3.T                                # (K, n_out)

        for name in ("FAB", "WEAK", "NO_PRI"):
            W1_est[name] = iterated_linear_update_3layer(
                W1_ref=W1_ref,
                W1_prior_sigma=priors[name].sigma,
                W2=W2, W3=W3,
                probe_inputs=x_probe_cpu,
                probe_outputs=y_full,
                sigma_y=sigma_y,
                n_iters=n_iters,
            )

        W_drift_now, _ = drifted_tile.get_weights()
        W_drift_now = W_drift_now.detach().cpu()

        acc = {"ORACLE": evaluate_digital_mlp3(W1_ref, W2, W3, x_test, y_test)}
        acc["DRIFTED"] = evaluate_analog_mlp3(drifted_tile, W2, W3,
                                              x_test, y_test, device=device)
        for name in ("FAB", "WEAK", "NO_PRI"):
            W_target = W1_ref + (W_drift_now - W1_est[name])
            eval_tile.set_weights(W_target.to(device))
            acc[name] = evaluate_analog_mlp3(eval_tile, W2, W3,
                                             x_test, y_test, device=device)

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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_windows", type=int, default=50)
    parser.add_argument("--n_seeds", type=int, default=5)
    parser.add_argument("--K", type=int, default=64)
    parser.add_argument("--n_hidden_1", type=int, default=16)
    parser.add_argument("--n_hidden_2", type=int, default=8)
    parser.add_argument("--sigma_y", type=float, default=0.04)
    parser.add_argument("--delta_t", type=float, default=1_000_000.0)
    parser.add_argument("--n_iters", type=int, default=3)
    parser.add_argument("--drift_scale", type=float, default=3.0)
    parser.add_argument("--prog_noise_scale", type=float, default=5.0)
    parser.add_argument("--read_noise_scale", type=float, default=2.0)
    parser.add_argument("--out", type=Path,
                        default=Path("outputs/memristive_pilot_p1_3layer"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--dataset", default="mnist", choices=["mnist", "fmnist"])
    parser.add_argument("--device",
                        default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    print(f"[memristive_pilot/3layer] device={args.device} dataset={args.dataset} "
          f"n_seeds={args.n_seeds} n_windows={args.n_windows} K={args.K} "
          f"n_h1={args.n_hidden_1} n_h2={args.n_hidden_2} "
          f"delta_t={args.delta_t}s n_iters={args.n_iters} "
          f"noise=(d={args.drift_scale},p={args.prog_noise_scale},r={args.read_noise_scale})")

    train_loader, x_test, y_test = load_dataset(args.device, args.dataset)
    print("[memristive_pilot/3layer] training digital reference 3-layer MLP ...")
    W1_ref, W2, W3 = pretrain_mlp3(train_loader, device=args.device,
                                    epochs=args.epochs,
                                    n_hidden_1=args.n_hidden_1,
                                    n_hidden_2=args.n_hidden_2)
    digital_acc = evaluate_digital_mlp3(W1_ref, W2, W3, x_test, y_test)
    print(f"[memristive_pilot/3layer] digital reference accuracy = {digital_acc:.4f}")

    all_results: list[dict] = []
    t0 = time.time()
    for seed in range(args.n_seeds):
        traj = run_one_seed_3layer(
            W1_ref=W1_ref, W2=W2, W3=W3,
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
    print(f"[memristive_pilot/3layer] {args.n_seeds} seeds completed in {elapsed:.1f}s")

    out_path = args.out / "trajectories.json"
    payload = {
        "config": {**vars(args), "out": str(args.out), "digital_acc": digital_acc},
        "seeds": all_results,
    }
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2, default=str)
    print(f"[memristive_pilot/3layer] wrote {out_path}")


if __name__ == "__main__":
    main()
