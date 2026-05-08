"""Software baseline 2: residual-MLP output corrector — OFFLINE post-processor.

Mirror the structure of `output_residual_baseline.py` (closed-form ridge) but
replace the closed-form linear corrector with a small residual MLP:

    y_cal = y_drifted + MLP(y_drifted)

trained per window on K paired (drifted, oracle-reference) probe pairs in
10-D logit space. Same drift trajectory as the canonical FAB run (re-uses
z_uncal from the canonical seed_*.json files); identical probe budget K and
identical probe selection (drawn from the val set with seed = seed * 13 + 1)
so the comparison is strictly paired.

Architecture:
    Input:  10-D logits (drifted)
    Hidden: 2 layers, hidden_dim = 8 (kept small to be comparable to ridge's
            110 free params and to remain trainable at K=5)
    Output: 10-D logit residual, added to input → y_cal

This is the second software baseline cited in §2.3 of the manuscript: a
learned (rather than closed-form) output corrector. If FAB still wins at
deployment-realistic K (5, 10), the manuscript claim is strengthened from
"FAB beats closed-form ridge" to "FAB beats both closed-form and learned
output correctors in the data-scarce regime."

Why offline: same as ridge baseline. The drift trajectory (z_uncal at every
window per seed) is identical between canonical FAB and any output-only
post-processor that does not act on z. Re-using the canonical z_uncal makes
this a strict paired comparison vs FAB and vs ridge.

Output: per-seed JSON with schema compatible with run.py's per-window record
plus the K-sweep figure script. Saves to a separate dir per K so canonical
FAB outputs are untouched.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


# ─────────────────────────────────────────────────────────────────────────
# Residual MLP corrector
# ─────────────────────────────────────────────────────────────────────────
class ResidualMLP(nn.Module):
    """y_cal = y_drifted + MLP(y_drifted).

    Initialised so the residual is near-zero at start (last layer weight
    set to small Gaussian, last bias zero) — at zero training steps the
    corrector behaves as identity, matching ridge's (A=I, b=0) starting
    behaviour.
    """

    def __init__(self, dim: int = 10, hidden: int = 8):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, dim)
        # Near-identity start: small last-layer weights, zero bias
        nn.init.normal_(self.fc3.weight, std=1e-3)
        nn.init.zeros_(self.fc3.bias)

    def forward(self, y):
        h = torch.relu(self.fc1(y))
        h = torch.relu(self.fc2(h))
        return y + self.fc3(h)


def fit_nn_corrector(
    y_drifted: torch.Tensor,
    y_pre: torch.Tensor,
    *,
    hidden: int = 8,
    epochs: int = 200,
    lr: float = 1e-3,
    weight_decay: float = 1e-3,
) -> ResidualMLP:
    """Fit ResidualMLP on K paired (y_drifted, y_pre) examples.

    Returns the trained model. Loss = MSE in logit space + L2 weight decay
    (the MLP analogue of ridge's λ regularisation).
    """
    K, D = y_drifted.shape
    assert y_pre.shape == (K, D)
    model = ResidualMLP(dim=D, hidden=hidden)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()
    last_loss = None
    for ep in range(epochs):
        opt.zero_grad()
        pred = model(y_drifted)
        loss = loss_fn(pred, y_pre)
        loss.backward()
        opt.step()
        # Plateau early-stop on training loss (cheap heuristic)
        if last_loss is not None and abs(last_loss - loss.item()) < 1e-7:
            break
        last_loss = loss.item()
    return model


# ─────────────────────────────────────────────────────────────────────────
# Model + data loading (mirror run.py's dispatch — verbatim from ridge baseline)
# ─────────────────────────────────────────────────────────────────────────
def load_model_and_data(canonical_seed_record: dict, config_yaml: Path):
    """Re-instantiate the classifier + load Fashion-MNIST same as run.py."""
    import yaml
    from experiments.task_recovery_pilot.run import _TOPOLOGY_REGISTRY
    from src.tasks.mnist_classification import load_mnist_test_val_split

    cfg = yaml.safe_load(open(config_yaml))
    ckpt_path = REPO / cfg["pretrain_output"]
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    n_modes = int(cfg["mesh"]["n_modes"])
    arch = ckpt["architecture"]
    task_cfg = cfg["task"]
    topo = _TOPOLOGY_REGISTRY[arch]
    mesh = topo["mesh_builder"](n_modes)
    n_classes = int(task_cfg.get("n_classes", 10))
    model = topo["classifier_cls"](mesh, n_classes=n_classes)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    pretrain_seed = int(ckpt["pretrain_seed"])
    dataset_kind = str(task_cfg.get("dataset", "fashion_mnist"))
    test_data, val_data = load_mnist_test_val_split(
        task_cfg["dataset_root"],
        test_n=int(task_cfg["test_n"]),
        val_n=int(task_cfg.get("val_n", 200)),
        seed=pretrain_seed,
        dataset_kind=dataset_kind,
    )
    z_ref = model.ideal_params.detach().clone()
    return model, test_data, val_data, z_ref


# ─────────────────────────────────────────────────────────────────────────
# Per-seed evaluation
# ─────────────────────────────────────────────────────────────────────────
def process_seed(canonical_path: Path, config_yaml: Path, out_path: Path,
                 n_probes: int, hidden: int, epochs: int, lr: float,
                 weight_decay: float):
    canonical = json.loads(canonical_path.read_text())
    if not isinstance(canonical, list):
        raise ValueError(f"unexpected schema in {canonical_path}")
    n_windows = len(canonical)
    if n_windows == 0:
        raise ValueError(f"empty record in {canonical_path}")

    model, test_data, val_data, z_ref = load_model_and_data(canonical[0], config_yaml)

    # Sanity: z_ref agreement
    z_ref_canonical = torch.tensor(canonical[0]["z_ref"], dtype=z_ref.dtype)
    if not torch.allclose(z_ref, z_ref_canonical, atol=1e-5):
        print(f"  [warn] z_ref differs by {torch.linalg.norm(z_ref - z_ref_canonical).item():.4e}; using canonical")
        z_ref = z_ref_canonical

    seed = int(canonical[0]["seed"])
    rng = np.random.default_rng(seed * 13 + 1)
    probe_idx = rng.choice(len(val_data), size=n_probes, replace=False)
    probe_x = val_data.x[probe_idx]

    with torch.no_grad():
        y_probe_pre = model(probe_x, params=z_ref)

    records = []
    for w_idx, c_rec in enumerate(canonical):
        z_uncal = torch.tensor(c_rec["z_uncal"], dtype=z_ref.dtype)
        with torch.no_grad():
            y_probe_drifted = model(probe_x, params=z_uncal)
            logits_oracle = model(test_data.x, params=z_ref)
            logits_drifted = model(test_data.x, params=z_uncal)

        # Fit residual MLP per window on K paired probe pairs
        nn_model = fit_nn_corrector(
            y_probe_drifted, y_probe_pre,
            hidden=hidden, epochs=epochs, lr=lr, weight_decay=weight_decay,
        )
        nn_model.eval()
        with torch.no_grad():
            logits_corrected = nn_model(logits_drifted)

        acc_oracle = float((logits_oracle.argmax(-1) == test_data.y).float().mean())
        acc_uncal = float((logits_drifted.argmax(-1) == test_data.y).float().mean())
        acc_cal = float((logits_corrected.argmax(-1) == test_data.y).float().mean())
        denom = acc_oracle - acc_uncal
        recovery = float((acc_cal - acc_uncal) / denom) if abs(denom) > 1e-6 else float("nan")

        rec = {
            "window": int(c_rec["window"]),
            "seed": seed,
            "K": 1,
            "acc_oracle": acc_oracle,
            "acc_uncal": acc_uncal,
            "acc_cal": acc_cal,
            "recovery_ratio": recovery,
            "rms_residual": float(torch.linalg.norm(z_uncal - z_ref).item() / np.sqrt(z_ref.numel())),
            "z_ref": z_ref.tolist(),
            "z_uncal": z_uncal.tolist(),
            "z_true": z_uncal.tolist(),
            "z_cal": z_uncal.tolist(),
            "controller": "nn_residual_corrector",
            "nn_hidden": int(hidden),
            "nn_epochs": int(epochs),
            "nn_lr": float(lr),
            "nn_weight_decay": float(weight_decay),
            "n_probes": int(n_probes),
            "transition": "brownian",
            "mode": "nn_residual_corrector",
            "drift_mode": c_rec.get("drift_mode", "brownian"),
            "cal_applied": True,
            "cal_cadence_K": 1,
            "converged": True,
            "steps": 0,
            "control_cumulative": [0.0] * z_ref.numel(),
            "control_cumulative_rms": 0.0,
            "control_increment_rms": 0.0,
            "gain_star": 0.0,
            "safety_floor_used": False,
            "posterior_mean": None,
            "posterior_std": None,
            "posterior_std_raw": None,
            "fid_cal": None,
            "fid_uncal": None,
        }
        records.append(rec)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(records, indent=2))
    return records


# ─────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--canonical-dir", type=Path, required=True,
                   help="Directory containing canonical FAB seed_*.json files. "
                   "Drift trajectories are read from these (z_uncal per window).")
    p.add_argument("--config", type=Path, required=True,
                   help="The same yaml config used by the canonical FAB run.")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--n-probes", type=int, default=46,
                   help="Probe budget per window. Default 46 = anchor_46 size.")
    p.add_argument("--hidden", type=int, default=8,
                   help="MLP hidden dim. Default 8 keeps params comparable to ridge's 110.")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--seed-glob", type=str, default="seed_*.json",
                   help="Glob pattern under canonical-dir for seed files.")
    args = p.parse_args()

    canonical_files = sorted(args.canonical_dir.glob(args.seed_glob))
    if not canonical_files:
        print(f"No files matching {args.canonical_dir / args.seed_glob}", file=sys.stderr)
        sys.exit(1)

    print(f"Found {len(canonical_files)} canonical seed files")
    print(f"K_probes={args.n_probes}  hidden={args.hidden}  epochs={args.epochs}  "
          f"lr={args.lr}  weight_decay={args.weight_decay}")

    all_summary = []
    for f in canonical_files:
        seed_id = f.stem
        out_path = args.out_dir / f"{seed_id}.json"
        if out_path.exists():
            try:
                d = json.loads(out_path.read_text())
                if isinstance(d, list) and len(d) >= 50:
                    print(f"  [{seed_id}] already done — skipping")
                    all_summary.append(d)
                    continue
            except Exception:
                pass

        t0 = time.time()
        print(f"  [{seed_id}] starting...")
        records = process_seed(f, args.config, out_path,
                               args.n_probes, args.hidden, args.epochs,
                               args.lr, args.weight_decay)
        elapsed = time.time() - t0
        terminal = records[-1]
        print(f"  [{seed_id}] done in {elapsed:.1f}s  "
              f"acc_cal[w=49]={terminal['acc_cal']:.3f} "
              f"vs uncal={terminal['acc_uncal']:.3f} "
              f"vs oracle={terminal['acc_oracle']:.3f}  "
              f"recov={terminal['recovery_ratio']:+.3f}")
        all_summary.append(records)

    print(f"\nWrote {len(all_summary)} per-seed files to {args.out_dir}/")


if __name__ == "__main__":
    main()
