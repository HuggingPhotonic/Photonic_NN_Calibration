"""Sprint 2 — port adaptive-probes feature to Nandi run.py.

Adds the per-window probe-pool selection feature so r=0.92 baseline
matches §2.4 canonical setup. Self-contained patch script:
  - Idempotent (sentinel detection skips on re-run)
  - 6 anchored substitutions to run.py
  - Requires src/probes/ dir already deployed separately

References:
  - paper §2.4 Bayes-vs-MAP ablation (job 31810): r=0.90 with adaptive
  - local 1542-line run.py for canonical logic

Usage:
  python experiments/clements_pilot/sprint2/patch_adaptive_probes.py [--dry-run]
"""
from __future__ import annotations
import argparse
from pathlib import Path

SENTINEL = "_compute_task_basis"

# 1. Add `import torch.nn.functional as F` after `import torch`.
PATCH_IMPORT = {
    "name": "import-functional",
    "old": "import torch\n",
    "new": "import torch\nimport torch.nn.functional as F\n",
}

# 2. Insert _compute_task_basis function after sample_control_trajectory.
TASK_BASIS_FUNCTION = '''def _compute_task_basis(
    model,
    val_data,
    z_lin,
    *,
    n_samples: int,
    tau: float,
):
    """Compute P_T(z_lin) from gradient covariance G_T = E[∇L ∇L^⊤].

    Top-k eigenvectors are taken so cumulative energy >= tau. Returns
    (P_T, info) where P_T is (n_params, k_task) orthonormal columns.
    Required for adaptive probe selection.
    """
    xs = val_data.x[:n_samples]
    ys = val_data.y[:n_samples]
    n_params = int(z_lin.numel())
    G = torch.zeros(n_params, n_params, dtype=torch.float64)
    for j in range(xs.size(0)):
        z = z_lin.detach().clone().to(torch.float32).requires_grad_(True)
        logits = model(xs[j : j + 1], params=z)
        loss = F.cross_entropy(logits, ys[j : j + 1])
        (g,) = torch.autograd.grad(loss, z)
        g64 = g.detach().to(torch.float64).view(-1, 1)
        G += g64 @ g64.T
    G = G / max(int(xs.size(0)), 1)
    eigvals, eigvecs = torch.linalg.eigh(G)
    order = torch.argsort(eigvals, descending=True)
    eigvals_desc = eigvals[order].clamp_min(0.0)
    eigvecs_desc = eigvecs[:, order]
    total = float(eigvals_desc.sum().item())
    if total <= 0.0:
        k = 1
    else:
        cum = torch.cumsum(eigvals_desc, dim=0) / total
        k = int((cum < tau).sum().item()) + 1
    k = max(k, 1)
    P_T = eigvecs_desc[:, :k].contiguous()
    info = {
        "k_task": int(k),
        "eig_top": eigvals_desc[: min(k, 8)].to(torch.float32).tolist(),
        "total_energy": total,
    }
    return P_T, info


'''

PATCH_TASK_BASIS = {
    "name": "task-basis-fn",
    "old": "def sample_control_trajectory(\n",
    "new": TASK_BASIS_FUNCTION + "def sample_control_trajectory(\n",
}

# 3. Add 6 CLI flags before `args = parser.parse_args()`.
ADAPTIVE_FLAGS = '''    parser.add_argument(
        "--adaptive-probes",
        action="store_true",
        help="Enable per-window adaptive probe selection from a pool.",
    )
    parser.add_argument(
        "--probe-pool-size",
        type=int, default=500,
        help="Random probe pool size; only used with --adaptive-probes.",
    )
    parser.add_argument(
        "--probe-selector",
        choices=("greedy", "svd"), default="greedy",
        help="Pool-to-bank selector: greedy QR (default) or SVD.",
    )
    parser.add_argument(
        "--probe-pool-seed",
        type=int, default=1234,
        help="Seed for the random probe pool. Independent of per-seed RNG.",
    )
    parser.add_argument(
        "--adaptive-probes-n-val",
        type=int, default=200,
        help="Val samples used to estimate P_T(z_hat_proxy) each window.",
    )
    parser.add_argument(
        "--adaptive-probes-tau",
        type=float, default=0.95,
        help="Cumulative-energy threshold for k_task in P_T construction.",
    )
'''

PATCH_FLAGS = {
    "name": "argparse-adaptive-flags",
    "old": "    args = parser.parse_args()\n",
    "new": ADAPTIVE_FLAGS + "    args = parser.parse_args()\n",
}

# 4. Add probe_pool init right after input_field is set up.
PROBE_POOL_INIT = '''    if args.adaptive_probes:
        from src.probes import build_probe_pool, select_probes
        probe_pool = build_probe_pool(
            n_modes,
            int(args.probe_pool_size),
            seed=int(args.probe_pool_seed),
        )
        probe_n_select = int(input_field.shape[1])
        print(
            f"adaptive probes ON: pool_size={probe_pool.shape[1]}  "
            f"n_select={probe_n_select}  selector={args.probe_selector}  "
            f"pool_seed={int(args.probe_pool_seed)}"
        )
    else:
        probe_pool = None
        probe_n_select = None
'''

PATCH_POOL_INIT = {
    "name": "probe-pool-init",
    "old": (
        "    input_field = build_input_field(n_modes, probe_bank)\n"
        "    print(f\"probe_bank={probe_bank}  n_probes={input_field.shape[1]}\")\n"
    ),
    "new": (
        "    input_field = build_input_field(n_modes, probe_bank)\n"
        "    print(f\"probe_bank={probe_bank}  n_probes={input_field.shape[1]}\")\n"
        + PROBE_POOL_INIT
    ),
}

# 5. Insert per-window adaptive probe selection BEFORE I_clean computation.
PER_WINDOW_ADAPTIVE = '''                    # Sprint 2 — per-window adaptive probe selection.
                    input_field_window = input_field
                    if args.adaptive_probes and probe_pool is not None:
                        z_hat_proxy = z_ref.detach().clone() if w == 0 else relay_mean.detach().clone()
                        P_T_probe, _PT_info = _compute_task_basis(
                            model, val_data, z_hat_proxy,
                            n_samples=int(args.adaptive_probes_n_val),
                            tau=float(args.adaptive_probes_tau),
                        )
                        sel_fields, _sel_idx, _sel_info = select_probes(
                            probe_pool, z_hat_proxy, mesh, P_T_probe,
                            n_select=int(probe_n_select),
                            method=str(args.probe_selector),
                            unitary_fn=clements_unitary,
                        )
                        input_field_window = sel_fields.to(torch.complex64)
                    '''

PATCH_PER_WINDOW = {
    "name": "per-window-adaptive",
    "old": (
        "                if cal_this_window:\n"
        "                    # Generate the probe observation (identity basis → full |U|²).\n"
        "                    I_clean = intensity_from_unitary(U_true, input_field)\n"
    ),
    "new": (
        "                if cal_this_window:\n"
        + PER_WINDOW_ADAPTIVE + "\n"
        "                    # Generate the probe observation (identity basis → full |U|²).\n"
        "                    I_clean = intensity_from_unitary(U_true, input_field_window)\n"
    ),
}

# 6. Update calibrator init to use input_field_window.
PATCH_CAL_INPUT = {
    "name": "calibrator-input-field",
    "old": (
        "                    cal = ClementsCalibrator(\n"
        "                        mesh=mesh,\n"
        "                        input_field=input_field,\n"
    ),
    "new": (
        "                    cal = ClementsCalibrator(\n"
        "                        mesh=mesh,\n"
        "                        input_field=input_field_window,\n"
    ),
}

PATCHES = [
    PATCH_IMPORT,
    PATCH_TASK_BASIS,
    PATCH_FLAGS,
    PATCH_POOL_INIT,
    PATCH_PER_WINDOW,
    PATCH_CAL_INPUT,
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=Path,
                    default=Path("experiments/task_recovery_pilot/run.py"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    text = args.target.read_text()
    if SENTINEL in text:
        print(f"[OK] adaptive-probes patches already present in {args.target}.")
        return

    n = 0
    for p in PATCHES:
        if p["old"] not in text:
            raise RuntimeError(f"patch {p['name']!r}: anchor not found.")
        if text.count(p["old"]) > 1:
            raise RuntimeError(
                f"patch {p['name']!r}: anchor matched {text.count(p['old'])}x; ambiguous."
            )
        text = text.replace(p["old"], p["new"], 1)
        n += 1
        print(f"  [{n}/{len(PATCHES)}] applied: {p['name']}")

    if args.dry_run:
        print("[DRY-RUN] no write performed.")
        return
    args.target.write_text(text)
    print(f"[DONE] wrote {args.target}; {n} patches applied.")


if __name__ == "__main__":
    main()
