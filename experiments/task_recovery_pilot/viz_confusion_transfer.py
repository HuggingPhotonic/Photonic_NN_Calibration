"""Confusion-matrix and device-response (|U|²) visualization for §2.3.

Produces two publication-quality figures per run directory:
  1. confusion_matrix.pdf/png — a 3×W panel of 10×10 CMs:
       rows = {Ideal hardware, No correction, Online calibration}
       cols = selected windows (default w ∈ {0, 5, 9})
  2. transfer_function.pdf/png — a 3×W panel of |U(z)|² heatmaps:
       same row / col structure, visualises the 16×16 device response.

Reuses z_ref (ideal), z_uncal (counterfactual), z_cal = z_uncal +
control_cumulative (the actually-deployed post-correction state) from the
seed_*.json records. Nature-style captioning: "Ideal hardware" = z_ref.

Usage:
    python -m experiments.task_recovery_pilot.viz_confusion_transfer \
        --output-dir outputs/task_recovery_hybrid_k46 \
        --ckpt outputs/task_recovery_hybrid_dr/classifier.pt \
        --windows 0 5 9
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.calibrator.clements import build_clements_mesh, clements_unitary
from src.tasks.mnist_classification import (
    HybridClementsClassifier,
    load_mnist_test_val_split,
)


ROW_LABELS = ["Ideal hardware", "No correction", "Online calibration"]
ROW_SHORT = ["oracle", "uncal", "cal"]


def _load_records(output_dir: Path, seed_file: Path | None) -> list[dict]:
    if seed_file is not None:
        return json.loads(seed_file.read_text())
    seeds = sorted(output_dir.glob("seed_*.json"))
    if not seeds:
        raise FileNotFoundError(f"no seed_*.json in {output_dir}")
    return json.loads(seeds[0].read_text())


def _derive_z_triple(rec: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (z_oracle, z_uncal_counterfactual, z_cal_deployed) at this window.

    z_cal_deployed = z_uncal + control_cumulative, i.e. the physical hardware
    state AFTER the controller committed this window's increment.
    """
    z_ref = torch.tensor(rec["z_ref"], dtype=torch.float32)
    z_uncal = torch.tensor(rec["z_uncal"], dtype=torch.float32)
    cc = torch.tensor(rec["control_cumulative"], dtype=torch.float32)
    z_cal = z_uncal + cc
    return z_ref, z_uncal, z_cal


def _load_model(ckpt_path: Path, n_modes: int) -> HybridClementsClassifier:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mesh = build_clements_mesh(n_modes)
    model = HybridClementsClassifier(mesh, n_classes=int(ckpt["n_classes"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def _compute_cm(
    model: HybridClementsClassifier,
    z: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    n_classes: int,
) -> np.ndarray:
    with torch.no_grad():
        logits = model(x, params=z)
        preds = logits.argmax(dim=-1).cpu().numpy()
    targets = y.cpu().numpy()
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t, p in zip(targets, preds):
        cm[int(t), int(p)] += 1
    return cm


def _plot_confusion_grid(
    cms: list[list[np.ndarray]],
    accs: list[list[float]],
    windows: list[int],
    title: str,
    out_base: Path,
) -> None:
    W = len(windows)
    fig, axes = plt.subplots(
        3, W, figsize=(2.4 * W + 1.2, 7.0), constrained_layout=True,
    )
    if W == 1:
        axes = axes.reshape(3, 1)
    vmax = max(cm.max() for row in cms for cm in row)
    for i, row_label in enumerate(ROW_LABELS):
        for j, w in enumerate(windows):
            ax = axes[i, j]
            cm = cms[i][j]
            # Normalise per-row (per-true-class) for visual clarity.
            row_sum = cm.sum(axis=1, keepdims=True).clip(min=1)
            cm_norm = cm / row_sum
            im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0, interpolation="nearest")
            if i == 0:
                ax.set_title(f"w={w}", fontsize=10)
            if j == 0:
                ax.set_ylabel(row_label, fontsize=10)
            ax.set_xticks(range(10))
            ax.set_yticks(range(10))
            ax.tick_params(labelsize=7)
            # Annotate accuracy in corner.
            ax.text(
                0.98, 0.02, f"acc={accs[i][j]:.3f}",
                transform=ax.transAxes, fontsize=8,
                ha="right", va="bottom",
                color="white" if accs[i][j] > 0.5 else "black",
                bbox=dict(facecolor="black" if accs[i][j] > 0.5 else "white",
                          alpha=0.5, pad=1, edgecolor="none"),
            )
    axes[-1, W // 2].set_xlabel("Predicted digit", fontsize=10)
    axes[1, 0].set_ylabel("True digit  /  " + ROW_LABELS[1], fontsize=10)
    # Colorbar on the right.
    fig.colorbar(im, ax=axes, shrink=0.6, label="Row-normalised count",
                 pad=0.02, aspect=30)
    fig.suptitle(title, fontsize=11)
    fig.savefig(out_base.with_suffix(".pdf"))
    fig.savefig(out_base.with_suffix(".png"), dpi=150)
    plt.close(fig)


def _plot_transfer_grid(
    mesh,
    z_triples: list[list[torch.Tensor]],
    windows: list[int],
    title: str,
    out_base: Path,
) -> None:
    W = len(windows)
    fig, axes = plt.subplots(
        3, W, figsize=(2.2 * W + 1.0, 6.6), constrained_layout=True,
    )
    if W == 1:
        axes = axes.reshape(3, 1)
    heatmaps = [[None] * W for _ in range(3)]
    for i in range(3):
        for j in range(W):
            z = z_triples[i][j]
            U = clements_unitary(mesh, z).detach()
            T = (U.abs() ** 2).cpu().numpy()
            heatmaps[i][j] = T
    vmax = max(h.max() for row in heatmaps for h in row)
    for i, row_label in enumerate(ROW_LABELS):
        for j, w in enumerate(windows):
            ax = axes[i, j]
            T = heatmaps[i][j]
            im = ax.imshow(T, cmap="magma", vmin=0.0, vmax=vmax, interpolation="nearest")
            if i == 0:
                ax.set_title(f"w={w}", fontsize=10)
            if j == 0:
                ax.set_ylabel(row_label, fontsize=10)
            ax.set_xticks([0, 7, 15])
            ax.set_yticks([0, 7, 15])
            ax.tick_params(labelsize=7)
    axes[-1, W // 2].set_xlabel("Input port", fontsize=10)
    axes[1, 0].set_ylabel("Output port  /  " + ROW_LABELS[1], fontsize=10)
    fig.colorbar(im, ax=axes, shrink=0.6, label=r"$|U(z)|^2$ per port",
                 pad=0.02, aspect=30)
    fig.suptitle(title, fontsize=11)
    fig.savefig(out_base.with_suffix(".pdf"))
    fig.savefig(out_base.with_suffix(".png"), dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--seed-file", type=Path, default=None,
                    help="Explicit seed_*.json path (overrides glob).")
    ap.add_argument("--ckpt", type=Path,
                    default=Path("outputs/task_recovery_hybrid_dr/classifier.pt"))
    ap.add_argument("--dataset-root", type=Path,
                    default=Path("/Users/fans/code/dataset"))
    ap.add_argument("--windows", type=int, nargs="+", default=[0, 5, 9])
    ap.add_argument("--n-modes", type=int, default=16)
    ap.add_argument("--test-n", type=int, default=2000)
    ap.add_argument("--val-n", type=int, default=500)
    ap.add_argument("--title", type=str, default=None)
    args = ap.parse_args()

    records = _load_records(args.output_dir, args.seed_file)
    n_windows = len(records)
    for w in args.windows:
        if w >= n_windows:
            raise ValueError(f"window {w} not in records (have 0..{n_windows-1})")

    model = _load_model(args.ckpt, args.n_modes)
    n_classes = int(torch.load(args.ckpt, map_location="cpu", weights_only=False)["n_classes"])
    mesh = build_clements_mesh(args.n_modes)

    test, val = load_mnist_test_val_split(
        root=str(args.dataset_root),
        test_n=args.test_n,
        val_n=args.val_n,
    )
    test_x, test_y = test.x, test.y

    # For each selected window gather the 3 z-vectors and 3 CMs.
    cms: list[list[np.ndarray]] = [[], [], []]
    accs: list[list[float]] = [[], [], []]
    z_triples: list[list[torch.Tensor]] = [[], [], []]
    for w in args.windows:
        rec = next(r for r in records if int(r["window"]) == w)
        z_oracle, z_uncal, z_cal = _derive_z_triple(rec)
        for i, z in enumerate([z_oracle, z_uncal, z_cal]):
            cm = _compute_cm(model, z, test_x, test_y, n_classes)
            acc = float(np.trace(cm)) / max(cm.sum(), 1)
            cms[i].append(cm)
            accs[i].append(acc)
            z_triples[i].append(z)

    title = args.title or f"§2.3 closed-loop task state — {args.output_dir.name}"
    _plot_confusion_grid(
        cms, accs, args.windows, title,
        out_base=args.output_dir / "confusion_matrix",
    )
    _plot_transfer_grid(
        mesh, z_triples, args.windows, title,
        out_base=args.output_dir / "transfer_function",
    )
    print(f"wrote {args.output_dir / 'confusion_matrix.pdf'}")
    print(f"wrote {args.output_dir / 'transfer_function.pdf'}")


if __name__ == "__main__":
    main()
