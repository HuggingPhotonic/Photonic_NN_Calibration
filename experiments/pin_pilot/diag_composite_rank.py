"""Composite channel Fisher-rank gain diagnostic (step N).

Question: does adding a structured probe channel to the PIN task-aware
CE likelihood lift the Fisher rank of the combined likelihood at z_ref?

PCNN's composite helps because `pcnn_bank_weight_vector` is a 1:1 z→w map
with diagonal Jacobian. PIN's analog is feeding structured probes through
`pin_flat_forward`, which mixes all z via the MZI mesh. We test whether
the COMBINED Jacobian rank exceeds the labels-only rank.

Output: rank_90, rank_99, cond for (J_label), (J_probe), (concat).
Decision gate:
  * rank_gain < 10%  →  composite NOT worth implementing, fall back to (E)
  * rank_gain > 30%  →  implement (O) PIN composite
  * 10–30%           →  marginal; decide based on prior

Usage:
  PYTHONPATH=. python -u -m experiments.pin_pilot.diag_composite_rank \
    --output-dir experiments/pin_pilot/artifacts/diag_composite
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
from torch.utils.data import Dataset
from torchvision import transforms


# -- import path matches smoke_10w_cal.py -----------------------------------
PAPER_ROOT = Path(
    "/Users/fans/code/Photonic neural network deployment reliability/"
    "baseline_architectures/pin_source_code/mnist_recognition"
)
MNIST_ROOT = PAPER_ROOT / "data_mnist" / "MNIST" / "raw"
CKPT_PATH = PAPER_ROOT / "ckpt_4" / "2_nl_layer.pt"
COEFF_PATH = Path(__file__).resolve().parents[2] / "data" / "pin" / "coefficient.mat"

WORKTREE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKTREE_ROOT))

from src.calibrator.pin_hybrid import (  # noqa: E402
    PaperDevicePINChipConfig,
    PaperPINMNIST4,
    pin_flat_forward,
    pin_pack_params,
)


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
    x1 = x[:, :, 0:2, 0:2]
    x2 = x[:, :, 0:2, 2:4]
    x3 = x[:, :, 2:4, 0:2]
    x4 = x[:, :, 2:4, 2:4]
    return torch.cat([x1, x2, x3, x4], dim=1).flatten(2)


def _materialise(dataset: FourClassMNIST) -> tuple[torch.Tensor, torch.Tensor]:
    xs, ys = [], []
    for i in range(len(dataset)):
        img, y = dataset[i]
        xs.append(img)
        ys.append(int(y))
    x_raw = torch.stack(xs)
    y = torch.tensor(ys, dtype=torch.long)
    x = data_process(x_raw).to(torch.complex128)
    return x, y


def compute_logit_jacobian(
    model: torch.nn.Module,
    z_lin: torch.Tensor,
    x_batch: torch.Tensor,
    spec,
) -> torch.Tensor:
    """Return Jacobian d logits / dz at z_lin, shape (B*C, n_total).

    logits has shape (B, C=4). We stack across B and C.
    """
    from torch.autograd.functional import jacobian

    def fn(z: torch.Tensor) -> torch.Tensor:
        logits = pin_flat_forward(model, z, x_batch, spec)
        return logits.reshape(-1)  # (B*C,)

    J = jacobian(fn, z_lin, create_graph=False, strict=False)
    return J.detach()


def rank_at_energy(singular_values: torch.Tensor, tau: float) -> int:
    s2 = singular_values.pow(2)
    total = float(s2.sum().item())
    if total <= 0.0:
        return 0
    cum = torch.cumsum(s2, dim=0) / total
    return int((cum < tau).sum().item()) + 1


def summarize(J: torch.Tensor, label: str) -> dict:
    # SVD in double
    Jd = J.to(torch.float64)
    # For large Jacobians, use gesdd via torch.linalg.svdvals
    s = torch.linalg.svdvals(Jd)
    out = {
        "label": label,
        "shape": list(J.shape),
        "rank_90": int(rank_at_energy(s, 0.90)),
        "rank_99": int(rank_at_energy(s, 0.99)),
        "s_max": float(s[0].item()),
        "s_min_nonzero": float(s[s > 1e-12].min().item()) if (s > 1e-12).any() else 0.0,
        "cond_top99": float(
            (s[0] / max(s[rank_at_energy(s, 0.99) - 1], torch.tensor(1e-30))).item()
        ),
        "num_nonzero_1e-8": int((s > 1e-8).sum().item()),
    }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--val-n", type=int, default=64,
                        help="Val batch size for J_label. Full MNIST val is overkill at rank level.")
    parser.add_argument("--probe-n", type=int, default=64,
                        help="Size of the structured probe batch for J_probe.")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)

    # Load model (matches smoke_10w_cal.py convention).
    if not CKPT_PATH.exists():
        raise SystemExit(f"Checkpoint not found: {CKPT_PATH}")
    if not COEFF_PATH.exists():
        raise SystemExit(f"coefficient.mat not found: {COEFF_PATH}")
    cfg = PaperDevicePINChipConfig(coeff_path=str(COEFF_PATH))
    model = PaperPINMNIST4(num_layer=2, nl_bool=True, cfg=cfg, real_dtype=torch.float64)
    model.load_paper_checkpoint(CKPT_PATH, strict=True)
    model.eval().double()
    z_ref, spec = pin_pack_params(model)
    z_ref = z_ref.to(torch.float64).detach()
    n_total = spec.n_total
    print(f"PIN spec: n_mzi={spec.n_mzi_total}, n_mrr={spec.n_mrr}, n_total={n_total}")
    print(f"z_ref loaded, |z_ref|_2 = {z_ref.norm().item():.4f}")

    # --- val batch (J_label channel) ---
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
    val_idx = torch.randperm(x_all.shape[0])[: args.val_n]
    val_x = x_all[val_idx]
    val_y = y_all[val_idx]
    print(f"val_x shape: {list(val_x.shape)}  val_y: {val_y.shape[0]} samples")

    # --- probe batch (J_probe channel) ---
    # Structured probes: a batch of orthogonal 4x4 complex inputs built from
    # random unitary columns. Matches "add a 2nd independent observation
    # channel" semantics at the hardware level (without actually claiming
    # this is Milanizadeh-style mesh taps — those would be a DIFFERENT channel).
    #
    # 4×4 flat complex probes, L2-normalised per-sample so intensity scale is
    # consistent with MNIST post-process.
    probe_raw = torch.randn(args.probe_n, 4, 4, dtype=torch.complex128)
    # Normalise each (4,4) probe to have unit Frobenius norm, rescale to
    # match typical val_x scale.
    val_norm = float(val_x.reshape(val_x.shape[0], -1).abs().pow(2).sum(-1).sqrt().mean().item())
    probe_norms = probe_raw.reshape(args.probe_n, -1).abs().pow(2).sum(-1).sqrt()
    probe_x = probe_raw * (val_norm / probe_norms.reshape(-1, 1, 1))
    print(f"probe_x shape: {list(probe_x.shape)}  scaled to val_x mean L2 = {val_norm:.4f}")

    # --- compute Jacobians ---
    print("\nComputing J_label at z_ref ...", flush=True)
    J_label = compute_logit_jacobian(model, z_ref, val_x, spec)
    print(f"  J_label shape = {list(J_label.shape)}")

    print("Computing J_probe at z_ref ...", flush=True)
    J_probe = compute_logit_jacobian(model, z_ref, probe_x, spec)
    print(f"  J_probe shape = {list(J_probe.shape)}")

    # --- per-channel ranks ---
    print("\nPer-channel SVD ...", flush=True)
    summary_lab = summarize(J_label, "J_label (val_x CE logits)")
    summary_prb = summarize(J_probe, "J_probe (structured probe logits)")

    # --- combined rank ---
    print("Computing combined rank ...", flush=True)
    J_both = torch.cat([J_label, J_probe], dim=0)
    summary_both = summarize(J_both, "J_combined (label + probe)")

    # --- rank gain metrics ---
    gain_abs_90 = summary_both["rank_90"] - summary_lab["rank_90"]
    gain_abs_99 = summary_both["rank_99"] - summary_lab["rank_99"]
    gain_rel_90 = gain_abs_90 / max(summary_lab["rank_90"], 1)
    gain_rel_99 = gain_abs_99 / max(summary_lab["rank_99"], 1)

    results = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "n_total": int(n_total),
        "val_n": int(args.val_n),
        "probe_n": int(args.probe_n),
        "seed": int(args.seed),
        "J_label": summary_lab,
        "J_probe": summary_prb,
        "J_combined": summary_both,
        "rank_gain": {
            "abs_90": int(gain_abs_90),
            "abs_99": int(gain_abs_99),
            "rel_90": float(gain_rel_90),
            "rel_99": float(gain_rel_99),
        },
    }

    out_path = args.output_dir / "diag_composite_rank.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    # --- pretty-print ---
    print(
        "\nchannel                      | shape          | rank_90 | rank_99 | cond(99) | num_nonzero"
    )
    for s in (summary_lab, summary_prb, summary_both):
        print(
            f"  {s['label']:<28} | {str(s['shape']):<14} | {s['rank_90']:>7} | {s['rank_99']:>7} | "
            f"{s['cond_top99']:>8.2e} | {s['num_nonzero_1e-8']:>11}"
        )
    print(
        f"\nRank gain from adding probe channel:\n"
        f"  at 90% energy: +{gain_abs_90} dims  (+{100*gain_rel_90:.1f}%)\n"
        f"  at 99% energy: +{gain_abs_99} dims  (+{100*gain_rel_99:.1f}%)\n"
    )
    print(f"Decision gate:")
    if gain_rel_90 < 0.10:
        print("  → rank_gain < 10%  |  composite NOT worth implementing — fall back to (E)")
    elif gain_rel_90 > 0.30:
        print("  → rank_gain > 30%  |  IMPLEMENT (O) PIN composite")
    else:
        print(f"  → rank_gain = {100*gain_rel_90:.1f}%  |  marginal; decide on prior")
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
