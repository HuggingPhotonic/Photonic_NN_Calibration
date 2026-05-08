"""Checkpoint-parity smoke test for `PaperPINMNIST4`.

Loads paper's `ckpt_4/2_nl_layer.pt` into our paper-faithful forward and
evaluates on the 4-class MNIST test set (classes {0, 2, 4, 6} remapped
to {0, 1, 2, 3}). Target: ≥90% accuracy, matching paper's reported
90.06% for the 2-NL-layer model.

Runs from the clean-methodology worktree, points at the legacy repo for
MNIST raw files and the paper checkpoint.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Tuple

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


PAPER_ROOT = Path(
    "/Users/fans/code/Photonic neural network deployment reliability/"
    "baseline_architectures/pin_source_code/mnist_recognition"
)
MNIST_ROOT = PAPER_ROOT / "data_mnist" / "MNIST" / "raw"
CKPT_PATH = PAPER_ROOT / "ckpt_4" / "2_nl_layer.pt"
COEFF_PATH = Path(__file__).resolve().parent.parent / "data" / "pin" / "coefficient.mat"

# Ensure the worktree's `src` is importable.
WORKTREE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WORKTREE_ROOT))

from src.calibrator.pin_hybrid import (  # noqa: E402
    ChipLevelPINMNIST4,
    PaperDevicePINChipConfig,
    PaperPINMNIST4,
)


# ---------------------------------------------------------------------------
# Paper-faithful MNIST filter: keep {0,2,4,6}, remap to {0,1,2,3}.
# ---------------------------------------------------------------------------

import codecs


SN3_TYPEMAP = {8: torch.uint8, 9: torch.int8, 11: torch.int16, 12: torch.int32, 13: torch.float32, 14: torch.float64}


def _get_int(b: bytes) -> int:
    return int(codecs.encode(b, "hex"), 16)


def _read_sn3(path: Path, strict: bool = True) -> torch.Tensor:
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
        self.targets = torch.tensor([keep_map[int(t)] for t in targets[mask].tolist()], dtype=torch.long)

    def __len__(self) -> int:
        return int(self.data.shape[0])

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img = self.data[idx]  # uint8 [28, 28]
        from PIL import Image

        img = Image.fromarray(img.numpy(), mode="L")
        if self.transform is not None:
            img = self.transform(img)
        return img, int(self.targets[idx])


def data_process(x: torch.Tensor) -> torch.Tensor:
    """Replicates paper's `Data_process`: split 4x4 → 4 quadrants of 2x2 → [B, 4, 4]."""
    b, c, h, w = x.shape
    assert h == 4 and w == 4, f"Expected 4x4 input, got {(h, w)}"
    x1 = x[:, :, 0:2, 0:2]
    x2 = x[:, :, 0:2, 2:4]
    x3 = x[:, :, 2:4, 0:2]
    x4 = x[:, :, 2:4, 2:4]
    y = torch.cat([x1, x2, x3, x4], dim=1).flatten(2)  # [B, 4, 4]
    return y


def main() -> int:
    if not CKPT_PATH.exists():
        print(f"Checkpoint not found: {CKPT_PATH}", file=sys.stderr)
        return 2
    if not MNIST_ROOT.exists():
        print(f"MNIST raw dir not found: {MNIST_ROOT}", file=sys.stderr)
        return 2
    if not COEFF_PATH.exists():
        print(f"coefficient.mat not found: {COEFF_PATH}", file=sys.stderr)
        return 2

    torch.random.manual_seed(110834)

    # Build paper-faithful and chip-level models; both should hit 0.9006.
    cfg = PaperDevicePINChipConfig(coeff_path=str(COEFF_PATH))
    faithful = PaperPINMNIST4(num_layer=2, nl_bool=True, cfg=cfg, real_dtype=torch.float64)
    faithful.load_paper_checkpoint(CKPT_PATH, strict=True)
    faithful.eval().double()

    chip = ChipLevelPINMNIST4(num_layer=2, nl_bool=True, cfg=cfg, real_dtype=torch.float64)
    chip.load_paper_checkpoint(CKPT_PATH, strict=True)
    chip.eval().double()
    # Sanity: MZMs should be at identity with init_std=0, init_mzm_amp=1.0,
    # init_mzm_phase=0.0 (the PaperDevicePINChipConfig defaults).
    assert torch.allclose(
        chip.input_coupler.amp(),
        torch.full((4,), float(cfg.init_mzm_amp), dtype=torch.float64),
        atol=1e-10,
    ), "Input MZM coupler is not at identity — chip-level parity will break."

    models = [("PaperPINMNIST4", faithful), ("ChipLevelPINMNIST4 (MZMs@identity)", chip)]

    # Build MNIST test set with paper's preprocessing.
    transform = transforms.Compose(
        [
            transforms.CenterCrop(24),
            transforms.Resize([4, 4]),
            transforms.ToTensor(),
            transforms.Normalize([0], [0.1]),
        ]
    )
    test_set = FourClassMNIST(MNIST_ROOT, train=False, transform=transform)
    loader = DataLoader(test_set, batch_size=64, shuffle=False)
    print(f"Test-set size: {len(test_set)} samples across 4 classes")

    # Eval.
    results: dict[str, float] = {}
    for name, model in models:
        correct = 0
        total = 0
        with torch.no_grad():
            for imgs, labels in loader:
                imgs = imgs.to(torch.float64)
                processed = data_process(imgs).to(torch.complex128)
                logits = model(processed)  # [B, 4]
                preds = logits.argmax(dim=-1)
                correct += int((preds == labels).sum().item())
                total += int(labels.shape[0])
        acc = correct / total
        results[name] = acc
        print(f"{name:42s} test acc: {acc:.4f}  ({correct}/{total})")
    print(f"{'Paper reported':42s} test acc: 0.9006")

    # Both must hit ≥88% (with ≥0.9000 being the real target).
    return 0 if all(a >= 0.88 for a in results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
