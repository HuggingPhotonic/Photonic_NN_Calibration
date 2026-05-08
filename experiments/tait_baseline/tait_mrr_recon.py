"""Tait MRR-bank image reconstruction baseline (MNIST autoencoder).

Architecture: 784 → hidden (photonic encoder) → ReLU → 784 (photonic decoder).
Both linear layers are MRRWeightBankLinear (Tait broadcast-and-weight). The
decoder output is interpreted as signed voltage; the training target is
target_v = 2 * pixel - 1 ∈ [-1, 1]. Reported pixel RMSE re-maps voltage back
to pixel space via pred_pixel = clamp((out_v + 1) / 2, 0, 1).

This mirrors the classification pretraining (`tait_mrr_mnist.py`) but with
an MSE objective in voltage space and RMSE diagnostics in pixel space —
matching how `experiments/mrr_pilot/run_recon.py` reports recon quality.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from experiments.tait_baseline.tait_mrr_mnist import (  # noqa: E402
    MRRWeightBankLinear,
    PhotonicCoreConfig,
)


class TaitMRRRecon(nn.Module):
    def __init__(self, hidden: int, config: PhotonicCoreConfig, electronic_bias: bool = False) -> None:
        super().__init__()
        self.encoder = MRRWeightBankLinear(28 * 28, hidden, config, bias=electronic_bias)
        self.activation = nn.ReLU()
        self.decoder = MRRWeightBankLinear(hidden, 28 * 28, config, bias=electronic_bias)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        x = image.flatten(start_dim=1).clamp(0.0, 1.0)
        h = self.activation(self.encoder(x)).clamp(0.0, 1.0)
        return self.decoder(h)

    @torch.no_grad()
    def clamp_photonic_parameters_(self) -> None:
        self.encoder.clamp_photonic_parameters_()
        self.decoder.clamp_photonic_parameters_()


def make_loaders(args: argparse.Namespace) -> tuple[DataLoader, DataLoader]:
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.0,), (1.0,))]
    )
    data_dir = Path(args.data_dir)
    train_set = datasets.MNIST(data_dir, train=True, download=True, transform=transform)
    test_set = datasets.MNIST(data_dir, train=False, download=True, transform=transform)

    if args.train_subset > 0:
        train_set = Subset(train_set, range(min(args.train_subset, len(train_set))))
    if args.test_subset > 0:
        test_set = Subset(test_set, range(min(args.test_subset, len(test_set))))

    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=False,
    )
    test_loader = DataLoader(
        test_set, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=False,
    )
    return train_loader, test_loader


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    model.eval()
    total_v_mse = 0.0
    total_pix_sq = 0.0
    n = 0
    with torch.no_grad():
        for image, _ in loader:
            image = image.to(device)
            pix_flat = image.flatten(start_dim=1)
            target_v = pix_flat * 2.0 - 1.0
            out_v = model(image)
            v_mse = (out_v - target_v).pow(2).mean(dim=1)
            pred_pix = ((out_v + 1.0) / 2.0).clamp(0.0, 1.0)
            pix_sq = (pred_pix - pix_flat).pow(2).mean(dim=1)
            total_v_mse += v_mse.sum().item()
            total_pix_sq += pix_sq.sum().item()
            n += image.size(0)
    avg_v_mse = total_v_mse / max(n, 1)
    avg_pix_rmse = math.sqrt(total_pix_sq / max(n, 1))
    return avg_v_mse, avg_pix_rmse


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    device = torch.device(args.device if args.device else "cpu")

    cfg = PhotonicCoreConfig(
        input_power_mw=args.input_power_mw,
        responsivity=args.responsivity,
        insertion_loss_db=args.insertion_loss_db,
        channel_spacing_ghz=args.channel_spacing_ghz,
        ring_linewidth_ghz=args.ring_linewidth_ghz,
        heater_tuning_range_ghz=args.heater_tuning_range_ghz,
        peak_drop_transmission=args.peak_drop_transmission,
        extinction_ratio_db=args.extinction_ratio_db,
        dac_bits=args.dac_bits,
        adc_bits=args.adc_bits,
        adc_full_scale_v=args.adc_full_scale_v,
        tia_gain_v_per_a=args.tia_gain_v_per_a,
        detector_bandwidth_hz=args.detector_bandwidth_hz,
        dark_current_a=args.dark_current_a,
        rin_std=args.rin_std,
        heater_noise_std=args.heater_noise_std,
        fabrication_detuning_std_ghz=args.fabrication_detuning_std_ghz,
        electronics_noise_std_v=args.electronics_noise_std_v,
        thermal_crosstalk=args.thermal_crosstalk,
        ideal=args.ideal,
    )

    model = TaitMRRRecon(hidden=args.hidden, config=cfg, electronic_bias=args.electronic_bias).to(device)
    train_loader, test_loader = make_loaders(args)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    print(f"device={device}")
    print(f"hidden={args.hidden}")
    print(f"photonic_core={cfg}")
    print(model)

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        for image, _ in train_loader:
            image = image.to(device)
            target_v = image.flatten(start_dim=1) * 2.0 - 1.0
            optimizer.zero_grad(set_to_none=True)
            out_v = model(image)
            loss = (out_v - target_v).pow(2).mean()
            loss.backward()
            optimizer.step()
            model.clamp_photonic_parameters_()
            running_loss += loss.item() * image.size(0)
            seen += image.size(0)
        test_v_mse, test_pix_rmse = evaluate(model, test_loader, device)
        print(
            f"epoch={epoch:02d} "
            f"train_v_mse={running_loss / max(seen, 1):.4f} "
            f"test_v_mse={test_v_mse:.4f} "
            f"test_pix_rmse={test_pix_rmse:.4f}",
            flush=True,
        )

    if args.save_path:
        save_path = Path(args.save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"model_state": model.state_dict(), "config": cfg.__dict__, "args": vars(args)},
            save_path,
        )
        print(f"saved={save_path}")


def smoke_test() -> None:
    cfg = PhotonicCoreConfig()
    model = TaitMRRRecon(hidden=64, config=cfg)
    x = torch.rand(4, 1, 28, 28)
    out = model(x)
    assert out.shape == (4, 28 * 28), out.shape
    assert torch.isfinite(out).all()
    target_v = x.flatten(start_dim=1) * 2.0 - 1.0
    loss = (out - target_v).pow(2).mean()
    assert torch.isfinite(loss)
    print(f"smoke_test=ok shape={tuple(out.shape)} loss={loss.item():.4f}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Tait MRR-bank MNIST autoencoder pretraining.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data-dir", default="./data")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--train-subset", type=int, default=0)
    p.add_argument("--test-subset", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--device", default="")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--save-path", default="experiments/tait_baseline/ckpt/tait_mrr_recon.pt")

    p.add_argument("--ideal", action="store_true")
    p.add_argument("--electronic-bias", action="store_true")
    p.add_argument("--input-power-mw", type=float, default=0.2)
    p.add_argument("--responsivity", type=float, default=0.8)
    p.add_argument("--insertion-loss-db", type=float, default=1.0)
    p.add_argument("--channel-spacing-ghz", type=float, default=100.0)
    p.add_argument("--ring-linewidth-ghz", type=float, default=12.5)
    p.add_argument("--heater-tuning-range-ghz", type=float, default=80.0)
    p.add_argument("--peak-drop-transmission", type=float, default=0.9)
    p.add_argument("--extinction-ratio-db", type=float, default=20.0)
    p.add_argument("--dac-bits", type=int, default=9)
    p.add_argument("--adc-bits", type=int, default=10)
    p.add_argument("--adc-full-scale-v", type=float, default=2.0)
    p.add_argument("--tia-gain-v-per-a", type=float, default=1000.0)
    p.add_argument("--detector-bandwidth-hz", type=float, default=10.0e9)
    p.add_argument("--dark-current-a", type=float, default=1.0e-9)
    p.add_argument("--rin-std", type=float, default=0.002)
    p.add_argument("--heater-noise-std", type=float, default=0.001)
    p.add_argument("--fabrication-detuning-std-ghz", type=float, default=3.0)
    p.add_argument("--electronics-noise-std-v", type=float, default=0.002)
    p.add_argument("--thermal-crosstalk", type=float, default=0.01)
    p.add_argument("--smoke-test", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.smoke_test:
        smoke_test()
    else:
        train(args)


if __name__ == "__main__":
    main()
