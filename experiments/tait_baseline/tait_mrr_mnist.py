"""MNIST classifier with a broadcast-and-weight microring-resonator weight-bank core.

Faithful Tait broadcast-and-weight reference, kept structurally identical to the
upstream `mrr_bank_mnist.py` from `Documents/Codex/2026-04-25/...` so that this
file can serve as a ground-truth canonical baseline against the in-house
`src/calibrator/mrr_bank.py`.

The single deviation from upstream: `MRRWeightBankLinear.forward` accepts
`heater_code_pos` / `heater_code_neg` keyword overrides so a Bayesian
calibration latent z = code can be plugged into the same forward without
mutating `nn.Parameter` state. This is the only hook needed for Stage-0
calibration.

References:
- Tait et al., JLT 2014, DOI 10.1109/JLT.2014.2345652
- Tait et al., JSTQE 2016, DOI 10.1109/JSTQE.2016.2573583
- Tait et al., Sci. Rep. 2017, DOI 10.1038/s41598-017-07754-z
- Tait et al., Optica 2022, DOI 10.1364/OPTICA.446100
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


@dataclass(frozen=True)
class PhotonicCoreConfig:
    """Hardware-level knobs for the MRR weight-bank matrix operator."""

    input_power_mw: float = 0.2
    responsivity: float = 0.8
    insertion_loss_db: float = 1.0
    channel_spacing_ghz: float = 100.0
    ring_linewidth_ghz: float = 12.5
    heater_tuning_range_ghz: float = 80.0
    peak_drop_transmission: float = 0.9
    extinction_ratio_db: float = 20.0
    dac_bits: int = 9
    adc_bits: int = 10
    adc_full_scale_v: float = 2.0
    tia_gain_v_per_a: float = 1000.0
    detector_bandwidth_hz: float = 10.0e9
    dark_current_a: float = 1.0e-9
    rin_std: float = 0.002
    heater_noise_std: float = 0.001
    fabrication_detuning_std_ghz: float = 3.0
    electronics_noise_std_v: float = 0.002
    thermal_crosstalk: float = 0.01
    ideal: bool = False


def quantize_ste(x: torch.Tensor, bits: int) -> torch.Tensor:
    """Uniform [0, 1] quantization with a straight-through estimator."""
    if bits <= 0:
        return x
    levels = (1 << bits) - 1
    x_quantized = torch.round(x.clamp(0.0, 1.0) * levels) / levels
    return x + (x_quantized - x).detach()


def quantize_signed_ste(x: torch.Tensor, bits: int, full_scale: float) -> torch.Tensor:
    """Uniform signed quantization with a straight-through estimator."""
    if bits <= 0:
        return x
    levels = (1 << bits) - 1
    normalized = ((x.clamp(-full_scale, full_scale) + full_scale) / (2.0 * full_scale)).clamp(0.0, 1.0)
    quantized = torch.round(normalized * levels) / levels
    restored = quantized * (2.0 * full_scale) - full_scale
    return x + (restored - x).detach()


class MRRWeightBankLinear(nn.Module):
    """Broadcast-and-weight MRR-bank linear layer with optional code override.

    Default forward uses the trainable `heater_code_pos` / `heater_code_neg`
    parameters. Passing `heater_code_pos=` and/or `heater_code_neg=` substitutes
    the supplied tensors (same shape as the parameters) without modifying the
    nn.Parameter state — required for Bayesian calibration that treats code as
    a latent z to be inferred per drift window.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        config: PhotonicCoreConfig,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.config = config

        limit = 1.0 / math.sqrt(in_features)
        signed_seed = torch.empty(out_features, in_features)
        nn.init.uniform_(signed_seed, -limit, limit)

        self.heater_code_pos = nn.Parameter(self._transmission_seed_to_heater_code(torch.relu(signed_seed)))
        self.heater_code_neg = nn.Parameter(self._transmission_seed_to_heater_code(torch.relu(-signed_seed)))

        self.register_buffer(
            "fabrication_detuning_pos_ghz",
            torch.randn(out_features, in_features) * config.fabrication_detuning_std_ghz,
        )
        self.register_buffer(
            "fabrication_detuning_neg_ghz",
            torch.randn(out_features, in_features) * config.fabrication_detuning_std_ghz,
        )

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)

    def _transmission_seed_to_heater_code(self, seed: torch.Tensor) -> torch.Tensor:
        peak = max(self.config.peak_drop_transmission, 1e-6)
        normalized_seed = seed.clamp(0.0, peak * 0.95) / peak
        detuning = 0.5 * self.config.ring_linewidth_ghz * torch.sqrt((1.0 / normalized_seed.clamp_min(1e-3)) - 1.0)
        code = 0.5 + detuning / max(self.config.heater_tuning_range_ghz, 1e-6)
        return code.clamp(0.0, 1.0)

    def _effective_heater_codes(self, code: torch.Tensor) -> torch.Tensor:
        code = code.clamp(0.0, 1.0)
        if self.config.ideal:
            return code

        code = quantize_ste(code, self.config.dac_bits)
        if self.config.heater_noise_std > 0:
            code = code + torch.randn_like(code) * self.config.heater_noise_std
        if self.config.thermal_crosstalk > 0:
            code = self._apply_thermal_crosstalk(code)
        return code.clamp(0.0, 1.0)

    def _heater_code_to_transmission(
        self,
        code: torch.Tensor,
        fabrication_detuning_ghz: torch.Tensor,
    ) -> torch.Tensor:
        detuning_ghz = self.config.heater_tuning_range_ghz * (code - 0.5) + fabrication_detuning_ghz
        linewidth = max(self.config.ring_linewidth_ghz, 1e-6)
        lorentz = 1.0 / (1.0 + (2.0 * detuning_ghz / linewidth).pow(2))
        extinction_floor = self.config.peak_drop_transmission * 10 ** (-self.config.extinction_ratio_db / 10.0)
        return extinction_floor + (self.config.peak_drop_transmission - extinction_floor) * lorentz

    def _effective_transmissions(
        self,
        code_pos: torch.Tensor | None = None,
        code_neg: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if code_pos is None:
            code_pos = self.heater_code_pos
        if code_neg is None:
            code_neg = self.heater_code_neg
        code_pos = self._effective_heater_codes(code_pos)
        code_neg = self._effective_heater_codes(code_neg)
        t_pos = self._heater_code_to_transmission(code_pos, self.fabrication_detuning_pos_ghz)
        t_neg = self._heater_code_to_transmission(code_neg, self.fabrication_detuning_neg_ghz)
        return t_pos.clamp(0.0, 1.0), t_neg.clamp(0.0, 1.0)

    @torch.no_grad()
    def clamp_photonic_parameters_(self) -> None:
        self.heater_code_pos.clamp_(0.0, 1.0)
        self.heater_code_neg.clamp_(0.0, 1.0)

    def _apply_thermal_crosstalk(self, code: torch.Tensor) -> torch.Tensor:
        alpha = self.config.thermal_crosstalk
        if code.numel() <= 1:
            return code

        shifted = torch.zeros_like(code)
        counts = torch.zeros_like(code)
        shifted[1:, :] += code[:-1, :]
        counts[1:, :] += 1
        shifted[:-1, :] += code[1:, :]
        counts[:-1, :] += 1
        shifted[:, 1:] += code[:, :-1]
        counts[:, 1:] += 1
        shifted[:, :-1] += code[:, 1:]
        counts[:, :-1] += 1
        mixed = shifted / counts.clamp_min(1.0)
        return (1.0 - alpha) * code + alpha * mixed

    def _apply_channel_leakage(self, input_power_w: torch.Tensor) -> torch.Tensor:
        if self.config.ideal or self.config.channel_spacing_ghz <= 0:
            return input_power_w

        linewidth = max(self.config.ring_linewidth_ghz, 1e-6)
        spacing = self.config.channel_spacing_ghz
        leak1 = 1.0 / (1.0 + (2.0 * spacing / linewidth) ** 2)
        leak2 = 1.0 / (1.0 + (4.0 * spacing / linewidth) ** 2)

        leaked = input_power_w.clone()
        leaked[:, 1:] += input_power_w[:, :-1] * leak1
        leaked[:, :-1] += input_power_w[:, 1:] * leak1
        if input_power_w.shape[1] > 2:
            leaked[:, 2:] += input_power_w[:, :-2] * leak2
            leaked[:, :-2] += input_power_w[:, 2:] * leak2
        return leaked

    def forward(
        self,
        input_power: torch.Tensor,
        *,
        heater_code_pos: torch.Tensor | None = None,
        heater_code_neg: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if input_power.min().detach().item() < -1e-6:
            raise ValueError("MRRWeightBankLinear expects nonnegative optical input power")

        x_w = input_power * (self.config.input_power_mw * 1e-3)
        if not self.config.ideal and self.config.rin_std > 0:
            x_w = (x_w + x_w * torch.randn_like(x_w) * self.config.rin_std).clamp_min(0.0)
        x_w = self._apply_channel_leakage(x_w)

        t_pos, t_neg = self._effective_transmissions(heater_code_pos, heater_code_neg)

        insertion_efficiency = 10 ** (-self.config.insertion_loss_db / 10.0)
        pos_power_w = insertion_efficiency * x_w.matmul(t_pos.t())
        neg_power_w = insertion_efficiency * x_w.matmul(t_neg.t())
        pos_current_a = self.config.responsivity * pos_power_w
        neg_current_a = self.config.responsivity * neg_power_w
        balanced_current_a = pos_current_a - neg_current_a

        if not self.config.ideal:
            electron_charge_c = 1.602176634e-19
            shot_reference_a = pos_current_a.abs() + neg_current_a.abs() + self.config.dark_current_a
            shot_std_a = torch.sqrt(2.0 * electron_charge_c * self.config.detector_bandwidth_hz * shot_reference_a)
            balanced_current_a = balanced_current_a + torch.randn_like(balanced_current_a) * shot_std_a

        balanced_voltage_v = balanced_current_a * self.config.tia_gain_v_per_a

        if not self.config.ideal and self.config.electronics_noise_std_v > 0:
            balanced_voltage_v = balanced_voltage_v + torch.randn_like(balanced_voltage_v) * self.config.electronics_noise_std_v

        balanced_voltage_v = balanced_voltage_v.clamp(-self.config.adc_full_scale_v, self.config.adc_full_scale_v)
        if not self.config.ideal:
            balanced_voltage_v = quantize_signed_ste(
                balanced_voltage_v,
                self.config.adc_bits,
                self.config.adc_full_scale_v,
            )

        if self.bias is not None:
            balanced_voltage_v = balanced_voltage_v + self.bias

        return balanced_voltage_v


class MRRBankMNIST(nn.Module):
    """MNIST model whose trainable linear operators are MRR weight-bank cores."""

    def __init__(self, hidden: int, config: PhotonicCoreConfig, electronic_bias: bool = False) -> None:
        super().__init__()
        self.photonic_hidden = MRRWeightBankLinear(28 * 28, hidden, config, bias=electronic_bias)
        self.activation = nn.ReLU()
        self.photonic_readout = MRRWeightBankLinear(hidden, 10, config, bias=electronic_bias)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        optical_power = image.flatten(start_dim=1).clamp(0.0, 1.0)
        hidden_voltage = self.photonic_hidden(optical_power)
        hidden_power = self.activation(hidden_voltage).clamp(0.0, 1.0)
        return self.photonic_readout(hidden_power)

    @torch.no_grad()
    def clamp_photonic_parameters_(self) -> None:
        self.photonic_hidden.clamp_photonic_parameters_()
        self.photonic_readout.clamp_photonic_parameters_()


def make_loaders(args: argparse.Namespace) -> tuple[DataLoader, DataLoader]:
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.0,), (1.0,)),
        ]
    )

    data_dir = Path(args.data_dir)
    train_set = datasets.MNIST(data_dir, train=True, download=True, transform=transform)
    test_set = datasets.MNIST(data_dir, train=False, download=True, transform=transform)

    if args.train_subset > 0:
        train_set = Subset(train_set, range(min(args.train_subset, len(train_set))))
    if args.test_subset > 0:
        test_set = Subset(test_set, range(min(args.test_subset, len(test_set))))

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, test_loader


def accuracy(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            pred = logits.argmax(dim=1)
            correct += (pred == labels).sum().item()
            total += labels.numel()
    model.train()
    return correct / max(total, 1)


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))

    config = PhotonicCoreConfig(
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

    model = MRRBankMNIST(hidden=args.hidden, config=config, electronic_bias=args.electronic_bias).to(device)
    train_loader, test_loader = make_loaders(args)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.CrossEntropyLoss()

    print(f"device={device}")
    print(f"photonic_core={config}")
    print(model)

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()
            model.clamp_photonic_parameters_()

            running_loss += loss.item() * labels.numel()
            seen += labels.numel()

        test_acc = accuracy(model, test_loader, device)
        print(
            f"epoch={epoch:02d} "
            f"train_loss={running_loss / max(seen, 1):.4f} "
            f"test_acc={test_acc * 100:.2f}%"
        )

    if args.save_path:
        save_path = Path(args.save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model_state": model.state_dict(), "config": config.__dict__, "args": vars(args)}, save_path)
        print(f"saved={save_path}")


def smoke_test() -> None:
    config = PhotonicCoreConfig(ideal=False, dac_bits=9)
    model = MRRBankMNIST(hidden=16, config=config)
    x = torch.rand(4, 1, 28, 28)
    y = model(x)
    assert y.shape == (4, 10), y.shape
    assert torch.isfinite(y).all()

    layer = model.photonic_hidden
    code_pos_alt = torch.full_like(layer.heater_code_pos, 0.5)
    code_neg_alt = torch.full_like(layer.heater_code_neg, 0.5)
    flat = x.flatten(start_dim=1).clamp(0.0, 1.0)
    y_override = layer(flat, heater_code_pos=code_pos_alt, heater_code_neg=code_neg_alt)
    assert y_override.shape == (4, 16)
    assert torch.isfinite(y_override).all()

    trainable = {name for name, param in model.named_parameters() if param.requires_grad}
    assert "photonic_hidden.heater_code_pos" in trainable
    assert "photonic_hidden.heater_code_neg" in trainable
    assert "photonic_readout.heater_code_pos" in trainable
    assert "photonic_readout.heater_code_neg" in trainable
    print("smoke_test=ok shape=(4, 10), override=(4, 16)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tait broadcast-and-weight MRR weight-bank MNIST baseline.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--train-subset", type=int, default=0)
    parser.add_argument("--test-subset", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", default="")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--save-path", default="experiments/tait_baseline/ckpt/tait_mrr_mnist.pt")

    parser.add_argument("--ideal", action="store_true")
    parser.add_argument("--electronic-bias", action="store_true")
    parser.add_argument("--input-power-mw", type=float, default=0.2)
    parser.add_argument("--responsivity", type=float, default=0.8)
    parser.add_argument("--insertion-loss-db", type=float, default=1.0)
    parser.add_argument("--channel-spacing-ghz", type=float, default=100.0)
    parser.add_argument("--ring-linewidth-ghz", type=float, default=12.5)
    parser.add_argument("--heater-tuning-range-ghz", type=float, default=80.0)
    parser.add_argument("--peak-drop-transmission", type=float, default=0.9)
    parser.add_argument("--extinction-ratio-db", type=float, default=20.0)
    parser.add_argument("--dac-bits", type=int, default=9)
    parser.add_argument("--adc-bits", type=int, default=10)
    parser.add_argument("--adc-full-scale-v", type=float, default=2.0)
    parser.add_argument("--tia-gain-v-per-a", type=float, default=1000.0)
    parser.add_argument("--detector-bandwidth-hz", type=float, default=10.0e9)
    parser.add_argument("--dark-current-a", type=float, default=1.0e-9)
    parser.add_argument("--rin-std", type=float, default=0.002)
    parser.add_argument("--heater-noise-std", type=float, default=0.001)
    parser.add_argument("--fabrication-detuning-std-ghz", type=float, default=3.0)
    parser.add_argument("--electronics-noise-std-v", type=float, default=0.002)
    parser.add_argument("--thermal-crosstalk", type=float, default=0.01)
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.smoke_test:
        smoke_test()
    else:
        train(args)
