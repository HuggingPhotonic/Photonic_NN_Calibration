"""Stage-0 1-seed Tait MRR recon calibration sanity (closed-loop controller).

Mirrors `calibrate_1seed.py` but on the autoencoder objective:
- latent z = flatten(heater_code_*) for encoder + decoder, ~803k dims
- per-window Brownian drift on z_true with σ_drift = 0.041 (rel-linewidth match)
- TransitionMode.FROZEN + PriorMode.FABRICATION_SCALE: prior_mean = z_0,
  prior_std = sigma_phy = 0.0375 every window
- VI infers z_chip from probe observations (probe = random optical input;
  observation = decoder voltage)
- Shrinkage commit: cum_control += -(posterior_mean - z_0)
- Three eval bands per window (pixel RMSE on full MNIST test):
    oracle_rmse = rmse(z_0)                            # constant lower bound (best)
    raw_rmse    = rmse((z_0 + cum_drift).clamp(0,1))   # FROZ — no controller
    cal_rmse    = rmse((z_0 + cum_drift + cum_control).clamp(0,1))  # PHY — closed loop

Sanity criterion: raw_rmse − cal_rmse ≥ 0.05 at terminal window (RMSE smaller is
better, so PHY < FROZ in RMSE means cal helps).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from experiments.tait_baseline.tait_mrr_mnist import PhotonicCoreConfig  # noqa: E402
from experiments.tait_baseline.tait_mrr_recon import TaitMRRRecon  # noqa: E402


def make_latent_shapes(hidden: int) -> dict[str, tuple[int, int]]:
    return {
        "enc_pos": (hidden, 28 * 28),
        "enc_neg": (hidden, 28 * 28),
        "dec_pos": (28 * 28, hidden),
        "dec_neg": (28 * 28, hidden),
    }


def flatten_codes(codes: dict[str, torch.Tensor], shapes: dict[str, tuple[int, int]]) -> torch.Tensor:
    return torch.cat([codes[k].reshape(-1) for k in shapes], dim=0)


def unflatten_codes(z: torch.Tensor, shapes: dict[str, tuple[int, int]]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    offset = 0
    for k, shape in shapes.items():
        n = shape[0] * shape[1]
        out[k] = z[offset : offset + n].reshape(*shape)
        offset += n
    return out


def extract_pretrained_codes(model: TaitMRRRecon) -> dict[str, torch.Tensor]:
    return {
        "enc_pos": model.encoder.heater_code_pos.detach().clone(),
        "enc_neg": model.encoder.heater_code_neg.detach().clone(),
        "dec_pos": model.decoder.heater_code_pos.detach().clone(),
        "dec_neg": model.decoder.heater_code_neg.detach().clone(),
    }


def forward_with_codes(
    model: TaitMRRRecon,
    image_or_power: torch.Tensor,
    codes: dict[str, torch.Tensor],
    *,
    is_flat_power: bool = False,
) -> torch.Tensor:
    if is_flat_power:
        optical_power = image_or_power.clamp(0.0, 1.0)
    else:
        optical_power = image_or_power.flatten(start_dim=1).clamp(0.0, 1.0)
    hidden_voltage = model.encoder(
        optical_power,
        heater_code_pos=codes["enc_pos"],
        heater_code_neg=codes["enc_neg"],
    )
    hidden_power = model.activation(hidden_voltage).clamp(0.0, 1.0)
    return model.decoder(
        hidden_power,
        heater_code_pos=codes["dec_pos"],
        heater_code_neg=codes["dec_neg"],
    )


@torch.no_grad()
def eval_rmse(model: TaitMRRRecon, loader: DataLoader, codes: dict[str, torch.Tensor]) -> float:
    total_pix_sq = 0.0
    n = 0
    for image, _ in loader:
        pix_flat = image.flatten(start_dim=1)
        out_v = forward_with_codes(model, image, codes)
        pred_pix = ((out_v + 1.0) / 2.0).clamp(0.0, 1.0)
        pix_sq = (pred_pix - pix_flat).pow(2).mean(dim=1)
        total_pix_sq += pix_sq.sum().item()
        n += image.size(0)
    return math.sqrt(total_pix_sq / max(n, 1))


def kl_diag_gaussian(mean_q, std_q, mean_p, std_p):
    return (
        torch.log(std_p / std_q)
        + (std_q.pow(2) + (mean_q - mean_p).pow(2)) / (2.0 * std_p.pow(2))
        - 0.5
    ).sum()


def fit_vi_window_probe(
    model, probe_x, probe_y_obs, prior_mean, prior_std,
    init_mean, init_log_std, *, sigma_obs, n_steps, n_mc, lr, shapes,
):
    mean = init_mean.clone().requires_grad_(True)
    log_std = init_log_std.clone().requires_grad_(True)
    opt = torch.optim.Adam([mean, log_std], lr=lr)
    for _step in range(n_steps):
        opt.zero_grad()
        std = log_std.exp()
        nll_total = torch.zeros((), dtype=mean.dtype, device=mean.device)
        for _mc in range(n_mc):
            eps = torch.randn_like(mean)
            z = mean + std * eps
            codes_z = unflatten_codes(z, shapes)
            y_pred = forward_with_codes(model, probe_x, codes_z, is_flat_power=True)
            nll_total = nll_total + 0.5 * ((y_pred - probe_y_obs) / sigma_obs).pow(2).sum()
        nll = nll_total / n_mc
        kl = kl_diag_gaussian(mean, std, prior_mean, prior_std)
        loss = nll + kl
        loss.backward()
        opt.step()
    return mean.detach(), log_std.exp().detach()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--ckpt", default="experiments/tait_baseline/ckpt/tait_mrr_recon.pt")
    p.add_argument("--data-dir", default="./data")
    p.add_argument("--n-windows", type=int, default=50)
    p.add_argument("--sigma-drift", type=float, default=0.041)
    p.add_argument("--sigma-phy", type=float, default=0.0375)
    p.add_argument("--n-probe", type=int, default=64)
    p.add_argument("--sigma-obs", type=float, default=0.01)
    p.add_argument("--vi-steps", type=int, default=50)
    p.add_argument("--n-mc", type=int, default=2)
    p.add_argument("--vi-lr", type=float, default=1e-2)
    p.add_argument("--init-std", type=float, default=0.05)
    p.add_argument("--commit-gain", type=float, default=1.0)
    p.add_argument("--eval-batch", type=int, default=1024)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out", default="experiments/tait_baseline/ckpt/calibrate_recon_1seed.json")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)

    payload = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = PhotonicCoreConfig(**payload["config"])
    hidden = payload["args"]["hidden"]
    model = TaitMRRRecon(hidden=hidden, config=cfg, electronic_bias=False)
    model.load_state_dict(payload["model_state"])
    model.eval()
    for prm in model.parameters():
        prm.requires_grad_(False)

    shapes = make_latent_shapes(hidden)

    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.0,), (1.0,))]
    )
    test_set = datasets.MNIST(args.data_dir, train=False, download=True, transform=transform)
    eval_loader = DataLoader(test_set, batch_size=args.eval_batch, shuffle=False, num_workers=0)

    z_0 = flatten_codes(extract_pretrained_codes(model), shapes)
    n_dim = z_0.numel()

    print(f"latent_dim   = {n_dim}  (hidden={hidden})")
    print(f"sigma_drift  = {args.sigma_drift}  (code units, rel-linewidth match)")
    print(f"sigma_phy    = {args.sigma_phy}  (FAB prior std, FROZEN transition)")
    print(f"sigma_obs    = {args.sigma_obs} V")
    print(f"n_probe      = {args.n_probe}")
    print(f"commit_gain  = {args.commit_gain}")
    print(f"vi: steps={args.vi_steps}, n_mc={args.n_mc}, lr={args.vi_lr}, init_std={args.init_std}")

    codes_zero = unflatten_codes(z_0, shapes)
    oracle_rmse = eval_rmse(model, eval_loader, codes_zero)
    print(f"oracle_rmse (z_0) = {oracle_rmse:.4f}")
    print()

    cum_drift = torch.zeros_like(z_0)
    cum_control = torch.zeros_like(z_0)
    init_log_std = torch.full_like(z_0, math.log(args.init_std))
    prior_std = torch.full_like(z_0, args.sigma_phy)

    header = f"{'w':>3} {'raw_FROZ':>9} {'cal_PHY':>8} {'raw-cal':>8} {'cal-or':>7} {'sec':>5}"
    print(header)
    print("-" * len(header))

    history = [{"oracle_rmse": oracle_rmse}]
    for w in range(args.n_windows):
        t0 = time.time()
        if w > 0:
            cum_drift = cum_drift + args.sigma_drift * torch.randn_like(z_0)

        z_uncal = (z_0 + cum_drift).clamp(0.0, 1.0)
        z_chip_pre = (z_0 + cum_drift + cum_control).clamp(0.0, 1.0)

        probe_x = torch.rand(args.n_probe, 784)
        with torch.no_grad():
            probe_y_obs = forward_with_codes(
                model, probe_x, unflatten_codes(z_chip_pre, shapes), is_flat_power=True
            )

        z_hat, _ = fit_vi_window_probe(
            model, probe_x, probe_y_obs,
            prior_mean=z_0,
            prior_std=prior_std,
            init_mean=z_chip_pre,
            init_log_std=init_log_std,
            sigma_obs=args.sigma_obs,
            n_steps=args.vi_steps,
            n_mc=args.n_mc,
            lr=args.vi_lr,
            shapes=shapes,
        )

        new_commit = -args.commit_gain * (z_hat - z_0)
        cum_control = cum_control + new_commit

        z_chip_post = (z_0 + cum_drift + cum_control).clamp(0.0, 1.0)

        with torch.no_grad():
            raw_rmse = eval_rmse(model, eval_loader, unflatten_codes(z_uncal, shapes))
            cal_rmse = eval_rmse(model, eval_loader, unflatten_codes(z_chip_post, shapes))

        dt = time.time() - t0
        row = {
            "w": w,
            "oracle_rmse": oracle_rmse,
            "raw_rmse": raw_rmse,
            "cal_rmse": cal_rmse,
            "raw_minus_cal": raw_rmse - cal_rmse,
            "cal_minus_oracle": cal_rmse - oracle_rmse,
            "cum_drift_norm": float(cum_drift.norm().item()),
            "cum_control_norm": float(cum_control.norm().item()),
            "elapsed_sec": dt,
        }
        history.append(row)
        print(
            f"{w:>3} {raw_rmse:>9.4f} {cal_rmse:>8.4f} "
            f"{raw_rmse - cal_rmse:>+8.4f} {cal_rmse - oracle_rmse:>+7.4f} {dt:>5.1f}",
            flush=True,
        )

    final = history[-1]
    print()
    print(f"FINAL (w={final['w']}):")
    print(f"  oracle_rmse          = {oracle_rmse:.4f}  (constant z_0)")
    print(f"  raw_rmse (FROZ)      = {final['raw_rmse']:.4f}")
    print(f"  cal_rmse (PHY)       = {final['cal_rmse']:.4f}")
    print(f"  RAW - CAL            = {final['raw_minus_cal']:+.4f}  (sanity ≥ +0.05)")
    print(f"  CAL - Oracle (gap)   = {final['cal_minus_oracle']:+.4f}")
    print(f"  ||cum_drift||        = {final['cum_drift_norm']:.3f}")
    print(f"  ||cum_control||      = {final['cum_control_norm']:.3f}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"args": vars(args), "history": history}, f, indent=2)
    print(f"saved={out_path}")


if __name__ == "__main__":
    main()
