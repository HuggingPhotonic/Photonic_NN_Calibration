"""Extended shim: same as ``smoke_50w_recon`` but also dumps full
RMSE/PSNR/SSIM per ``evaluate_accuracy`` call into a sidecar JSON.

Call order in the runner is (per :file:`experiments/pcnn_pilot/smoke_50w_methods.py`):
    1. once per run: oracle  (z_ref)
    2. per window, in this order: uncal (z_true), cal (z_cal)

So the sidecar's ``call_log`` is shape:
    [oracle_metrics, w0_uncal, w0_cal, w1_uncal, w1_cal, ..., w_{N-1}_uncal, w_{N-1}_cal]

Plot scripts can reshape this into per-window {uncal, cal} pairs.

Usage: identical to ``smoke_50w_recon``, with the same CLI flags.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

import experiments.pcnn_pilot.smoke_50w_methods as _runner
from src.tasks.mnist_reconstruction import evaluate_reconstruction


_metric_log: list[dict[str, float]] = []


def _eval_as_neg_rmse(
    model: torch.nn.Module,
    data,
    params: torch.Tensor,
) -> float:
    """Drop-in for ``evaluate_accuracy`` — captures full metric dict and
    returns -RMSE so the runner's "higher is better" assumption holds.
    """
    m = evaluate_reconstruction(model, data, params=params)
    _metric_log.append({
        "rmse": float(m["rmse"]),
        "psnr": float(m["psnr"]),
        "ssim": float(m["ssim"]),
    })
    return -float(m["rmse"])


_runner.evaluate_accuracy = _eval_as_neg_rmse


def _peek_arg(argv: list[str], flag: str) -> str:
    for i, a in enumerate(argv):
        if a == flag and i + 1 < len(argv):
            return argv[i + 1]
    raise SystemExit(f"{flag} not found in argv (needed for sidecar path)")


def main() -> None:
    output_dir = _peek_arg(sys.argv, "--output-dir")
    method = _peek_arg(sys.argv, "--method")
    try:
        _runner.main()
    finally:
        sidecar = Path(output_dir) / f"smoke_50w_{method}.full_metrics.json"
        sidecar.parent.mkdir(parents=True, exist_ok=True)
        sidecar.write_text(json.dumps({"call_log": _metric_log}, indent=2))
        print(f"sidecar written: {sidecar}  (n_calls={len(_metric_log)})")


if __name__ == "__main__":
    main()
