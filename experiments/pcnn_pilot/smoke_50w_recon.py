"""Shim for §2.3 PCNN HYBRID RECONSTRUCTION calibration.

Identical runner as ``experiments.pcnn_pilot.smoke_50w_methods`` with one
tweak: ``evaluate_accuracy`` is monkey-patched to return ``-RMSE`` so the
"higher-is-better" monotonicity assumed by every comparison in the runner
(IEKF cost, oracle/uncal/cal compares) reuses unchanged.

Per-window JSONs will therefore contain ``accuracy_oracle = -rmse_oracle``,
``accuracy_cal = -rmse_cal`` etc. — same convention as
``experiments.mrr_pilot.run_recon``. Aggregator/plot scripts sign-flip
these back to RMSE for human-readable output and additionally compute
PSNR/SSIM by re-running ``evaluate_reconstruction`` from saved windows
(or from ``z_hat`` if vectors were dumped).

Usage:
    PYTHONPATH=. python -m experiments.pcnn_pilot.smoke_50w_recon \\
        --checkpoint outputs/pcnn_pilot_hybrid_recon/classifier.pt \\
        --output-dir outputs/pcnn_pilot_hybrid_recon/opt_smoke/dl_1.0 \\
        --method iekf-sign --n-windows 50 --n-seeds 1 \\
        --step-std-rad 0.03 --lambda-offset-nm 1.0
"""
from __future__ import annotations

import torch

import experiments.pcnn_pilot.smoke_50w_methods as _runner
from src.tasks.mnist_reconstruction import evaluate_reconstruction


def _eval_as_neg_rmse(
    model: torch.nn.Module,
    data,
    params: torch.Tensor,
) -> float:
    """Replacement for evaluate_accuracy in the reconstruction setting.

    Returns ``-RMSE`` so that "higher = better" still holds. The runner's
    record fields keep the legacy ``accuracy_*`` names; consumers must
    sign-flip to recover RMSE.
    """
    m = evaluate_reconstruction(model, data, params=params)
    return -float(m["rmse"])


_runner.evaluate_accuracy = _eval_as_neg_rmse


def main() -> None:
    _runner.main()


if __name__ == "__main__":
    main()
