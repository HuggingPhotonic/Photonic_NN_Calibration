"""Shim for §2.3 MRR signed-hybrid RECONSTRUCTION deployment.

Identical runner as experiments.mrr_pilot.run with one tweak: the
``evaluate_accuracy`` symbol in run.py is monkey-patched to return
``-RMSE`` (lower RMSE → higher scalar). This preserves the
"higher-is-better" monotonicity assumed by every comparison in run.py
(gain_search, safety-floor, k-grid commit) so we can reuse the
deployment runner unchanged.

Per-window JSONs will therefore contain ``acc_oracle = -rmse_oracle``,
``acc_committed = -rmse_committed`` etc. The aggregator/plot scripts
that consume these JSONs sign-flip back to RMSE for human-readable
plots and additionally compute PSNR/SSIM from the rebuilt model.

Usage:
    PYTHONPATH=. python -m experiments.mrr_pilot.run_recon \
        --config experiments/mrr_pilot/config_mrr_signed_hybrid_n16_recon.yaml
"""
from __future__ import annotations

import torch

import experiments.mrr_pilot.run as _mrr_run
from src.tasks.mnist_reconstruction import evaluate_reconstruction


def _eval_as_neg_rmse(
    model: torch.nn.Module,
    data,
    params: torch.Tensor,
) -> float:
    m = evaluate_reconstruction(model, data, params=params)
    return -float(m["rmse"])


_mrr_run.evaluate_accuracy = _eval_as_neg_rmse


def main() -> None:
    _mrr_run.main()


if __name__ == "__main__":
    main()
