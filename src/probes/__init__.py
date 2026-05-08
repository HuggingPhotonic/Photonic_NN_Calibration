"""Adaptive-probe utilities for §2.3 task-recovery deployment.

This package complements `src/tasks/utils/probe.py` (static banks) with
a per-window adapter that re-scores a large probe pool against the
current task subspace P_T(z_hat_proxy) and selects the top-k probes
whose sensitivity Jacobian has the largest principal-angle alignment
with P_T.

The static identity / anchor_46 / adjacent_46 banks in
`experiments.task_recovery_pilot.run.build_input_field` remain the
default. `build_probe_pool` + `select_probes_greedy_qr` are only
invoked when the `--adaptive-probes` CLI flag is set.
"""

from .adaptive import (
    build_probe_pool,
    probe_sensitivity_jacobian,
    project_onto_task_basis,
    select_probes_greedy_qr,
    select_probes_svd,
    select_probes,
    alpha_cross,
)

__all__ = [
    "build_probe_pool",
    "probe_sensitivity_jacobian",
    "project_onto_task_basis",
    "select_probes_greedy_qr",
    "select_probes_svd",
    "select_probes",
    "alpha_cross",
]
