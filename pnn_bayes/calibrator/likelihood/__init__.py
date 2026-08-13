"""Architecture-agnostic likelihood modules for Bayesian calibration.

Each module in this subpackage is a *likelihood* - i.e. a `log_prob(z)`
callable - that the outer VI / Kalman / Laplace loop can drop in
without knowing anything about the photonic architecture. The outer
loop supplies a differentiable `task_forward(z, x) -> logits` closure;
this subpackage contains no Clements / Reck / MRR imports.

Currently registered:
  * TaskAwareLikelihood  (task_aware.py)
        Uses a labeled val batch as the likelihood. The VI "observation"
        is p(val_labels | val_images, z, z_cal), i.e. the classifier's
        cross-entropy at the candidate parameter z.
"""
from .task_aware import TaskAwareLikelihood

__all__ = ["TaskAwareLikelihood"]
