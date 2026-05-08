"""Task-aware classification-loss likelihood for Bayesian calibration.

Problem context
---------------
The default calibration likelihood in this codebase is intensity-based:
    I_obs  ~  N( |U(z) E_in|^2 + eps,  sigma_obs^2 )
where U(z) is the photonic mesh unitary at calibration parameters z and
E_in is a probe. At the §2.3 deployed operating point (near-identity
mesh, drift ~1.3 rad), the Jacobian rank of |U(z)E_in|^2 at z_ref is
only 43/240. >80% of parameter directions are in the observation's
null space, so the posterior mean under this likelihood collapses to
the prior center regardless of the inference algorithm (see
`outputs/overnight_synthesis.md`).

Task-aware alternative
----------------------
Replace the intensity factor with the classifier's own loss on a
labeled held-out batch:
    p(val_labels | val_images, z, z_cal)
      = prod_b Cat(y_b ; softmax( task_forward(z + z_cal, x_b) ))
This is the task's task-observable subspace by construction — every
direction in z that changes the argmax is observable, every direction
that leaves the argmax invariant is (appropriately) in the null space.

The tradeoff is that val LABELS must be available at deployment, which
weakens the "blind calibration" narrative. Frame as "periodic
supervised recalibration" — a distinct operating regime.

Architecture-agnostic constraint
--------------------------------
This module MUST NOT import ClementsMesh, ReckMesh, or any MNIST /
CIFAR loader. The caller passes:
  * `task_forward(z, x) -> logits`  an arbitrary differentiable closure
  * val images + labels              arbitrary tensors
and this module produces a scalar log-likelihood over z. Reusable for
classification tasks on any photonic backbone.

Usage pattern (pseudocode)
--------------------------
    # outer loop builds a closure that applies the currently committed
    # calibration z_cal to the architecture:
    def task_fwd(z, x):
        return classifier(x, params=z_cal_applied + z)
    lik = TaskAwareLikelihood(task_fwd, val_x, val_y, z_cal_applied)
    # ELBO: E_q[lik.log_prob(z)] - KL(q || prior)
    elbo = lik.log_prob(z_sample) - kl
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn.functional as F


TaskForward = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
"""Differentiable forward: task_forward(z, x) -> logits. z has shape
(n_params,); x is whatever the task consumes; logits has shape
(batch, n_classes) and MUST be differentiable w.r.t. z."""


@dataclass
class TaskAwareLikelihood:
    """Classification-loss-based likelihood for Bayesian calibration.

    The likelihood factor this class returns is
        log p(val_labels | val_images, z) = sum_b log softmax( logits_b )[y_b]
    where logits_b = task_forward(z, x_b). Summation is over the full
    held-out batch supplied at construction time.

    Parameters
    ----------
    task_forward :
        Differentiable mapping (z, x) -> logits. Must accept z of shape
        (n_params,) and a batch x of shape (B, ...) and return logits
        of shape (B, n_classes). Gradients w.r.t. z must flow through
        the task. See `task_aware_forward_from_classifier` in this
        module for a reference wrapper around the §2.3 classifier.
    val_images :
        (B, ...) input tensor, held constant across all calls. The
        caller is responsible for drawing this batch ONCE from a
        held-out split and reusing it across VI steps and windows — so
        that different inference algorithms see the exact same data
        (apples-to-apples). Tensor is stored as-is; we do not clone.
    val_labels :
        (B,) integer class labels in [0, n_classes).
    z_cal_applied :
        (n_params,) currently applied calibration correction. The VI
        q(z) is a distribution over the ADDITIONAL correction needed on
        top of z_cal_applied; the task sees (z_cal_applied + z). If the
        caller wants to parametrise q directly over z_total rather than
        a residual, pass z_cal_applied = 0 and absorb the additive shift
        into `task_forward` instead.

    Notes
    -----
    * Log-likelihood is a scalar (summed over the batch). VI's ELBO then
      adds the negative KL to this scalar.
    * Unlike intensity likelihood, there is no noise model - the labels
      are exact. In Bayesian terms we treat cross-entropy as the
      negative log-likelihood of a Categorical observation model.
    * For MC estimation in VI, the caller draws z ~ q and evaluates
      `log_prob(z)` multiple times, averaging. This module is agnostic
      about that outer loop.
    """

    task_forward: TaskForward
    val_images: torch.Tensor
    val_labels: torch.Tensor
    z_cal_applied: torch.Tensor

    def __post_init__(self) -> None:
        if self.val_images.shape[0] != self.val_labels.shape[0]:
            raise ValueError(
                f"val_images batch {self.val_images.shape[0]} != "
                f"val_labels batch {self.val_labels.shape[0]}"
            )
        if self.val_labels.dtype not in (torch.int32, torch.int64):
            raise ValueError(
                f"val_labels must be integer class IDs, got dtype {self.val_labels.dtype}"
            )
        if self.z_cal_applied.ndim != 1:
            raise ValueError(
                f"z_cal_applied must be 1-D (n_params,), got shape {tuple(self.z_cal_applied.shape)}"
            )

    @property
    def batch_size(self) -> int:
        return int(self.val_images.shape[0])

    def log_prob(self, z: torch.Tensor) -> torch.Tensor:
        """Scalar log-likelihood: sum_b log softmax(logits(z_total))_b[y_b].

        Parameters
        ----------
        z : (n_params,) parameter sample. This is typically a single draw
            from the variational posterior q(z). Must be 1-D so that
            `task_forward` can embed it into its internal mesh.

        Returns
        -------
        scalar tensor, differentiable w.r.t. z. Units: nats.
        """
        if z.ndim != 1:
            raise ValueError(f"expected 1-D z, got shape {tuple(z.shape)}")
        z_total = self.z_cal_applied + z
        logits = self.task_forward(z_total, self.val_images)  # (B, C)
        if logits.shape[0] != self.val_labels.shape[0]:
            raise RuntimeError(
                f"task_forward returned batch {logits.shape[0]} for input batch "
                f"{self.val_labels.shape[0]} — wrapper mismatch"
            )
        # log_softmax.gather gives per-sample log-lik; sum over batch.
        # Using F.cross_entropy with reduction='sum' returns NEGATIVE
        # log-lik, so we flip the sign.
        return -F.cross_entropy(logits, self.val_labels, reduction="sum")

    def accuracy(self, z: torch.Tensor) -> float:
        """Companion diagnostic: classification accuracy at z on the val
        batch. Useful for logging but NOT used by the VI loss (which
        consumes log_prob directly). Does not backprop."""
        with torch.no_grad():
            z_total = self.z_cal_applied + z
            logits = self.task_forward(z_total, self.val_images)
            pred = logits.argmax(dim=-1)
            correct = (pred == self.val_labels).sum().item()
        return float(correct) / float(self.val_labels.shape[0])


__all__ = ["TaskAwareLikelihood", "TaskForward"]
