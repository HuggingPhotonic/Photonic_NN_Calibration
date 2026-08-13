"""Classification task handlers per architecture (§2.3).

Each module wraps an architecture forward into a small `nn.Module` with
    .encoder (digital pre-processing)
    .optical_forward(x, params) → intensity
    .head (digital post-processing)
and exposes `train_classifier` / `evaluate_accuracy` consistent with the
Clements reference in `src/tasks/mnist_classification.py`. The mesh
parameters are accepted as an external override at evaluation time so
the same module can be scored under {ideal, drifted, calibrated} phase
vectors without leaking trained phases into a drifted evaluation.

Modules populated during §2.3/§2.5 migration:
    reck_mnist.py       — Reck triangular mesh, 16-mode, MNIST
    mrr_bank_fmnist.py  — MRR weight-bank, 8-mode, Fashion-MNIST
    pin_mnist.py        — PIN hybrid with measured_piecewise nonlinearity, MNIST
"""
