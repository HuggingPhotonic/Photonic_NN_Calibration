"""Reconstruction task handlers per architecture (§2.3).

Autoencoder-style modules with a photonic bottleneck: digital encoder →
optical forward (architecture-specific) → intensity latent → digital
decoder → reconstructed image. Evaluation metric is PSNR on held-out
samples, computed under {ideal, drifted, calibrated} mesh parameters.

Modules populated during §2.3 migration:
    clements_fmnist.py    — 16-mode Clements, Fashion-MNIST
    reck_mnist.py         — 32-mode Reck, MNIST
    mrr_bank_mnist.py     — MRR weight-bank, MNIST
"""
