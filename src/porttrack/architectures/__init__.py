"""Differentiable physical forward models for four photonic neural network architectures."""

from .base import AnalogCircuit
from .clements import (
    ClementsMesh,
    build_clements_pairs,
    clements_unitary,
    mzi_unitary_2x2,
    phase_invariant_fidelity,
    random_optical_probes,
    unitary_fidelity,
)
from .mrr_bank import MRRPhysicsConfig, MRRWeightBank
from .pin_kerr import KerrPINLayer, kerr_poly6_activation
from .reck import ReckMesh, build_reck_pairs

__all__ = [
    "AnalogCircuit",
    "ClementsMesh",
    "ReckMesh",
    "MRRWeightBank",
    "MRRPhysicsConfig",
    "KerrPINLayer",
    "build_clements_pairs",
    "build_reck_pairs",
    "mzi_unitary_2x2",
    "clements_unitary",
    "unitary_fidelity",
    "phase_invariant_fidelity",
    "random_optical_probes",
    "kerr_poly6_activation",
]
