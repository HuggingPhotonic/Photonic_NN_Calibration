"""Unit tests for the paper-faithful PIN forward in `src/calibrator/pin_hybrid.py`.

The 90.06% MNIST accuracy verification is a standalone script at
`scripts/check_pin_ckpt_parity.py` because it needs the paper checkpoint
and the MNIST raw data from the external legacy repo. The tests here
cover the algebraic invariants and small-tensor parity checks that can
run standalone without those external artifacts.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from src.calibrator._pin_primitives import (
    MeasuredPiecewiseNL,
    MZI2x2,
    TriangularMZIMesh4x4,
    samplewise_rescale,
)
from src.calibrator.pin_hybrid import (
    ChipLevelPINMNIST4,
    PaperDevicePINChipConfig,
    PaperPINConvLayer,
    PaperPINMNIST4,
)

COEFF_PATH = Path(__file__).resolve().parent.parent / "data" / "pin" / "coefficient.mat"


# ---------------------------------------------------------------------------
# measured-piecewise NL parity vs paper nl_relation
# ---------------------------------------------------------------------------


def _paper_nl_relation(inten: torch.Tensor, coefficients: torch.Tensor) -> torch.Tensor:
    """Inline port of paper's `nl_relation` (pin_source_code/mnist_recognition/conv_nl.py).

    `coefficients` expected length-7 tensor, paper uses
    `coefficients[0, i] * inten^(6-i)` for i=0..6 — identical to Horner
    eval with the same coeffs in [c0, c1, ..., c6] order.
    """
    out = torch.zeros_like(inten)
    mask_low = inten < 0.256703
    mask_high = inten > 0.470658
    mask_mid = ~(mask_low | mask_high)
    out[mask_low] = 0.0
    out[mask_high] = -1.51281
    if mask_mid.any():
        y = torch.zeros_like(inten[mask_mid])
        for i in range(7):
            y = y + coefficients[i] * inten[mask_mid] ** (6 - i)
        out[mask_mid] = y
    return out


def _paper_rescale_matrix(a: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    """Inline port of paper's `rescale_matrix`."""
    assert a.dim() >= 2
    b = a.shape[0]
    minv = a.reshape(b, -1).amin(dim=1).view(b, *([1] * (a.dim() - 1)))
    maxv = a.reshape(b, -1).amax(dim=1).view(b, *([1] * (a.dim() - 1)))
    return (a - minv) / (maxv - minv) * (hi - lo) + lo


@pytest.mark.skipif(not COEFF_PATH.exists(), reason="coefficient.mat not staged")
def test_measured_piecewise_phase_matches_paper_nl_relation():
    """`MeasuredPiecewiseNL.phase()` must equal paper's `nl_relation(rescale_matrix(|x|^2, 0.257, 0.35))`."""
    torch.manual_seed(42)
    intensity = torch.rand(8, 4, 16, dtype=torch.float64)

    nl = MeasuredPiecewiseNL(coeff_path=str(COEFF_PATH), dtype=torch.float64)
    ours = nl.phase(intensity)

    paper_rescaled = _paper_rescale_matrix(intensity, 0.257, 0.35)
    paper_phase = _paper_nl_relation(paper_rescaled, nl.coeffs)

    assert torch.allclose(ours, paper_phase, atol=1e-10), (
        f"max abs diff = {(ours - paper_phase).abs().max().item():.2e}"
    )


@pytest.mark.skipif(not COEFF_PATH.exists(), reason="coefficient.mat not staged")
def test_nl_layer_forward_matches_paper_formula():
    """`nl_core(x, gain)` must equal `x * exp(j * gain * nl_relation(rescale(|x|^2)))`."""
    torch.manual_seed(7)
    x = torch.randn(4, 4, 8, dtype=torch.float64) + 1j * torch.randn(4, 4, 8, dtype=torch.float64)
    x = x.to(torch.complex128)

    nl = MeasuredPiecewiseNL(coeff_path=str(COEFF_PATH), dtype=torch.float64)

    gain = torch.tensor(0.7311 * 3.0, dtype=torch.float64)  # sigmoid(1)*3
    y, _ = nl(x, gain)

    # Paper formula.
    intensity = x.real.square() + x.imag.square()
    paper_phase = _paper_nl_relation(_paper_rescale_matrix(intensity, 0.257, 0.35), nl.coeffs)
    paper_y = x * torch.exp(1j * (paper_phase * gain).to(torch.complex128))

    assert torch.allclose(y, paper_y, atol=1e-10)


def test_samplewise_rescale_pool_basis_matches_paper():
    """`samplewise_rescale` must pool min/max over `view(B, -1)` per sample."""
    x = torch.randn(3, 4, 5, dtype=torch.float64).abs()
    ours = samplewise_rescale(x, 0.2, 0.5)
    for b in range(3):
        sample = x[b]
        lo, hi = sample.min(), sample.max()
        expected = (sample - lo) / (hi - lo) * (0.5 - 0.2) + 0.2
        assert torch.allclose(ours[b], expected, atol=1e-12)


# ---------------------------------------------------------------------------
# MZI mesh unitarity
# ---------------------------------------------------------------------------


def test_mzi_2x2_block_is_unitary_modulo_global_phase():
    """|M|^T·|M| should be identity up to global phase."""
    torch.manual_seed(1)
    mzi = MZI2x2(theta_init=0.73, phi_init=-0.41, dtype=torch.float64)
    m = mzi.transfer_matrix(complex_dtype=torch.complex128)
    prod = m.conj().T @ m
    assert torch.allclose(prod, torch.eye(2, dtype=torch.complex128), atol=1e-10)


def test_triangular_mesh_4x4_is_unitary():
    torch.manual_seed(2)
    mesh = TriangularMZIMesh4x4(dtype=torch.float64)
    for mzi in mesh.mzis:
        with torch.no_grad():
            mzi.theta.copy_(torch.randn_like(mzi.theta))
            mzi.phi.copy_(torch.randn_like(mzi.phi))
    u = mesh.matrix()
    prod = u.conj().T @ u
    assert torch.allclose(prod, torch.eye(4, dtype=torch.complex128), atol=1e-9)


# ---------------------------------------------------------------------------
# Forward shape + state-dict compatibility
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not COEFF_PATH.exists(), reason="coefficient.mat not staged")
def test_paper_pin_conv_layer_forward_shape():
    cfg = PaperDevicePINChipConfig(coeff_path=str(COEFF_PATH))
    layer = PaperPINConvLayer(cfg=cfg, output_nl=True, output_delay=True)
    x = torch.randn(2, 4, 8, dtype=torch.complex128)
    y = layer(x)
    assert y.shape == (2, 4, 8)
    assert y.dtype == torch.complex128


@pytest.mark.skipif(not COEFF_PATH.exists(), reason="coefficient.mat not staged")
def test_paper_pin_mnist4_state_dict_keys():
    """State-dict keys must match paper checkpoint naming after `model.` → `layers.` rewrite."""
    cfg = PaperDevicePINChipConfig(coeff_path=str(COEFF_PATH))
    model = PaperPINMNIST4(num_layer=2, nl_bool=True, cfg=cfg)
    keys = set(model.state_dict().keys())
    expected = {
        "layers.0.kernel1_1",
        "layers.0.kernel1_2",
        "layers.0.kernel2_1",
        "layers.1.kernel1_1",
        "layers.1.kernel1_2",
        "layers.1.kernel2_1",
    }
    assert expected.issubset(keys), f"Missing: {expected - keys}"
    # `nl_core.coeffs` is `persistent=False`, so it should not be in state_dict.
    assert not any("nl_core.coeffs" in k for k in keys)


# ---------------------------------------------------------------------------
# Chip-level identity equivalence (photonic-dominant forward collapses
# to paper-faithful forward at MZM identity initialization).
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not COEFF_PATH.exists(), reason="coefficient.mat not staged")
def test_chip_level_with_identity_mzm_matches_paper_faithful():
    """`ChipLevelPINMNIST4` at MZM identity should produce identical logits to `PaperPINMNIST4`."""
    torch.manual_seed(100)
    cfg = PaperDevicePINChipConfig(coeff_path=str(COEFF_PATH))

    faithful = PaperPINMNIST4(num_layer=2, nl_bool=True, cfg=cfg).double().eval()
    chip = ChipLevelPINMNIST4(num_layer=2, nl_bool=True, cfg=cfg).double().eval()

    # Copy faithful's random core weights into chip.core so both forwards share
    # the MZI/MZM-output parameters — MZMs stay at identity in chip.
    chip.core.load_state_dict(faithful.state_dict(), strict=True)

    x = torch.randn(3, 4, 8, dtype=torch.complex128)
    with torch.no_grad():
        y_faithful = faithful(x)
        y_chip = chip(x)

    # At MZM identity (amp≈1-eps, phase=0, init_std=0), the input/output MZMs
    # each apply (1-eps)·exp(j·0)=1-eps per channel. Over the two MZM
    # stages, logits are scaled by (1-eps)^4 (two couplers × amp² from the
    # |y|² readout). With eps=1e-6, the scale is ~1 - 4e-6; allow tight tol.
    atol = 1e-4
    assert torch.allclose(y_faithful, y_chip, atol=atol), (
        f"max abs diff: {(y_faithful - y_chip).abs().max().item():.2e}"
    )
