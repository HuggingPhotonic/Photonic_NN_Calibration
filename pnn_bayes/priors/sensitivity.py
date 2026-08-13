from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from .fabrication import LUT2D


@dataclass(frozen=True)
class SensitivityResult:
    """Local sensitivity of a pushed parameter to geometry variables.

    `grads[name]` is the partial derivative ∂f/∂<name> evaluated at the
    nominal geometry, where f is the LUT value. `linearized_std` is the
    first-order error-propagation estimate
        sigma_f ≈ sqrt(sum_i (∂f/∂x_i · sigma_{x_i})^2)
    which is exact for a locally-linear f. Divergence from the MC std
    quantifies how nonlinear the local LUT is over the geometry window.
    """

    grads: dict[str, float]
    linearized_std: float


def gradient_fields(lut: LUT2D) -> tuple[np.ndarray, np.ndarray]:
    """Central-difference ∂f/∂x and ∂f/∂y on the LUT grid.

    Handles NaNs by filling with the nan-mean of `values` first; NaNs in
    a structured LUT usually mean an unphysical (gap, Lc) corner that
    should not be sampled anyway (clip to the LUT domain).
    """
    v = lut.values
    if np.isnan(v).any():
        v = np.where(np.isnan(v), np.nanmean(v), v)
    dfdx = np.gradient(v, lut.x, axis=0)
    dfdy = np.gradient(v, lut.y, axis=1)
    return dfdx, dfdy


def grad_interpolators(lut: LUT2D) -> tuple[RegularGridInterpolator, RegularGridInterpolator]:
    """Bilinear interpolators for ∂f/∂x and ∂f/∂y."""
    dfdx, dfdy = gradient_fields(lut)
    gx = RegularGridInterpolator((lut.x, lut.y), dfdx, bounds_error=False, fill_value=None)
    gy = RegularGridInterpolator((lut.x, lut.y), dfdy, bounds_error=False, fill_value=None)
    return gx, gy


def sensitivity_at_nominal(
    lut: LUT2D,
    nominal: Mapping[str, float],
    sigma: Mapping[str, float],
) -> SensitivityResult:
    """First-order propagation of Gaussian geometry uncertainty.

    Ordering convention: `nominal.keys()` must be (x_name, y_name) in
    the order that matches the LUT. Enforced here so that silent
    axis-swaps become a fail-fast error.
    """
    keys = list(nominal.keys())
    if len(keys) != 2 or keys[0] != lut.x_name or keys[1] != lut.y_name:
        raise ValueError(
            f"nominal keys {keys} must equal LUT axes ({lut.x_name}, {lut.y_name}) in order"
        )
    if set(sigma.keys()) != set(nominal.keys()):
        raise ValueError("sigma must share keys with nominal")

    gx, gy = grad_interpolators(lut)
    pt = np.array([[nominal[keys[0]], nominal[keys[1]]]])
    dfdx = float(gx(pt)[0])
    dfdy = float(gy(pt)[0])

    sx, sy = float(sigma[keys[0]]), float(sigma[keys[1]])
    lin_std = float(np.sqrt((dfdx * sx) ** 2 + (dfdy * sy) ** 2))

    return SensitivityResult(
        grads={keys[0]: dfdx, keys[1]: dfdy},
        linearized_std=lin_std,
    )


def finite_difference_check(
    lut: LUT2D,
    nominal: Mapping[str, float],
    *,
    rel_step: float = 1e-3,
) -> dict[str, float]:
    """Sanity check: ∂f/∂x via symmetric FD at the nominal point.

    Used by tests to verify that `sensitivity_at_nominal` agrees with a
    direct FD on the underlying interpolator. Returns a dict of
    {axis_name: FD_gradient}. `rel_step` is applied multiplicatively to
    each axis scale; absolute floor is 1e-12 to avoid zero steps for
    near-zero nominals.
    """
    interp = lut.interpolator()
    keys = list(nominal.keys())
    pt = np.array([nominal[k] for k in keys], dtype=np.float64)
    out: dict[str, float] = {}
    for i, k in enumerate(keys):
        scale = max(abs(pt[i]), 1.0) * rel_step
        scale = max(scale, 1e-12)
        pt_plus = pt.copy()
        pt_minus = pt.copy()
        pt_plus[i] += scale
        pt_minus[i] -= scale
        f_plus = float(interp(pt_plus[None, :])[0])
        f_minus = float(interp(pt_minus[None, :])[0])
        out[k] = (f_plus - f_minus) / (2.0 * scale)
    return out
