"""IBM aihwkit-calibrated phase-change memory (PCM) crossbar & drift simulator (Eq. 5).

Device physics coefficients match IBM ``aihwkit`` (commit ``86681d9``):
  * :class:`PCMLikeDevice`: single mushroom-type cell (``g_max = 25 uS``, ``t0 = 20 s``,
    ``t_read = 250 ns``; Nandakumar et al. 2019, Joshi et al. 2020, Rasch et al. 2021).
  * :class:`Hermes2Device`: two-device PCM cell (``g_max = 20.7 uS``, ``t0 = 300 s``,
    ``t_read = 512 ns``; Le Gallo et al. 2023).

Includes:
  * Exact folded-normal moment-generating function for per-window drift factors ``E[r]``, ``E[r^2]``.
  * Two-layer differential PCM crossbar MLP (``16 -> 16 -> 10``, ``d = 416`` weights / ``832`` cells).
  * Device-level true world supporting ``"ideal"``, ``"age_preserving"`` incremental trims,
    and ``"reset_clock"`` melt-quench refreshes (reproducing Fig. 8D-F & Table S47).
  * Online scalar decay estimator ``a_hat`` and read-only Global Drift Compensation (GDC).
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from scipy import special
import torch

from .base import AnalogCircuit

SQRT2PI = math.sqrt(2.0 * math.pi)
PCMWriteMode = Literal["ideal", "age_preserving", "reset_clock"]


class PCMLikeDevice:
    """IBM mushroom-cell PCM conductance-drift and 1/f read-noise model."""

    name: str = "pcmlike"
    g_max: float = 25.0
    t0: float = 20.0
    t_read: float = 250.0e-9
    prog_coeff: tuple[float, ...] = (0.26348, 1.9650, -1.1731)
    prog_ref: float = 25.0

    def sigma_prog(self, g_target: np.ndarray | float) -> np.ndarray:
        x = np.asarray(g_target, dtype=np.float64) / self.g_max
        mat = np.ones_like(x)
        sig = np.full_like(x, self.prog_coeff[0], dtype=np.float64)
        for c in self.prog_coeff[1:]:
            mat = mat * x
            sig = sig + mat * c
        return sig * (self.g_max / self.prog_ref)

    def nu_params(self, g_target: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
        g = np.maximum(np.abs(np.asarray(g_target, dtype=np.float64) / self.g_max), 1e-7)
        mu = np.clip(-0.0155 * np.log(g) + 0.0244, 0.049, 0.1)
        sd = np.clip(-0.0125 * np.log(g) - 0.0059, 0.008, 0.045)
        return mu, sd

    def q_s(self, g_prog: np.ndarray | float) -> np.ndarray:
        x = np.abs(np.asarray(g_prog, dtype=np.float64)) / self.g_max
        return np.minimum(0.0088 / np.maximum(x**0.65, 1e-3), 0.2)


class Hermes2Device(PCMLikeDevice):
    """IBM two-device PCM conductance-drift and 1/f read-noise model."""

    name: str = "hermes2"
    g_max: float = 20.7
    t0: float = 300.0
    t_read: float = 512.0e-9
    prog_coeff: tuple[float, ...] = (0.16603222, 4.71806468, -8.48101252, 4.68961419)
    prog_ref: float = 20.7

    def nu_params(self, g_target: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
        g = np.maximum(np.abs(np.asarray(g_target, dtype=np.float64) / self.g_max), 1e-7)
        lg = np.log(g)
        mu = np.where(
            g < 0.0945,
            np.clip(-0.0387 * lg - 0.0182, 0.0720, 0.13),
            -0.0436 * g**2 - 0.0126 * g + 0.0736,
        )
        sd = np.where(
            g < 0.3055,
            np.clip(-0.0117 * lg - 0.0057, 0.0091, 0.04),
            -0.0118 * g**2 + 0.0093 * g + 0.0073,
        )
        return mu, sd

    def q_s(self, g_prog: np.ndarray | float) -> np.ndarray:
        g = np.abs(np.asarray(g_prog, dtype=np.float64)) / self.g_max
        lg = np.log(g)
        low = np.clip(-0.0117 * lg - 0.0069, 0.015, 0.04)
        high = 0.0069 * g**3 - 0.0280 * g**2 + 0.0211 * g + 0.0123
        return np.where(g < 0.16, low, high)


def fold_mgf(s: np.ndarray | float, mu: np.ndarray | float, sd: np.ndarray | float) -> np.ndarray:
    """Closed-form folded-normal MGF ``E[exp(-s |X|)]`` for ``X ~ N(mu, sd^2)``."""
    s_arr = np.asarray(s, dtype=np.float64)
    mu_arr = np.asarray(mu, dtype=np.float64)
    sd_arr = np.asarray(sd, dtype=np.float64)
    a = np.exp(-s_arr * mu_arr + 0.5 * (s_arr * sd_arr) ** 2) * special.ndtr(mu_arr / sd_arr - s_arr * sd_arr)
    b = np.exp(s_arr * mu_arr + 0.5 * (s_arr * sd_arr) ** 2) * special.ndtr(-mu_arr / sd_arr - s_arr * sd_arr)
    return a + b


def window_drift_factors(
    device: PCMLikeDevice,
    g_target: np.ndarray,
    t_start: float,
    t_end: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact per-device moments ``(E[r], E[r^2])`` for ``r = (t_end / t_start)^{-nu}`` (Eq. 5)."""
    mu, sd = device.nu_params(g_target)
    delta_lnt = math.log(t_end / t_start)
    return fold_mgf(delta_lnt, mu, sd), fold_mgf(2.0 * delta_lnt, mu, sd)


def pcm_log_timestamps(
    t_start: float = 20.0,
    t_end: float = 1.0e7,
    n_windows: int = 30,
) -> np.ndarray:
    """Log-spaced retention timestamps from 20 s to 10^7 s (~4 months)."""
    return np.geomspace(t_start, t_end, n_windows + 1)


class PCMCrossbar(AnalogCircuit):
    """Two-layer differential PCM crossbar ReLU network (``in -> hidden -> out``).

    Default dimensions (``16 -> 16 -> 10``) match the manuscript's 416-weight /
    832-cell crossbar benchmark, where each signed weight ``z_j = G_j^+ - G_j^-``
    is expressed in microsiemens (uS) and scaled by fixed digital tile gains
    ``(alpha1, alpha2)``.
    """

    def __init__(
        self,
        in_dim: int = 16,
        hidden_dim: int = 16,
        out_dim: int = 10,
        *,
        alpha1: float = 1.0 / 25.0,
        alpha2: float = 1.0 / 25.0,
        adc_sigma: float = 0.02,
        device_model: PCMLikeDevice | None = None,
    ) -> None:
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.out_dim = int(out_dim)
        self.n_w1 = self.hidden_dim * self.in_dim
        self.n_w2 = self.out_dim * self.hidden_dim
        self.alpha1 = float(alpha1)
        self.alpha2 = float(alpha2)
        self.adc_sigma = float(adc_sigma)
        self.device_model = PCMLikeDevice() if device_model is None else device_model

    @property
    def state_dim(self) -> int:
        return self.n_w1 + self.n_w2

    @property
    def block_slices(self) -> dict[str, slice]:
        return {
            "layer1": slice(0, self.n_w1),
            "layer2": slice(self.n_w1, self.state_dim),
        }

    def forward_logits(self, z: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
        """Compute clean two-layer ReLU MLP logits ``W2 ReLU(W1 x)``."""
        z64 = z.to(torch.float64)
        x = inputs.to(dtype=torch.float64, device=z64.device)
        W1 = self.alpha1 * z64[: self.n_w1].reshape(self.hidden_dim, self.in_dim)
        W2 = self.alpha2 * z64[self.n_w1 :].reshape(self.out_dim, self.hidden_dim)
        h = torch.relu(x @ W1.T)
        return h @ W2.T

    def forward_probes(self, z: torch.Tensor, probes: torch.Tensor) -> torch.Tensor:
        return self.forward_logits(z, probes).reshape(-1)

    def observation_std(self, y_clean: torch.Tensor) -> torch.Tensor:
        return torch.full_like(y_clean.detach().to(torch.float64), self.adc_sigma)

    def build_physics_transition(
        self,
        z_ref: torch.Tensor,
        t_start: float,
        t_end: float,
        *,
        nu_bias_scale: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute Eq. (5) per-weight contraction ``a_j`` and process variance ``q_j``.

        Returns ``(drift_diag, process_std)`` in float64 microsiemens.
        """
        g_abs = np.abs(z_ref.detach().cpu().numpy().astype(np.float64))
        mu, sd = self.device_model.nu_params(g_abs)
        mu = mu * float(nu_bias_scale)
        delta_lnt = math.log(t_end / t_start)
        e_r = fold_mgf(delta_lnt, mu, sd)
        e_r2 = fold_mgf(2.0 * delta_lnt, mu, sd)
        var_r = np.maximum(e_r2 - e_r**2, 0.0)
        q_s2 = self.device_model.q_s(np.maximum(g_abs, 1e-3)) ** 2
        lam_inc = math.log((t_end + self.device_model.t_read) / (t_start + self.device_model.t_read))
        q_var = (g_abs**2) * (var_r + e_r2 * q_s2 * lam_inc) + 1e-8
        return (
            torch.from_numpy(e_r).to(dtype=torch.float64, device=z_ref.device),
            torch.from_numpy(np.sqrt(np.maximum(q_var, 1e-12))).to(dtype=torch.float64, device=z_ref.device),
        )


class PCMDriftWorld:
    """Device-level power-law conductance drift + log-time 1/f noise simulator.

    Supports exact comparison of:
      * ``write_mode="ideal"``: noiseless exact conductance write-back.
      * ``write_mode="age_preserving"``: noisy incremental pulse write
        (``sigma_prog`` noise) preserving each cell's aged relaxation clock ``t_w``.
      * ``write_mode="reset_clock"``: noisy melt-quench write resetting the written
        cell's relaxation clock back to ``t_0``, triggering rapid early decay.
    """

    def __init__(
        self,
        z_ref: torch.Tensor,
        device_model: PCMLikeDevice | None = None,
        *,
        prog_noise: bool = True,
        seed: int = 0,
    ) -> None:
        self.device_model = PCMLikeDevice() if device_model is None else device_model
        self.rng = np.random.default_rng(seed)
        self.z_ref = z_ref.detach().cpu().numpy().astype(np.float64).copy()
        self.d = self.z_ref.size
        self.sign = np.where(self.z_ref >= 0.0, 1.0, -1.0)
        self.g_target = np.abs(self.z_ref)

        # Initial programming with or without programming noise
        if prog_noise:
            sig0 = self.device_model.sigma_prog(self.g_target)
            self.g_prog = np.maximum(0.0, self.g_target + sig0 * self.rng.standard_normal(self.d))
        else:
            self.g_prog = self.g_target.copy()

        mu_nu, sd_nu = self.device_model.nu_params(self.g_target)
        self.nu = np.abs(mu_nu + sd_nu * self.rng.standard_normal(self.d))
        self.q_s = self.device_model.q_s(np.maximum(self.g_prog, 1e-3))

        # Per-cell aging clock origin (initialized at t0 for all cells)
        self.cell_age = np.full(self.d, self.device_model.t0, dtype=np.float64)
        self.D = self.g_prog.copy()
        lam0 = math.log((self.device_model.t0 + self.device_model.t_read) / (2.0 * self.device_model.t_read))
        self.F = np.abs(self.D) * self.q_s * math.sqrt(max(lam0, 0.0)) * self.rng.standard_normal(self.d)

    @property
    def conductance(self) -> np.ndarray:
        return np.maximum(0.0, self.D + self.F)

    @property
    def signed_weights(self) -> torch.Tensor:
        return torch.from_numpy(self.sign * self.conductance).to(torch.float64)

    def advance(self, dt: float) -> torch.Tensor:
        """Advance physical aging clocks by ``dt`` seconds (power-law + 1/f increment)."""
        t_prev = self.cell_age
        t_next = t_prev + float(dt)
        ratio = (t_next / t_prev) ** (-self.nu)
        self.D = ratio * self.D
        dlam = np.log((t_next + self.device_model.t_read) / (t_prev + self.device_model.t_read))
        self.F = ratio * self.F + np.abs(self.D) * self.q_s * np.sqrt(np.maximum(dlam, 0.0)) * self.rng.standard_normal(self.d)
        self.cell_age = t_next
        return self.signed_weights

    def apply_write(
        self,
        delta_u: torch.Tensor,
        *,
        write_mode: PCMWriteMode = "age_preserving",
        write_mask: torch.Tensor | None = None,
    ) -> float:
        """Commit signed conductance correction ``delta_u`` onto physical PCM cells.

        Returns the fraction of active cells written.
        """
        du = delta_u.detach().cpu().numpy().astype(np.float64)
        if write_mask is None:
            mask = np.abs(du) > 1e-12
        else:
            mask = write_mask.detach().cpu().numpy().astype(bool)

        if not np.any(mask):
            return 0.0

        # Map signed update back onto active cell conductance magnitude
        delta_g = self.sign * du
        new_g = np.maximum(0.0, self.conductance + delta_g)
        if write_mode != "ideal":
            sig = self.device_model.sigma_prog(new_g)
            new_g = np.maximum(0.0, new_g + sig * self.rng.standard_normal(self.d))

        self.D = np.where(mask, new_g, self.D)
        self.F = np.where(mask, 0.0, self.F)

        if write_mode == "reset_clock":
            # Melt-quench resets structural relaxation clock back to t0
            self.cell_age = np.where(mask, self.device_model.t0, self.cell_age)
            self.q_s = np.where(mask, self.device_model.q_s(np.maximum(new_g, 1e-3)), self.q_s)

        return float(np.mean(mask))


def estimate_online_scalar_decay(
    y_ref: torch.Tensor,
    y_obs: torch.Tensor,
    *,
    num_layers: int = 2,
    clip_range: tuple[float, float] = (0.5, 1.05),
) -> float:
    """Estimate online scalar per-layer decay factor ``a_hat`` from unlabeled probes.

    Because a 2-layer bias-free ReLU MLP scales homogeneously as ``alpha^2``,
    matching probe output norms yields ``a_hat = (||y_obs|| / ||y_ref||)^{1/L}``
    (or closed-form least-squares ratio ``<y_ref, y_obs> / ||y_ref||^2``).
    """
    yr = y_ref.detach().to(torch.float64).reshape(-1)
    yo = y_obs.detach().to(torch.float64).reshape(-1)
    denom = float(torch.dot(yr, yr).clamp_min(1e-12).item())
    gain_total = max(float(torch.dot(yr, yo).item()) / denom, 1e-6)
    a_hat = gain_total ** (1.0 / float(num_layers))
    return float(np.clip(a_hat, clip_range[0], clip_range[1]))


def apply_gdc_rescaling(logits_drifted: torch.Tensor, y_ref_probes: torch.Tensor, y_obs_probes: torch.Tensor) -> torch.Tensor:
    """Read-only Global Drift Compensation (GDC): scalar output rescaling via probe norm."""
    yr = y_ref_probes.detach().to(torch.float64).reshape(-1)
    yo = y_obs_probes.detach().to(torch.float64).reshape(-1)
    scale = float(torch.dot(yr, yo).item() / torch.dot(yo, yo).clamp_min(1e-12).item())
    return logits_drifted * scale
