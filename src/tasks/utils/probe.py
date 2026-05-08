"""Probe bank construction, information-based selection, and measurement.

Probe families (matching legacy v10.py:479-505 construction order):
    0. eye-basis      — n_modes one-hot probes (identifiability anchor)
    1. adjacent pairs — n_modes-1 unit-power two-mode probes
    2. harmonics      — 2 · max_harmonic cosine probes (low-freq content)
    3. random         — n_random uniform(0, 1) probes

Each probe is power-normalized so its total input power equals `n_modes`.

Forward-fn contract (arch-agnostic):
    forward_fn(params, probes) -> predictions
      params: (n_params,)                       # flat latent
      probes: (K, n_inputs)                     # one probe per row
      predictions: (K, n_outputs)               # per-probe measurement

Scoring uses MC samples of the flat latent that the caller provides.
This decouples the module from architecture-specific prior grouping
(e.g. per-layer residuals for MZI meshes, per-heater for MRR banks).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import torch


@dataclass(frozen=True)
class ProbeFamilyLayout:
    """Construction-order boundaries of the probe families.

    For a bank built by `build_probe_bank(n_modes, n_random, ...)`:
        [0, eye_end)              — eye-basis
        [eye_end, pair_end)       — adjacent pairs
        [pair_end, harmonic_end)  — harmonics
        [harmonic_end, total)     — random
    """

    n_modes: int
    eye_end: int
    pair_end: int
    harmonic_end: int
    total: int

    @property
    def max_harmonic(self) -> int:
        return max(1, min(4, self.n_modes // 4))


def _normalize_probe_powers(probes: torch.Tensor, n_modes: int) -> torch.Tensor:
    return probes / (probes.sum(dim=1, keepdim=True) + 1e-12) * float(n_modes)


def build_probe_bank(
    n_modes: int,
    n_random: int = 8,
    *,
    seed: int = 0,
    include_pairs: bool = True,
    include_harmonics: bool = True,
) -> tuple[torch.Tensor, ProbeFamilyLayout]:
    """Construct a diverse probe bank plus its family layout.

    Matches legacy `build_probe_bank` (v10.py:479-505) when both
    `include_pairs` and `include_harmonics` are True.
    """
    if n_modes < 1:
        raise ValueError("n_modes must be >= 1")

    probes: list[torch.Tensor] = [torch.eye(n_modes, dtype=torch.float32)]
    eye_end = n_modes

    if include_pairs and n_modes >= 2:
        pair_probes = []
        for idx in range(n_modes - 1):
            pair = torch.zeros(n_modes, dtype=torch.float32)
            pair[idx] = 1.0
            pair[idx + 1] = 1.0
            pair_probes.append(pair)
        probes.append(torch.stack(pair_probes, dim=0))
        pair_end = eye_end + len(pair_probes)
    else:
        pair_end = eye_end

    max_harmonic = max(1, min(4, n_modes // 4))
    if include_harmonics and n_modes >= 2:
        mode_axis = torch.linspace(0.0, 1.0, n_modes, dtype=torch.float32)
        harmonic_probes = []
        for k in range(1, max_harmonic + 1):
            for phase in (0.0, 0.5 * math.pi):
                harmonic = 1.1 + torch.cos(2.0 * math.pi * k * mode_axis + phase)
                harmonic_probes.append(torch.clamp(harmonic, min=1e-4))
        probes.append(torch.stack(harmonic_probes, dim=0))
        harmonic_end = pair_end + len(harmonic_probes)
    else:
        harmonic_end = pair_end

    if n_random > 0:
        g = torch.Generator().manual_seed(seed)
        random_probes = torch.rand(n_random, n_modes, generator=g, dtype=torch.float32)
        probes.append(random_probes)

    probe_bank = torch.cat(probes, dim=0)
    total = probe_bank.shape[0]
    probe_bank = _normalize_probe_powers(probe_bank, n_modes)
    layout = ProbeFamilyLayout(
        n_modes=n_modes,
        eye_end=eye_end,
        pair_end=pair_end,
        harmonic_end=harmonic_end,
        total=total,
    )
    return probe_bank, layout


ForwardFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


@torch.no_grad()
def score_probe_bank_by_predictive_variance(
    forward_fn: ForwardFn,
    param_samples: torch.Tensor,
    probe_bank: torch.Tensor,
) -> torch.Tensor:
    """MC predictive variance averaged over output dim, per probe.

    `param_samples` has shape (n_mc, n_params). Returns (K,) scores.
    The caller can include the prior/posterior mean as sample 0 to
    reproduce the legacy behavior (v10.py:524-541).
    """
    if param_samples.dim() != 2:
        raise ValueError("param_samples must be (n_mc, n_params)")
    if param_samples.shape[0] < 2:
        raise ValueError("need at least 2 MC samples to compute variance")

    predictions = []
    for i in range(param_samples.shape[0]):
        predictions.append(forward_fn(param_samples[i], probe_bank))
    pred_stack = torch.stack(predictions, dim=0)  # (n_mc, K, ...)
    predictive_var = pred_stack.var(dim=0, unbiased=False)
    while predictive_var.dim() > 1:
        predictive_var = predictive_var.mean(dim=-1)
    return predictive_var


@torch.no_grad()
def select_informative_probes(
    forward_fn: ForwardFn,
    param_samples: torch.Tensor,
    candidate_probe_bank: torch.Tensor,
    layout: ProbeFamilyLayout,
    *,
    total_count: int,
    anchor_count: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Family-stratified greedy probe selection with eye-basis anchor.

    Port of `v10.py:548-631`:
      * `anchor_count` evenly-spaced eye-basis probes are selected first
        to guarantee identifiability of per-mode structure.
      * Each remaining family (pair, harmonic, random) gets a budget
        reserving at least one slot for every subsequent family, then
        greedy-tops within the family by predictive-variance score.
      * Any shortfall is filled from the highest remaining scores.

    Returns (selected_probes, selected_indices, selected_scores).
    """
    total_candidates = candidate_probe_bank.shape[0]
    scores = score_probe_bank_by_predictive_variance(
        forward_fn, param_samples, candidate_probe_bank
    )
    if total_candidates <= total_count:
        idx = torch.arange(total_candidates, device=candidate_probe_bank.device)
        return candidate_probe_bank, idx, scores

    dev = candidate_probe_bank.device
    eye_end = min(layout.eye_end, total_candidates)
    pair_end = min(layout.pair_end, total_candidates)
    harmonic_end = min(layout.harmonic_end, total_candidates)
    family_slices = [
        torch.arange(0, eye_end, device=dev),
        torch.arange(eye_end, pair_end, device=dev),
        torch.arange(pair_end, harmonic_end, device=dev),
        torch.arange(harmonic_end, total_candidates, device=dev),
    ]

    anchor_count = min(anchor_count, total_count, eye_end)
    if anchor_count > 0:
        anchor_idx = (
            torch.linspace(0, eye_end - 1, steps=anchor_count, device=dev)
            .round()
            .long()
            .unique()
        )
    else:
        anchor_idx = torch.empty(0, dtype=torch.long, device=dev)

    selected_parts: list[torch.Tensor] = [anchor_idx] if anchor_idx.numel() > 0 else []
    masked_scores = scores.clone()
    if anchor_idx.numel() > 0:
        masked_scores[anchor_idx] = -torch.inf

    remaining = max(total_count - int(anchor_idx.numel()), 0)
    family_count = len(family_slices) - 1
    remaining_slots = remaining
    for offset, family in enumerate(family_slices[1:]):
        families_left = family_count - offset
        if remaining_slots <= 0 or family.numel() == 0:
            continue
        min_reserve = max(families_left - 1, 0)
        max_budget = max(remaining_slots - min_reserve, 0)
        target_budget = max(1, remaining_slots // max(families_left, 1))
        budget = min(target_budget, max_budget, int(family.numel()))
        if budget <= 0:
            continue
        family_scores = masked_scores[family]
        top_local = family[torch.topk(family_scores, k=budget).indices]
        selected_parts.append(top_local)
        masked_scores[top_local] = -torch.inf
        remaining_slots -= budget

    if selected_parts:
        selected_idx = torch.cat(selected_parts, dim=0).unique(sorted=True)
    else:
        selected_idx = torch.empty(0, dtype=torch.long, device=dev)
    if selected_idx.numel() < total_count:
        fill_count = total_count - int(selected_idx.numel())
        fill_idx = torch.topk(masked_scores, k=fill_count).indices
        selected_idx = torch.cat([selected_idx, fill_idx], dim=0).unique(sorted=True)
    selected_idx = selected_idx[:total_count]
    return candidate_probe_bank[selected_idx], selected_idx, scores[selected_idx]


@torch.no_grad()
def measure_probe_statistics(
    forward_fn: ForwardFn,
    probe_powers: torch.Tensor,
    params_true: torch.Tensor,
    *,
    readout_std: float,
    n_reads: int,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Repeated-measurement mean/variance under additive Gaussian noise.

    Port of `v10.py:635-663`. Additive-Gaussian model at the output
    dimension — architecture-specific noise (e.g. signal-dependent
    shot noise) should be handled by wrapping `forward_fn` so that the
    returned tensor is already noisy; then set `readout_std=0`.
    """
    n_reads = max(int(n_reads), 1)
    measurements = []
    for _ in range(n_reads):
        I_clean = forward_fn(params_true, probe_powers)
        if readout_std > 0:
            noise = readout_std * torch.randn(
                I_clean.shape,
                device=I_clean.device,
                dtype=I_clean.dtype,
                generator=generator,
            )
            I_meas = I_clean + noise
        else:
            I_meas = I_clean
        measurements.append(I_meas)
    I_stack = torch.stack(measurements, dim=0)
    I_mean = I_stack.mean(dim=0)
    if n_reads > 1:
        I_var = I_stack.var(dim=0, unbiased=False)
    else:
        I_var = torch.full_like(I_mean, readout_std ** 2)
    floor = max(readout_std ** 2 / n_reads, 1e-8)
    I_var = torch.clamp(I_var, min=floor)
    return I_mean, I_var


__all__ = [
    "ProbeFamilyLayout",
    "ForwardFn",
    "build_probe_bank",
    "score_probe_bank_by_predictive_variance",
    "select_informative_probes",
    "measure_probe_statistics",
]
