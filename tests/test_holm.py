"""Holm-Bonferroni step-down correction — arithmetic + edge cases.

Pre-registration §4 names Holm as the correction for the confirmatory
family {A1, A2, A3, B1, C1}. The test values are hand-computed so the
reject/non-reject boundary can't silently drift under refactor.
"""
from __future__ import annotations

from src.stats.paired import holm_bonferroni


def test_hand_computed_five_hypothesis_family():
    """With n=5 and sorted p-values (0.001, 0.008, 0.039, 0.041, 0.90),
    the step-down factors are (5, 4, 3, 2, 1) so Holm-adjusted p-values
    are (0.005, 0.032, 0.117, 0.117, 0.90) after the cumulative-max step.
    At α=0.05 only the first two reject."""
    p = [0.001, 0.008, 0.039, 0.041, 0.90]
    out = holm_bonferroni(p, alpha=0.05)

    expected_adj = [0.005, 0.032, 0.117, 0.117, 0.90]
    expected_reject = [True, True, False, False, False]
    for (raw, adj, rej), p_raw, p_adj, r_exp in zip(
        out, p, expected_adj, expected_reject
    ):
        assert abs(raw - p_raw) < 1e-12
        assert abs(adj - p_adj) < 1e-6
        assert rej == r_exp


def test_preserves_input_order():
    """Unsorted input: result must be in the same positional order."""
    p = [0.9, 0.001, 0.04, 0.008, 0.041]
    out = holm_bonferroni(p, alpha=0.05)
    raws = [r for r, _, _ in out]
    assert raws == p  # positional preservation


def test_monotone_in_raw_p():
    """Sorted adjusted p is non-decreasing — a hallmark of the
    cumulative-max step that prevents non-monotone decisions."""
    p = [0.001, 0.004, 0.008, 0.02, 0.045, 0.9]
    out = holm_bonferroni(p, alpha=0.05)
    sorted_adj = sorted([adj for _, adj, _ in out])
    for a, b in zip(sorted_adj, sorted_adj[1:]):
        assert a <= b + 1e-12


def test_all_ones_rejects_nothing():
    p = [0.5, 0.7, 0.9, 1.0, 1.0]
    out = holm_bonferroni(p, alpha=0.05)
    assert not any(rej for _, _, rej in out)


def test_empty_input():
    assert holm_bonferroni([], alpha=0.05) == []
