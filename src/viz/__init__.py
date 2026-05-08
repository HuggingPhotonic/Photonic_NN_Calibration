"""Visualization helpers for deployment-calibration experiments.

Keeps plotting code out of `src/tasks/` and `src/calibrator/` so those
stay import-light. Matplotlib is imported lazily inside each function.

Public API:
    apply_publication_style(preset='paper')   install rcParams for paper figures
    color_for(role)                           palette lookup by semantic role
    PALETTE                                   semantic colour dict (fab/mm/no/...)
"""

from .figure_style import PALETTE, apply_publication_style, color_for

__all__ = ["PALETTE", "apply_publication_style", "color_for"]
