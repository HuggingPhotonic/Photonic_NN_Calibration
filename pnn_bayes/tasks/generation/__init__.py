"""Dynamic-task generation modules for paper §2.5 (Sequential calibration
tracks dynamic drift in online deployment).

Primary task: PIN motion generation on MSR-Action3D (Yan 2025 Fig 4 pipeline).

Exports are populated lazily; see `pin_motion_forward.py` for the parameterized
PIN motion model that accepts external θ/φ (MZI phase) + detune (NL coef)
latents for Bayesian calibration.
"""
