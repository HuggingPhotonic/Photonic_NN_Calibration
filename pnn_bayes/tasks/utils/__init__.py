"""Task-level utilities shared across architectures (§2.3–§2.5).

Modules live here when their logic is architecture-agnostic:
    drift.py           — drift/noise injection (static fabrication, dynamic AR(1), mixed)
    window_loop.py     — online calibration window loop (predict → probe → fit → control)
    probe.py           — eye-basis and Hadamard-style probe construction
    metrics.py         — R (gap-closure), coverage, AUC, bootstrap utilities

Architecture-specific code (forward model, prior tensor packing) belongs in
`src/calibrator/<arch>.py`, not here.
"""
