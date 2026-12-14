#!/usr/bin/env python3
"""Standalone <5 s CPU-only demonstration of physics-informed port tracking.

Runs out of the box with zero external downloads or GPUs. Demonstrates:
  1. 8-mode Clements MZI photonic mesh (d = 56): threshold-free observability
     eta_{perp,SNR} and 25-window tracking comparing EKF FAB vs MM vs WEAK vs Uncalibrated.
  2. 832-cell IBM mushroom-PCM crossbar (d = 416, 20 s to 10^7 s ~ 4 months):
     PHYS mean decay vs Online scalar a_hat vs Zero-mean EKF vs read-only GDC.

Usage:
    python examples/quickstart_cpu_demo.py
    python examples/quickstart_cpu_demo.py --mode optical --plot demo_optical.png
"""

from __future__ import annotations

from porttrack.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
