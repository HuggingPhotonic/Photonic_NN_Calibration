#!/usr/bin/env python3
"""Standalone <5 s CPU-only demonstration of physics-informed port tracking.

Runs out of the box with zero external downloads or GPUs. Demonstrates:
  - 8-mode Clements MZI photonic mesh (d = 56): threshold-free observability
    eta_{perp,SNR} and 25-window tracking comparing EKF FAB vs. MM vs. WEAK vs. Uncalibrated.

Usage:
    python examples/quickstart_cpu_demo.py
    python examples/quickstart_cpu_demo.py --mode optical --plot demo_optical.png
"""

from __future__ import annotations

from porttrack.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
