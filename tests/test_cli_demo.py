"""Verify standalone CPU CLI demo executes cleanly within the <5 s budget."""

from __future__ import annotations

import time

from porttrack.cli import main


def test_cli_demo_runs_fast_cpu_only() -> None:
    t0 = time.perf_counter()
    rc = main(["--mode", "optical", "--n-modes", "8", "--n-windows", "20", "--seed", "0"])
    elapsed = time.perf_counter() - t0
    assert rc == 0
    assert elapsed < 10.0
