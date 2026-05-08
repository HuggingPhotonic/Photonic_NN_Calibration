"""W1: probe-budget (K) sweep on the memristive cross-domain demo.

Tests whether the framework's recovery on the memristive substrate is bounded
by the information budget of the inverse problem (K probes against ~12,500
weights), or by some other limit.  The hypothesis: recovery monotonically
rises with K and saturates near the information-theoretic ceiling defined by
the linearised-Jacobian rank.

For each K, run 5 paired drift seeds x 50 deployment windows.  Approximate
total runtime on Nandi CPU: ~5 K x 340 s ≈ 30 min.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--K_values", type=int, nargs="+",
                        default=[32, 64, 128, 256, 512])
    parser.add_argument("--n_windows", type=int, default=50)
    parser.add_argument("--n_seeds", type=int, default=5)
    parser.add_argument("--n_hidden", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--delta_t", type=float, default=1_000_000.0)
    parser.add_argument("--out_root", type=Path, default=Path("outputs"))
    parser.add_argument("--tag", default="memristive_pilot_p1_Ksweep")
    args = parser.parse_args()

    for K in args.K_values:
        out_dir = args.out_root / f"{args.tag}_K{K}"
        print(f"\n{'=' * 60}\n=== K = {K} ({args.n_seeds} seeds x {args.n_windows} windows) ===\n{'=' * 60}")
        cmd = [
            sys.executable,
            "experiments/memristive_pilot/run_demo.py",
            "--n_windows", str(args.n_windows),
            "--n_seeds", str(args.n_seeds),
            "--K", str(K),
            "--n_hidden", str(args.n_hidden),
            "--epochs", str(args.epochs),
            "--device", args.device,
            "--delta_t", str(args.delta_t),
            "--out", str(out_dir),
        ]
        ret = subprocess.run(cmd)
        if ret.returncode != 0:
            print(f"[sweep_K] K={K} failed with returncode {ret.returncode}")
            sys.exit(ret.returncode)


if __name__ == "__main__":
    main()
