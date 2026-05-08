"""Gauge-corrected operator fidelity: how much of G3's gap is output-phase-gauge?

Claim (§2.3.6): the operator-fidelity G3 gate ≥ 0.90 fails under raw F
because classification is invariant to output-mode phase rotations while
the operator F is not. If the *gauge-corrected* F — optimised over
diagonal output-phase rotations — crosses 0.90, the G3 failure is a
metric-gauge issue, not a functional calibration failure.

For each window in a seed's record we compute:
  F_raw   = | tr(U_cal† U_ref) |² / N²
  F_gauge = max_α | tr((diag e^{iα}) U_cal)† U_ref) |² / N²
with α ∈ R^N optimised by 200 Adam steps (lr=0.05).

U_cal here is approximated from the recorded posterior_mean (the VI
estimate of z_true), since the actual z_cal after shrinkage +
safety-floor is not stored. The comparison therefore reports the best
gauge-aligned fidelity the *posterior* could achieve against the oracle
— a tight upper bound on what any shrinkage controller could commit.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

# The script lives in scripts/; add the repo root to the path.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.calibrator import build_clements_mesh, clements_unitary


def F_raw(U_a: torch.Tensor, U_b: torch.Tensor) -> float:
    n = U_a.shape[0]
    tr = torch.einsum("ij,ij->", U_a.conj(), U_b).abs().pow(2)
    return float(tr.item() / (n * n))


def F_gauge(U_a: torch.Tensor, U_b: torch.Tensor, n_iter: int = 200,
            lr: float = 0.05) -> tuple[float, np.ndarray]:
    n = U_a.shape[0]
    alpha = torch.zeros(n, requires_grad=True)
    opt = torch.optim.Adam([alpha], lr=lr)
    for _ in range(n_iter):
        opt.zero_grad()
        D = torch.diag(torch.exp(1j * alpha.to(torch.complex64)))
        U_da = D @ U_a
        tr = torch.einsum("ij,ij->", U_da.conj(), U_b).abs().pow(2)
        loss = -(tr / (n * n))
        loss.backward()
        opt.step()
    with torch.no_grad():
        D = torch.diag(torch.exp(1j * alpha.to(torch.complex64)))
        f = F_raw(D @ U_a, U_b)
    return f, alpha.detach().numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-file", type=Path, required=True)
    ap.add_argument("--n-modes", type=int, default=16)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--field", type=str, default="z_cal",
                    choices=["posterior_mean", "z_true", "z_cal"],
                    help="Which phase vector to use as U_cal. 'z_cal' is"
                         " reconstructed from z_uncal + control_cumulative"
                         " (i.e. the controller-committed state including"
                         " safety-floor decisions — the one G3 gates on).")
    args = ap.parse_args()

    d = json.loads(args.seed_file.read_text())
    if not isinstance(d, list) or not d:
        raise ValueError(f"{args.seed_file} is not a non-empty list of windows")

    mesh = build_clements_mesh(args.n_modes)
    out = []
    for w, rec in enumerate(d):
        z_ref = torch.tensor(rec["z_ref"], dtype=torch.float32)
        if args.field == "z_cal":
            z_uncal = torch.tensor(rec["z_uncal"], dtype=torch.float32)
            control_cumulative = torch.tensor(
                rec["control_cumulative"], dtype=torch.float32
            )
            z_cal = z_uncal + control_cumulative
        else:
            z_cal = torch.tensor(rec[args.field], dtype=torch.float32)
        U_ref = clements_unitary(mesh, z_ref)
        U_cal = clements_unitary(mesh, z_cal)
        f_raw = F_raw(U_cal, U_ref)
        f_gauge, alpha = F_gauge(U_cal, U_ref)
        out.append({
            "window": w,
            "F_raw": f_raw,
            "F_gauge": f_gauge,
            "gauge_gap": f_gauge - f_raw,
            "alpha": alpha.tolist(),
            "recorded_fid_cal": rec.get("fid_cal"),
        })

    # Summary
    f_raw_mean = float(np.mean([o["F_raw"] for o in out]))
    f_gauge_mean = float(np.mean([o["F_gauge"] for o in out]))
    gap_mean = f_gauge_mean - f_raw_mean
    summary = {
        "seed_file": str(args.seed_file),
        "n_windows": len(out),
        "F_raw_mean": f_raw_mean,
        "F_gauge_mean": f_gauge_mean,
        "mean_gauge_gap": gap_mean,
        "G3_threshold": 0.90,
        "F_raw_crosses_G3": f_raw_mean >= 0.90,
        "F_gauge_crosses_G3": f_gauge_mean >= 0.90,
        "per_window": out,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2))
    print(f"wrote {args.out}")
    print(f"F_raw   mean = {f_raw_mean:.4f}")
    print(f"F_gauge mean = {f_gauge_mean:.4f}  (gap = {gap_mean:+.4f})")
    print(f"G3 threshold = 0.90 : raw {'CROSSES' if f_raw_mean>=0.9 else 'MISSES'} | "
          f"gauge {'CROSSES' if f_gauge_mean>=0.9 else 'MISSES'}")


if __name__ == "__main__":
    main()
