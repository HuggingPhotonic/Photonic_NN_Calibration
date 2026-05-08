"""Quick side-by-side diff of IEKF baseline vs optimized runs.

Reads both JSON outputs from outputs/pcnn_pilot_hybrid/opt_smoke/{baseline,opt_v1}
and prints per-window accuracy_cal, post_std_mean, residual L2, and vi_steps.
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path


def _load_seed0(run_dir: Path) -> dict:
    hits = sorted(glob.glob(str(run_dir / "smoke_50w_*.json")))
    if not hits:
        print(f"no JSON under {run_dir}")
        sys.exit(1)
    with open(hits[0]) as f:
        return json.load(f)


def _fmt(v, n=3):
    return "----" if v is None else f"{v:.{n}f}"


def main() -> None:
    root = Path("outputs/pcnn_pilot_hybrid/opt_smoke")
    a = _load_seed0(root / "baseline")
    b = _load_seed0(root / "opt_v1")
    wa = a["seeds"][0]["windows"]
    wb = b["seeds"][0]["windows"]
    n = min(len(wa), len(wb))

    oracle = float(a.get("accuracy_oracle", wa[0].get("accuracy_oracle") or 0.0))
    print(f"oracle: {oracle:.3f}")
    print(f"{'w':>2}  {'unc':>6}  {'cal_B':>6} {'cal_O':>6} {'Δ':>6}  "
          f"{'post_B':>8} {'post_O':>8}  {'res_B':>8} {'res_O':>8}  {'stp_B':>5} {'stp_O':>5}")
    avg_cal_b = 0.0
    avg_cal_o = 0.0
    for w in range(n):
        rb = wa[w]; ro = wb[w]
        cb, co = rb["accuracy_cal"], ro["accuracy_cal"]
        avg_cal_b += cb
        avg_cal_o += co
        print(
            f"{w:>2}  {_fmt(rb['accuracy_uncal']):>6}  "
            f"{_fmt(cb):>6} {_fmt(co):>6} {co-cb:+.3f}  "
            f"{_fmt(rb['post_std_mean'],4):>8} {_fmt(ro['post_std_mean'],4):>8}  "
            f"{_fmt(rb['residual_true_minus_hat_l2'],3):>8} "
            f"{_fmt(ro['residual_true_minus_hat_l2'],3):>8}  "
            f"{rb['vi_steps']:>5} {ro['vi_steps']:>5}"
        )
    avg_cal_b /= n
    avg_cal_o /= n
    print(f"\nmean cal_B={avg_cal_b:.3f}  cal_O={avg_cal_o:.3f}  Δ={avg_cal_o-avg_cal_b:+.3f}")
    print(f"iekf_params B: n_iter={a.get('iekf_iter')} "
          f"step_lim={a.get('iekf_step_limit_rad')} infl={a.get('iekf_inflation')} "
          f"cost_acc={a.get('iekf_cost_accept')}")
    print(f"iekf_params O: n_iter={b.get('iekf_iter')} "
          f"step_lim={b.get('iekf_step_limit_rad')} infl={b.get('iekf_inflation')} "
          f"cost_acc={b.get('iekf_cost_accept')}")


if __name__ == "__main__":
    main()
