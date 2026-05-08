"""Analyzer for the F3 (full-rank VI) and F4 (n_mc ablation) pilots.

F3 gate (PREREG §10.8): for the diagonal VI to be acceptable on the
primary metric, |mean(ΔH_theta)| < 0.5 nats across the 12 windows per
prior mode. We additionally report the per-window ΔH distribution and
the symmetric KL between q_diag and q_full — if the two are small, the
paper can state "full-rank VI yields posteriors indistinguishable from
diagonal VI on the primary metric". If the gate fails, the confirmatory
C.4 claim must be qualified (or refit with full-rank VI, at ~3× cost).

F4 gate (PREREG §10.8): entropy shift across n_mc ∈ {4, 16, 64} should
be smaller than the between-seed SE on entropy_theta from c3_n10 (≈0.3
nats, single cell). If n_mc=4 sits within that SE of n_mc=64, the
confirmatory C.4 n_mc=4 is defensible on the MC-noise axis.

Usage:
    python -m experiments.clements_pilot.analyze_f3_f4 \\
        --f3-dir outputs/clements_f3_fullrank \\
        --f4-dirs outputs/clements_f4_nmc04 \\
                  outputs/clements_f4_nmc16 \\
                  outputs/clements_f4_nmc64
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any


def _load_all(out_dir: Path) -> list[dict[str, Any]]:
    recs: list[dict[str, Any]] = []
    for seed_json in sorted(out_dir.glob("seed_*.json")):
        with open(seed_json, "r") as f:
            recs.extend(json.load(f))
    return recs


def analyze_f3(f3_dir: Path) -> dict[str, Any]:
    """Per-mode summary of the diag-vs-full-rank comparison on the primary metric.

    Gate (§10.8 F3): |mean(ΔH_theta)| < 0.5 nats AND mean(sym-KL) < 1 nat.
    """
    recs = _load_all(f3_dir)
    if not recs:
        return {"error": f"no seed_*.json found in {f3_dir}"}
    modes = sorted({r["mode"] for r in recs})
    summary: dict[str, Any] = {"n_records": len(recs), "modes": modes, "by_mode": {}}
    for mode in modes:
        mode_recs = [r for r in recs if r["mode"] == mode]
        dH_theta = [r["delta_entropy_theta"] for r in mode_recs]
        dH_all = [r["delta_entropy_all"] for r in mode_recs]
        sym_kl = [
            0.5 * (r["kl_diag_to_full"] + r["kl_full_to_diag"]) for r in mode_recs
        ]
        off_ratio = [r["off_to_diag_ratio"] for r in mode_recs]
        dKL_prior = [r["delta_kl_to_prior"] for r in mode_recs]
        rms_diag = [r["rms_residual_theta_diag"] for r in mode_recs]
        rms_full = [r["rms_residual_theta_full"] for r in mode_recs]
        summary["by_mode"][mode] = {
            "n": len(mode_recs),
            "delta_H_theta_mean": statistics.fmean(dH_theta),
            "delta_H_theta_abs_mean": statistics.fmean(abs(x) for x in dH_theta),
            "delta_H_theta_max_abs": max(abs(x) for x in dH_theta),
            "delta_H_theta_values": dH_theta,
            "delta_H_all_mean": statistics.fmean(dH_all),
            "sym_kl_mean": statistics.fmean(sym_kl),
            "sym_kl_max": max(sym_kl),
            "off_to_diag_ratio_mean": statistics.fmean(off_ratio),
            "off_to_diag_ratio_max": max(off_ratio),
            "delta_kl_to_prior_mean": statistics.fmean(dKL_prior),
            "delta_kl_to_prior_abs_mean": statistics.fmean(abs(x) for x in dKL_prior),
            "rms_theta_diag_mean": statistics.fmean(rms_diag),
            "rms_theta_full_mean": statistics.fmean(rms_full),
            "both_converged_rate": statistics.fmean(
                1.0 if (r["converged_diag"] and r["converged_full"]) else 0.0
                for r in mode_recs
            ),
            "steps_diag_mean": statistics.fmean(r["steps_diag"] for r in mode_recs),
            "steps_full_mean": statistics.fmean(r["steps_full"] for r in mode_recs),
        }

    # Gate verdict.
    gate_dH = 0.5
    gate_sym_kl = 1.0
    passes = []
    for mode, s in summary["by_mode"].items():
        p_dH = abs(s["delta_H_theta_mean"]) < gate_dH
        p_sym = s["sym_kl_mean"] < gate_sym_kl
        passes.append({
            "mode": mode,
            "delta_H_theta_mean": s["delta_H_theta_mean"],
            "sym_kl_mean": s["sym_kl_mean"],
            "delta_H_gate_pass": p_dH,
            "sym_kl_gate_pass": p_sym,
            "both_pass": p_dH and p_sym,
        })
    summary["gate"] = {
        "gate_abs_delta_H_theta_nats": gate_dH,
        "gate_sym_kl_nats": gate_sym_kl,
        "verdicts": passes,
        "overall_pass": all(v["both_pass"] for v in passes),
    }
    return summary


def analyze_f4(f4_dirs: list[Path]) -> dict[str, Any]:
    """Summarize entropy / ELBO variance as a function of n_mc.

    Each dir is expected to contain exactly one seed_*.json; its n_mc is
    read from run_provenance.json's resolved_config.vi.n_mc (canonical).
    """
    per_variant: dict[int, dict[str, Any]] = {}
    for d in f4_dirs:
        prov_path = d / "run_provenance.json"
        with open(prov_path, "r") as f:
            prov = json.load(f)
        n_mc = int(prov["resolved_config"]["vi"]["n_mc"])
        recs = _load_all(d)
        H_theta = [r["entropy_theta"] for r in recs]
        final_elbo = [r["final_elbo"] for r in recs]
        steps = [r["steps"] for r in recs]
        per_variant[n_mc] = {
            "dir": str(d),
            "n_windows": len(recs),
            "H_theta_mean": statistics.fmean(H_theta),
            "H_theta_stdev": statistics.pstdev(H_theta) if len(H_theta) > 1 else 0.0,
            "H_theta_values": H_theta,
            "final_elbo_mean": statistics.fmean(final_elbo),
            "final_elbo_stdev": (
                statistics.pstdev(final_elbo) if len(final_elbo) > 1 else 0.0
            ),
            "steps_mean": statistics.fmean(steps),
            "steps_max": max(steps),
        }

    # Cross-variant comparison: shift between n_mc=4 and n_mc=64 baselines.
    if 4 in per_variant and 64 in per_variant:
        H_shift_4_vs_64 = abs(
            per_variant[4]["H_theta_mean"] - per_variant[64]["H_theta_mean"]
        )
        elbo_shift_4_vs_64 = abs(
            per_variant[4]["final_elbo_mean"] - per_variant[64]["final_elbo_mean"]
        )
    else:
        H_shift_4_vs_64 = None
        elbo_shift_4_vs_64 = None

    # Gate verdict — entropy shift from n_mc=4 to n_mc=64 should be smaller
    # than the c3_n10 between-seed SE on entropy_theta (≈0.3 nats, heuristic
    # from the c3_n10 analysis summary). Report numeric and let the paper
    # decide; don't hard-gate without the actual SE.
    gate_threshold = 0.3
    return {
        "per_variant": per_variant,
        "cross_variant": {
            "H_theta_shift_nmc4_vs_nmc64": H_shift_4_vs_64,
            "final_elbo_shift_nmc4_vs_nmc64": elbo_shift_4_vs_64,
            "gate_heuristic_H_shift_nats": gate_threshold,
            "H_shift_within_gate": (
                (H_shift_4_vs_64 is not None)
                and (H_shift_4_vs_64 < gate_threshold)
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--f3-dir", type=Path, default=None)
    parser.add_argument("--f4-dirs", type=Path, nargs="*", default=[])
    parser.add_argument("--out-path", type=Path, default=None)
    args = parser.parse_args()

    result: dict[str, Any] = {}
    if args.f3_dir is not None:
        result["F3"] = analyze_f3(args.f3_dir)
    if args.f4_dirs:
        result["F4"] = analyze_f4(list(args.f4_dirs))

    out = json.dumps(result, indent=2)
    print(out)
    if args.out_path is not None:
        args.out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_path, "w") as f:
            f.write(out)


if __name__ == "__main__":
    main()
