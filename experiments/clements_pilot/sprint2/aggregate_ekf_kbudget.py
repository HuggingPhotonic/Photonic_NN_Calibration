"""Aggregate EKF probe-budget sweep — closes §4.2 open question.

Reads:
  outputs/clem_fashion_ekf_32399/{fab,noprior}/seed_*.json  (K=46 reference)
  outputs/clem_fashion_ekf_kbudget_<JID>/K{K}/{fab,noprior}/seed_*.json
    for K in {5, 10, 20}

Reports per-K:
  - terminal-window cal accuracy (FAB+EKF vs noprior+EKF)
  - terminal recovery ratio
  - paired Wilcoxon p (one-sided FAB > noprior)
  - Cohen's d_z

Writes:
  z_paper_writing/tables/ekf_kbudget_sweep.tex (auto-generated supp table)
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats


REPO = Path(__file__).resolve().parents[3]
K46_ROOT = REPO / "outputs" / "clem_fashion_ekf_32399"
K_LIST = [5, 10, 20, 46]


def collect_arm(root: Path, prior: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (acc_cal, acc_uncal, acc_oracle) of shape (n_seeds,) at w=49.

    The K=46 reference lives directly under {root}/{prior}/, while the
    K-budget sweep nests JSONs under {root}/{prior}/adapt_probes_P500_sel-greedy/.
    """
    arm_dir = root / prior
    files = sorted(arm_dir.rglob("seed_*.json"))
    if not files:
        return None, None, None
    acc_cal, acc_uncal, acc_oracle = [], [], []
    for fp in files:
        windows = json.loads(fp.read_text())
        last = windows[-1]
        acc_cal.append(float(last["acc_cal"]))
        acc_uncal.append(float(last["acc_uncal"]))
        acc_oracle.append(float(last["acc_oracle"]))
    return (np.asarray(acc_cal), np.asarray(acc_uncal), np.asarray(acc_oracle))


def per_K_summary(K: int, kbudget_root: Path | None) -> dict:
    if K == 46:
        root = K46_ROOT
    else:
        root = kbudget_root / f"K{K}"
    fab_arm = collect_arm(root, "fab")
    no_arm  = collect_arm(root, "noprior")
    if fab_arm[0] is None or no_arm[0] is None:
        return {"K": K, "missing": True}
    f_cal, f_uncal, f_or = fab_arm
    n_cal, n_uncal, n_or = no_arm
    # Pair only on shared seed indices (both arms typically have 5 seeds).
    n_pairs = min(len(f_cal), len(n_cal))
    f_cal, n_cal = f_cal[:n_pairs], n_cal[:n_pairs]
    f_uncal, n_uncal = f_uncal[:n_pairs], n_uncal[:n_pairs]
    f_or, n_or = f_or[:n_pairs], n_or[:n_pairs]
    # Recovery: per-seed (cal - uncal) / (oracle - uncal + eps)
    eps = 1e-6
    f_rec = (f_cal - f_uncal) / (f_or - f_uncal + eps)
    n_rec = (n_cal - n_uncal) / (n_or - n_uncal + eps)
    diff = f_cal - n_cal
    diff_rec = f_rec - n_rec
    # One-sided Wilcoxon (FAB > noprior)
    if n_pairs >= 5 and not np.allclose(diff, 0):
        try:
            wstat, wp = stats.wilcoxon(diff, alternative="greater")
        except ValueError:
            wstat, wp = float("nan"), float("nan")
    else:
        wstat, wp = float("nan"), float("nan")
    cohen_dz = float(diff.mean() / diff.std(ddof=1)) if n_pairs > 1 else float("nan")
    return {
        "K": K,
        "n_pairs": int(n_pairs),
        "fab_acc_cal_mean": float(f_cal.mean()),
        "fab_acc_cal_sem": float(f_cal.std(ddof=1) / np.sqrt(n_pairs)),
        "no_acc_cal_mean": float(n_cal.mean()),
        "no_acc_cal_sem": float(n_cal.std(ddof=1) / np.sqrt(n_pairs)),
        "fab_recovery_mean": float(f_rec.mean()),
        "fab_recovery_sem": float(f_rec.std(ddof=1) / np.sqrt(n_pairs)),
        "no_recovery_mean": float(n_rec.mean()),
        "no_recovery_sem": float(n_rec.std(ddof=1) / np.sqrt(n_pairs)),
        "delta_acc_mean": float(diff.mean()),
        "delta_acc_sem": float(diff.std(ddof=1) / np.sqrt(n_pairs)),
        "delta_rec_mean": float(diff_rec.mean()),
        "delta_rec_sem": float(diff_rec.std(ddof=1) / np.sqrt(n_pairs)),
        "wilcoxon_p_one_sided": wp,
        "cohen_dz": cohen_dz,
    }


def write_supp_table(rows: list[dict], out_path: Path) -> None:
    """Auto-generated LaTeX table for Supplementary."""
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{\textbf{EKF probe-budget sweep on the canonical 16-mode Clements Fashion-MNIST cell.} ",
        r"FAB+EKF versus no-prior+EKF, both with the same FAB-derived adaptive-probe pool. ",
        r"All other axes (drift trajectory, observation noise, control law) match the canonical ",
        r"FAB+VI run. Terminal-window ($w\!=\!49$) classification accuracy and recovery ratio ",
        r"$r=(\mathrm{cal}-\mathrm{drifted})/(\mathrm{ref}-\mathrm{drifted})$ over $n$ paired drift seeds. ",
        r"$p$ is the one-sided paired Wilcoxon test for $\mathrm{FAB}>\mathrm{no\text{-}prior}$.}",
        r"\label{tab:ekf_kbudget_sweep}",
        r"\begin{tabular}{r|r r|r r|r l}",
        r"\toprule",
        r"$K$ & FAB acc & no-prior acc & FAB $r$ & no-prior $r$ & $\Delta_\mathrm{acc}$ & $p$ \\",
        r"\midrule",
    ]
    for r in rows:
        if r.get("missing"):
            lines.append(f"{r['K']} & --- & --- & --- & --- & --- & --- \\\\")
            continue
        lines.append(
            f"{r['K']} & "
            f"{r['fab_acc_cal_mean']*100:.1f}$\\pm${r['fab_acc_cal_sem']*100:.1f}\\% & "
            f"{r['no_acc_cal_mean']*100:.1f}$\\pm${r['no_acc_cal_sem']*100:.1f}\\% & "
            f"${r['fab_recovery_mean']:+.2f}\\pm{r['fab_recovery_sem']:.2f}$ & "
            f"${r['no_recovery_mean']:+.2f}\\pm{r['no_recovery_sem']:.2f}$ & "
            f"${r['delta_acc_mean']*100:+.1f}$ pp & "
            f"${_p_format(r['wilcoxon_p_one_sided'])}$ ($d_z={r['cohen_dz']:+.2f}$) \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    out_path.write_text("\n".join(lines) + "\n")


def _p_format(p: float) -> str:
    if not np.isfinite(p):
        return "n/a"
    if p < 1e-3:
        return "p<10^{-3}"
    if p < 0.01:
        return f"p={p:.3f}"
    return f"p={p:.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kbudget-root", type=Path,
                    default=REPO / "outputs" / "clem_fashion_ekf_kbudget_32555")
    ap.add_argument("--out-tex", type=Path,
                    default=REPO / "z_paper_writing" / "tables" / "ekf_kbudget_sweep.tex")
    ap.add_argument("--out-json", type=Path,
                    default=REPO / "outputs" / "ekf_kbudget_summary.json")
    args = ap.parse_args()

    rows = [per_K_summary(K, args.kbudget_root) for K in K_LIST]

    print(f"{'K':>4}  {'n':>3}  {'FAB acc':>14}  {'no-pri acc':>14}  "
          f"{'FAB rec':>10}  {'no-pri rec':>11}  {'Δacc(pp)':>9}  {'p':>10}  {'d_z':>6}")
    for r in rows:
        if r.get("missing"):
            print(f"{r['K']:>4}  --- (missing)")
            continue
        print(
            f"{r['K']:>4}  {r['n_pairs']:>3}  "
            f"{r['fab_acc_cal_mean']*100:>6.2f}±{r['fab_acc_cal_sem']*100:>4.2f}%  "
            f"{r['no_acc_cal_mean']*100:>6.2f}±{r['no_acc_cal_sem']*100:>4.2f}%  "
            f"{r['fab_recovery_mean']:>+5.2f}±{r['fab_recovery_sem']:.2f}  "
            f"{r['no_recovery_mean']:>+5.2f}±{r['no_recovery_sem']:.2f}  "
            f"{r['delta_acc_mean']*100:>+8.2f}  "
            f"{_p_format(r['wilcoxon_p_one_sided']):>10s}  "
            f"{r['cohen_dz']:>+5.2f}"
        )

    args.out_tex.parent.mkdir(parents=True, exist_ok=True)
    write_supp_table(rows, args.out_tex)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rows, indent=2, default=str))
    print(f"\nwrote {args.out_tex}\nwrote {args.out_json}")


if __name__ == "__main__":
    main()
