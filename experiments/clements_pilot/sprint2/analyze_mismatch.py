"""Sprint 2 v2 analysis — paired FAB-vs-noprior retention per mismatch axis.

For each (cell, seed) pair, compute:
  Δ = acc_cal_FAB[w=49] - acc_cal_noprior[w=49]  (paired diff)

Then per cell:
  - Δ̄ ± SE across 5 paired seeds
  - paired Wilcoxon p (one-sided, FAB>noprior)
  - retention ratio = Δ̄_cell / Δ̄_baseline

Output:
  CSV table: outputs/sprint2_mismatch_results_{dataset}.csv
  LaTeX ED Table: outputs/sprint2_mismatch_table_{dataset}.tex

Usage:
  python analyze_mismatch.py --root outputs/clem_mnist_mm_v2_31994 --dataset mnist
  python analyze_mismatch.py --root outputs/clem_fashion_mm_v2_32027 --dataset fashion
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from statistics import mean, stdev

CELLS = [
    "baseline",
    "lut_bias_2sigma",
    "drift_studentT3",
    "quantize_8bit",
    "readout_AR1_tau2",
    "combined_worstcase",
]
PRIORS = ["fab", "noprior"]
TERMINAL_W = 49
N_SEEDS = 5


def load_terminal_acc(seed_path: Path) -> float | None:
    """Return acc_cal at window=TERMINAL_W, or None if seed incomplete."""
    try:
        records = json.load(open(seed_path))
    except Exception:
        return None
    if not records:
        return None
    last_w = max(r.get("window", -1) for r in records)
    if last_w < TERMINAL_W:
        return None
    for r in records:
        if r.get("window") == TERMINAL_W:
            return float(r["acc_cal"])
    return None


def wilcoxon_one_sided(deltas: list[float]) -> tuple[float, str]:
    """One-sided Wilcoxon signed-rank p-value (FAB > noprior).
    Returns (p_value, status). status = 'ok' / 'tied' / 'too_few'.
    """
    nonzero = [d for d in deltas if d != 0]
    if len(nonzero) < 2:
        return (1.0, "too_few")
    abs_d = sorted([(abs(d), 1 if d > 0 else -1) for d in nonzero])
    # Rank by absolute value (ties: average rank).
    ranks = []
    i = 0
    while i < len(abs_d):
        j = i
        while j < len(abs_d) and abs_d[j][0] == abs_d[i][0]:
            j += 1
        avg_rank = (i + j + 1) / 2.0  # 1-based ranks
        for k in range(i, j):
            ranks.append((avg_rank, abs_d[k][1]))
        i = j
    W_plus = sum(r for r, sgn in ranks if sgn > 0)
    n = len(nonzero)
    # Exact p (1-sided, FAB > noprior) — for n<=15 use enumeration; here n=5 trivial.
    # For n=5: 2^5=32 sign permutations; W_plus distribution known.
    # Use approximation: μ=n(n+1)/4, σ=sqrt(n(n+1)(2n+1)/24).
    mu = n * (n + 1) / 4
    sigma = (n * (n + 1) * (2 * n + 1) / 24) ** 0.5
    if sigma == 0:
        return (1.0, "tied")
    z = (W_plus - mu) / sigma
    # Right-tailed p
    from math import erf, sqrt
    p = 0.5 * (1 - erf(z / sqrt(2)))
    return (p, "ok")


def analyze(root: Path) -> list[dict]:
    """Return list of per-cell results."""
    rows = []
    for cell in CELLS:
        deltas = []
        fab_terminal = []
        np_terminal = []
        for seed in range(N_SEEDS):
            fab_path = root / cell / "fab" / f"seed_{seed:03d}.json"
            np_path = root / cell / "noprior" / f"seed_{seed:03d}.json"
            fab_acc = load_terminal_acc(fab_path)
            np_acc = load_terminal_acc(np_path)
            if fab_acc is None or np_acc is None:
                continue
            deltas.append(fab_acc - np_acc)
            fab_terminal.append(fab_acc)
            np_terminal.append(np_acc)
        if not deltas:
            rows.append({"cell": cell, "n": 0, "complete": False})
            continue
        n = len(deltas)
        delta_mean = mean(deltas)
        delta_se = stdev(deltas) / (n ** 0.5) if n >= 2 else float("nan")
        p_val, status = wilcoxon_one_sided(deltas) if n >= 3 else (float("nan"), "too_few")
        rows.append({
            "cell": cell,
            "n": n,
            "fab_mean": mean(fab_terminal),
            "np_mean": mean(np_terminal),
            "delta_mean": delta_mean,
            "delta_se": delta_se,
            "p_wilcoxon": p_val,
            "status": status,
            "complete": n == N_SEEDS,
            "deltas": deltas,
        })
    return rows


def report(rows: list[dict], dataset: str) -> str:
    """Format human-readable report + CSV + LaTeX table."""
    lines = []
    lines.append(f"# Sprint 2 v2 — model-mismatch retention ({dataset.upper()} 16-mode Fashion-MNIST classification)")
    lines.append("")
    lines.append(f"{'cell':22s}  {'n':>3}  {'FAB':>7}  {'NoP':>7}  {'Δ':>8}  {'SE':>7}  {'Wilcoxon p':>11}  retention%")
    lines.append("-" * 85)
    baseline_delta = None
    for r in rows:
        if not r.get("complete") and r["n"] == 0:
            lines.append(f"{r['cell']:22s}  ---  (no completed seeds)")
            continue
        if r["cell"] == "baseline":
            baseline_delta = r["delta_mean"]
        retention = (
            f"{100 * r['delta_mean'] / baseline_delta:5.1f}%"
            if baseline_delta and baseline_delta != 0
            else "  -- "
        )
        p_str = f"{r['p_wilcoxon']:.4f}" if r["p_wilcoxon"] == r["p_wilcoxon"] else "n/a"
        lines.append(
            f"{r['cell']:22s}  {r['n']:3d}  {r['fab_mean']:7.4f}  {r['np_mean']:7.4f}  "
            f"{r['delta_mean']:+7.4f}  {r['delta_se']:7.4f}  {p_str:>11}  {retention}"
        )
    lines.append("")
    lines.append("Convention: Δ = acc_cal_FAB - acc_cal_noprior at w=49 (terminal); positive = FAB advantage.")
    lines.append("Retention% = Δ_cell / Δ_baseline. > 50% indicates the FAB advantage survives the mismatch axis.")
    return "\n".join(lines)


def write_csv(rows: list[dict], out_path: Path) -> None:
    import csv
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cell", "n_seeds", "fab_mean_w49", "np_mean_w49", "delta_mean",
                    "delta_se", "wilcoxon_p", "status"])
        for r in rows:
            w.writerow([
                r["cell"], r["n"],
                f"{r.get('fab_mean', float('nan')):.6f}",
                f"{r.get('np_mean', float('nan')):.6f}",
                f"{r.get('delta_mean', float('nan')):.6f}",
                f"{r.get('delta_se', float('nan')):.6f}",
                f"{r.get('p_wilcoxon', float('nan')):.6f}",
                r.get("status", "n/a"),
            ])


def _escape_underscore(s: str) -> str:
    return s.replace("_", "\\_")


def write_latex(rows: list[dict], dataset: str, out_path: Path) -> None:
    """Write Extended Data table snippet."""
    baseline_delta = next((r["delta_mean"] for r in rows if r["cell"] == "baseline" and r.get("complete")), None)
    label = f"tab:sprint2_mismatch_{dataset}"
    cap = (
        f"\\textbf{{Model-mismatch retention on the 16-mode Clements--{dataset.title()}-MNIST cell.}} "
        f"FAB-vs-no-prior paired terminal-window accuracy gap $\\Delta$ ($w=49$, $N=5$ paired seeds) "
        f"under each mismatch axis. Retention percentage is $\\Delta_{{\\text{{cell}}}} / \\Delta_{{\\text{{baseline}}}}$."
    )
    lines = [
        "\\begin{table}[!htbp]",
        "\\centering",
        f"\\caption{{{cap}}}",
        f"\\label{{{label}}}",
        "\\begin{tabular}{lcccccc}",
        "\\toprule",
        "Mismatch axis & $n$ & FAB acc & noprior acc & $\\Delta$ & Wilcoxon $p$ & retention \\\\",
        "\\midrule",
    ]
    for r in rows:
        if r["n"] == 0:
            lines.append(f"{_escape_underscore(r['cell'])} & --- & --- & --- & --- & --- & --- \\\\")
            continue
        retention = (
            f"{100 * r['delta_mean'] / baseline_delta:.0f}\\%"
            if baseline_delta else "---"
        )
        p = r.get("p_wilcoxon", float("nan"))
        p_str = f"{p:.3f}" if p == p else "n/a"
        lines.append(
            f"{_escape_underscore(r['cell'])} & {r['n']} & "
            f"{r['fab_mean']:.3f} & {r['np_mean']:.3f} & "
            f"$+{r['delta_mean']:.3f}\\pm{r['delta_se']:.3f}$ & {p_str} & {retention} \\\\"
        )
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ]
    out_path.write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True, help="e.g. outputs/clem_mnist_mm_v2_31994")
    ap.add_argument("--dataset", choices=["mnist", "fashion"], required=True)
    args = ap.parse_args()

    rows = analyze(args.root)
    print(report(rows, args.dataset))

    csv_path = args.root.parent / f"sprint2_mismatch_results_{args.dataset}.csv"
    tex_path = args.root.parent / f"sprint2_mismatch_table_{args.dataset}.tex"
    write_csv(rows, csv_path)
    write_latex(rows, args.dataset, tex_path)
    print(f"\nWrote CSV: {csv_path}")
    print(f"Wrote ED Table: {tex_path}")


if __name__ == "__main__":
    main()
