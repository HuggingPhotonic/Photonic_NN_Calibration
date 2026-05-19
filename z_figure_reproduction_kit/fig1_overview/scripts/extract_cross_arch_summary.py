"""Extract per-cell recovery summary from cross_arch_recovery.tex into JSON
suitable for Fig. 1 panel (c) heatmap rendering.
"""
import json, re
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
TEX = REPO / "z_paper_writing" / "tables" / "cross_arch_recovery.tex"
OUT = REPO / "docs" / "fig1_overview" / "source_data" / "cross_arch_recovery.json"


def parse():
    rows = []
    for line in TEX.read_text().splitlines():
        line = line.strip().rstrip(r"\\").strip()
        if not line or line.startswith("%") or "&" not in line:
            continue
        if line.startswith("Architecture") or line.startswith("\\toprule") or line.startswith("\\bottomrule"):
            continue
        if line.startswith("\\rowcolor"):
            line = re.sub(r"\\rowcolor\{[^}]+\}", "", line).strip()
        cols = [c.strip() for c in line.split("&")]
        if len(cols) < 6:
            continue
        # cleanup math: $...$ → numeric
        def num(s):
            # strip LaTeX commands like \mathbf, \textbf, then math markers
            s = re.sub(r"\\(mathbf|textbf|mathrm|emph|hl|good|warn)\{([^}]*)\}", r"\2", s)
            s = re.sub(r"[\$\\pm\s\{\}]", " ", s).strip()
            m = re.match(r"([+\-]?\d*\.?\d+)\s*([+\-]?\d*\.?\d+)?", s)
            if not m: return (None, None)
            mean = float(m.group(1))
            err = float(m.group(2)) if m.group(2) else None
            return (mean, err)
        arch = cols[0]
        task_dataset = cols[1]
        # task / dataset split
        if "/" in task_dataset:
            task, dataset = [x.strip() for x in task_dataset.split("/")]
        else:
            task, dataset = task_dataset, ""
        fab_mean, fab_err = num(cols[2])
        weak_mean, weak_err = num(cols[3])
        no_mean, no_err = num(cols[4])
        bonf = "$\\star$" in cols[5] or "star" in cols[5].lower()
        rows.append(dict(
            architecture=arch,
            task=task,
            dataset=dataset,
            fab_recovery=fab_mean,
            fab_sd=fab_err,
            weak_recovery=weak_mean,
            weak_sd=weak_err,
            noprior_recovery=no_mean,
            noprior_sd=no_err,
            bonferroni_significant=bonf,
        ))
    return rows


def main():
    rows = parse()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "_comment": "Per-cell recovery ratio r=(cal-drifted)/(ref-drifted) at w=49 under FAB / MM (weak / moment-matched) / NO (weakly informative no-prior) priors. Auto-generated from z_paper_writing/tables/cross_arch_recovery.tex via extract_cross_arch_summary.py. Values are mean ± 1 standard deviation across paired drift seeds.",
        "stat_convention": "mean ± 1 standard deviation across paired seeds",
        "cells": rows,
        "n_cells": len(rows),
    }
    OUT.write_text(json.dumps(payload, indent=2))
    print(f"Wrote {OUT}")
    print(f"Parsed {len(rows)} cells:")
    for r in rows:
        bonf = " ★" if r["bonferroni_significant"] else ""
        print(f"  {r['architecture']:25s} | {r['task']:6s} | {r['dataset']:7s}"
              f" | FAB={r['fab_recovery']:+.2f} Weak={r['weak_recovery']:+.2f}"
              f" NoPrior={r['noprior_recovery']:+.2f}{bonf}")


if __name__ == "__main__":
    main()
