#!/usr/bin/env python3
"""Regenerate Extended Data Table 1 from the sealed clean-E1 analysis.

The table uses the same 192 evaluator artifacts, exact paired sign-flip tests,
BCa intervals and two Holm-16 families as Fig. 4.  No older pilot outputs or
alternative tests enter this export.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ANALYSIS = REPO_ROOT / "source_data" / "clean_e1_analysis.json"
DEFAULT_OUTPUTS = (REPO_ROOT / "reported_tables" / "cross_arch_pairwise.tex",)
ARCHITECTURES = (
    ("clements", "Clements", False),
    ("reck", "Reck", True),
    ("mrr", "MRR", False),
    ("pin", "PIN", True),
)
DATASETS = (("mnist", "MNIST"), ("fashion_mnist", "Fashion"))
CONTRASTS = ("FAB_minus_MM", "FAB_minus_WEAK")


def _load_analysis(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_id") != "ncs-stage7/clean-e1-analysis":
        raise ValueError(f"unexpected analysis schema: {path}")
    if payload.get("complete") is not True:
        raise ValueError(f"analysis is not complete: {path}")
    if payload.get("input_cardinality") != {
        "cells": 16,
        "seeds_per_cell": 12,
        "stage4_artifacts": 48,
        "stage7_artifacts": 144,
        "total_artifacts": 192,
    }:
        raise ValueError("clean-E1 input cardinality changed")
    cells = payload.get("cells")
    if not isinstance(cells, dict) or len(cells) != 16:
        raise ValueError("clean-E1 cell inventory changed")
    return payload


def _terminal_score(cell: dict[str, Any], arm: str, *, classification: bool) -> str:
    values = cell["terminal_by_arm"][arm]
    if len(values) != 12:
        raise ValueError(f"{arm} does not contain 12 paired seeds")
    mean = statistics.fmean(values)
    return f"{mean * 100:.1f}" if classification else f"{mean:.2f}"


def _effect(contrast: dict[str, Any], *, classification: bool) -> str:
    mean = float(contrast["display_mean"])
    precision = 2 if classification else 3
    value = f"{mean:+.{precision}f}"
    if contrast["holm_reject"] and mean > 0:
        return rf"\mathbf{{{value}}}"
    if contrast["holm_reject"] and mean < 0:
        return rf"{value}^\dagger"
    return value


def _interval(contrast: dict[str, Any], *, classification: bool) -> str:
    ci = contrast["display_bca95"]
    precision = 1 if classification else 2
    lower = float(ci["lower"])
    upper = float(ci["upper"])
    return rf"[{{lower:.{precision}f}},\,{{upper:.{precision}f}}]".format(
        lower=lower, upper=upper
    )


def render_table(analysis: dict[str, Any]) -> str:
    lines = [
        "% ED Table 1 -- held-out W49 clean-E1 results.",
        "% Third redesign 2026-07-15: landscape, single-line cells (no stacked",
        "% makecell), CI bounds display-rounded (1 dp classification, 2 dp",
        "% reconstruction; effects unchanged and matching the text), unified grey",
        "% architecture-block shading. Values are the frozen Stage-7 terminal",
        "% analysis, unchanged.",
        r"\begin{sidewaystable}[p]",
        r"\centering",
        r"\caption[Final-test terminal prior contrasts across 16 cells.]{\raggedright\sloppy Final-test terminal-window ($w=49$) task scores and paired prior contrasts across all 16 cells ($n=12$ paired drift seeds per cell; calibration data disjoint from this final-test evaluation). Effects are FAB$-$MM and FAB$-$WEAK paired means with BCa bootstrap 95\% intervals over seeds in brackets (display-rounded; not multiplicity-adjusted). Significance uses exact two-sided paired permutation tests (all $2^{12}$ sign assignments), Holm-corrected across the sixteen cells of each contrast ($p_\mathrm{H}$). Bold effects are positive and Holm-significant; $\dagger$ marks the one significant adverse effect. Shading distinguishes architecture blocks.}",
        r"\label{tab:cross_arch_pairwise}",
        r"\setlength{\tabcolsep}{7pt}",
        r"\renewcommand{\arraystretch}{1.22}",
        r"{\footnotesize",
        r"\begin{tabular}{@{}llccclclc@{}}",
        r"\toprule",
        r" & & \multicolumn{3}{c}{Terminal score} & \multicolumn{2}{c}{FAB$-$MM} & \multicolumn{2}{c}{FAB$-$WEAK} \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
        r"Architecture & Dataset & FAB & MM & WEAK & Effect [BCa 95\%] & $p_\mathrm{H}$ & Effect [BCa 95\%] & $p_\mathrm{H}$ \\",
        r"\midrule",
    ]

    positive_counts = {contrast: 0 for contrast in CONTRASTS}
    for task, task_label, classification in (
        ("classification", "Classification (accuracy, \\%; effects in percentage points)", True),
        ("reconstruction", "Reconstruction (PSNR, dB; effects in dB)", False),
    ):
        if task == "reconstruction":
            lines.append(r"\midrule")
        lines.extend(
            [
                rf"\multicolumn{{9}}{{@{{}}l}}{{\textit{{{task_label}}}}} \\",
                r"\addlinespace[2pt]",
            ]
        )
        for architecture, architecture_label, shaded in ARCHITECTURES:
            for dataset, dataset_label in DATASETS:
                cell_id = f"{architecture}__{task}__{dataset}"
                cell = analysis["cells"].get(cell_id)
                if not isinstance(cell, dict) or cell.get("n_pairs") != 12:
                    raise ValueError(f"missing or incomplete cell: {cell_id}")
                contrasts = cell["contrasts"]
                for contrast_name in CONTRASTS:
                    contrast = contrasts[contrast_name]
                    if contrast["holm_reject"] and contrast["display_mean"] > 0:
                        positive_counts[contrast_name] += 1

                prefix = r"\rowcolor{winshade} " if shaded else ""
                fields = [
                    prefix + architecture_label,
                    dataset_label,
                    _terminal_score(cell, "FAB", classification=classification),
                    _terminal_score(cell, "MM", classification=classification),
                    _terminal_score(cell, "WEAK", classification=classification),
                ]
                for contrast_name in CONTRASTS:
                    contrast = contrasts[contrast_name]
                    effect = _effect(contrast, classification=classification)
                    interval = _interval(contrast, classification=classification)
                    fields.extend(
                        [
                            rf"${effect}$ {{\scriptsize${interval}$}}",
                            rf"${float(contrast['holm_adjusted_p']):.3f}$",
                        ]
                    )
                lines.append(" & ".join(fields) + r" \\")

    lines.extend(
        [
            r"\midrule",
            rf"\multicolumn{{5}}{{@{{}}l}}{{Cells with a significant positive effect (of 16)}} & \textbf{{{positive_counts['FAB_minus_MM']}}} & & \textbf{{{positive_counts['FAB_minus_WEAK']}}} & \\",
            r"\bottomrule",
            r"\end{tabular}}",
            r"\end{sidewaystable}",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path, default=DEFAULT_ANALYSIS)
    parser.add_argument("--out-tex", type=Path, action="append")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    outputs = tuple(args.out_tex) if args.out_tex else DEFAULT_OUTPUTS
    rendered = render_table(_load_analysis(args.analysis))
    for output in outputs:
        if args.check:
            if not output.exists() or output.read_text(encoding="utf-8") != rendered:
                raise SystemExit(f"generated table differs from {output}")
            print(f"verified: {output}")
        else:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(rendered, encoding="utf-8")
            print(f"wrote: {output}")


if __name__ == "__main__":
    main()
