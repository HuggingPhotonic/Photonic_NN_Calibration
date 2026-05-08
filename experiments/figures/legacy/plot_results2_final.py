from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "calibration_outputs" / "results2_structure_paper_formal_20260415"
OUTPUT_DIR = PROJECT_ROOT / "z_paper_writing" / "figures" / "results2_final"
TABLE_DIR = OUTPUT_DIR / "tables"

MM_TO_INCH = 1.0 / 25.4
DOUBLE_COL_W = 180.0 * MM_TO_INCH

STRUCTURE_ORDER = [
    "full_physics",
    "no_static_physics",
    "no_transition_physics",
    "no_static_no_transition",
]
STRUCTURE_LABELS = {
    "full_physics": "Full physics",
    "no_static_physics": "No static",
    "no_transition_physics": "No transition",
    "no_static_no_transition": "No static + no transition",
    "wide_isotropic": "Wide isotropic",
    "permuted_static": "Permuted static",
    "negative_control": "No prior",
}
COLORS = {
    "full_physics": "#0072B2",
    "no_static_physics": "#D55E00",
    "no_transition_physics": "#009E73",
    "no_static_no_transition": "#666666",
    "wide_isotropic": "#E69F00",
    "permuted_static": "#CC79A7",
    "negative_control": "#30343B",
}
MARKERS = {
    "full_physics": "o",
    "no_static_physics": "s",
    "no_transition_physics": "^",
    "no_static_no_transition": "D",
    "wide_isotropic": "P",
    "permuted_static": "X",
    "negative_control": "x",
}
LINESTYLES = {
    "full_physics": "-",
    "no_static_physics": "-",
    "no_transition_physics": "--",
    "no_static_no_transition": "-.",
    "wide_isotropic": ":",
    "permuted_static": ":",
    "negative_control": "-.",
}


def setup_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7,
            "axes.labelsize": 7,
            "axes.titlesize": 8,
            "axes.linewidth": 0.6,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "legend.fontsize": 6,
            "legend.frameon": False,
            "lines.linewidth": 1.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 600,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
            "figure.dpi": 150,
        }
    )


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def classify_structure(summary: Mapping[str, Any]) -> str:
    prior_mode = str(summary.get("prior_mode", ""))
    transform = str(summary.get("physical_prior_transform", "identity"))
    transition_mode = str(summary.get("transition_mode", "physics_aware"))
    if prior_mode == "weak_gaussian" and transform == "scaled_x2" and transition_mode == "physics_aware":
        return "wide_isotropic"
    if prior_mode == "fabrication_scale" and transform == "permuted" and transition_mode == "physics_aware":
        return "permuted_static"
    if prior_mode == "no_prior" and transition_mode == "generic":
        return "negative_control"
    if prior_mode == "fabrication_scale" and transition_mode == "physics_aware":
        return "full_physics"
    if prior_mode == "weak_gaussian" and transform == "identity" and transition_mode == "physics_aware":
        return "no_static_physics"
    if prior_mode == "fabrication_scale" and transition_mode == "generic":
        return "no_transition_physics"
    if prior_mode == "weak_gaussian" and transform == "identity" and transition_mode == "generic":
        return "no_static_no_transition"
    raise ValueError(f"Unrecognized structure: {prior_mode}, {transform}, {transition_mode}")


def save_figure(fig: plt.Figure, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".png"))
    plt.close(fig)


def despine(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", length=2.5, width=0.6)


def panel_label(fig: plt.Figure, ax: plt.Axes, letter: str) -> None:
    fig.canvas.draw()
    bbox = ax.get_position()
    x = bbox.x0 - (3.5 * MM_TO_INCH) / fig.get_size_inches()[0]
    y = bbox.y1 + (2.0 * MM_TO_INCH) / fig.get_size_inches()[1]
    fig.text(x, y, letter, fontsize=8, fontweight="bold", ha="left", va="bottom")


def sem(values: Sequence[float]) -> float:
    arr = np.asarray(values, dtype=float)
    if arr.size < 2:
        return 0.0
    return float(arr.std(ddof=1) / np.sqrt(arr.size))


def bootstrap_ci(values: Sequence[float], *, seed: int = 0, n_boot: int = 2000) -> Tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return (0.0, 0.0)
    if arr.size == 1:
        return (float(arr[0]), float(arr[0]))
    rng = np.random.default_rng(seed)
    means = rng.choice(arr, size=(n_boot, arr.size), replace=True).mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def mechanism_rows() -> List[Dict[str, Any]]:
    rows = load_json(DATA_ROOT / "mechanism" / "mechanism_rows.json")
    if not isinstance(rows, list):
        raise TypeError("Unexpected mechanism_rows.json payload.")
    return rows


def budget_rows() -> List[Dict[str, Any]]:
    rows = []
    for path in sorted((DATA_ROOT / "mixed_suite" / "budget_sweep").glob("budget_*/*/clements_*/summary_mnist.json")):
        rows.append(load_json(path))
    return rows


def repeat_rows() -> List[Dict[str, Any]]:
    rows = []
    for path in sorted((DATA_ROOT / "mixed_suite" / "repeatability").glob("*/*/clements_*/summary_mnist.json")):
        rows.append(load_json(path))
    return rows


def stress_rows() -> List[Dict[str, Any]]:
    rows = []
    for path in sorted((DATA_ROOT / "mixed_suite" / "stress").glob("scale_*/*/*/clements_*/summary_mnist.json")):
        rows.append(load_json(path))
    return rows


def mechanism_lookup(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Mapping[str, Any]]:
    return {str(row["prior_key"]): row for row in rows}


def aggregate_budget(rows: Sequence[Mapping[str, Any]], structure: str, metric: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    grouped: Dict[int, List[float]] = {}
    for row in rows:
        if classify_structure(row) != structure:
            continue
        budget = int(row["active_probe_count"])
        grouped.setdefault(budget, []).append(float(row[metric]))
    budgets = np.asarray(sorted(grouped), dtype=float)
    means = np.asarray([np.mean(grouped[int(b)]) for b in budgets], dtype=float)
    errors = np.asarray([sem(grouped[int(b)]) for b in budgets], dtype=float)
    return budgets, means, errors


def mechanism_percent_improvement(full: float, baseline: float) -> float:
    return 100.0 * (baseline - full) / max(abs(baseline), 1e-8)


def plot_main_figure() -> None:
    mech = mechanism_lookup(mechanism_rows())
    b_rows = budget_rows()
    r_rows = repeat_rows()

    fig = plt.figure(figsize=(DOUBLE_COL_W, 118 * MM_TO_INCH))
    gs = fig.add_gridspec(2, 2, left=0.07, right=0.98, top=0.97, bottom=0.10, wspace=0.32, hspace=0.42)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    # a: mechanism slice
    slice_img = plt.imread(DATA_ROOT / "mechanism" / "figures" / "slice_panel.png")
    ax_a.imshow(slice_img)
    ax_a.set_axis_off()

    # b: static theta RMSE across budgets
    for structure in ("full_physics", "no_static_physics"):
        budgets, means, errors = aggregate_budget(b_rows, structure, "static_rmse_theta")
        ax_b.plot(
            budgets,
            means,
            color=COLORS[structure],
            marker=MARKERS[structure],
            linestyle="-",
            markersize=3.2,
            markeredgecolor="white",
            markeredgewidth=0.5,
            label=STRUCTURE_LABELS[structure],
        )
        ax_b.fill_between(budgets, means - errors, means + errors, color=COLORS[structure], alpha=0.15, linewidth=0)
    ax_b.set_xscale("log", base=2)
    ax_b.set_xticks([8, 16, 32, 64])
    ax_b.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax_b.set_xlabel("Calibration budget (probes)")
    ax_b.set_ylabel(r"Static $\theta$ RMSE (rad)")
    ax_b.set_title("Static component under mixed noise", pad=4)
    ax_b.grid(alpha=0.12, linewidth=0.5, color="#DDE3EA")
    ax_b.legend(loc="upper left")
    despine(ax_b)

    # c: dynamic theta RMSE across budgets
    for structure in ("full_physics", "no_static_physics"):
        budgets, means, errors = aggregate_budget(b_rows, structure, "dynamic_rmse_theta")
        ax_c.plot(
            budgets,
            means,
            color=COLORS[structure],
            marker=MARKERS[structure],
            linestyle="-",
            markersize=3.2,
            markeredgecolor="white",
            markeredgewidth=0.5,
            label=STRUCTURE_LABELS[structure],
        )
        ax_c.fill_between(budgets, means - errors, means + errors, color=COLORS[structure], alpha=0.15, linewidth=0)
    ax_c.set_xscale("log", base=2)
    ax_c.set_xticks([8, 16, 32, 64])
    ax_c.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax_c.set_xlabel("Calibration budget (probes)")
    ax_c.set_ylabel(r"Dynamic $\theta$ RMSE (rad)")
    ax_c.set_title("Dynamic component under mixed noise", pad=4)
    ax_c.grid(alpha=0.12, linewidth=0.5, color="#DDE3EA")
    despine(ax_c)

    # d: repeatability distribution
    grouped_repeat: Dict[str, List[float]] = {key: [] for key in STRUCTURE_ORDER}
    for row in r_rows:
        grouped_repeat[classify_structure(row)].append(float(row["last3_mean_recovery_ratio"]))
    positions = np.arange(1, len(STRUCTURE_ORDER) + 1)
    violin = ax_d.violinplot(
        [grouped_repeat[key] for key in STRUCTURE_ORDER],
        positions=positions,
        showmeans=False,
        showmedians=False,
        showextrema=False,
        widths=0.72,
    )
    for body, structure in zip(violin["bodies"], STRUCTURE_ORDER):
        body.set_facecolor(COLORS[structure])
        body.set_edgecolor(COLORS[structure])
        body.set_alpha(0.22)
        body.set_linewidth(0.6)

    for xpos, structure in zip(positions, STRUCTURE_ORDER):
        values = np.asarray(grouped_repeat[structure], dtype=float)
        jitter = np.linspace(-0.12, 0.12, num=values.size)
        ax_d.scatter(
            xpos + jitter,
            values,
            s=16,
            marker=MARKERS[structure],
            color=COLORS[structure],
            edgecolors="white" if MARKERS[structure] != "x" else COLORS[structure],
            linewidths=0.5,
            zorder=3,
        )
        mean_val = float(values.mean())
        lo, hi = bootstrap_ci(values, seed=100 + xpos)
        ax_d.plot([xpos - 0.18, xpos + 0.18], [mean_val, mean_val], color="black", linewidth=1.1, zorder=4)
        ax_d.plot([xpos, xpos], [lo, hi], color="black", linewidth=0.7, zorder=4)
        failures = int(np.sum(values < 0.5))
        ax_d.text(xpos, max(values) + 0.05, f"fail {failures}/8", ha="center", va="bottom", fontsize=5.5, color="#333333")

    ax_d.axhline(0.5, color="#8C939A", linewidth=0.7, linestyle="--", alpha=0.7)
    ax_d.set_xticks(positions)
    ax_d.set_xticklabels(["full", "no\nstatic", "no\ntransition", "no\nphysics"], linespacing=0.9)
    ax_d.set_ylabel("Last-3-window mean recovery")
    ax_d.set_title("Repeatability at budget 8", pad=4)
    ax_d.grid(axis="y", alpha=0.12, linewidth=0.5, color="#DDE3EA")
    despine(ax_d)

    panel_label(fig, ax_a, "a")
    panel_label(fig, ax_b, "b")
    panel_label(fig, ax_c, "c")
    panel_label(fig, ax_d, "d")
    save_figure(fig, OUTPUT_DIR / "fig2_results2_main")


def plot_stress_figure() -> None:
    rows = stress_rows()
    grouped: Dict[str, Dict[float, List[float]]] = {}
    for row in rows:
        structure = classify_structure(row)
        scale = float(row["selected_truth_scale"])
        grouped.setdefault(structure, {}).setdefault(scale, []).append(float(row["mean_post_control_operator_mismatch"]))

    scales = sorted({float(row["selected_truth_scale"]) for row in rows})
    fig, ax = plt.subplots(figsize=(110 * MM_TO_INCH, 62 * MM_TO_INCH))
    ordered_structures = [
        "full_physics",
        "no_static_physics",
        "no_transition_physics",
        "no_static_no_transition",
        "wide_isotropic",
        "permuted_static",
        "negative_control",
    ]
    for structure in ordered_structures:
        if structure not in grouped:
            continue
        xs = np.asarray(sorted(grouped[structure]), dtype=float)
        means = np.asarray([np.mean(grouped[structure][float(x)]) for x in xs], dtype=float)
        errs = np.asarray([sem(grouped[structure][float(x)]) for x in xs], dtype=float)
        ax.plot(
            xs,
            means,
            color=COLORS[structure],
            linestyle=LINESTYLES[structure],
            marker=MARKERS[structure],
            markersize=3.2,
            markeredgecolor="white" if MARKERS[structure] != "x" else COLORS[structure],
            markeredgewidth=0.5,
            label=STRUCTURE_LABELS[structure],
        )
        ax.fill_between(xs, means - errs, means + errs, color=COLORS[structure], alpha=0.10, linewidth=0)
    ax.set_xlabel("Drift scale")
    ax.set_ylabel("Post-control operator mismatch (rad)")
    ax.set_title("Extended Data | operator-level stress test")
    ax.grid(alpha=0.12, linewidth=0.5, color="#DDE3EA")
    despine(ax)
    ax.legend(loc="upper left", ncol=2)
    save_figure(fig, OUTPUT_DIR / "ed_results2_stress")


def write_table(path_stem: Path, latex: str, markdown: str) -> None:
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    path_stem.with_suffix(".tex").write_text(latex, encoding="utf-8")
    path_stem.with_suffix(".md").write_text(markdown, encoding="utf-8")


def write_tables() -> None:
    mech = mechanism_lookup(mechanism_rows())
    full = mech["full_physics"]
    no_static = mech["no_static_physics"]
    mech_latex = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Representative mechanism-level comparison in the fabrication-dominated regime. Recovery ratio is omitted because the selected mechanism scenario has vanishing oracle gap. Lower is better for all reported quantities.}",
        r"\label{tab:results2_mechanism}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Structure & Pre-op. & Post-op. & Static $\theta$ & Static $\phi$ & Dynamic $\theta$ & Dynamic $\phi$ \\",
        r"\midrule",
        f"Full physics & {float(full['mean_pre_control_operator_mismatch']):.3f} & {float(full['mean_post_control_operator_mismatch']):.3f} & {float(full['static_rmse_theta']):.3f} & {float(full['static_rmse_phi']):.3f} & {float(full['dynamic_rmse_theta']):.3f} & {float(full['dynamic_rmse_phi']):.3f} \\\\",
        f"No static physics & {float(no_static['mean_pre_control_operator_mismatch']):.3f} & {float(no_static['mean_post_control_operator_mismatch']):.3f} & {float(no_static['static_rmse_theta']):.3f} & {float(no_static['static_rmse_phi']):.3f} & {float(no_static['dynamic_rmse_theta']):.3f} & {float(no_static['dynamic_rmse_phi']):.3f} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    mech_md = [
        "# Results II mechanism table",
        "",
        "| Structure | Pre-op. | Post-op. | Static theta | Static phi | Dynamic theta | Dynamic phi |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| Full physics | {float(full['mean_pre_control_operator_mismatch']):.3f} | {float(full['mean_post_control_operator_mismatch']):.3f} | {float(full['static_rmse_theta']):.3f} | {float(full['static_rmse_phi']):.3f} | {float(full['dynamic_rmse_theta']):.3f} | {float(full['dynamic_rmse_phi']):.3f} |",
        f"| No static physics | {float(no_static['mean_pre_control_operator_mismatch']):.3f} | {float(no_static['mean_post_control_operator_mismatch']):.3f} | {float(no_static['static_rmse_theta']):.3f} | {float(no_static['static_rmse_phi']):.3f} | {float(no_static['dynamic_rmse_theta']):.3f} | {float(no_static['dynamic_rmse_phi']):.3f} |",
    ]
    write_table(TABLE_DIR / "table_results2_mechanism", "\n".join(mech_latex) + "\n", "\n".join(mech_md) + "\n")

    rows = repeat_rows()
    grouped: Dict[str, List[float]] = {key: [] for key in STRUCTURE_ORDER}
    grouped_post: Dict[str, List[float]] = {key: [] for key in STRUCTURE_ORDER}
    for row in rows:
        structure = classify_structure(row)
        grouped[structure].append(float(row["last3_mean_recovery_ratio"]))
        grouped_post[structure].append(float(row["mean_post_control_operator_mismatch"]))
    rep_latex = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Repeatability summary at budget~8 under mixed deployment noise ($N=8$ seeds per structure). Failure denotes last-3-window mean recovery below 0.5.}",
        r"\label{tab:results2_repeatability}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Structure & Mean post-op. & Mean last-3 recovery & 95\% CI (recovery) & Failure \\",
        r"\midrule",
    ]
    rep_md = [
        "# Results II repeatability table",
        "",
        "| Structure | Mean post-op. | Mean last-3 recovery | 95% CI | Failure |",
        "|---|---:|---:|---:|---:|",
    ]
    for idx, structure in enumerate(STRUCTURE_ORDER):
        values = np.asarray(grouped[structure], dtype=float)
        post_values = np.asarray(grouped_post[structure], dtype=float)
        lo, hi = bootstrap_ci(values, seed=1000 + idx)
        failures = int(np.sum(values < 0.5))
        rep_latex.append(
            f"{STRUCTURE_LABELS[structure]} & {post_values.mean():.3f} & {values.mean():.3f} & [{lo:.3f}, {hi:.3f}] & {failures}/{values.size} \\\\"
        )
        rep_md.append(
            f"| {STRUCTURE_LABELS[structure]} | {post_values.mean():.3f} | {values.mean():.3f} | [{lo:.3f}, {hi:.3f}] | {failures}/{values.size} |"
        )
    rep_latex.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    write_table(TABLE_DIR / "table_results2_repeatability", "\n".join(rep_latex) + "\n", "\n".join(rep_md) + "\n")


def main() -> None:
    setup_style()
    if not DATA_ROOT.exists():
        raise FileNotFoundError(DATA_ROOT)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    plot_main_figure()
    plot_stress_figure()
    write_tables()
    print(f"Saved Results II figures to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
