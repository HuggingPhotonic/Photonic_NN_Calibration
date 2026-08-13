#!/usr/bin/env python3
"""Render the V6 main-text Figs. 4 and 5 from committed source-data CSVs."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "source_data"
OUT_DIR = ROOT / "figures" / "regenerated"

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
        "font.size": 10,
        "axes.titlesize": 10.5,
        "axes.labelsize": 10,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.5,
        "axes.linewidth": 0.9,
        "xtick.major.width": 0.9,
        "ytick.major.width": 0.9,
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
    }
)

ARCH_COLORS = {
    "Clements": (0.46, 0.70, 0.84),
    "Reck": (0.49, 0.78, 0.68),
    "MRR": (0.87, 0.70, 0.80),
    "PIN": (0.91, 0.73, 0.58),
}
ARCH_EDGES = {
    "Clements": "#0072B2",
    "Reck": "#009E73",
    "MRR": "#CC79A7",
    "PIN": "#D55E00",
}
SHORT_ARCH = {"Clements": "Clem.", "Reck": "Reck", "MRR": "MRR", "PIN": "PIN"}
SHORT_DATA = {"MNIST": "MNIST", "Fashion-MNIST": "Fashion"}


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _clean_axes(ax: mpl.axes.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)


def _format_effect(value: float, unit: str, adverse: bool = False) -> str:
    digits = 2 if unit == "percentage_points" else 3
    label = f"{value:+.{digits}f}".replace("-", "−")
    return f"{label}†" if adverse else label


def _draw_fig4_panel(ax: mpl.axes.Axes, panel: str, rows: list[dict[str, str]]) -> None:
    subset = [row for row in rows if row["panel"] == panel]
    means = np.array([float(row["mean"]) for row in subset])
    lows = np.array([float(row["ci_lower"]) for row in subset])
    highs = np.array([float(row["ci_upper"]) for row in subset])
    y = np.arange(len(subset))

    for index, row in enumerate(subset):
        arch = row["architecture"]
        ax.barh(
            index,
            means[index],
            height=0.64,
            color=ARCH_COLORS[arch],
            edgecolor=ARCH_EDGES[arch],
            linewidth=0.9,
            zorder=2,
        )
    ax.errorbar(
        means,
        y,
        xerr=np.vstack((means - lows, highs - means)),
        fmt="none",
        ecolor="#202020",
        elinewidth=0.75,
        capsize=2.2,
        capthick=0.75,
        zorder=3,
    )
    ax.axvline(0, color="#666666", linewidth=0.7, zorder=1)

    unit = subset[0]["unit"]
    if panel == "a":
        xlim = (-4.7, 49.5)
    elif panel == "b":
        xlim = (-4.0, 56.0)
    elif panel == "c":
        xlim = (-0.045, 1.82)
    else:
        xlim = (-0.22, 10.65)
    ax.set_xlim(*xlim)
    offset = 0.03 * (xlim[1] - xlim[0])
    for index, row in enumerate(subset):
        mean, low, high = means[index], lows[index], highs[index]
        xpos = (max(mean, high) if mean >= 0 else max(0.0, high)) + offset
        supported = row["holm_supported"].lower() == "true"
        adverse = supported and mean < 0
        ax.text(
            xpos,
            index,
            _format_effect(mean, unit, adverse),
            va="center",
            ha="left",
            fontsize=9.5,
            fontweight="bold" if supported and mean > 0 else "normal",
            color="#202020",
            clip_on=False,
        )

    labels = [
        f"{SHORT_ARCH[row['architecture']]} · {SHORT_DATA[row['dataset']]}"
        for row in subset
    ]
    ax.set_yticks(y, labels)
    ax.tick_params(axis="y", pad=2)
    plt.setp(
        ax.get_yticklabels(),
        rotation=30,
        ha="right",
        va="center",
        rotation_mode="anchor",
    )
    ax.invert_yaxis()
    contrast = subset[0]["contrast"].replace("-", "–")
    task = subset[0]["task"]
    ax.set_title(f"{contrast}, {task}", pad=4)
    ax.set_xlabel("Effect on accuracy (pp)" if unit == "percentage_points" else "Effect on PSNR (dB)", labelpad=3)
    ax.text(-0.16, 1.045, panel, transform=ax.transAxes, fontsize=10.5, fontweight="bold", va="top")
    _clean_axes(ax)


def render_fig4() -> None:
    rows = _rows(DATA_DIR / "fig4_terminal_contrasts.csv")
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.1))
    for ax, panel in zip(axes.flat, "abcd"):
        _draw_fig4_panel(ax, panel, rows)
    handles = [
        Patch(facecolor=ARCH_COLORS[name], edgecolor=ARCH_EDGES[name], linewidth=0.9, label=label)
        for name, label in (
            ("Clements", "Clements 16-mode"),
            ("Reck", "Reck 16-mode"),
            ("MRR", "MRR crossbar"),
            ("PIN", "PIN 4-class"),
        )
    ]
    fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.005), handlelength=1.2)
    fig.subplots_adjust(left=0.18, right=0.985, bottom=0.075, top=0.90, wspace=0.58, hspace=0.45)
    base = OUT_DIR / "fig4_cross_arch_effects_neutral"
    fig.savefig(base.with_suffix(".pdf"))
    fig.savefig(base.with_suffix(".svg"))
    fig.savefig(base.with_suffix(".png"), dpi=300)
    plt.close(fig)


def render_fig5() -> None:
    rows = _rows(DATA_DIR / "fig5_isotropized_interventions.csv")
    centres = {
        ("Clements", "MNIST"): 0.0,
        ("Clements", "Fashion-MNIST"): 1.4,
        ("Reck", "MNIST"): 2.8,
        ("Reck", "Fashion-MNIST"): 4.2,
    }
    offsets = {"standard_anisotropic": -0.18, "isotropic": 0.18, "severity_matched_isotropic": 0.34}
    colours = {
        "standard_anisotropic": ("#73ADD1", "#006FAE"),
        "isotropic": ("#7EC7A6", "#168263"),
        "severity_matched_isotropic": ("#E4A261", "#B85C18"),
    }
    labels = {
        "standard_anisotropic": "standard anisotropic",
        "isotropic": "isotropic",
        "severity_matched_isotropic": "severity-matched isotropic",
    }

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.axvline(0, color="#8A8A8A", linewidth=0.8, zorder=0)
    ax.axhline(2.1, color="#B8B8B8", linewidth=0.7, zorder=0)
    for row in rows:
        deployment = row["deployment"]
        mean = float(row["mean"])
        half = float(row["ci_half_width"])
        centre = centres[(row["architecture"], row["dataset"])]
        offset = offsets[deployment]
        if (row["architecture"], row["dataset"], deployment) == (
            "Clements",
            "Fashion-MNIST",
            "standard_anisotropic",
        ):
            offset = -0.34
        elif (row["architecture"], row["dataset"], deployment) == (
            "Clements",
            "Fashion-MNIST",
            "isotropic",
        ):
            offset = 0.0
        y = centre + offset
        fill, edge = colours[deployment]
        ax.barh(y, mean, height=0.27, color=fill, edgecolor=edge, linewidth=1.0, zorder=2)
        ax.errorbar(mean, y, xerr=half, fmt="none", ecolor=edge, elinewidth=1.1, capsize=2.8, capthick=1.1, zorder=3)
        sign = "+" if mean >= 0 else "−"
        label = f"{sign}{abs(mean):.1f}"
        xpos = mean + half + 0.8 if mean >= 0 else mean - half - 0.8
        ax.text(xpos, y, label, fontsize=11.0, ha="left" if mean >= 0 else "right", va="center", color="#202020")

    ytick_labels = ["Clem. · MNIST", "Clem. · Fashion", "Reck · MNIST", "Reck · Fashion"]
    ax.set_yticks(list(centres.values()), ytick_labels)
    ax.tick_params(axis="y", labelsize=11.0, pad=2)
    ax.tick_params(axis="x", labelsize=11.0)
    plt.setp(ax.get_yticklabels(), rotation=30, ha="right", va="center", rotation_mode="anchor")
    ax.set_ylim(4.72, -0.55)
    ax.set_xlim(-29, 42)
    ax.set_xlabel("FAB–MM effect on final-window classification accuracy (pp)", labelpad=4, fontsize=11.0)
    handles = [
        Patch(facecolor=colours[key][0], edgecolor=colours[key][1], linewidth=0.9, label=labels[key])
        for key in ("standard_anisotropic", "isotropic", "severity_matched_isotropic")
    ]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.015), ncol=3, fontsize=10.5, handlelength=1.25, columnspacing=1.2, handletextpad=0.45)
    _clean_axes(ax)
    fig.subplots_adjust(left=0.23, right=0.985, bottom=0.14, top=0.84)
    base = OUT_DIR / "fig5_alignment_mechanism_intervention"
    fig.savefig(base.with_suffix(".pdf"))
    fig.savefig(base.with_suffix(".svg"))
    fig.savefig(base.with_suffix(".tiff"), dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(base.with_suffix(".png"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    render_fig4()
    render_fig5()
    print(OUT_DIR / "fig4_cross_arch_effects_neutral.pdf")
    print(OUT_DIR / "fig5_alignment_mechanism_intervention.pdf")
