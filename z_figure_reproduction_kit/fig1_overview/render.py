"""Fig. 1 overview composite — prototype renderer.

Produces a draft of the four-panel Nature-style overview described in
`Fig1_overview_design.md`. Schematic in panel (a) uses placeholder geometry
(boxes + labelled arrows + inset curve); production version should swap in
designer-polished icons via SVG.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.gridspec import GridSpec
import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "experiments" / "figures"))
from _paper_style import apply_paper_style, PALETTE, ROLE_COLORS  # noqa: E402

DATA = REPO / "docs" / "fig1_overview" / "source_data"
OUT = REPO / "experiments" / "figures" / "fig1_overview"


# ─────────────────────────────────────────────────────────────────────────
# Panel a — schematic
# ─────────────────────────────────────────────────────────────────────────
def draw_panel_a(ax_a, traj):
    ax_a.set_xlim(0, 10)
    ax_a.set_ylim(0, 4)
    ax_a.axis("off")

    # ===== LEFT HALF: deployment problem =====
    # Chip box
    chip = FancyBboxPatch(
        (0.7, 1.4), 1.6, 1.1, boxstyle="round,pad=0.08,rounding_size=0.12",
        linewidth=1.4, edgecolor=PALETTE["neutral_dark"],
        facecolor=PALETTE["band_light_blue"], zorder=3,
    )
    ax_a.add_patch(chip)
    ax_a.text(1.5, 1.95, "Photonic NN", ha="center", va="center",
              fontsize=8.5, fontweight="bold", zorder=4)
    ax_a.text(1.5, 1.65, "(deployed)", ha="center", va="center",
              fontsize=7, color=PALETTE["neutral_dark"], zorder=4)

    # Input / output waveguides
    for y in (1.6, 1.85, 2.10, 2.35):
        ax_a.plot([0.2, 0.7], [y, y], color=PALETTE["neutral_mid"],
                  lw=1.2, zorder=2)
        ax_a.plot([2.3, 2.8], [y, y], color=PALETTE["neutral_mid"],
                  lw=1.2, zorder=2)

    # 4 drift arrows (pointing INTO the chip)
    drifts = [
        (1.0, 3.4, 1.1, 2.5, "Fabrication\ntolerance"),
        (2.0, 3.4, 1.9, 2.5, "Thermal\ncrosstalk"),
        (2.0, 0.4, 1.9, 1.4, "Temporal\ndrift"),
        (1.0, 0.4, 1.1, 1.4, "Readout\nnoise"),
    ]
    for x0, y0, x1, y1, label in drifts:
        arr = FancyArrowPatch(
            (x0, y0), (x1, y1), arrowstyle="-|>",
            mutation_scale=10, lw=1.0,
            color=PALETTE["neutral_mid"], zorder=2,
        )
        ax_a.add_patch(arr)
        ax_a.text(x0, y0 + (0.18 if y0 > 2 else -0.18), label,
                  ha="center", va="bottom" if y0 > 2 else "top",
                  fontsize=6.5, color=PALETTE["neutral_dark"])

    # Inset trajectory curve (deployment gap teaser)
    inset = ax_a.inset_axes([3.0, 1.0, 2.5, 2.4], transform=ax_a.transData)
    win = np.arange(50)
    oracle = np.array(traj["fab_oracle"]["mean"])
    uncal = np.array(traj["fab_uncal"]["mean"])
    inset.plot(win, oracle, ls="--", color="black", lw=1.0, label="oracle")
    inset.plot(win, uncal, ls=":", color=PALETTE["neutral_mid"], lw=1.0, label="uncal")
    inset.fill_between(win, uncal, oracle, color=PALETTE["vermilion"],
                       alpha=0.15, zorder=1)
    inset.text(25, (oracle.mean() + uncal.mean()) / 2, "deployment\ngap",
               ha="center", va="center", fontsize=6.5, fontweight="bold",
               color=PALETTE["vermilion"])
    inset.set_xlabel("window", fontsize=6.5)
    inset.set_ylabel("accuracy", fontsize=6.5)
    inset.tick_params(labelsize=5.5, pad=1)
    inset.set_xlim(0, 49)
    inset.set_ylim(0.20, 0.80)
    for spine in ("top", "right"):
        inset.spines[spine].set_visible(False)

    # ===== Vertical separator =====
    ax_a.plot([5.5, 5.5], [0.3, 3.7], color=PALETTE["neutral_mid"],
              lw=0.4, ls=":", alpha=0.6)

    # ===== RIGHT HALF: physics-informed Bayesian loop =====
    # FAB-prior derivation: 3 boxes left → right (top row)
    fab_boxes = [
        (5.9, 3.0, "Device\nLUT"),
        (7.1, 3.0, "MC\npropagation"),
        (8.3, 3.0, r"$\sigma_\theta\!\ll\!\sigma_\varphi$"),
    ]
    for x, y, label in fab_boxes:
        box = FancyBboxPatch(
            (x - 0.42, y - 0.28), 0.84, 0.56,
            boxstyle="round,pad=0.04,rounding_size=0.08",
            linewidth=1.0, edgecolor=PALETTE["neutral_dark"],
            facecolor="white", zorder=3,
        )
        ax_a.add_patch(box)
        ax_a.text(x, y, label, ha="center", va="center", fontsize=7,
                  fontweight="bold" if "σ" in label else "normal", zorder=4)
    for (x0, y, _), (x1, _, _) in zip(fab_boxes[:-1], fab_boxes[1:]):
        ax_a.add_patch(FancyArrowPatch(
            (x0 + 0.42, y), (x1 - 0.42, y),
            arrowstyle="-|>", mutation_scale=8, lw=0.9,
            color=PALETTE["neutral_dark"], zorder=2,
        ))
    ax_a.text(7.1, 3.55, "FAB prior (physics-informed)",
              ha="center", fontsize=7.5, fontweight="bold",
              color=ROLE_COLORS["FAB"])

    # Bayesian inference + control loop (5-node)
    nodes = [
        (6.0, 1.5, "probe"),
        (7.0, 2.0, "likelihood"),
        (8.2, 1.5, "posterior\n(Bayes)"),
        (8.2, 0.6, "control\nupdate"),
        (6.5, 0.6, "drift step"),
    ]
    for i, (x, y, label) in enumerate(nodes):
        is_post = ("Bayes" in label)
        ec = ROLE_COLORS["FAB"] if is_post else PALETTE["neutral_dark"]
        lw = 1.6 if is_post else 1.0
        face = PALETTE["band_light_blue"] if is_post else "white"
        box = FancyBboxPatch(
            (x - 0.45, y - 0.22), 0.90, 0.44,
            boxstyle="round,pad=0.04,rounding_size=0.08",
            linewidth=lw, edgecolor=ec, facecolor=face, zorder=3,
        )
        ax_a.add_patch(box)
        ax_a.text(x, y, label, ha="center", va="center",
                  fontsize=6.5, fontweight="bold" if is_post else "normal",
                  zorder=4)
    # Loop arrows
    edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)]
    for a, b in edges:
        x0, y0 = nodes[a][0], nodes[a][1]
        x1, y1 = nodes[b][0], nodes[b][1]
        ax_a.add_patch(FancyArrowPatch(
            (x0, y0), (x1, y1),
            arrowstyle="-|>", mutation_scale=8, lw=0.9,
            color=PALETTE["neutral_mid"], zorder=2,
            connectionstyle="arc3,rad=0.18",
        ))
    ax_a.text(7.3, 0.15, "architecture-agnostic inference + control loop",
              ha="center", fontsize=7, style="italic",
              color=PALETTE["neutral_dark"])


# ─────────────────────────────────────────────────────────────────────────
# Panel b — coverage heatmap
# ─────────────────────────────────────────────────────────────────────────
def draw_panel_b(ax, summary):
    archs = ["Clements 16-mode", "Reck 16-mode",
             "MRR signed-hybrid", "PIN 4-class hybrid"]
    arch_short = {"Clements 16-mode": "Clem",
                  "Reck 16-mode": "Reck",
                  "MRR signed-hybrid": "MRR",
                  "PIN 4-class hybrid": "PIN"}
    arch_color = {"Clements 16-mode": ROLE_COLORS["Clements"],
                  "Reck 16-mode": ROLE_COLORS["Reck"],
                  "MRR signed-hybrid": ROLE_COLORS["MRR"],
                  "PIN 4-class hybrid": ROLE_COLORS["PIN"]}
    cols = [("class", "Fashion"), ("class", "MNIST"),
            ("recon", "Fashion"), ("recon", "MNIST")]
    cells = summary["cells"]
    M = np.full((len(archs), len(cols)), np.nan)
    bonf = np.zeros_like(M, dtype=bool)
    for r in cells:
        if r["architecture"] not in archs: continue
        i = archs.index(r["architecture"])
        key = (r["task"], r["dataset"])
        if key not in cols: continue
        j = cols.index(key)
        M[i, j] = r["fab_recovery"]
        bonf[i, j] = r["bonferroni_significant"]

    im = ax.imshow(M, cmap="Blues", vmin=-0.1, vmax=1.0, aspect="auto",
                   origin="upper")
    # Cell text + ★
    for i in range(len(archs)):
        for j in range(len(cols)):
            v = M[i, j]
            if np.isnan(v): continue
            text_color = "white" if v > 0.55 else PALETTE["neutral_dark"]
            ax.text(j, i, f"{v:+.2f}", ha="center", va="center",
                    fontsize=6.8, color=text_color, fontweight="bold")
            if bonf[i, j]:
                ax.text(j + 0.34, i - 0.30, "*", ha="center", va="center",
                        fontsize=8, color="white" if v > 0.55 else PALETTE["FAB"] if False else "gold",
                        fontweight="bold")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([f"{t}\n{d}" for t, d in cols], fontsize=7)
    ax.set_yticks(range(len(archs)))
    ax.set_yticklabels([arch_short[a] for a in archs], fontsize=7.5)
    # Colour the y-tick labels by architecture
    for tick, arch in zip(ax.get_yticklabels(), archs):
        tick.set_color(arch_color[arch])
        tick.set_fontweight("bold")
    ax.set_xlabel("task / dataset", fontsize=8)
    n_bonf = sum(c["bonferroni_significant"] for c in cells)
    ax.set_title(f"FAB recovery ratio  ({n_bonf}/{len(cells)} cells * = Bonferroni)",
                 fontsize=8, pad=4)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(left=False, bottom=False)


# ─────────────────────────────────────────────────────────────────────────
# Panel c — rank-anisotropy bar chart (compact reproduction)
# ─────────────────────────────────────────────────────────────────────────
def draw_panel_c(ax):
    POINTS = [
        # (arch, dataset, Δ, fab_anisotropic)
        ("Clem", "Fashion", +0.293, True),
        ("Reck", "MNIST",   +0.239, True),
        ("Clem", "MNIST",   +0.207, True),
        ("Reck", "Fashion", +0.125, True),
        ("PIN",  "MNIST",   +0.008, False),
        ("MRR",  "MNIST",   -0.002, False),
        ("MRR",  "Fashion", -0.009, False),
        ("PIN",  "Fashion", -0.024, False),
    ]
    arch_color = {"Clem": ROLE_COLORS["Clements"], "Reck": ROLE_COLORS["Reck"],
                  "MRR":  ROLE_COLORS["MRR"],      "PIN":  ROLE_COLORS["PIN"]}
    aniso = [p for p in POINTS if p[3]]
    iso   = [p for p in POINTS if not p[3]]
    aniso_d = np.array([p[2] for p in aniso])
    iso_d   = np.array([p[2] for p in iso])
    aniso_mean = aniso_d.mean()
    iso_mean = iso_d.mean()
    from scipy import stats
    t, pval = stats.ttest_ind(aniso_d, iso_d, equal_var=False)
    cohen_d = (aniso_mean - iso_mean) / np.sqrt(
        (aniso_d.var(ddof=1) + iso_d.var(ddof=1)) / 2)

    n_top = len(aniso)
    n_bot = len(iso)
    y_top = np.arange(n_top, 0, -1) + n_bot + 1
    y_bot = np.arange(n_bot, 0, -1)
    ax.axhspan(min(y_top) - 0.5, max(y_top) + 0.5,
               facecolor=PALETTE["band_light_blue"], alpha=0.5, zorder=0)
    ax.axhspan(min(y_bot) - 0.5, max(y_bot) + 0.5,
               facecolor=PALETTE["band_light_grey"], alpha=0.6, zorder=0)
    for ys, cells_ in [(y_top, aniso), (y_bot, iso)]:
        for y, p in zip(ys, cells_):
            color = arch_color[p[0]]
            kw = dict(height=0.62, color=color,
                      edgecolor=PALETTE["neutral_dark"], linewidth=0.7,
                      zorder=3)
            if p[1] == "MNIST":
                kw.update(hatch="///", alpha=1.0)
            ax.barh(y, p[2], **kw)
            offset = 0.012 if p[2] >= 0 else -0.012
            ha = "left" if p[2] >= 0 else "right"
            ax.text(p[2] + offset, y, f"{p[2]:+.2f}",
                    va="center", ha=ha, fontsize=6.5,
                    color=PALETTE["neutral_dark"])
    # Group-mean lines
    ax.plot([aniso_mean, aniso_mean], [min(y_top) - 0.45, max(y_top) + 0.45],
            color=ROLE_COLORS["FAB"], lw=1.5, ls=":", zorder=4)
    ax.plot([iso_mean, iso_mean], [min(y_bot) - 0.45, max(y_bot) + 0.45],
            color=PALETTE["neutral_mid"], lw=1.5, ls=":", zorder=4)
    ax.axvline(0, color="black", lw=0.6, alpha=0.55)
    ax.set_yticks(list(y_top) + list(y_bot))
    ax.set_yticklabels(
        [f"{p[0]}·{p[1]}" for p in (aniso + iso)], fontsize=6.5)
    ax.set_xlabel(r"$\Delta_\mathrm{FAB-Weak}$  at $w_\mathrm{end}$", fontsize=8)
    ax.set_xlim(-0.08, 0.40)
    ax.set_title(r"FAB anisotropy $\Rightarrow$ Weak gap", fontsize=8, pad=4)
    ax.text(0.97, 0.07, f"Welch $p={pval:.3f}$\nCohen's $d={cohen_d:+.1f}$",
            transform=ax.transAxes, ha="right", va="bottom",
            fontsize=6.2, color=PALETTE["neutral_dark"],
            bbox=dict(facecolor="white", edgecolor="none", pad=2))
    # Group annotations placed in left band
    ax.text(-0.07, np.mean(y_top), "anisotropic\n-FAB",
            fontsize=6, ha="right", va="center", color=ROLE_COLORS["FAB"],
            fontweight="bold", rotation=0)
    ax.text(-0.07, np.mean(y_bot), "isotropic\n-FAB",
            fontsize=6, ha="right", va="center", color=PALETTE["neutral_mid"],
            fontweight="bold", rotation=0)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


# ─────────────────────────────────────────────────────────────────────────
# Panel d — hero trajectory
# ─────────────────────────────────────────────────────────────────────────
def draw_panel_d(ax, traj):
    win = np.arange(50)
    or_m = np.array(traj["fab_oracle"]["mean"])
    un_m = np.array(traj["fab_uncal"]["mean"])
    fab_m = np.array(traj["fab_cal"]["mean"]); fab_ci = np.array(traj["fab_cal"]["ci95"])
    weak_m = np.array(traj["weak_cal"]["mean"]); weak_ci = np.array(traj["weak_cal"]["ci95"])
    np_m = np.array(traj["noprior_cal"]["mean"]); np_ci = np.array(traj["noprior_cal"]["ci95"])

    ax.plot(win, or_m, ls="--", color="black", lw=1.0, label="Oracle")
    ax.plot(win, un_m, ls=":", color=PALETTE["neutral_mid"], lw=1.0, label="Uncalibrated")
    ax.fill_between(win, fab_m - fab_ci, fab_m + fab_ci,
                    alpha=0.20, color=ROLE_COLORS["FAB"])
    ax.plot(win, fab_m, color=ROLE_COLORS["FAB"], lw=1.6, label="FAB cal")
    ax.fill_between(win, weak_m - weak_ci, weak_m + weak_ci,
                    alpha=0.18, color=ROLE_COLORS["Weak"])
    ax.plot(win, weak_m, color=ROLE_COLORS["Weak"], lw=1.4, label="Weak cal")
    ax.fill_between(win, np_m - np_ci, np_m + np_ci,
                    alpha=0.15, color=ROLE_COLORS["No prior"])
    ax.plot(win, np_m, color=ROLE_COLORS["No prior"], lw=1.4, label="No-prior cal")

    ax.set_xlabel("Deployment window", fontsize=8)
    ax.set_ylabel("Cal accuracy", fontsize=8)
    ax.set_title("Hero · Clem 16 · Fashion · σ=0.020",
                 fontsize=8.5, pad=4)
    ax.set_xlim(0, 49)
    ax.set_ylim(0.10, 0.80)
    ax.legend(loc="lower left", fontsize=6.2, framealpha=0.92,
              handlelength=1.4, handletextpad=0.4, ncol=1)
    # Recovery callout
    ax.text(0.97, 0.97,
            "FAB closes 92% of gap\nWeak: 17%   No prior: 0%",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=6.5, color=PALETTE["neutral_dark"],
            bbox=dict(boxstyle="round,pad=0.3",
                      facecolor="white", edgecolor=PALETTE["neutral_mid"], lw=0.4))
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


# ─────────────────────────────────────────────────────────────────────────
# Compose
# ─────────────────────────────────────────────────────────────────────────
def main():
    apply_paper_style(font_size=8.5)
    cross = json.loads((DATA / "cross_arch_recovery.json").read_text())
    traj = json.loads((DATA / "hero_trajectory_clem_fashion_sig020.json").read_text())

    fig = plt.figure(figsize=(7.2, 5.7), constrained_layout=False)
    gs = GridSpec(2, 12, figure=fig,
                  height_ratios=[1.20, 1.00],
                  hspace=0.55, wspace=2.0,
                  left=0.06, right=0.985, top=0.95, bottom=0.10)

    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, 0:4])
    ax_c = fig.add_subplot(gs[1, 4:8])
    ax_d = fig.add_subplot(gs[1, 8:12])

    draw_panel_a(ax_a, traj)
    draw_panel_b(ax_b, cross)
    draw_panel_c(ax_c)
    draw_panel_d(ax_d, traj)

    for ax, label in zip([ax_a, ax_b, ax_c, ax_d], "abcd"):
        ax.text(-0.03, 1.05, label, transform=ax.transAxes,
                fontsize=11, fontweight="bold", ha="right", va="bottom")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(OUT) + ".png", dpi=300, bbox_inches="tight")
    fig.savefig(str(OUT) + ".pdf", bbox_inches="tight")
    print(f"Wrote {OUT}.png / .pdf")


if __name__ == "__main__":
    main()
