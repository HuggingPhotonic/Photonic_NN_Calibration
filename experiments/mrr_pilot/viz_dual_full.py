"""Full picture viz of MRR-recon dual-head + label + projection results.

3-row figure:
  Row 1 (4 cols): 10w σ=0.01 trajectories
                  (pixel-only unproj | pixel-only proj | dual+label | dual pix-only ablation)
  Row 2 (1 col, full width): 30w σ=0.01 long-horizon stress (dual+label)
  Row 3 (1 col, full width): 10w σ=0.03 high-drift stress (dual+label)

Per memory feedback_recon_viz_focus_calibration: every panel reports
RMSE trajectory + recovery % vs (raw → oracle), no GT-vs-oracle.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


HEADLINE_CONFIGS = [
    ("unproj  (pixel-only ckpt)",            "outputs/mrr_recon_smoke_pix_10w/seed_000.json"),
    ("proj e=0.99 (pixel-only ckpt)",        "outputs/mrr_recon_pixproj99_v2/seed_000.json"),
    ("dual+label (NEW)",                     "outputs/mrr_recon_smoke_pixprojdual/seed_000.json"),
    ("dual pix-only (ablation)",             "outputs/mrr_recon_smoke_dual_pixonly/seed_000.json"),
]
STRESS_30W = ("dual+label, 30w σ=0.01 (long-horizon)",
              "outputs/mrr_recon_smoke_pixprojdual_30w/seed_000.json")
STRESS_SIG = ("dual+label, 10w σ=0.03 (3× drift)",
              "outputs/mrr_recon_smoke_pixprojdual_sig030/seed_000.json")
OUT = Path("outputs/mrr_recon_smoke_pixprojdual/viz_full_compare.png")


def load(path):
    if not Path(path).exists():
        return None
    d = json.load(open(path))
    oracle = -d["oracle_acc"]
    raw = np.array([-x for x in d["acc_raw_per_window"]])
    modes = [k for k in d if k.startswith("mode_")]
    m = d[modes[0]]
    fr = np.array([-e["acc_true"] for e in m])
    cl = np.array([-e["acc_cal"] for e in m])
    floor = np.array([bool(e["floor_fired"]) for e in m])
    return raw, fr, cl, oracle, floor


def draw_panel(ax_top, ax_bot, label, payload, ylim=(0.10, 0.55)):
    raw, fr, cl, oracle, floor = payload
    ws = np.arange(len(raw))
    ax_top.axhline(oracle, color="k", ls="--", lw=1.0,
                   label=f"oracle = {oracle:.3f}")
    ax_top.plot(ws, raw, "-o", color="#888", lw=1.1, ms=3, label="raw")
    ax_top.plot(ws, fr, "-s", color="#d62728", lw=1.3, ms=3.2, label="frozen")
    ax_top.plot(ws, cl, "-D", color="#1f77b4", lw=1.6, ms=3.6, label="cal")
    for w, fl in enumerate(floor):
        if fl:
            ax_top.axvspan(w - 0.4, w + 0.4, color="orange", alpha=0.10, zorder=0)
    ax_top.set_title(label, fontsize=10)
    ax_top.set_ylim(*ylim)
    ax_top.legend(loc="upper left", fontsize=7.5)
    ax_top.grid(True, alpha=0.3)

    rec = np.where((raw - oracle) > 1e-12, (raw - cl) / (raw - oracle) * 100, 0.0)
    ax_bot.bar(ws, rec, color="#1f77b4", edgecolor="k", lw=0.4, alpha=0.85)
    ax_bot.axhline(0, color="k", lw=0.4)
    ax_bot.axhline(100, color="k", ls=":", lw=0.6, alpha=0.5)
    ax_bot.set_ylim(-25, 110)
    ax_bot.set_xticks(ws if len(ws) <= 12 else ws[::3])
    ax_bot.set_xlabel("window", fontsize=9)
    ax_bot.grid(True, axis="y", alpha=0.3)

    rec_last = rec[-1]
    rec_mean = rec.mean()
    floor_count = int(floor.sum())
    ax_bot.text(
        0.01, 0.97,
        f"oracle={oracle:.3f}\n"
        f"cal_last={cl[-1]:.3f}\n"
        f"gap={cl[-1] - oracle:+.3f}\n"
        f"rec_last={rec_last:.0f}%\n"
        f"rec_mean={rec_mean:.0f}%\n"
        f"floor={floor_count}/{len(ws)}",
        transform=ax_bot.transAxes, fontsize=7.5, va="top",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.7", alpha=0.9),
    )


def main() -> None:
    head_payloads = [(l, load(p)) for l, p in HEADLINE_CONFIGS]
    head_payloads = [(l, p) for l, p in head_payloads if p is not None]
    n_head = len(head_payloads)

    fig = plt.figure(figsize=(4.0 * n_head, 11))
    gs = fig.add_gridspec(
        4, n_head,
        height_ratios=[2, 1, 1, 1],
        hspace=0.35, wspace=0.3,
    )

    # Row 1: headline 10w σ=0.01 (4 configs side by side, with stacked recovery row)
    for col, (label, payload) in enumerate(head_payloads):
        ax_top = fig.add_subplot(gs[0, col])
        ax_bot = fig.add_subplot(gs[1, col])
        if col == 0:
            ax_top.set_ylabel("RMSE (lower=better)")
            ax_bot.set_ylabel("rec %\n(raw→oracle)")
        draw_panel(ax_top, ax_bot, label, payload, ylim=(0.10, 0.55))

    # Row 2: 30w long-horizon (full width)
    p30 = load(STRESS_30W[1])
    if p30 is not None:
        ax_top = fig.add_subplot(gs[2, :])
        ax_bot_30 = ax_top  # we'll do trajectory only — recovery shown via title metrics
        raw, fr, cl, oracle, floor = p30
        ws = np.arange(len(raw))
        ax_top.axhline(oracle, color="k", ls="--", lw=1.0, label=f"oracle = {oracle:.3f}")
        ax_top.plot(ws, raw, "-o", color="#888", lw=1.0, ms=2.5, label="raw")
        ax_top.plot(ws, fr, "-s", color="#d62728", lw=1.2, ms=3, label="frozen")
        ax_top.plot(ws, cl, "-D", color="#1f77b4", lw=1.5, ms=3.5, label="cal")
        for w, fl in enumerate(floor):
            if fl:
                ax_top.axvspan(w - 0.4, w + 0.4, color="orange", alpha=0.10, zorder=0)
        ax_top.set_title(STRESS_30W[0], fontsize=10)
        ax_top.set_ylabel("RMSE")
        ax_top.set_ylim(0.10, 0.30)
        ax_top.set_xticks(ws[::2])
        ax_top.legend(loc="upper left", fontsize=8)
        ax_top.grid(True, alpha=0.3)
        rec = np.where((raw - oracle) > 1e-12, (raw - cl) / (raw - oracle) * 100, 0.0)
        floor_count = int(floor.sum())
        ax_top.text(
            0.99, 0.05,
            f"rec_mean (w=10–29)={rec[10:].mean():.1f}%   "
            f"rec_last={rec[-1]:.1f}%   "
            f"gap_last={cl[-1]-oracle:+.3f}   "
            f"floor={floor_count}/{len(ws)}",
            transform=ax_top.transAxes, fontsize=8, ha="right", va="bottom",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.7", alpha=0.9),
        )

    # Row 3: σ=0.03 high-drift
    psig = load(STRESS_SIG[1])
    if psig is not None:
        ax_top = fig.add_subplot(gs[3, :])
        raw, fr, cl, oracle, floor = psig
        ws = np.arange(len(raw))
        ax_top.axhline(oracle, color="k", ls="--", lw=1.0, label=f"oracle = {oracle:.3f}")
        ax_top.plot(ws, raw, "-o", color="#888", lw=1.0, ms=3, label="raw")
        ax_top.plot(ws, fr, "-s", color="#d62728", lw=1.2, ms=3.5, label="frozen")
        ax_top.plot(ws, cl, "-D", color="#1f77b4", lw=1.5, ms=4, label="cal")
        for w, fl in enumerate(floor):
            if fl:
                ax_top.axvspan(w - 0.4, w + 0.4, color="orange", alpha=0.10, zorder=0)
        ax_top.set_title(STRESS_SIG[0], fontsize=10)
        ax_top.set_ylabel("RMSE")
        ax_top.set_xlabel("window")
        ax_top.set_ylim(0.15, 0.35)
        ax_top.set_xticks(ws)
        ax_top.legend(loc="upper left", fontsize=8)
        ax_top.grid(True, alpha=0.3)
        rec = np.where((raw - oracle) > 1e-12, (raw - cl) / (raw - oracle) * 100, 0.0)
        floor_count = int(floor.sum())
        ax_top.text(
            0.99, 0.05,
            f"rec_mean={rec.mean():.1f}%   "
            f"rec_last={rec[-1]:.1f}%   "
            f"gap_last={cl[-1]-oracle:+.3f}   "
            f"floor={floor_count}/{len(ws)}   "
            f"(stick-at-oracle FAILS at 3× drift)",
            transform=ax_top.transAxes, fontsize=8, ha="right", va="bottom",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.7", alpha=0.9),
        )

    fig.suptitle(
        "§2.3 MRR recon — dual-head + composite label + pixel + SVD null-space proj  "
        "(M1 fab, 1 seed, local smokes)",
        fontsize=11, y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=140)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
