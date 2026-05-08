"""Aggregate per-bank §2.3 closed-loop smokes into one summary + figure.

Inputs: a list of (label, seed_*.json) pairs — each JSON is per-seed records.
Outputs:
  - summary_bank_comparison.csv  (per-bank mean±std of recovery, rms, acc_cal, floor rate)
  - summary_bank_comparison.md   (same, markdown-formatted, for paper)
  - bank_comparison.pdf/png      (2-panel figure: mean recovery bar + rms trajectory)

Usage:
    python -m experiments.task_recovery_pilot.analyse_bank_comparison \
        --label-json "Identity-16:outputs/task_recovery_hybrid_kscan/seed_000_K001.json" \
                     "Anchor-46:outputs/task_recovery_hybrid_k46/seed_000.json" \
                     "Adjacent-46:outputs/task_recovery_ablation_adjacent_46/seed_000.json" \
                     "Identity-46:outputs/task_recovery_ablation_identity_46/seed_000.json" \
                     "Random-46:outputs/task_recovery_ablation_random_46/seed_000.json" \
        --out-dir outputs/_analysis
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


BANK_COLOUR = {
    "Identity-16":  "#d62728",
    "Identity-46":  "#ff9896",
    "Anchor-46":    "#1f77b4",
    "Adjacent-46":  "#2ca02c",
    "Random-46":    "#ff7f0e",
    "Weak-prior":   "#9467bd",
    "Fab-prior":    "#1f77b4",
}


def _safe_mean(xs: list[float]) -> float:
    xs = [x for x in xs if x is not None and not np.isnan(x)]
    return float(np.mean(xs)) if xs else float("nan")


def _safe_ci95(xs: list[float]) -> float:
    xs = np.array([x for x in xs if x is not None and not np.isnan(x)])
    if len(xs) < 2:
        return float("nan")
    return 1.96 * xs.std(ddof=1) / np.sqrt(len(xs))


def _load_records(path: Path) -> list[dict]:
    return json.loads(path.read_text())


def _per_bank_summary(records: list[dict]) -> dict:
    n = len(records)
    recov = [r.get("recovery_ratio") for r in records]
    rms = [r.get("rms_residual") for r in records]
    acc_cal = [r.get("acc_cal") for r in records]
    acc_uncal = [r.get("acc_uncal") for r in records]
    acc_oracle = [r.get("acc_oracle") for r in records]
    floor = [bool(r.get("safety_floor_used", False)) for r in records]
    fid_cal = [r.get("fid_cal") for r in records]
    return {
        "n_windows": n,
        "mean_recovery": _safe_mean(recov),
        "ci95_recovery": _safe_ci95(recov),
        "median_recovery": float(np.nanmedian([r if r is not None else np.nan for r in recov])),
        "mean_rms": _safe_mean(rms),
        "final_rms": rms[-1] if rms else float("nan"),
        "mean_acc_cal": _safe_mean(acc_cal),
        "mean_acc_uncal": _safe_mean(acc_uncal),
        "mean_acc_oracle": _safe_mean(acc_oracle),
        "mean_fid_cal": _safe_mean(fid_cal),
        "floor_rate": sum(floor) / max(n, 1),
        "recov_per_win": recov,
        "rms_per_win": rms,
        "acc_cal_per_win": acc_cal,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label-json", nargs="+", required=True,
                    help="One or more LABEL:path specifications.")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    summaries: list[tuple[str, dict]] = []
    for spec in args.label_json:
        label, path_str = spec.split(":", 1)
        path = Path(path_str)
        if not path.exists():
            print(f"skip {label} (missing {path})")
            continue
        recs = _load_records(path)
        summaries.append((label, _per_bank_summary(recs)))

    # --- CSV / Markdown table -------------------------------------------------
    fields = ["label", "n_windows", "mean_recovery", "ci95_recovery",
              "median_recovery", "mean_rms", "final_rms",
              "mean_acc_cal", "mean_acc_uncal", "mean_acc_oracle",
              "mean_fid_cal", "floor_rate"]
    csv_path = args.out_dir / "summary_bank_comparison.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(fields)
        for label, s in summaries:
            w.writerow([label] + [
                f"{s[k]:.4f}" if isinstance(s[k], float) else s[k]
                for k in fields[1:]
            ])
    print(f"wrote {csv_path}")

    md_path = args.out_dir / "summary_bank_comparison.md"
    with md_path.open("w") as f:
        f.write("| " + " | ".join(fields) + " |\n")
        f.write("|" + "|".join("---" for _ in fields) + "|\n")
        for label, s in summaries:
            row = [label]
            for k in fields[1:]:
                v = s[k]
                row.append(f"{v:.4f}" if isinstance(v, float) else str(v))
            f.write("| " + " | ".join(row) + " |\n")
    print(f"wrote {md_path}")

    # --- 2-panel figure -------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), constrained_layout=True)

    # (a) Mean recovery ± CI95 bar chart
    ax = axes[0]
    labels = [lb for lb, _ in summaries]
    means = [s["mean_recovery"] for _, s in summaries]
    cis = [s["ci95_recovery"] if not np.isnan(s["ci95_recovery"]) else 0.0
           for _, s in summaries]
    colours = [BANK_COLOUR.get(lb, "#888888") for lb in labels]
    xs = np.arange(len(labels))
    ax.bar(xs, means, yerr=cis, color=colours, alpha=0.85, capsize=4,
           edgecolor="black", linewidth=0.5)
    ax.axhline(0, color="black", linewidth=0.6)
    ax.axhline(1, color="green", linestyle=":", linewidth=0.8,
               label="oracle ceiling")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("Mean recovery ratio  (± 95 % CI)")
    ax.set_title("(a) Per-bank closed-loop recovery")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    # Floor-rate annotation above bars
    for i, (_, s) in enumerate(summaries):
        ax.text(xs[i], means[i] + (cis[i] if cis[i] else 0) + 0.02,
                f"floor={s['floor_rate']:.0%}", ha="center", fontsize=7)

    # (b) RMS residual trajectory
    ax = axes[1]
    for label, s in summaries:
        rms = np.array([x if x is not None else np.nan for x in s["rms_per_win"]],
                       dtype=float)
        xs_t = np.arange(len(rms))
        ax.plot(xs_t, rms, marker="o", linewidth=1.8, markersize=4,
                color=BANK_COLOUR.get(label, "#888888"), label=label)
    ax.set_xlabel("Deployment window")
    ax.set_ylabel(r"rms$(z_{\mathrm{hat}}-z_{\mathrm{true}})$  [rad]")
    ax.set_title("(b) Posterior residual trajectory")
    ax.legend(fontsize=8, loc="best")
    ax.grid(True, alpha=0.3)

    fig.suptitle("§2.3 probe-bank comparison — mean recovery + RMS trajectory", fontsize=12)
    out_pdf = args.out_dir / "bank_comparison.pdf"
    out_png = args.out_dir / "bank_comparison.png"
    fig.savefig(out_pdf)
    fig.savefig(out_png, dpi=150)
    print(f"wrote {out_pdf}")
    print(f"wrote {out_png}")


if __name__ == "__main__":
    main()
