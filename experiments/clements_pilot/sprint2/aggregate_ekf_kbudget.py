"""Regenerate Supplementary Table S12 from the post-fix EKF FAB--MM sweep.

The authoritative record set is Nandi job 47670, mirrored locally as
``outputs/clem_fashion_ekf_mm_47670_remote``. It contains four probe budgets,
two paired prior arms and five seeds per arm. The code name ``weak_gaussian``
is the manuscript's MM arm: :func:`src.priors.modes.build_prior_spec` replaces
the FAB marginal standard deviations by their scalar root-mean-square value.
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import stats


REPO = Path(__file__).resolve().parents[3]
DEFAULT_ROOT = REPO / "outputs" / "clem_fashion_ekf_mm_47670_remote"
DEFAULT_TABLES = (REPO / "reported_tables" / "ekf_kbudget_sweep.tex",)
DEFAULT_JSON = REPO / "source_data" / "ekf_kbudget_summary.json"
K_VALUES = (5, 10, 20, 46)
SEEDS = tuple(range(5))
ARM_MODES = {"fab": "fabrication_scale", "mm": "weak_gaussian"}


def _record_path(root: Path, k: int, arm: str, seed: int) -> Path:
    matches = sorted((root / f"K{k}" / arm).rglob(f"seed_{seed:03d}.json"))
    if len(matches) != 1:
        raise ValueError(
            f"expected one K={k}, arm={arm}, seed={seed} record; found {len(matches)}"
        )
    return matches[0]


def _load_terminal(path: Path, *, seed: int, expected_mode: str) -> dict:
    records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, list) or len(records) != 50:
        raise ValueError(f"{path}: expected 50 window records")
    windows = [int(record["window"]) for record in records]
    if windows != list(range(50)):
        raise ValueError(f"{path}: windows must be exactly 0..49")
    if any(int(record["seed"]) != seed for record in records):
        raise ValueError(f"{path}: seed metadata does not match filename")
    if any(record["mode"] != expected_mode for record in records):
        raise ValueError(f"{path}: prior mode is not {expected_mode!r}")
    return records[-1]


def _manifest_sha256(root: Path) -> tuple[str, int]:
    files = sorted(path for path in root.rglob("*") if path.is_file())
    digest = hashlib.sha256()
    for path in files:
        file_sha = hashlib.sha256(path.read_bytes()).hexdigest()
        relative = path.relative_to(root).as_posix()
        digest.update(f"{file_sha}  ./{relative}\n".encode("utf-8"))
    return digest.hexdigest(), len(files)


def summarize_budget(root: Path, k: int) -> dict:
    terminal: dict[str, list[dict]] = {arm: [] for arm in ARM_MODES}
    for arm, expected_mode in ARM_MODES.items():
        for seed in SEEDS:
            terminal[arm].append(
                _load_terminal(
                    _record_path(root, k, arm, seed),
                    seed=seed,
                    expected_mode=expected_mode,
                )
            )

    fab = terminal["fab"]
    mm = terminal["mm"]
    for seed, (fab_row, mm_row) in enumerate(zip(fab, mm, strict=True)):
        paired_reference = (fab_row["acc_uncal"], fab_row["acc_oracle"])
        if paired_reference != (mm_row["acc_uncal"], mm_row["acc_oracle"]):
            raise ValueError(f"K={k}, seed={seed}: FAB/MM trajectories are not paired")

    fab_cal = np.asarray([float(row["acc_cal"]) for row in fab])
    mm_cal = np.asarray([float(row["acc_cal"]) for row in mm])
    fab_uncal = np.asarray([float(row["acc_uncal"]) for row in fab])
    mm_uncal = np.asarray([float(row["acc_uncal"]) for row in mm])
    fab_oracle = np.asarray([float(row["acc_oracle"]) for row in fab])
    mm_oracle = np.asarray([float(row["acc_oracle"]) for row in mm])

    eps = 1e-6
    fab_recovery = (fab_cal - fab_uncal) / (fab_oracle - fab_uncal + eps)
    mm_recovery = (mm_cal - mm_uncal) / (mm_oracle - mm_uncal + eps)
    difference = fab_cal - mm_cal
    wilcoxon = stats.wilcoxon(difference, alternative="greater", method="exact")

    def mean_sem(values: np.ndarray) -> tuple[float, float]:
        return float(values.mean()), float(values.std(ddof=1) / np.sqrt(values.size))

    fab_acc_mean, fab_acc_sem = mean_sem(fab_cal)
    mm_acc_mean, mm_acc_sem = mean_sem(mm_cal)
    fab_rec_mean, fab_rec_sem = mean_sem(fab_recovery)
    mm_rec_mean, mm_rec_sem = mean_sem(mm_recovery)
    difference_mean, difference_sem = mean_sem(difference)
    return {
        "K": k,
        "paired_seeds": list(SEEDS),
        "fab_terminal_accuracy_by_seed": fab_cal.tolist(),
        "mm_terminal_accuracy_by_seed": mm_cal.tolist(),
        "fab_acc_cal_mean": fab_acc_mean,
        "fab_acc_cal_sem": fab_acc_sem,
        "mm_acc_cal_mean": mm_acc_mean,
        "mm_acc_cal_sem": mm_acc_sem,
        "fab_recovery_mean": fab_rec_mean,
        "fab_recovery_sem": fab_rec_sem,
        "mm_recovery_mean": mm_rec_mean,
        "mm_recovery_sem": mm_rec_sem,
        "delta_acc_mean": difference_mean,
        "delta_acc_sem": difference_sem,
        "wilcoxon_statistic": float(wilcoxon.statistic),
        "wilcoxon_p_one_sided": float(wilcoxon.pvalue),
        "cohen_dz": float(difference.mean() / difference.std(ddof=1)),
    }


def render_table(rows: list[dict]) -> str:
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption[EKF probe-budget sweep (Clements Fashion-MNIST).]{EKF probe-budget $K$ sweep on the 16-mode Clements Fashion-MNIST configuration. A single closed-form EKF update replaces the iterative posterior update. FAB (the physics-structured anisotropic prior) is compared with MM (a moment-matched isotropic prior of equal total variance, with the directional structure removed); both arms use the same drift trajectories, adaptive probe pool and shrinkage control across five paired drift seeds. Terminal-window ($w{=}49$) accuracy and recovery ratio $r=(\mathrm{cal}-\mathrm{drifted})/(\mathrm{ref}-\mathrm{drifted})$ are reported, with $\Delta_\mathrm{acc}=\mathrm{FAB}-\mathrm{MM}$ and the exact one-sided paired Wilcoxon $p$ for $\mathrm{FAB}>\mathrm{MM}$. The looser WEAK prior ($4\times$ RMS) is not used here: its width destabilizes the single linear update, whereas MM isolates prior structure from prior scale at the FAB variance. Bold: significant at the exact Wilcoxon threshold ($p<0.05$).}",
        r"\label{tab:ekf_kbudget_sweep}",
        r"\footnotesize",
        r"\begin{tabular}{@{}rcccccc@{}}",
        r"\toprule",
        " & \\multicolumn{2}{c}{Terminal accuracy} & "
        "\\multicolumn{2}{c}{Recovery ratio $r$} & "
        r"\multicolumn{2}{c}{Paired contrast} " + r"\\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
        "$K$ & FAB+EKF & MM+EKF & FAB+EKF & MM+EKF & "
        "$\\Delta_\\mathrm{acc}$ & Wilcoxon $p$ \\\\",
        r"\midrule",
    ]
    for row in rows:
        delta = f"{row['delta_acc_mean'] * 100:+.1f}"
        if row["wilcoxon_p_one_sided"] < 0.05:
            delta = f"\\mathbf{{{delta}}}"
        lines.append(
            f"{row['K']:<2} & "
            f"${row['fab_acc_cal_mean'] * 100:.1f}\\!\\pm\\!{row['fab_acc_cal_sem'] * 100:.1f}\\%$ & "
            f"${row['mm_acc_cal_mean'] * 100:.1f}\\!\\pm\\!{row['mm_acc_cal_sem'] * 100:.1f}\\%$ & "
            f"${row['fab_recovery_mean']:+.2f}\\!\\pm\\!{row['fab_recovery_sem']:.2f}$ & "
            f"${row['mm_recovery_mean']:+.2f}\\!\\pm\\!{row['mm_recovery_sem']:.2f}$ & "
            f"${delta}$ pp & "
            f"{row['wilcoxon_p_one_sided']:.3f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines) + "\n"


def render_summary(root: Path, rows: list[dict]) -> str:
    manifest_sha256, file_count = _manifest_sha256(root)
    payload = {
        "schema_version": "1.0",
        "source_record_set": root.name,
        "source_manifest_sha256": manifest_sha256,
        "source_file_count": file_count,
        "design": {
            "probe_budgets": list(K_VALUES),
            "arms": ARM_MODES,
            "paired_seeds": list(SEEDS),
            "windows_per_record": 50,
            "terminal_window": 49,
        },
        "rows": rows,
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _write_or_check(path: Path, content: str, *, check: bool) -> None:
    if check:
        if not path.is_file():
            raise FileNotFoundError(f"expected generated file is missing: {path}")
        current = path.read_text(encoding="utf-8")
        if current != content:
            diff = "".join(
                difflib.unified_diff(
                    current.splitlines(keepends=True),
                    content.splitlines(keepends=True),
                    fromfile=str(path),
                    tofile="regenerated",
                )
            )
            raise ValueError(f"generated output differs from {path}:\n{diff}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument(
        "--out-tex",
        type=Path,
        action="append",
        help="LaTeX output; may be supplied more than once",
    )
    parser.add_argument("--out-json", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--expected-manifest-sha256")
    parser.add_argument(
        "--check",
        action="store_true",
        help="compare regenerated outputs with existing files instead of writing",
    )
    args = parser.parse_args()

    root = args.root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"EKF result root does not exist: {root}")
    manifest_sha256, file_count = _manifest_sha256(root)
    if file_count != 56:
        raise ValueError(f"expected 56 files in the authenticated record set; found {file_count}")
    if args.expected_manifest_sha256 and manifest_sha256 != args.expected_manifest_sha256:
        raise ValueError(
            "EKF record-set manifest mismatch: "
            f"expected {args.expected_manifest_sha256}, got {manifest_sha256}"
        )

    rows = [summarize_budget(root, k) for k in K_VALUES]
    table = render_table(rows)
    summary = render_summary(root, rows)
    table_paths = tuple(args.out_tex) if args.out_tex else DEFAULT_TABLES
    for table_path in table_paths:
        _write_or_check(table_path, table, check=args.check)
    _write_or_check(args.out_json, summary, check=args.check)

    print(f"source: {root}")
    print(f"manifest sha256: {manifest_sha256} ({file_count} files)")
    print(" K    FAB acc      MM acc    FAB-MM     Wilcoxon p")
    for row in rows:
        print(
            f"{row['K']:>2}  "
            f"{row['fab_acc_cal_mean'] * 100:>5.1f}%  "
            f"{row['mm_acc_cal_mean'] * 100:>5.1f}%  "
            f"{row['delta_acc_mean'] * 100:>+7.1f} pp  "
            f"{row['wilcoxon_p_one_sided']:.5f}"
        )
    verb = "verified" if args.check else "wrote"
    for table_path in table_paths:
        print(f"{verb}: {table_path}")
    print(f"{verb}: {args.out_json}")


if __name__ == "__main__":
    main()
