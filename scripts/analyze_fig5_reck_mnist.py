#!/usr/bin/env python3
from __future__ import annotations

import csv
import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon


ROOT = Path(__file__).resolve().parent
NEW_ROOT = ROOT / "outputs"


def load_final(root: Path, arm: str) -> np.ndarray:
    folder = root / arm / "gaingrid_1p0" / "adapt_probes_P500_sel-greedy" / "w50"
    values = []
    for seed in range(12):
        path = folder / f"seed_{seed:03d}.json"
        records = json.loads(path.read_text())
        if not isinstance(records, list) or len(records) != 50:
            raise ValueError(f"expected 50 windows in {path}, found {len(records)}")
        values.append(float(records[-1]["acc_cal"]))
    return np.asarray(values)


def summarize(diff: np.ndarray) -> dict[str, float | int | list[float]]:
    n = int(diff.size)
    return {
        "n": n,
        "mean_pp": float(100.0 * diff.mean()),
        "normal_95_half_width_pp": float(100.0 * 1.96 * diff.std(ddof=1) / math.sqrt(n)),
        "wilcoxon_two_sided_p": float(wilcoxon(diff, alternative="two-sided", method="exact").pvalue),
        "seedwise_pp": [float(100.0 * x) for x in diff],
    }


def exact_signflip_p(diff: np.ndarray, alternative: str) -> float:
    observed = float(diff.mean())
    permuted = []
    for signs in itertools.product((-1.0, 1.0), repeat=diff.size):
        permuted.append(float(np.mean(diff * np.asarray(signs))))
    if alternative == "less":
        return float(np.mean(np.asarray(permuted) <= observed + 1e-15))
    if alternative == "greater":
        return float(np.mean(np.asarray(permuted) >= observed - 1e-15))
    raise ValueError(alternative)


def main() -> None:
    iso_fab = load_final(NEW_ROOT, "fab")
    iso_mm = load_final(NEW_ROOT, "mm")
    iso_weak = load_final(NEW_ROOT, "weak")
    aniso_fab = load_final(NEW_ROOT, "aniso_fab")
    aniso_mm = load_final(NEW_ROOT, "aniso_mm")

    iso_fab_mm = iso_fab - iso_mm
    iso_mm_weak = iso_mm - iso_weak
    aniso_fab_mm = aniso_fab - aniso_mm
    difference_in_differences = iso_fab_mm - aniso_fab_mm

    result = {
        "cell": "Reck--MNIST",
        "window": 49,
        "post_hoc_extension": True,
        "standard_anisotropic_fab_mm": summarize(aniso_fab_mm),
        "isotropic_fab_mm": summarize(iso_fab_mm),
        "isotropic_mm_weak": summarize(iso_mm_weak),
        "difference_in_differences_iso_minus_aniso": {
            **summarize(difference_in_differences),
            "exact_one_sided_signflip_p_less_than_zero": exact_signflip_p(
                difference_in_differences, "less"
            ),
        },
        "exact_one_sided_signflip_p_mm_minus_weak_greater_than_zero": exact_signflip_p(
            iso_mm_weak, "greater"
        ),
    }
    (ROOT / "analysis.json").write_text(json.dumps(result, indent=2) + "\n")

    with (ROOT / "seedwise_effects.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "seed",
                "aniso_fab_mm_pp",
                "iso_fab_mm_pp",
                "iso_mm_weak_pp",
                "difference_in_differences_pp",
            ]
        )
        for seed in range(12):
            writer.writerow(
                [
                    seed,
                    100.0 * aniso_fab_mm[seed],
                    100.0 * iso_fab_mm[seed],
                    100.0 * iso_mm_weak[seed],
                    100.0 * difference_in_differences[seed],
                ]
            )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
