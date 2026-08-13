"""Migrate legacy seed_*.json files into the v1.0.0 :mod:`output_schema`.

Two legacy formats are observed in `outputs/`:

* **Format A** (per-seed wide layout, used by `mrr_pilot/`, `pcnn_pilot/`,
  `pin_pilot/`):

  .. code-block:: json

      {
        "seed": 0,
        "n_windows": 30,
        "transition": "frozen",
        "mode_fabrication_scale": [{"w": 0, "acc_true": ..., "acc_cal": ...,
                                     "acc_oracle": ..., "z_hat_rms_resid": ...,
                                     "w_shrink_mean": ..., "post_std_rms": ...,
                                     ...}, ...],
        "mode_weak_gaussian":     [...],
        "mode_no_prior":          [...]
      }

* **Format B** (per-seed flat-list layout, used by `task_recovery_pilot/`):

  .. code-block:: json

      [
        {"seed": 0, "window": 0, "mode": "weak_gaussian",
         "transition": "physics_relay", "acc_oracle": ..., "acc_uncal": ...,
         "acc_cal": ..., "w_mean": ..., "rms_residual": ..., ...},
        ...
      ]

The migrator detects the format from the top-level JSON shape, applies the
field renames documented below, groups format-B records by
``(mode, transition)``, and writes a v1.0.0 :class:`SeedRun` JSON.

Field renames (legacy → v1.0.0):

    Format A:
        acc_true            → acc_drifted     (legacy ``acc_true`` was the
                                                drifted-state accuracy, not
                                                the GT)
        z_hat_rms_resid     → z_hat_rms_resid (unchanged)
        w_shrink_mean       → w_shrink_mean   (unchanged)
        post_std_rms        → post_std_rms    (unchanged)
        elbo_final          → elbo_final      (NaN coerced to ``None``)
        elbo_steps          → optimiser_steps
        converged           → converged

    Format B:
        acc_uncal           → acc_drifted
        rms_residual        → z_hat_rms_resid
        w_mean              → w_shrink_mean
        steps               → optimiser_steps
        final_elbo          → elbo_final
        converged           → converged

    Common-name harmonisation across both formats:
        ``mode_<name>`` (Format A key) and ``mode`` (Format B field) →
        :attr:`PriorArm.prior_mode`.

CLI usage::

    python -m src.stats.migrate_legacy_outputs \
        --input outputs/mrr_pilot_signed_hybrid_smoke_iekf_offset_froz \
        --output outputs/mrr_pilot_signed_hybrid_smoke_iekf_offset_froz_v1 \
        [--dry-run] [--task-type classification|reconstruction|motion_generation]

The migrator does not modify the source directory.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from .output_schema import (
    SCHEMA_VERSION,
    PriorArm,
    SeedRun,
    WindowRecord,
    dump_seed_run,
)


# ---------------------------------------------------------------------------
# NaN sanitisation
# ---------------------------------------------------------------------------


def _sanitise_float(x: Any) -> float | None:
    """Coerce NaN, Inf, ``None`` and unparseable values to ``None``.

    JSON technically does not allow ``NaN``; some legacy writers emitted it
    anyway, and the v1.0.0 schema models the missing case as ``None`` rather
    than ``NaN``.
    """
    if x is None:
        return None
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    if math.isnan(f) or math.isinf(f):
        return None
    return f


def _require_float(x: Any, field: str) -> float:
    """Like :func:`_sanitise_float` but raises if the value is missing.

    Used for fields the v1.0.0 schema marks as required.
    """
    f = _sanitise_float(x)
    if f is None:
        raise ValueError(f"required field {field!r} is missing or NaN/Inf")
    return f


# ---------------------------------------------------------------------------
# Format detection
# ---------------------------------------------------------------------------


def _detect_format(raw: Any) -> str:
    """Return ``'A'`` (wide), ``'B'`` (flat list) or ``'v1'`` (already v1.0.0)."""
    if isinstance(raw, list):
        return "B"
    if isinstance(raw, dict):
        if raw.get("schema_version") == SCHEMA_VERSION:
            return "v1"
        if any(k.startswith("mode_") for k in raw):
            return "A"
        if "arms" in raw and "n_windows" in raw:
            # Already structured but not yet stamped -- treat as v1 lookalike.
            return "v1"
    raise ValueError(
        "unrecognised legacy JSON shape: top-level is "
        f"{type(raw).__name__} with keys "
        f"{list(raw)[:6] if isinstance(raw, dict) else 'N/A'}"
    )


# ---------------------------------------------------------------------------
# Format A → v1.0.0
# ---------------------------------------------------------------------------


def _build_window_from_format_a(rec: dict[str, Any]) -> WindowRecord:
    return WindowRecord(
        w=int(rec["w"]),
        acc_drifted=_require_float(rec["acc_true"], "acc_true"),
        acc_cal=_require_float(rec["acc_cal"], "acc_cal"),
        acc_oracle=_require_float(rec["acc_oracle"], "acc_oracle"),
        z_hat_rms_resid=_require_float(rec["z_hat_rms_resid"], "z_hat_rms_resid"),
        post_std_rms=_require_float(rec["post_std_rms"], "post_std_rms"),
        w_shrink_mean=_require_float(rec["w_shrink_mean"], "w_shrink_mean"),
        elbo_final=_sanitise_float(rec.get("elbo_final")),
        optimiser_steps=(
            int(rec["elbo_steps"])
            if "elbo_steps" in rec and rec["elbo_steps"] is not None
            else None
        ),
        converged=rec.get("converged"),
    )


def _migrate_format_a(raw: dict[str, Any], task_type: str) -> SeedRun:
    transition = raw.get("transition", "frozen")
    arms: list[PriorArm] = []
    for key, recs in raw.items():
        if not key.startswith("mode_"):
            continue
        if not isinstance(recs, list):
            continue  # malformed; skip
        prior_mode = key[len("mode_"):]
        windows = [_build_window_from_format_a(r) for r in recs]
        arms.append(
            PriorArm(
                prior_mode=prior_mode,
                transition=transition,
                task_type=task_type,
                windows=windows,
            )
        )
    return SeedRun(
        schema_version=SCHEMA_VERSION,
        seed=int(raw["seed"]),
        n_windows=int(raw["n_windows"]),
        arms=arms,
    )


# ---------------------------------------------------------------------------
# Format B → v1.0.0
# ---------------------------------------------------------------------------


def _build_window_from_format_b(rec: dict[str, Any]) -> WindowRecord:
    return WindowRecord(
        w=int(rec["window"]),
        acc_drifted=_require_float(rec["acc_uncal"], "acc_uncal"),
        acc_cal=_require_float(rec["acc_cal"], "acc_cal"),
        acc_oracle=_require_float(rec["acc_oracle"], "acc_oracle"),
        z_hat_rms_resid=_require_float(rec["rms_residual"], "rms_residual"),
        # Format-B records do not always carry post_std_rms; coerce missing
        # to the legacy fallback (rms_residual) so downstream consumers get a
        # finite value. This is documented in the schema notes.
        post_std_rms=_sanitise_float(rec.get("post_std_rms")) or _require_float(
            rec["rms_residual"], "rms_residual"
        ),
        w_shrink_mean=_require_float(rec["w_mean"], "w_mean"),
        elbo_final=_sanitise_float(rec.get("final_elbo")),
        optimiser_steps=(
            int(rec["steps"]) if "steps" in rec and rec["steps"] is not None
            else None
        ),
        converged=rec.get("converged"),
    )


def _migrate_format_b(raw: list[dict[str, Any]], task_type: str) -> SeedRun:
    if not raw:
        raise ValueError("format-B JSON is an empty list")

    seed = int(raw[0]["seed"])
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in raw:
        if int(rec["seed"]) != seed:
            raise ValueError(
                f"format-B JSON mixes seeds: expected {seed}, found "
                f"{rec['seed']}; migrate one seed at a time"
            )
        key = (rec["mode"], rec.get("transition", "frozen"))
        grouped[key].append(rec)

    n_windows = max(int(r["window"]) for r in raw) + 1
    arms: list[PriorArm] = []
    for (prior_mode, transition), recs in grouped.items():
        recs_sorted = sorted(recs, key=lambda r: int(r["window"]))
        windows = [_build_window_from_format_b(r) for r in recs_sorted]
        arms.append(
            PriorArm(
                prior_mode=prior_mode,
                transition=transition,
                task_type=task_type,
                windows=windows,
            )
        )
    return SeedRun(
        schema_version=SCHEMA_VERSION,
        seed=seed,
        n_windows=n_windows,
        arms=arms,
    )


# ---------------------------------------------------------------------------
# Top-level migrator
# ---------------------------------------------------------------------------


def migrate_one(path: str | Path, task_type: str) -> SeedRun:
    """Migrate a single legacy seed JSON to v1.0.0.

    Args:
        path: Path to the legacy ``seed_<id>.json``.
        task_type: One of ``'classification'``, ``'reconstruction'`` or
            ``'motion_generation'``. The schema records this on every
            :class:`PriorArm`; legacy formats do not encode it explicitly.

    Returns:
        SeedRun: a populated v1.0.0 dataclass instance, ready to dump.
    """
    path = Path(path)
    raw = json.loads(path.read_text())
    fmt = _detect_format(raw)
    if fmt == "A":
        return _migrate_format_a(raw, task_type)
    if fmt == "B":
        return _migrate_format_b(raw, task_type)
    if fmt == "v1":
        # Already v1.0.0; round-trip via dataclasses to validate.
        from .output_schema import _build_seed_run
        return _build_seed_run(raw)
    raise ValueError(f"unhandled format detected: {fmt!r}")


def migrate_directory(
    input_dir: str | Path,
    output_dir: str | Path,
    task_type: str,
    dry_run: bool = False,
) -> list[Path]:
    """Migrate every ``seed_*.json`` in *input_dir* into *output_dir*.

    Returns the list of output paths (or what *would* be written if
    ``dry_run=True``).
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    if not input_dir.is_dir():
        raise FileNotFoundError(input_dir)

    seed_files = sorted(input_dir.glob("seed_*.json"))
    if not seed_files:
        raise FileNotFoundError(f"no seed_*.json under {input_dir}")

    if not dry_run:
        output_dir.mkdir(parents=True, exist_ok=True)

    written: list[Path] = []
    for src in seed_files:
        run = migrate_one(src, task_type=task_type)
        out_path = output_dir / src.name
        if not dry_run:
            dump_seed_run(run, out_path)
        written.append(out_path)

    # Carry the run-provenance file across as-is so downstream consumers can
    # still find it.  We do not promote it to RunProvenance v1.0.0 here -- the
    # legacy provenance JSON is a superset, not a subset, of the v1 one.
    legacy_provenance = input_dir / "run_provenance.json"
    if legacy_provenance.is_file() and not dry_run:
        (output_dir / "run_provenance.json").write_text(
            legacy_provenance.read_text()
        )

    return written


def _cli() -> None:
    parser = argparse.ArgumentParser(
        description="Migrate legacy seed_*.json files to the v1.0.0 schema.",
    )
    parser.add_argument("--input", required=True, type=Path,
                        help="legacy outputs directory")
    parser.add_argument("--output", required=True, type=Path,
                        help="destination directory for v1.0.0 JSONs")
    parser.add_argument("--task-type", required=True,
                        choices=("classification", "reconstruction",
                                 "motion_generation"))
    parser.add_argument("--dry-run", action="store_true",
                        help="enumerate files but do not write")
    args = parser.parse_args()

    written = migrate_directory(
        args.input, args.output, args.task_type, dry_run=args.dry_run
    )
    label = "would write" if args.dry_run else "wrote"
    print(f"{label} {len(written)} files to {args.output}")


if __name__ == "__main__":
    _cli()


__all__ = [
    "migrate_one",
    "migrate_directory",
]
