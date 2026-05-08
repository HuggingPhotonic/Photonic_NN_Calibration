"""Per-window experiment output schema.

Every per-seed `seed_<id>.json` produced by an experiment driver under
`experiments/<pilot>/` MUST conform to the dataclass hierarchy defined here.
The schema is dataclass-first (so the experiment driver constructs it directly
in Python) but every field is JSON-serialisable, so the on-disk file is the
``dataclasses.asdict`` of the top-level object.

The schema captures three layers, mirroring the inference loop:

    SeedRun                    (one JSON file)
    └── PriorArm × {1..M}      (one per prior mode -- fab / mm / no)
        └── WindowRecord × W   (one per deployment window 0..W-1)

Pre-experiment configuration metadata lives in a separate ``run_provenance.json``
captured by :class:`RunProvenance` so that the per-seed JSON stays focused on
the per-window numbers.

A schema-aware loader at the bottom (:func:`load_seed_run`) validates an
existing JSON file against the dataclasses and surfaces missing fields with
the path of the offending JSON, which is more useful than the raw KeyError.

Versioning: every JSON gets a ``schema_version`` string. Bump
:data:`SCHEMA_VERSION` when adding a *required* field; consumers can branch on
the version. Optional fields can be added without a bump.
"""
from __future__ import annotations

import dataclasses as dc
import json
from pathlib import Path
from typing import Any

SCHEMA_VERSION: str = "1.0.0"

# ---------------------------------------------------------------------------
# Run-level provenance (one per seed sweep, lives in run_provenance.json)
# ---------------------------------------------------------------------------


@dc.dataclass(frozen=True)
class PriorProvenance:
    """Provenance of the FAB prior used in a run.

    Attributes:
        samples_path: Path to the Monte-Carlo push-forward NPZ underpinning
            the FAB block covariance.
        mu_fab_broadcast: Per-coordinate mean of the FAB prior (broadcast scalar
            if the prior is isotropic on a block; vector otherwise).
        sigma_fab_broadcast: Per-coordinate stddev of the FAB prior (same
            broadcast convention).
        device_lut_paths: Optional list of Lumerical look-up table paths the
            FAB prior was derived from (e.g. coupler LUT, n_eff LUT).
    """

    samples_path: str
    mu_fab_broadcast: float | list[float]
    sigma_fab_broadcast: float | list[float]
    device_lut_paths: list[str] = dc.field(default_factory=list)


@dc.dataclass(frozen=True)
class CheckpointProvenance:
    """Provenance of the pretrained classifier / reconstructor used in a run."""

    ckpt_path: str
    ckpt_architecture: str
    ckpt_pretrain_seed: int
    ckpt_accuracy_ideal: float          # oracle accuracy (or PSNR for recon)
    ckpt_epochs_used: int


@dc.dataclass(frozen=True)
class RunProvenance:
    """Top-level metadata for a multi-seed sweep.

    Saved as ``outputs/<pilot>_<scope>/run_provenance.json``.
    """

    schema_version: str
    pilot: str                          # e.g. "clements_pilot"
    config_path: str                    # YAML / JSON config that drove the run
    config_sha256: str                  # for reproducibility audits
    architecture: str                   # "Clements" | "Reck" | "MRR" | "PIN"
    n_params: int                       # latent dimension d
    n_classes: int                      # 0 for reconstruction tasks
    seeds_start: int
    seeds_end: int                      # exclusive
    prior_provenance: PriorProvenance
    checkpoint_provenance: CheckpointProvenance
    drift_kernel: str                   # "brownian" | "ar1"
    theta_step_std_rad: float
    obs_sigma: float
    cluster_job_id: str | None = None   # e.g. Nandi SLURM job ID, optional


# ---------------------------------------------------------------------------
# Per-window record (the building block of per-seed JSONs)
# ---------------------------------------------------------------------------


@dc.dataclass
class WindowRecord:
    """One deployment window's calibration outcome.

    Required fields are the ones every published table / figure depends on.
    Optional fields are diagnostics (ELBO trace, optimiser steps) used in
    Extended Data Tables but not in the headline numbers.
    """

    # --- Identity ----------------------------------------------------------
    w: int                              # window index, 0..W-1

    # --- Task-level metrics (the headline numbers) -------------------------
    acc_drifted: float                  # uncalibrated accuracy at z_w
    acc_cal: float                      # calibrated accuracy after VI + control
    acc_oracle: float                   # at z_ref (constant within a seed)
    # For reconstruction: acc_* fields hold PSNR (dB); the loader checks the
    # ``task_type`` in PriorArm to disambiguate.

    # --- Posterior / device-state diagnostics ------------------------------
    z_hat_rms_resid: float              # ||mu_w - z_true||_2 / sqrt(d)
    post_std_rms: float                 # mean per-coordinate posterior stddev
    w_shrink_mean: float                # mean per-coordinate shrinkage weight

    # --- Optional VI diagnostics (None for IEKF inner loop) ----------------
    elbo_final: float | None = None
    optimiser_steps: int | None = None
    converged: bool | None = None

    # --- Optional IEKF diagnostics (None for VI inner loop) ----------------
    gn_iters_used: int | None = None
    cg_iters_total: int | None = None
    lm_damping_final: float | None = None

    # --- Optional motion-task metrics (Section 2.5) ------------------------
    mpjpe_drifted: float | None = None  # uncalibrated MPJPE in metres
    mpjpe_cal: float | None = None
    mpjpe_oracle: float | None = None
    fid_drifted: float | None = None
    fid_cal: float | None = None
    fid_oracle: float | None = None

    # --- Optional fidelity metric (Section 2.3, U_cal vs U_ref) ------------
    unitary_fid_drifted: float | None = None
    unitary_fid_cal: float | None = None


@dc.dataclass
class PriorArm:
    """All windows for one prior mode within a seed.

    A seed run typically has 2-3 arms: ``fabrication_scale``, ``moment_matched``
    and / or ``weak_gaussian`` (corresponding to FAB / MM / NO in the paper).
    """

    prior_mode: str                     # "fabrication_scale" | "moment_matched"
                                        #   | "weak_gaussian"
    transition: str                     # "frozen" | "posterior_relay"
                                        #   | "physics_relay"
    task_type: str                      # "classification" | "reconstruction"
                                        #   | "motion_generation"
    windows: list[WindowRecord]


@dc.dataclass
class SeedRun:
    """A single-seed JSON file's contents.

    Saved as ``outputs/<pilot>_<scope>/seed_<seed:03d>.json``.
    """

    schema_version: str
    seed: int
    n_windows: int                      # length of every PriorArm.windows list
    arms: list[PriorArm]


# ---------------------------------------------------------------------------
# Loader / validator
# ---------------------------------------------------------------------------


def load_seed_run(path: str | Path) -> SeedRun:
    """Load a per-seed JSON and validate it against the schema.

    Raises:
        FileNotFoundError: the path does not exist.
        ValueError: a required field is missing or has the wrong type. The
            error message names the offending field and the JSON path so the
            user can `jq` the bad file.

    Returns:
        SeedRun: a populated dataclass instance.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"per-seed JSON not found: {path}")
    raw = json.loads(path.read_text())
    try:
        return _build_seed_run(raw)
    except (TypeError, KeyError) as exc:
        raise ValueError(f"schema mismatch in {path}: {exc}") from exc


def _build_seed_run(raw: dict[str, Any]) -> SeedRun:
    arms = [
        PriorArm(
            prior_mode=arm["prior_mode"],
            transition=arm["transition"],
            task_type=arm["task_type"],
            windows=[WindowRecord(**w) for w in arm["windows"]],
        )
        for arm in raw["arms"]
    ]
    return SeedRun(
        schema_version=raw.get("schema_version", "0.0.0"),
        seed=int(raw["seed"]),
        n_windows=int(raw["n_windows"]),
        arms=arms,
    )


def dump_seed_run(run: SeedRun, path: str | Path) -> None:
    """Write a SeedRun to disk as JSON. Idempotent; overwrites existing file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dc.asdict(run), indent=2))


__all__ = [
    "SCHEMA_VERSION",
    "PriorProvenance",
    "CheckpointProvenance",
    "RunProvenance",
    "WindowRecord",
    "PriorArm",
    "SeedRun",
    "load_seed_run",
    "dump_seed_run",
]
