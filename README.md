# pnn-bayes — Physics-informed Bayesian calibration of analogue hardware

Reference implementation accompanying the manuscript *A computational framework for analogue-hardware deployment calibration via physics-informed Bayesian inference*. The framework treats the deployment-time hardware state as a latent variable, builds a structured prior over that state by Monte-Carlo propagation of fabrication tolerances through a calibrated digital twin, and recovers the deployed state from limited probe observations through sequential Bayesian inference and a posterior-shrinkage closed-loop control law. The reference implementation is exercised on four photonic primitives (Clements and Reck Mach–Zehnder meshes, microring weight banks, hybrid Photonic Integrated Network) and three downstream task families (10-class image classification, 784-dimensional image reconstruction, sequential motion generation on MSR-Action3D); the same prior-and-loop recipe extends, in principle, to any analogue substrate whose fabrication tolerances can be characterised through a calibrated digital twin.

The manuscript is at [`z_paper_writing/sn-article.tex`](z_paper_writing/sn-article.tex); the supplementary information is at [`z_paper_writing/sn-supplementary.tex`](z_paper_writing/sn-supplementary.tex).

## Installation

```bash
git clone https://github.com/HuggingPhotonic/pnn-bayes.git
cd pnn-bayes
pip install -e .                                 # core install
pip install -e ".[benchmarks,notebooks,dev]"     # full development stack
```

Tested on Python 3.10–3.12. GPU runs require a CUDA-enabled PyTorch wheel matched to your local CUDA version. Lumerical lookup tables for the FAB-prior construction ship under `fabricated_prior/`; regenerating them requires an Ansys Lumerical install (the `lumapi` Python module is not on PyPI).

## Quick start

```python
from pnn_bayes import (
    BayesianCalibrator, build_clements_mesh, fabrication_monte_carlo,
)

mesh = build_clements_mesh(n_modes=8)              # Clements 8-mode MZI mesh
prior = fabrication_monte_carlo(                   # FAB prior from device tolerances
    coupler_lut="fabricated_prior/varfdtd_lut.h5",
    sigma_g=10e-9, sigma_Lc=500e-9,                # geometric tolerances (metres)
    n_samples=30_000,
)
calibrator = BayesianCalibrator(mesh=mesh, prior=prior)

# One deployment window: probe → posterior → control update.
posterior = calibrator.step(observation=hw_response, probe_inputs=probe_x)
control_update = calibrator.shrinkage_control(posterior, target=z_ref)
```

A walkthrough of the same pipeline on a Clements–MNIST cell is in [`docs/quickstart.md`](docs/quickstart.md); the per-cell drivers used in the manuscript live under `experiments/`.

## Public API

```python
from pnn_bayes import (
    BayesianCalibrator,                              # closed-loop calibrator (ABC + sub-classes)
    JointObservation, Posterior,                     # data classes for the inference cycle
    ClementsMesh, build_clements_mesh,               # Clements MZI mesh forward map
    clements_unitary, intensity_from_unitary,
    FabricationMCResult, fabrication_monte_carlo,    # FAB prior construction
    LUT2D, load_coupler_lut, sample_geometry,
)
```

The Reck mesh, MRR weight bank and hybrid PIN calibrators live under `pnn_bayes.calibrator`; their public surface mirrors the Clements API.

## Reproducing the manuscript

The eight architecture × dataset cells of §2.4 are driven from `experiments/<arch>_pilot/`. Each pilot directory holds (i) a `config/` folder with the pre-registered protocol, (ii) a SLURM array script for the Aston Nandi cluster (16 × A100), and (iii) a local-only smoke-test script for laptop validation. Pre-registration freeze-points are tagged in [`PREREGISTRATION.md`](PREREGISTRATION.md). The per-seed deployment trajectories used by every main-text figure and Extended Data table are released under DOI [10.5281/zenodo.XXXXXXX] (to be minted at acceptance).

## Repository layout

```
.
├── src/                 Reusable library: priors, calibrator, inference, controllers, metrics
│   ├── calibrator/      Per-architecture calibrator wrappers (Clements / Reck / MRR / PIN)
│   ├── inference/       Variational inference + iterated EKF (Hessian-free Gauss--Newton) inner loops
│   ├── likelihood/      Photonic forward maps and observation models
│   ├── priors/          FAB (fabrication-scale) prior construction from Lumerical look-up tables
│   ├── probes/          Probe-bank construction and adaptive probe selection
│   ├── stats/           Recovery metrics, paired tests, bootstrap utilities
│   ├── tasks/           Pretrained classifier and reconstruction-network adapters
│   └── viz/             Publication-figure style helpers
│
├── experiments/         Per-architecture experiment drivers (one sub-folder per pilot)
│   ├── clements_pilot/  Section 2.4 identifiability run (51 seeds × 12 windows)
│   ├── mrr_pilot/       MRR signed-hybrid bank classification + reconstruction
│   ├── pcnn_pilot/      Hybrid PIN classification on MNIST / Fashion-MNIST
│   ├── pin_motion_pilot/ Section 2.5 sequential motion-generation calibration (W=50)
│   ├── pin_pilot/       PIN classification + reconstruction
│   ├── baselines/       Software-only output correctors (ridge, residual MLP)
│   └── tait_baseline/   Tait-style open-loop reference
│
├── scripts/             Top-level utility scripts (figure rendering, smoke tests, status pollers)
├── tests/               Unit tests (pytest)
├── fabricated_prior/    FAB prior provenance JSONs (Lumerical varFDTD + MODE outputs)
├── data/                Pre-deployment dataset cache (read-only)
│
├── docs/                Working notes, design memos, supervisor reports
├── z_paper_writing/     LaTeX manuscript + supplementary + figures + tables + bibliography
│
├── archive/             Intermediate experiment bundles and historical reports
│   ├── experiment_bundles/   Compressed Nandi-cluster output bundles (one per submission run)
│   └── reports/         Weekly progress reports
│
├── BRANCH_PLAN.md       Branch-level scope, success criteria, gating tests
├── PREREGISTRATION.md   Pre-registered hypotheses and admissibility gates
├── README.md            (this file)
└── .gitignore           Excludes outputs/, logs/, _remote_data/, dataset_tmp/, build artefacts
```

## Quick start

```bash
# 1. Create environment (Python ≥ 3.11)
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # see Requirements section below

# 2. Run unit tests
pytest tests/

# 3. Reproduce a single Section 2.4 (identifiability) seed
python -m experiments.clements_pilot.run_single_seed --seed 100 --windows 12

# 4. Reproduce the W=50 motion-generation calibration (Section 2.5)
python -m experiments.pin_motion_pilot.run_w50 --seeds 0 1 2 3 4 --action a01

# 5. Render Extended Data Fig. on prior derivation
python scripts/render_fig_c4_prior_derivation.py
```

Multi-seed sweeps are dispatched to the Aston Nandi GPU cluster via the `sbatch` templates in `scripts/`; refer to `BRANCH_PLAN.md` and the per-pilot `README.md` files for the canonical recipe.

## Requirements

- **Python**: 3.11+
- **Core**: PyTorch 2.x, NumPy, SciPy, scikit-learn, matplotlib, h5py
- **Plotting**: Helvetica font (or fallback Arial / DejaVu Sans)
- **Device-level simulation** (only required to regenerate Lumerical look-up tables — pre-computed JSONs ship in `fabricated_prior/`): Ansys Lumerical varFDTD and MODE under a commercial academic licence
- **Cluster**: SLURM (Aston Nandi templates in `scripts/nandi_*.sbatch`); the same drivers also run on a single GPU workstation

## Reproducing a published figure

Each main-text and Extended Data figure has a generation script under `scripts/render_*.py` or `experiments/<pilot>/_plot_*.py`. The provenance map (figure → script → input artefact) is at `z_paper_writing/figures/PROVENANCE.md` (work in progress; for now use `git log` on each figure's `.pdf`).

Some figure scripts read from `_remote_data/`, a local cache of multi-seed sweeps that ran on the Aston Nandi GPU cluster (1.2 GB total, not version-controlled). To populate this cache:

```bash
# List available subdirectories and where each comes from on Nandi
bash scripts/fetch_remote_data.sh --list

# Fetch one subdirectory (e.g. for Fig. 5 only)
bash scripts/fetch_remote_data.sh clem_sigma_sweep

# Fetch everything (~1.2 GB)
bash scripts/fetch_remote_data.sh
```

If you do not have Nandi access, the equivalent immutable snapshots are under `archive/experiment_bundles/*.tar.gz` — see `docs/REMOTE_DATA.md` for the manifest and the symlink-from-bundle reproducibility recipe.

## Data and code availability

The framework, all pretrained checkpoints, the fabrication-prior provenance JSONs and the per-seed calibration trajectories are deposited at Zenodo at acceptance — see Methods § *Data availability* and *Code availability* in the manuscript. Reused public datasets (MNIST, Fashion-MNIST, MSR-Action3D) are cited there.

## Citation

To be completed at acceptance:

```bibtex
@article{feng2026photonic,
  title  = {A unified physics-informed Bayesian framework for online calibration of photonic neural networks},
  author = {Feng, Fan and Prilepsky, Jaroslaw E. and Freire, Pedro and Turitsyn, Sergei K.},
  journal = {Nature Computational Science},
  year   = {2026},
  note   = {Manuscript under review}
}
```

## License

To be added at first public release. Code is intended for permissive open-source release (MIT) once the manuscript is accepted; the FAB prior provenance JSONs and pretrained checkpoints will be released under CC BY 4.0.
