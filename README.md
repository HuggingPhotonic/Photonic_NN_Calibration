# Physics-informed Bayesian calibration of photonic analog hardware

Reference implementation for **“Reliable deployment of photonic analog AI hardware by physics-informed Bayesian hidden-state estimation.”**

The framework treats the physical state of a deployed analog processor as a latent variable. Sparse probe measurements update a fabrication-derived prior over that state, and the posterior estimate is converted into a control update. The same inference–measurement–control loop is implemented for Mach–Zehnder interferometer meshes, microring-resonator weight banks and hybrid photonic integrated networks.

<p align="center">
  <img src="assets/framework_overview.svg" width="900" alt="Physics-informed Bayesian deployment-calibration framework">
</p>

## What is included

- `pnn_bayes/`: reusable priors, photonic forward models, Bayesian inference, probe selection, controllers and task adapters.
- `experiments/`: the analysis and rendering code directly associated with the submitted numerical results.
- `scripts/`: small supporting analysis and rendering entry points.
- `assets/`: three selected figures used in this README.
- `run`: the single entry point used by the Code Ocean capsule.
- `REPRODUCE.md`: the figure-to-data map and exact reproduction commands.
- `environment.yml`, `requirements.txt` and `pyproject.toml`: Python environment and packaging metadata.

The repository deliberately excludes manuscript files, cover letters, internal notes, preregistration records, development logs, raw experimental outputs, model checkpoints and third-party datasets. The fixed numerical data and complete review snapshot are shared separately through Figshare. A public archival link will be added when that record is released.

## Installation

Python 3.10–3.12 is supported.

```bash
git clone https://github.com/HuggingPhotonic/Photonic_NN_Calibration.git
cd Photonic_NN_Calibration
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

For a Conda environment:

```bash
conda env create -f environment.yml
conda activate pnn-bayes
```

## Minimal forward-model example

```python
import torch

from pnn_bayes import (
    build_clements_mesh,
    clements_unitary,
    intensity_from_unitary,
)

mesh = build_clements_mesh(n_modes=8)
phases = torch.zeros(mesh.n_params)
unitary = clements_unitary(mesh, phases)

input_field = torch.zeros(8, dtype=torch.complex64)
input_field[0] = 1.0
output_power = intensity_from_unitary(unitary, input_field)

print(output_power)
print("total power:", output_power.sum().item())
```

Architecture-specific calibrators are available under `pnn_bayes.calibrator`; prior construction is under `pnn_bayes.priors`; sequential inference and posterior diagnostics are under `pnn_bayes.inference`.

## Main numerical results

Across four photonic architectures, the fabrication-derived prior is compared with a moment-matched isotropic control and a wider weak isotropic control:

<p align="center">
  <img src="assets/cross_architecture_effects.svg" width="900" alt="Cross-architecture calibration effects">
</p>

Isotropized-deployment interventions test whether the advantage depends on covariance structure rather than prior scale alone:

<p align="center">
  <img src="assets/isotropized_deployment_test.svg" width="760" alt="Isotropized-deployment intervention results">
</p>

The plotting scripts expect the corresponding Figshare source-data snapshot at the paths documented inside each script. The repository does not duplicate those records.

For a compact end-to-end check that does not require downloaded data, run:

```bash
python experiments/reproduction/run_representative_calibration.py
```

This check constructs a fabrication-structured prior, generates sparse noisy
probe measurements from a drifted Clements mesh, estimates the latent state by
iterated linearized-Gaussian inference, applies posterior-shrinkage control and
reports the held-out optical error before and after control.

To regenerate the submitted numerical figures from the fixed Figshare records,
follow [`REPRODUCE.md`](REPRODUCE.md). After the Figshare archive has been
extracted, the complete automated run is:

```bash
PNN_DATA_ROOT=/path/to/photonic_bayesian_calibration_v6 ./run
```

The same command is used in Code Ocean, where the Figshare snapshot is attached
as the capsule's data asset.

## Licence

Code is released under the [MIT Licence](LICENSE).
