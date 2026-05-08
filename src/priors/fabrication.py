from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.io import loadmat

try:
    import h5py
except ImportError:
    h5py = None


@dataclass(frozen=True)
class LUT2D:
    """2-D structured grid f(x, y) with axis arrays and value matrix.

    Axis convention: values.shape == (len(x), len(y)). Callers must enforce
    this; `load_coupler_lut` transposes as needed.
    """

    x: np.ndarray
    y: np.ndarray
    values: np.ndarray
    x_name: str = "x"
    y_name: str = "y"
    value_name: str = "f"

    def interpolator(self, *, fill_value: float | None = None) -> RegularGridInterpolator:
        filled = self.values
        if np.isnan(filled).any():
            filled = np.where(np.isnan(filled), np.nanmean(filled), filled)
        return RegularGridInterpolator(
            (self.x, self.y),
            filled,
            bounds_error=False,
            fill_value=fill_value,
        )


@dataclass(frozen=True)
class FabricationMCResult:
    """Monte-Carlo pushforward of geometry uncertainty through a LUT.

    The `samples` array has length `n_samples`. `sample_mean`/`sample_std`
    are the empirical moments used as the Gaussian prior hyperparameters.
    `gmm` is optional — populated only when a GMM was fit.
    """

    geometry_samples: dict[str, np.ndarray]
    parameter_samples: dict[str, np.ndarray]
    sample_mean: dict[str, float]
    sample_std: dict[str, float]
    gmm: dict[str, dict] | None = None


def _load_mat_any_version(path: Path) -> dict[str, np.ndarray]:
    """Load a MATLAB .mat file regardless of version (v4–v7 or v7.3/HDF5).

    scipy.io.loadmat handles v4–v7. v7.3 uses HDF5 and needs h5py; we fall
    back automatically. Lumerical exports default to v7.3 for arrays
    larger than ~2GB or when "Compress data" is on — both common.
    """
    try:
        raw = loadmat(str(path))
        return {k: v for k, v in raw.items() if not k.startswith("__")}
    except NotImplementedError:
        if h5py is None:
            raise RuntimeError(
                f"{path} is MAT v7.3 (HDF5) but h5py is not installed. "
                "pip install h5py"
            )
        with h5py.File(str(path), "r") as f:
            out: dict[str, np.ndarray] = {}
            for k in f.keys():
                if k.startswith("#"):
                    continue
                # MATLAB stores arrays in row-major as seen from HDF5, which
                # means axes appear transposed vs. a MATLAB user's view.
                # Transpose to restore MATLAB's column-major convention.
                arr = np.asarray(f[k])
                if arr.ndim >= 2:
                    arr = arr.T
                out[k] = arr
            return out


def load_coupler_lut(
    mat_path: str | Path,
    *,
    gap_key: str = "gap_list",
    lc_key: str = "lc_list",
    matrix_keys: Iterable[str] = ("theta_cpl_matrix", "T_drop_matrix", "T_thru_matrix"),
) -> dict[str, LUT2D]:
    """Load coupler LUTs from a MATLAB .mat file.

    Returns a dict keyed by `matrix_keys`, each value a LUT2D oriented so
    that `values.shape == (len(gap), len(Lc))`. Transposes if needed.
    """
    path = Path(mat_path)
    if not path.exists():
        raise FileNotFoundError(f"MAT file not found: {path}")
    raw = _load_mat_any_version(path)

    gap = np.squeeze(np.asarray(raw[gap_key], dtype=np.float64))
    lc = np.squeeze(np.asarray(raw[lc_key], dtype=np.float64))
    expected = (gap.size, lc.size)

    out: dict[str, LUT2D] = {}
    for name in matrix_keys:
        if name not in raw:
            raise KeyError(f"Missing key '{name}' in {path}. Found: {list(raw.keys())}")
        mat = np.asarray(raw[name], dtype=np.float64)
        if mat.shape == expected:
            pass
        elif mat.T.shape == expected:
            mat = mat.T
        else:
            raise ValueError(
                f"Matrix '{name}' has shape {mat.shape}; expected {expected} or transpose"
            )
        out[name] = LUT2D(
            x=gap, y=lc, values=mat, x_name=gap_key, y_name=lc_key, value_name=name
        )
    return out


def sample_geometry(
    nominal: Mapping[str, float],
    sigma: Mapping[str, float],
    n_samples: int,
    rng: np.random.Generator,
    *,
    clip_bounds: Mapping[str, tuple[float, float]] | None = None,
) -> dict[str, np.ndarray]:
    """Independent Gaussian draws for each geometry variable.

    `clip_bounds[name] = (lo, hi)` constrains samples to the LUT domain to
    avoid extrapolation. This is a well-defined physical constraint: gap
    and Lc cannot leave the characterized range.
    """
    if nominal.keys() != sigma.keys():
        raise ValueError("nominal and sigma must share keys")
    out: dict[str, np.ndarray] = {}
    for name in nominal:
        draws = rng.normal(nominal[name], sigma[name], n_samples).astype(np.float64)
        if clip_bounds is not None and name in clip_bounds:
            lo, hi = clip_bounds[name]
            draws = np.clip(draws, lo, hi)
        out[name] = draws
    return out


def _fit_gmm_1d(x: np.ndarray, component_list: Iterable[int]) -> dict:
    from sklearn.mixture import GaussianMixture

    x2 = x.reshape(-1, 1)
    bics, aics, models = [], [], []
    for k in component_list:
        gmm = GaussianMixture(
            n_components=k, covariance_type="full", random_state=0, reg_covar=1e-8
        )
        gmm.fit(x2)
        bics.append(float(gmm.bic(x2)))
        aics.append(float(gmm.aic(x2)))
        models.append(gmm)
    best_idx = int(np.argmin(bics))
    best = models[best_idx]
    return {
        "component_list": list(component_list),
        "aic": aics,
        "bic": bics,
        "best_k": int(list(component_list)[best_idx]),
        "weights": best.weights_.tolist(),
        "means": best.means_.ravel().tolist(),
        "stds": np.sqrt(best.covariances_.reshape(-1)).tolist(),
    }


def fabrication_monte_carlo(
    luts: Mapping[str, LUT2D],
    nominal_geometry: Mapping[str, float],
    sigma_geometry: Mapping[str, float],
    *,
    n_samples: int = 30_000,
    rng: np.random.Generator | None = None,
    fit_gmm: bool = False,
    gmm_components: Iterable[int] = (1, 2, 3, 4),
    clip_to_lut_domain: bool = True,
    value_clamps: Mapping[str, tuple[float, float]] | None = None,
) -> FabricationMCResult:
    """Push geometry uncertainty through LUTs via Monte Carlo.

    Assumes every LUT is indexed by the *same* two geometry variables,
    in the order implied by `nominal_geometry.keys()` (first key → LUT.x,
    second key → LUT.y). Enforce this upstream if you change callers.

    `value_clamps[name] = (lo, hi)` clamps the pushed-forward samples
    (e.g. 0 ≤ T ≤ 1, 0 ≤ theta ≤ pi). Use only when the physical bound
    is hard — do not use to hide interpolation pathology.
    """
    if rng is None:
        rng = np.random.default_rng()
    keys = list(nominal_geometry.keys())
    if len(keys) != 2:
        raise ValueError("fabrication_monte_carlo currently supports 2-D geometry LUTs")

    clip_bounds: dict[str, tuple[float, float]] | None = None
    if clip_to_lut_domain:
        clip_bounds = {}
        any_lut = next(iter(luts.values()))
        clip_bounds[keys[0]] = (float(any_lut.x.min()), float(any_lut.x.max()))
        clip_bounds[keys[1]] = (float(any_lut.y.min()), float(any_lut.y.max()))

    geom = sample_geometry(nominal_geometry, sigma_geometry, n_samples, rng, clip_bounds=clip_bounds)
    points = np.column_stack([geom[keys[0]], geom[keys[1]]])

    param_samples: dict[str, np.ndarray] = {}
    for name, lut in luts.items():
        interp = lut.interpolator()
        vals = np.asarray(interp(points), dtype=np.float64)
        if value_clamps is not None and name in value_clamps:
            lo, hi = value_clamps[name]
            vals = np.clip(vals, lo, hi)
        param_samples[name] = vals

    sample_mean = {k: float(v.mean()) for k, v in param_samples.items()}
    sample_std = {k: float(v.std(ddof=1)) for k, v in param_samples.items()}

    gmm = None
    if fit_gmm:
        gmm = {k: _fit_gmm_1d(v, gmm_components) for k, v in param_samples.items()}

    return FabricationMCResult(
        geometry_samples=geom,
        parameter_samples=param_samples,
        sample_mean=sample_mean,
        sample_std=sample_std,
        gmm=gmm,
    )
