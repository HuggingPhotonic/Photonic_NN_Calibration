from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FormatStrFormatter
from scipy.interpolate import RectBivariateSpline


CSV_PATH = Path(__file__).resolve().parent / "n_eff" / "neff_mapping_table.csv"
OUT_BASE = Path(__file__).resolve().parent / "n_eff" / "neff_3d_surface"
SURFACE_GRID_SIZE = 220
SURFACE_SMOOTHNESS = 8e-4


def _set_nature_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8.5,
            "axes.labelsize": 8.5,
            "axes.linewidth": 0.8,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.03,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _load_surface(csv_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    df = pd.read_csv(csv_path)
    required_columns = {"width_m", "height_m", "neff"}
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        raise ValueError(f"Missing columns in {csv_path}: {sorted(missing_columns)}")

    pivot = (
        df.pivot(index="width_m", columns="height_m", values="neff")
        .sort_index(axis=0)
        .sort_index(axis=1)
    )
    if pivot.isna().any().any():
        raise ValueError("CSV cannot be reshaped into a complete width-height grid.")

    width_nm = pivot.index.to_numpy(dtype=np.float64) * 1e9
    height_nm = pivot.columns.to_numpy(dtype=np.float64) * 1e9
    neff = pivot.to_numpy(dtype=np.float64)
    return width_nm, height_nm, neff


def _surface_cmap() -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list(
        "nature_neff",
        ["#f6f4ef", "#b7d8d6", "#4e89a9", "#17324d"],
        N=256,
    )


def _smooth_surface(
    width_nm: np.ndarray,
    height_nm: np.ndarray,
    neff: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    spline = RectBivariateSpline(
        width_nm,
        height_nm,
        neff,
        kx=3,
        ky=3,
        s=SURFACE_SMOOTHNESS,
    )
    width_dense = np.linspace(width_nm.min(), width_nm.max(), SURFACE_GRID_SIZE)
    height_dense = np.linspace(height_nm.min(), height_nm.max(), SURFACE_GRID_SIZE)
    neff_dense = spline(width_dense, height_dense)
    return width_dense, height_dense, neff_dense


def _style_3d_axis(
    ax: plt.Axes,
    width_nm: np.ndarray,
    height_nm: np.ndarray,
    neff: np.ndarray,
) -> None:
    z_min = float(np.floor(neff.min() * 100.0) / 100.0)
    z_max = float(np.ceil(neff.max() * 100.0) / 100.0)

    ax.set_proj_type("ortho")
    ax.view_init(elev=28, azim=-132)
    ax.set_box_aspect((2.0, 1.4, 1.0))

    ax.set_xlim(width_nm.min(), width_nm.max())
    ax.set_ylim(height_nm.min(), height_nm.max())
    ax.set_zlim(z_min, z_max)

    ax.set_xlabel("Width (nm)", labelpad=2)
    ax.set_ylabel("Height (nm)", labelpad=3)
    ax.set_zlabel(r"$n_{\mathrm{eff}}$", labelpad=4)

    ax.set_xticks([380, 390, 400, 410, 420])
    ax.set_yticks([170, 175, 180, 185, 190])
    ax.set_zticks([1.90, 2.00, 2.10, 2.20])
    ax.zaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.tick_params(axis="x", pad=-1, labelsize=7.0)
    ax.tick_params(axis="y", pad=-1, labelsize=7.0)
    ax.tick_params(axis="z", pad=0, labelsize=7.0)

    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((0.97, 0.97, 0.98, 0.68))
        axis._axinfo["grid"]["linestyle"] = "-"  # type: ignore[attr-defined]
        axis._axinfo["grid"]["linewidth"] = 0.5  # type: ignore[attr-defined]
        axis._axinfo["grid"]["color"] = (0.83, 0.85, 0.88, 0.8)  # type: ignore[attr-defined]
        axis.line.set_linewidth(0.7)  # type: ignore[attr-defined]

    ax.grid(True)


def render_neff_surface(csv_path: Path = CSV_PATH, out_base: Path = OUT_BASE) -> list[Path]:
    _set_nature_style()
    width_nm, height_nm, neff = _load_surface(csv_path)
    width_dense, height_dense, neff_dense = _smooth_surface(width_nm, height_nm, neff)
    width_grid, height_grid = np.meshgrid(width_dense, height_dense, indexing="ij")
    cmap = _surface_cmap()

    fig = plt.figure(figsize=(5.0, 3.9))
    ax = fig.add_subplot(111, projection="3d")

    z_floor = float(np.floor(neff.min() * 100.0) / 100.0)
    surface = ax.plot_surface(
        width_grid,
        height_grid,
        neff_dense,
        cmap=cmap,
        linewidth=0.0,
        edgecolor="none",
        antialiased=True,
        shade=True,
    )
    _style_3d_axis(ax, width_nm, height_nm, neff_dense)

    cbar = fig.colorbar(surface, ax=ax, shrink=0.72, pad=0.05, aspect=20, format="%.2f")
    cbar.set_label(r"$n_{\mathrm{eff}}$", rotation=90, labelpad=6)
    cbar.set_ticks([1.90, 2.00, 2.10, 2.20])
    cbar.ax.tick_params(labelsize=7.0, width=0.7, length=2.5)
    cbar.outline.set_linewidth(0.7)

    out_base.parent.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []
    for ext in ("png", "pdf", "svg"):
        out_path = out_base.with_suffix(f".{ext}")
        fig.savefig(out_path, dpi=600 if ext == "png" else None)
        saved_paths.append(out_path)
    plt.close(fig)
    return saved_paths


if __name__ == "__main__":
    paths = render_neff_surface()
    for path in paths:
        print(path)
