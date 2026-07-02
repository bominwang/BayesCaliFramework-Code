# -*- coding: utf-8 -*-
"""Plot final Case03 two-dimensional posterior KDE grids for each method."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np
import torch
from scipy.stats import gaussian_kde

CASE_DIR = Path(__file__).resolve().parent
ROOT = CASE_DIR.parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(CASE_DIR) not in sys.path:
    sys.path.insert(0, str(CASE_DIR))

from problem_definition import CASE03  # noqa: E402
from case03_run_utils import pseudo_true_theta_np  # noqa: E402

BASE_DIR = CASE_DIR / "outputs" / "final_determine"
FIG_DIR = BASE_DIR / "figures"
N_SIM_VALUES = [16, 32, 64, 128]
PANEL_LABELS = ["(a)", "(b)", "(c)", "(d)"]
METHODS = ["koh", "sgasp", "okoh", "angular_rtkoh"]
METHOD_TITLES = {
    "koh": "KOH",
    "okoh": "OKOH",
    "sgasp": "S-GaSP",
    "angular_rtkoh": "RTKOH-Angular",
}
METHOD_COLORS = {
    "koh": "#d62728",
    "okoh": "#9467bd",
    "sgasp": "#ff7f0e",
    "angular_rtkoh": "#0072b2",
}
CONTOUR_LEVELS = [0.25, 0.50, 0.75]
SEED_LINESTYLE = "solid"
MEAN_LINESTYLE = "dashed"
SEED_CONTOUR_COLOR = "0.48"
SEED_CONTOUR_LINEWIDTHS = [0.54, 0.60, 0.66]
SEED_CONTOUR_ALPHA = 0.58
MEAN_CONTOUR_LINEWIDTHS = [0.98, 1.08, 1.18]
MEAN_CONTOUR_HALO_WIDTH = 1.85
TEXT_FONT = "Times New Roman"

plt.rcParams.update(
    {
        "font.family": TEXT_FONT,
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif", "serif"],
        "mathtext.fontset": "custom",
        "mathtext.rm": TEXT_FONT,
        "mathtext.it": f"{TEXT_FONT}:italic",
        "mathtext.bf": f"{TEXT_FONT}:bold",
        "svg.fonttype": "none",
        "axes.unicode_minus": False,
        "axes.labelsize": 10.0,
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.2,
    }
)


def _load_artifact(path: Path) -> dict[str, Any]:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _theta_samples(path: Path) -> np.ndarray:
    payload = _load_artifact(path)
    samples = np.asarray(payload["theta_samples"], dtype=float).reshape(-1, 2)
    return samples[np.all(np.isfinite(samples), axis=1)]


def _method_files(method: str, n_sim: int) -> list[Path]:
    folder = BASE_DIR / method
    if method == "angular_rtkoh":
        pattern = f"case03_angular_rtkoh_nobs011_nsim{int(n_sim):03d}_closureangular_second_moment_seed*.pt"
    elif method == "sgasp":
        pattern = f"case03_skoh_nobs011_nsim{int(n_sim):03d}_seed*.pt"
    else:
        pattern = f"case03_{method}_nobs011_nsim{int(n_sim):03d}_seed*.pt"
    return sorted(folder.glob(pattern))


def _bounded_logit(samples: np.ndarray, bounds: tuple[tuple[float, float], tuple[float, float]]) -> np.ndarray:
    values = np.asarray(samples, dtype=float).reshape(-1, 2)
    out = np.empty_like(values)
    eps = 1.0e-8
    for index, (lower, upper) in enumerate(bounds):
        scaled = (values[:, index] - float(lower)) / (float(upper) - float(lower))
        scaled = np.clip(scaled, eps, 1.0 - eps)
        out[:, index] = np.log(scaled / (1.0 - scaled))
    return out


def _bounded_logit_grid(theta1_grid: np.ndarray, theta2_grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    bounds = CASE03.theta_bounds
    xx, yy = np.meshgrid(theta1_grid, theta2_grid, indexing="xy")
    points = np.column_stack([xx.reshape(-1), yy.reshape(-1)])
    transformed = _bounded_logit(points, bounds)
    return xx, yy, transformed.T


def _normalize_density(density: np.ndarray | None) -> np.ndarray | None:
    if density is None:
        return None
    density = np.asarray(density, dtype=float)
    density = np.where(np.isfinite(density), np.clip(density, min=0.0), 0.0)
    peak = float(np.nanmax(density))
    if not np.isfinite(peak) or peak <= 0.0:
        return None
    return density / peak


def _density_for_samples(
    samples: np.ndarray,
    grid_transformed: np.ndarray,
    grid_shape: tuple[int, int],
    *,
    kde_bw: float,
) -> np.ndarray | None:
    samples = np.asarray(samples, dtype=float).reshape(-1, 2)
    if samples.shape[0] < 8:
        return None
    try:
        transformed = _bounded_logit(samples, CASE03.theta_bounds)
        kde = gaussian_kde(transformed.T, bw_method=float(kde_bw))
        density = kde(grid_transformed).reshape(grid_shape)
        return _normalize_density(density)
    except Exception:
        return None


def _contour_levels(density: np.ndarray) -> list[float]:
    max_value = float(np.nanmax(density))
    if not np.isfinite(max_value) or max_value <= 0.0:
        return []
    return [level for level in CONTOUR_LEVELS if level < max_value]


def _linewidths_for_levels(levels: list[float], base_widths: list[float]) -> list[float]:
    return base_widths[: len(levels)]


def _add_contour_halo(contour: Any) -> None:
    contour.set_path_effects(
        [
            pe.Stroke(linewidth=MEAN_CONTOUR_HALO_WIDTH, foreground="white"),
            pe.Normal(),
        ]
    )


def _style_axes(ax: plt.Axes, *, show_ylabel: bool) -> None:
    bounds = CASE03.theta_bounds
    ax.set_xlim(float(bounds[0][0]), float(bounds[0][1]))
    ax.set_ylim(float(bounds[1][0]), float(bounds[1][1]))
    ax.set_xlabel(r"$\theta_1$")
    if show_ylabel:
        ax.set_ylabel(r"$\theta_2$")
    else:
        ax.set_ylabel("")
        ax.set_yticklabels([])
    ax.grid(True, color="#dddddd", linewidth=0.45, alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for tick_label in [*ax.get_xticklabels(), *ax.get_yticklabels()]:
        tick_label.set_fontname(TEXT_FONT)


def plot_method(method: str, *, kde_bw: float = 0.28, grid_size: int = 180) -> Path:
    bounds = CASE03.theta_bounds
    theta1_grid = np.linspace(float(bounds[0][0]), float(bounds[0][1]), int(grid_size))
    theta2_grid = np.linspace(float(bounds[1][0]), float(bounds[1][1]), int(grid_size))
    xx, yy, grid_transformed = _bounded_logit_grid(theta1_grid, theta2_grid)
    color = METHOD_COLORS[method]
    pseudo_theta = pseudo_true_theta_np().reshape(2)

    fig, axes = plt.subplots(1, 4, figsize=(7.25, 2.05), sharey=False)
    fig.subplots_adjust(left=0.068, right=0.99, bottom=0.32, top=0.96, wspace=0.25)

    for index, (ax, n_sim) in enumerate(zip(axes, N_SIM_VALUES)):
        seed_densities: list[np.ndarray] = []
        for artifact in _method_files(method, n_sim):
            density = _density_for_samples(
                _theta_samples(artifact),
                grid_transformed,
                xx.shape,
                kde_bw=float(kde_bw),
            )
            if density is None:
                continue
            seed_densities.append(density)
            levels = _contour_levels(density)
            if levels:
                ax.contour(
                    xx,
                    yy,
                    density,
                    levels=levels,
                    colors=SEED_CONTOUR_COLOR,
                    linewidths=_linewidths_for_levels(levels, SEED_CONTOUR_LINEWIDTHS),
                    alpha=SEED_CONTOUR_ALPHA,
                    linestyles=SEED_LINESTYLE,
                )

        if seed_densities:
            mean_density = _normalize_density(np.mean(np.stack(seed_densities, axis=0), axis=0))
            if mean_density is not None:
                levels = _contour_levels(mean_density)
                if levels:
                    mean_contour = ax.contour(
                        xx,
                        yy,
                        mean_density,
                        levels=levels,
                        colors=color,
                        linewidths=_linewidths_for_levels(levels, MEAN_CONTOUR_LINEWIDTHS),
                        alpha=1.0,
                        linestyles=MEAN_LINESTYLE,
                    )
                    _add_contour_halo(mean_contour)

        ax.scatter(
            [float(pseudo_theta[0])],
            [float(pseudo_theta[1])],
            s=40,
            marker="X",
            color="#000000",
            linewidths=0.0,
            zorder=5,
        )
        _style_axes(ax, show_ylabel=index == 0)
        ax.text(
            0.5,
            -0.34,
            f"{PANEL_LABELS[index]} $m={int(n_sim)}$",
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=10.0,
            fontname=TEXT_FONT,
        )

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    svg_path = FIG_DIR / f"case03_final_determine_{method}_theta2d_kde_grid.svg"
    fig.savefig(svg_path, bbox_inches="tight")
    plt.close(fig)
    return svg_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", type=str, nargs="+", default=METHODS)
    parser.add_argument("--kde-bw", type=float, default=0.28)
    parser.add_argument("--grid-size", type=int, default=180)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for method in args.methods:
        if method not in METHODS:
            raise ValueError(f"unknown method: {method}")
        path = plot_method(method, kde_bw=float(args.kde_bw), grid_size=int(args.grid_size))
        print(path)


if __name__ == "__main__":
    main()
