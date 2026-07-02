# -*- coding: utf-8 -*-
"""Plot standalone square Case03 RTKOH posterior KDE panel for m=128."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from plot_final_determine_kde_grid import (  # noqa: E402
    BASE_DIR,
    CONTOUR_LEVELS,
    MEAN_CONTOUR_LINEWIDTHS,
    MEAN_LINESTYLE,
    SEED_CONTOUR_ALPHA,
    SEED_CONTOUR_COLOR,
    SEED_CONTOUR_LINEWIDTHS,
    SEED_LINESTYLE,
    _add_contour_halo,
    _bounded_logit_grid,
    _density_for_samples,
    _method_files,
    _normalize_density,
    _theta_samples,
)
from case03_run_utils import pseudo_true_theta_np  # noqa: E402
from problem_definition import CASE03  # noqa: E402

N_SIM = 128
METHOD = "angular_rtkoh"
FIG_DIR = BASE_DIR / "figures" / "m128_square"
X_LIMITS = (0.0, 1.5)
Y_LIMITS = (float(CASE03.theta_bounds[1][0]), 1.5)
BLUE_FILL_CMAP = LinearSegmentedColormap.from_list(
    "rtkoh_kde_blue",
    [
        (0.95, 0.98, 1.00, 1.0),
        (0.73, 0.87, 0.96, 1.0),
        (0.34, 0.64, 0.86, 1.0),
        (0.03, 0.31, 0.61, 1.0),
    ],
)


def _levels(density: np.ndarray) -> list[float]:
    max_value = float(np.nanmax(density))
    if not np.isfinite(max_value) or max_value <= 0.0:
        return []
    return [level for level in CONTOUR_LEVELS if level < max_value]


def _linewidths(levels: list[float], base_widths: list[float]) -> list[float]:
    return base_widths[: len(levels)]


def _style_square_axis(ax: plt.Axes) -> None:
    ax.set_xlim(*X_LIMITS)
    ax.set_ylim(*Y_LIMITS)
    ax.set_box_aspect(1.0)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)
    ax.tick_params(axis="both", width=0.75, length=3.0, labelsize=8.8)


def plot_rtkoh_kde(*, kde_bw: float = 0.28, grid_size: int = 240) -> Path:
    theta1_grid = np.linspace(X_LIMITS[0], X_LIMITS[1], int(grid_size))
    theta2_grid = np.linspace(Y_LIMITS[0], Y_LIMITS[1], int(grid_size))
    xx, yy, grid_transformed = _bounded_logit_grid(theta1_grid, theta2_grid)
    pseudo_theta = pseudo_true_theta_np().reshape(2)

    fig, ax = plt.subplots(figsize=(2.35, 2.35))
    fig.subplots_adjust(left=0.16, right=0.98, bottom=0.15, top=0.98)

    seed_densities: list[np.ndarray] = []
    for artifact in _method_files(METHOD, N_SIM):
        density = _density_for_samples(
            _theta_samples(artifact),
            grid_transformed,
            xx.shape,
            kde_bw=float(kde_bw),
        )
        if density is None:
            continue
        seed_densities.append(density)
        levels = _levels(density)
        if levels:
            ax.contour(
                xx,
                yy,
                density,
                levels=levels,
                colors=SEED_CONTOUR_COLOR,
                linewidths=_linewidths(levels, SEED_CONTOUR_LINEWIDTHS),
                alpha=SEED_CONTOUR_ALPHA,
                linestyles=SEED_LINESTYLE,
            )

    if seed_densities:
        mean_density = _normalize_density(np.mean(np.stack(seed_densities, axis=0), axis=0))
        if mean_density is not None:
            fill_levels = np.linspace(0.12, 1.0, 10)
            ax.contourf(
                xx,
                yy,
                mean_density,
                levels=fill_levels,
                cmap=BLUE_FILL_CMAP,
                alpha=0.58,
                antialiased=True,
            )
            levels = _levels(mean_density)
            if levels:
                mean_contour = ax.contour(
                    xx,
                    yy,
                    mean_density,
                    levels=levels,
                    colors="#0072b2",
                    linewidths=_linewidths(levels, MEAN_CONTOUR_LINEWIDTHS),
                    alpha=1.0,
                    linestyles=MEAN_LINESTYLE,
                )
                _add_contour_halo(mean_contour)

    ax.scatter(
        [float(pseudo_theta[0])],
        [float(pseudo_theta[1])],
        s=44,
        marker="X",
        color="#000000",
        linewidths=0.0,
        zorder=6,
    )

    _style_square_axis(ax)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    base = FIG_DIR / "case03_final_determine_rtkoh_theta2d_kde_m128_square"
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".png"), dpi=600, bbox_inches="tight")
    plt.close(fig)
    return base.with_suffix(".svg")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kde-bw", type=float, default=0.28)
    parser.add_argument("--grid-size", type=int, default=240)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    path = plot_rtkoh_kde(kde_bw=float(args.kde_bw), grid_size=int(args.grid_size))
    print(path)


if __name__ == "__main__":
    main()
