# -*- coding: utf-8 -*-
"""Plot separate Case04 cloud maps for y(x) and the projection residual."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import numpy as np

from problem_definition import (
    DEFAULT_DT,
    DEFAULT_GRID_SIZE,
    DEFAULT_N_OBS,
    DEFAULT_N_STEPS,
    TRUE_THETA,
    gray_scott_solve,
    least_squares_pseudo_true,
    make_observation_points,
)


plt.rcParams.update(
    {
        "font.family": "Times New Roman",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif", "serif"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Times New Roman",
        "mathtext.it": "Times New Roman:italic",
        "mathtext.bf": "Times New Roman:bold",
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "axes.unicode_minus": False,
        "font.size": 9.2,
        "axes.labelsize": 10.0,
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.2,
    }
)


PROJECTION_THETA_ESTIMATE = np.array(
    [0.1566505158, 0.0805319132, 0.0410932882, 0.0598452314],
    dtype=float,
)


def _to_numpy(field) -> np.ndarray:
    return field.detach().cpu().numpy()


def _save_single(fig: plt.Figure, output_base: Path) -> list[Path]:
    output_base.parent.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for suffix, kwargs in {
        ".svg": {},
        ".pdf": {},
        ".png": {"dpi": 600},
    }.items():
        path = output_base.with_suffix(suffix)
        fig.savefig(path, bbox_inches="tight", **kwargs)
        saved.append(path)
    plt.close(fig)
    return saved


def _draw_cloud_map(
    data: np.ndarray,
    *,
    output_base: Path,
    cmap: str,
    levels: np.ndarray,
    observation_points: np.ndarray,
    colorbar_label: str,
) -> list[Path]:
    n_y, n_x = data.shape
    x = np.linspace(0.0, 1.0, n_x)
    y = np.linspace(0.0, 1.0, n_y)
    xx, yy = np.meshgrid(x, y, indexing="xy")

    fig, ax = plt.subplots(figsize=(3.35, 2.75))
    fig.subplots_adjust(left=0.15, right=0.86, bottom=0.15, top=0.97)

    contour = ax.contourf(xx, yy, data, levels=levels, cmap=cmap, extend="max")
    ax.set_box_aspect(1)
    ax.set_xlabel(r"$x_1$")
    ax.set_ylabel(r"$x_2$")
    ax.set_xticks([0.0, 0.5, 1.0])
    ax.set_yticks([0.0, 0.5, 1.0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.tick_params(axis="both", labelsize=9.2, width=0.75, length=3.2)
    ax.scatter(
        observation_points[:, 0],
        observation_points[:, 1],
        marker="s",
        s=18,
        facecolors="white",
        edgecolors="black",
        linewidths=0.65,
        zorder=6,
    )

    cbar = fig.colorbar(contour, ax=ax, fraction=0.046, pad=0.025)
    cbar.set_ticks(np.linspace(float(levels[0]), float(levels[-1]), 5))
    cbar.ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    cbar.ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    cbar.set_label(colorbar_label)
    cbar.ax.tick_params(labelsize=9.0, width=0.75, length=3.0, pad=2.0)

    return _save_single(fig, output_base)


def _levels_from_data(data: np.ndarray, n_levels: int = 42) -> np.ndarray:
    lower = float(np.nanmin(data))
    upper = float(np.nanmax(data))
    if np.isclose(lower, upper):
        upper = lower + 1.0
    return np.linspace(lower, upper, int(n_levels))


def build_figures(
    *,
    output_dir: Path,
    grid_size: int,
    n_steps: int,
    dt: float,
    projection_theta: np.ndarray,
) -> list[Path]:
    physical = _to_numpy(
        gray_scott_solve(TRUE_THETA, physical=True, n_grid=grid_size, n_steps=n_steps, dt=dt)
    )
    simulator_projection = _to_numpy(
        gray_scott_solve(projection_theta, physical=False, n_grid=grid_size, n_steps=n_steps, dt=dt)
    )
    projection_residual = np.abs(physical - simulator_projection)
    observation_points = _to_numpy(make_observation_points(DEFAULT_N_OBS)).reshape(-1, 2)

    saved: list[Path] = []
    saved.extend(
        _draw_cloud_map(
            physical,
            output_base=output_dir / "case04_physical_response_y",
            cmap="coolwarm",
            levels=_levels_from_data(physical),
            observation_points=observation_points,
            colorbar_label=r"$y(x)$",
        )
    )

    saved.extend(
        _draw_cloud_map(
            projection_residual,
            output_base=output_dir / "case04_projection_residual",
            cmap="magma",
            levels=_levels_from_data(projection_residual),
            observation_points=observation_points,
            colorbar_label=r"$\delta(x)$",
        )
    )
    return saved


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "outputs" / "figures",
    )
    parser.add_argument("--grid-size", type=int, default=DEFAULT_GRID_SIZE)
    parser.add_argument("--n-steps", type=int, default=DEFAULT_N_STEPS)
    parser.add_argument("--dt", type=float, default=DEFAULT_DT)
    parser.add_argument(
        "--recompute-projection-target",
        action="store_true",
        help="Recompute theta_proj before plotting. This is slower but tracks changes in the problem definition.",
    )
    parser.add_argument("--target-candidates", type=int, default=64)
    parser.add_argument("--target-grid", type=int, default=28)
    parser.add_argument("--target-refine-starts", type=int, default=3)
    parser.add_argument("--target-max-local-evals", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    projection_theta = PROJECTION_THETA_ESTIMATE
    if args.recompute_projection_target:
        projection_theta = (
            least_squares_pseudo_true(
                n_candidates=args.target_candidates,
                n_grid=args.target_grid,
                n_refine_starts=args.target_refine_starts,
                max_local_evals=args.target_max_local_evals,
            )
            .detach()
            .cpu()
            .numpy()
        )

    saved = build_figures(
        output_dir=args.output_dir,
        grid_size=args.grid_size,
        n_steps=args.n_steps,
        dt=args.dt,
        projection_theta=np.asarray(projection_theta, dtype=float),
    )
    for path in saved:
        print(path)


if __name__ == "__main__":
    main()
