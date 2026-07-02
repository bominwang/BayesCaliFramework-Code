# -*- coding: utf-8 -*-
"""Visualize Case03 problem definition with prior response profiles and L2 projection."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D

CASE_DIR = Path(__file__).resolve().parent
if str(CASE_DIR) not in sys.path:
    sys.path.insert(0, str(CASE_DIR))

from problem_definition import (  # noqa: E402
    CASE03,
    THETA_BOUNDS,
    deterministic_l2_mismatch,
    eta_simulator,
    eta_truth,
    least_squares_pseudo_true,
    make_observation_points,
    make_uniform_grid,
    pack_x_theta,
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
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "axes.unicode_minus": False,
        "font.size": 9.2,
        "axes.labelsize": 10.0,
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.2,
        "legend.fontsize": 9.0,
    }
)


def _np(value: torch.Tensor) -> np.ndarray:
    return value.detach().cpu().numpy().reshape(-1)


def _theta_prior_sobol(n: int, *, seed: int, dtype: torch.dtype) -> torch.Tensor:
    engine = torch.quasirandom.SobolEngine(2, scramble=True, seed=int(seed))
    unit = engine.draw(int(n)).to(dtype=dtype)
    bounds = torch.as_tensor(THETA_BOUNDS, dtype=dtype)
    return bounds[:, 0] + (bounds[:, 1] - bounds[:, 0]) * unit


def _save_all(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=260, bbox_inches="tight")


def _plot_response_family(out_dir: Path, *, dtype: torch.dtype) -> Path:
    x = make_uniform_grid(700, dtype=dtype)
    theta_family = _theta_prior_sobol(80, seed=20260620, dtype=dtype)
    obs_x = make_observation_points(CASE03.n_observations, dtype=dtype)
    obs_y = eta_truth(obs_x)

    fig, ax = plt.subplots(figsize=(3.35, 2.6))
    fig.subplots_adjust(left=0.13, right=0.97, bottom=0.15, top=0.97)
    cmap = plt.get_cmap("Blues")
    theta_bounds = torch.as_tensor(THETA_BOUNDS, dtype=dtype)
    theta_unit = (theta_family - theta_bounds[:, 0]) / (theta_bounds[:, 1] - theta_bounds[:, 0])
    color_values = 0.18 + 0.74 * torch.mean(theta_unit, dim=1)

    for theta, color_value in zip(theta_family, color_values):
        y_sim = eta_simulator(pack_x_theta(x, theta.reshape(1, 2)))
        ax.plot(
            _np(x),
            _np(y_sim),
            color=cmap(float(color_value)),
            linewidth=0.75,
            alpha=0.36,
        )

    ax.plot(
        _np(x),
        _np(eta_truth(x)),
        color="black",
        linewidth=1.75,
    )
    ax.scatter(
        _np(obs_x),
        _np(obs_y),
        s=14,
        facecolors="white",
        edgecolors="black",
        linewidths=0.55,
        zorder=5,
    )
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$y$")
    ax.set_xlim(*CASE03.x_bounds)
    ax.tick_params(axis="both", labelsize=9.2, width=0.75, length=3.2)
    ax.grid(True, color="#dedede", linewidth=0.5, alpha=0.8)

    path = out_dir / "case03_response_family.svg"
    _save_all(fig, path)
    plt.close(fig)
    return path


def _plot_mismatch_surface(out_dir: Path, *, dtype: torch.dtype) -> tuple[Path, torch.Tensor]:
    pseudo_theta = least_squares_pseudo_true()
    theta1_values = torch.linspace(CASE03.theta_bounds[0][0], CASE03.theta_bounds[0][1], 220, dtype=dtype)
    theta2_values = torch.linspace(CASE03.theta_bounds[1][0], CASE03.theta_bounds[1][1], 220, dtype=dtype)
    tt1, tt2 = torch.meshgrid(theta1_values, theta2_values, indexing="xy")
    theta_grid = torch.stack([tt1.reshape(-1), tt2.reshape(-1)], dim=1)
    mismatch = deterministic_l2_mismatch(theta_grid, n_grid=1201).reshape(tt1.shape)

    mismatch_np = mismatch.detach().cpu().numpy()
    upper = float(torch.quantile(mismatch, 0.96))
    levels = np.linspace(float(torch.min(mismatch)), upper, 44)

    fig, ax = plt.subplots(figsize=(3.35, 2.75))
    fig.subplots_adjust(left=0.15, right=0.86, bottom=0.15, top=0.97)

    contour = ax.contourf(
        tt1.detach().cpu().numpy(),
        tt2.detach().cpu().numpy(),
        np.clip(mismatch_np, levels[0], levels[-1]),
        levels=levels,
        cmap="Blues",
        extend="max",
    )
    ax.contour(
        tt1.detach().cpu().numpy(),
        tt2.detach().cpu().numpy(),
        mismatch_np,
        levels=9,
        colors="black",
        linewidths=0.32,
        alpha=0.36,
    )
    ax.axvline(float(pseudo_theta[0]), color="black", linestyle="--", linewidth=0.9, alpha=0.85)
    ax.axhline(float(pseudo_theta[1]), color="black", linestyle="--", linewidth=0.9, alpha=0.85)
    ax.scatter(
        [float(pseudo_theta[0])],
        [float(pseudo_theta[1])],
        s=40,
        marker="X",
        color="#000000",
        linewidths=0.0,
        zorder=5,
    )

    ax.set_xlabel(r"$\theta_1$")
    ax.set_ylabel(r"$\theta_2$")
    ax.set_xlim(*CASE03.theta_bounds[0])
    ax.set_ylim(*CASE03.theta_bounds[1])
    ax.tick_params(axis="both", labelsize=9.2, width=0.75, length=3.2)

    cbar = fig.colorbar(contour, ax=ax, fraction=0.046, pad=0.025)
    cbar.set_label(r"$\int\{y(x)-f(x,\theta)\}^2\,dx$")
    cbar.ax.tick_params(labelsize=9.0, width=0.75, length=3.0)

    path = out_dir / "case03_mismatch_surface.svg"
    _save_all(fig, path)
    plt.close(fig)
    return path, pseudo_theta


def _plot_legend(out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7.0, 0.42))
    ax.axis("off")
    cmap = plt.get_cmap("Blues")
    legend_handles = [
        Line2D(
            [0],
            [0],
            color=cmap(0.62),
            linewidth=1.05,
            alpha=0.58,
            label=r"Simulator profiles $f(x,\theta)$",
        ),
        Line2D(
            [0],
            [0],
            color="black",
            linewidth=1.75,
            label=r"Physical response $y(x)$",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="None",
            markersize=4.4,
            markerfacecolor="white",
            markeredgecolor="black",
            markeredgewidth=0.65,
            label=r"Observations",
        ),
        Line2D(
            [0],
            [0],
            marker="X",
            linestyle="None",
            markersize=6.2,
            markerfacecolor="black",
            markeredgecolor="black",
            markeredgewidth=0.0,
            label=r"Projection-induced target",
        ),
    ]
    ax.legend(
        handles=legend_handles,
        loc="center",
        ncol=4,
        frameon=False,
        handlelength=2.35,
        handletextpad=0.55,
        columnspacing=1.35,
        borderaxespad=0.0,
        fontsize=9.2,
    )

    path = out_dir / "case03_case_definition_legend.svg"
    _save_all(fig, path)
    plt.close(fig)
    return path


def main() -> None:
    out_dir = CASE_DIR / "outputs" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    dtype = torch.float64
    response_path = _plot_response_family(out_dir, dtype=dtype)
    mismatch_path, pseudo_theta = _plot_mismatch_surface(out_dir, dtype=dtype)
    legend_path = _plot_legend(out_dir)

    print(f"saved: {response_path}")
    print(f"saved: {mismatch_path}")
    print(f"saved: {legend_path}")
    print(f"L2 projection theta: theta1={float(pseudo_theta[0]):.6f}, theta2={float(pseudo_theta[1]):.6f}")


if __name__ == "__main__":
    main()
