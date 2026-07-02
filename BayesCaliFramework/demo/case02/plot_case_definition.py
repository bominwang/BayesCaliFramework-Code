# -*- coding: utf-8 -*-
"""Visualize demo Case02 problem definition.

Two separate publication figures:
  case02_response_family.svg  - simulator response family + truth
  case02_mismatch.svg         - deterministic L2 mismatch
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

CASE_DIR = Path(__file__).resolve().parent
if str(CASE_DIR) not in sys.path:
    sys.path.insert(0, str(CASE_DIR))

from problem_definition import (  # noqa: E402
    CASE02,
    deterministic_l2_mismatch,
    eta_simulator,
    eta_truth,
    make_observation_points,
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


def _local_minima(theta_grid: torch.Tensor, mismatch: torch.Tensor) -> list[tuple[float, float]]:
    theta = _np(theta_grid)
    y = _np(mismatch)
    minima: list[tuple[float, float]] = []
    for i in range(1, len(y) - 1):
        if y[i] < y[i - 1] and y[i] < y[i + 1]:
            minima.append((float(theta[i]), float(y[i])))
    return minima


def main() -> None:
    out_dir = CASE_DIR / "outputs" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    dtype = torch.float64
    x = torch.linspace(0.0, 1.0, 700, dtype=dtype).reshape(-1, 1)
    theta_family = torch.linspace(
        CASE02.theta_bounds[0],
        CASE02.theta_bounds[1],
        17,
        dtype=dtype,
    )
    theta_grid = torch.linspace(
        CASE02.theta_bounds[0],
        CASE02.theta_bounds[1],
        2401,
        dtype=dtype,
    )
    mismatch = deterministic_l2_mismatch(theta_grid, n_grid=2401)
    minima = _local_minima(theta_grid, mismatch)

    obs_x = make_observation_points(CASE02.n_observations, dtype=dtype)
    obs_y = eta_truth(obs_x)

    cmap = plt.get_cmap("Blues")
    norm = plt.Normalize(CASE02.theta_bounds[0], CASE02.theta_bounds[1])

    fig1, ax_fam = plt.subplots(figsize=(3.35, 2.6))
    fig1.subplots_adjust(left=0.13, right=0.82, bottom=0.15, top=0.97)

    for theta in theta_family:
        y_sim = eta_simulator(pack_x_theta(x, torch.full_like(x, float(theta))))
        ax_fam.plot(
            _np(x),
            _np(y_sim),
            color=cmap(0.18 + 0.74 * norm(float(theta))),
            linewidth=0.95,
            alpha=0.58,
        )
    ax_fam.plot(
        _np(x),
        _np(eta_truth(x)),
        color="black",
        linewidth=1.75,
    )
    ax_fam.scatter(
        _np(obs_x),
        _np(obs_y),
        s=14,
        facecolors="white",
        edgecolors="black",
        linewidths=0.55,
        zorder=5,
    )
    ax_fam.set_xlabel(r"$x$")
    ax_fam.set_ylabel(r"$y$")
    ax_fam.set_xlim(0.0, 1.0)
    ax_fam.tick_params(axis="both", labelsize=9.2, width=0.75, length=3.2)
    ax_fam.grid(True, color="#dedede", linewidth=0.5, alpha=0.8)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig1.colorbar(sm, ax=ax_fam, fraction=0.046, pad=0.025)
    cbar.set_label(r"$\theta$")
    cbar.ax.tick_params(labelsize=9.0, width=0.75, length=3.0)

    path1 = out_dir / "case02_response_family.svg"
    fig1.savefig(path1, bbox_inches="tight")
    plt.close(fig1)
    print(f"saved: {path1}")

    fig2, ax_mis = plt.subplots(figsize=(3.35, 2.6))
    fig2.subplots_adjust(left=0.16, right=0.97, bottom=0.15, top=0.97)

    ax_mis.plot(
        _np(theta_grid),
        _np(mismatch),
        color="black",
        linestyle="--",
        linewidth=1.35,
    )
    for theta_min, value_min in minima:
        ax_mis.scatter([theta_min], [value_min], s=18, color="#c44e52", zorder=5)
        ax_mis.text(
            theta_min,
            value_min + 0.004,
            rf"$\theta={theta_min:.3f}$",
            ha="center",
            va="bottom",
            fontsize=9.0,
        )
    ax_mis.set_xlabel(r"$\theta$")
    ax_mis.set_ylabel(r"$\int_0^1\{y(x)-f(x,\theta)\}^2\,dx$")
    ax_mis.set_xlim(*CASE02.theta_bounds)
    ax_mis.tick_params(axis="both", labelsize=9.2, width=0.75, length=3.2)
    ax_mis.grid(True, color="#dedede", linewidth=0.5, alpha=0.8)

    path2 = out_dir / "case02_mismatch.svg"
    fig2.savefig(path2, bbox_inches="tight")
    plt.close(fig2)
    print(f"saved: {path2}")

    print("local minima:")
    for theta_min, value_min in minima:
        print(f"  theta={theta_min:.6f}, L2={value_min:.8f}")


if __name__ == "__main__":
    main()
