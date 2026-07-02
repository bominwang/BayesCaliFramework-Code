# -*- coding: utf-8 -*-
"""Plot Case03 x-slice averaged Jacobian uncertainty surfaces for different training sizes."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.ticker import MaxNLocator

CASE_DIR = Path(__file__).resolve().parent
ROOT = CASE_DIR.parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(CASE_DIR) not in sys.path:
    sys.path.insert(0, str(CASE_DIR))

from plot_case03_summary import _sliced_jacobian_surface, _train_emulator  # noqa: E402
from problem_definition import CASE03, make_field_sobol_design, least_squares_pseudo_true, make_uniform_grid  # noqa: E402

plt.rcParams.update(
    {
        "font.family": "Arial",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "mathtext.fontset": "stix",
        "svg.fonttype": "none",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "axes.unicode_minus": False,
        "font.size": 7.0,
        "axes.labelsize": 7.5,
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.8,
    }
)

OUT_DIR = CASE_DIR / "outputs" / "figures"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-sim-values", type=int, nargs="+", default=[16, 32, 64, 128])
    parser.add_argument("--seed", type=int, default=20260520)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--kernel", type=str, default="rbf", choices=["rbf", "matern"])
    parser.add_argument("--grid-size", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--clip-percent", type=float, default=12.0)
    parser.add_argument("--adam-steps", type=int, default=120)
    parser.add_argument("--emulator-nugget", type=float, default=CASE03.emulator_nugget)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if str(args.device).startswith("cuda") and not torch.cuda.is_available():
        print("[case03] CUDA requested but unavailable, falling back to CPU.")
        args.device = "cpu"
    device = torch.device(args.device)
    n_values = [int(value) for value in args.n_sim_values]
    if len(n_values) < 2:
        raise ValueError("provide at least two n_sim values")

    pseudo_theta = least_squares_pseudo_true()
    x_sim = make_field_sobol_design(
        int(max(n_values)),
        theta_bounds=CASE03.theta_bounds,
        seed=int(args.seed),
        dtype=torch.float64,
        device=device,
    )

    v0_grid = np.linspace(CASE03.theta_bounds[0][0], CASE03.theta_bounds[0][1], int(args.grid_size))
    g_grid = np.linspace(CASE03.theta_bounds[1][0], CASE03.theta_bounds[1][1], int(args.grid_size))
    x_slices = make_uniform_grid(10, include_boundary=False, dtype=torch.float64, device=device).detach().cpu().numpy().reshape(-1)

    surfaces: list[tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]] = []
    for n_sim in n_values:
        print(f"[case03 x-slice jacobian] train n_sim={n_sim} on {device}")
        emulator, _ = _train_emulator(
            n_sim=int(n_sim),
            seed=int(args.seed),
            device=device,
            kernel=args.kernel,
            adam_steps=int(args.adam_steps),
            deterministic_noise=float(args.emulator_nugget),
        )
        surface = _sliced_jacobian_surface(
            emulator,
            v0_grid=v0_grid,
            g_grid=g_grid,
            x_slices=x_slices,
            batch_size=int(args.batch_size),
        )
        metrics = {
            "mean": float(np.mean(surface)),
            "max": float(np.max(surface)),
        }
        surfaces.append((v0_grid, g_grid, surface, metrics))
        print(f"  mean={metrics['mean']:.3e}% max={metrics['max']:.3e}%")

    all_values = np.concatenate([item[2].reshape(-1) for item in surfaces])
    upper = max(float(np.nanmax(all_values)), 1e-10)
    levels = np.linspace(0.0, upper, 42)

    fig_width = max(6.8, 2.25 * len(n_values) + 0.55)
    fig = plt.figure(figsize=(fig_width, 3.35))
    grid = fig.add_gridspec(2, len(n_values), height_ratios=[0.075, 1.0], hspace=0.28, wspace=0.12)
    axes = [fig.add_subplot(grid[1, i]) for i in range(len(n_values))]
    contour = None
    for idx, (ax, n_sim, item) in enumerate(zip(axes, n_values, surfaces)):
        v0_grid_i, g_grid_i, surface, _ = item
        contour = ax.contourf(
            v0_grid_i,
            g_grid_i,
            np.clip(surface, levels[0], levels[-1]),
            levels=levels,
            cmap="magma",
            extend="max",
        )
        train = x_sim[: int(n_sim)].detach().cpu().numpy()
        ax.scatter(train[:, 1], train[:, 2], s=10, facecolors="white", edgecolors="black", linewidths=0.45)
        ax.scatter([float(pseudo_theta[0])], [float(pseudo_theta[1])], s=40, marker="X", color="#000000", linewidths=0.0, zorder=5)
        ax.set_box_aspect(1)
        ax.set_xlabel(r"$\theta_1$")
        ax.set_xlim(*CASE03.theta_bounds[0])
        ax.set_ylim(*CASE03.theta_bounds[1])
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        if idx == 0:
            ax.set_ylabel(r"$\theta_2$")
        else:
            ax.tick_params(labelleft=False)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))

    if contour is not None:
        cax = fig.add_subplot(grid[0, :])
        cbar = fig.colorbar(contour, cax=cax, orientation="horizontal")
        cbar.locator = MaxNLocator(nbins=5)
        cbar.update_ticks()
        cbar.ax.xaxis.set_ticks_position("top")
        cbar.ax.xaxis.set_label_position("top")
        cbar.set_label("mean tangent s.d. (% of max true tangent), avg over 10 x-slices", labelpad=4)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "_".join(str(value) for value in n_values)
    path = OUT_DIR / f"case03_jacobian_uncertainty_surface_nsim_{suffix}.svg"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {path}")


if __name__ == "__main__":
    main()
