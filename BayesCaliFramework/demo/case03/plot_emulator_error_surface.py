# -*- coding: utf-8 -*-
"""Plot Case03 x-slice averaged emulator Jacobian uncertainty maps."""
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

from plot_case03_summary import _train_emulator  # noqa: E402
from problem_definition import CASE03, deta_dtheta_simulator, make_field_sobol_design, least_squares_pseudo_true, make_uniform_grid  # noqa: E402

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


def _jacobian_uncertainty_surface(
    emulator,
    *,
    theta1_grid: np.ndarray,
    theta2_grid: np.ndarray,
    x_slices: np.ndarray,
    batch_size: int,
) -> np.ndarray:
    theta1_mesh, theta2_mesh = np.meshgrid(theta1_grid, theta2_grid, indexing="xy")
    theta_points = np.column_stack([theta1_mesh.reshape(-1), theta2_mesh.reshape(-1)])
    all_packed = np.vstack(
        [np.column_stack([np.full(theta_points.shape[0], float(x_value)), theta_points]) for x_value in x_slices]
    )
    true_tangent = deta_dtheta_simulator(torch.as_tensor(all_packed, dtype=torch.float64, device=emulator.device))
    true_scale = max(float(torch.linalg.norm(true_tangent, dim=-1).max().detach().cpu().item()), 1e-12)

    surface = np.zeros((theta2_grid.size, theta1_grid.size), dtype=float)
    for x_value in x_slices:
        packed = np.column_stack([np.full(theta_points.shape[0], float(x_value)), theta_points])
        values = np.empty(theta_points.shape[0], dtype=float)
        for start in range(0, packed.shape[0], int(batch_size)):
            stop = min(start + int(batch_size), packed.shape[0])
            batch = packed[start:stop]
            x = torch.as_tensor(batch[:, :1].copy(), dtype=torch.float64, device=emulator.device)
            theta = torch.as_tensor(batch[:, 1:].copy(), dtype=torch.float64, device=emulator.device)
            posterior = emulator.geometry_posterior(
                x,
                theta,
                jacobian_x=x,
                jacobian_theta=theta,
                include_value_noise=False,
            )
            diag = torch.diagonal(posterior.jacobian_covariance, dim1=-2, dim2=-1)
            variance_by_dim = diag.reshape(batch.shape[0], 2).clamp_min(0.0)
            norm_std = torch.sqrt(torch.sum(variance_by_dim, dim=1))
            values[start:stop] = norm_std.detach().cpu().numpy()
        surface += 100.0 * values.reshape(theta2_grid.size, theta1_grid.size) / true_scale
    return surface / float(x_slices.size)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-sim-values", type=int, nargs="+", default=[16, 32, 64, 128])
    parser.add_argument("--seed", type=int, default=20260520)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--kernel", type=str, default="rbf", choices=["rbf", "matern"])
    parser.add_argument("--grid-size", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--clip-percent", type=float, default=30.0)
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
        print(f"[case03 jacobian uncertainty] train n_sim={n_sim} on {device}")
        emulator, _ = _train_emulator(
            n_sim=int(n_sim),
            seed=int(args.seed),
            device=device,
            kernel=args.kernel,
            adam_steps=int(args.adam_steps),
            deterministic_noise=float(args.emulator_nugget),
        )
        surface = _jacobian_uncertainty_surface(
            emulator,
            theta1_grid=v0_grid,
            theta2_grid=g_grid,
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
    upper = min(max(float(np.nanmax(all_values)), 1e-10), float(args.clip_percent))
    levels = np.linspace(0.0, upper, 42)

    fig_width = max(6.8, 2.25 * len(n_values) + 0.55)
    fig = plt.figure(figsize=(fig_width, 3.35))
    grid = fig.add_gridspec(2, len(n_values), height_ratios=[0.075, 1.0], hspace=0.28, wspace=0.12)
    axes = [fig.add_subplot(grid[1, i]) for i in range(len(n_values))]
    contour = None
    letters = "abcdefghijklmnopqrstuvwxyz"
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
        ax.set_xlabel(fr"$\theta_1$" + "\n" + fr"({letters[idx]}) $n_{{sim}}={int(n_sim)}$")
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

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "_".join(str(value) for value in n_values)
    path = OUT_DIR / f"case03_jacobian_uncertainty_map_nsim_{suffix}.svg"
    legacy_path = OUT_DIR / f"case03_emulator_error_surface_nsim_{suffix}.svg"
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(legacy_path, bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {path}")
    print(f"saved: {legacy_path}")


if __name__ == "__main__":
    main()
