# -*- coding: utf-8 -*-
"""Plot demo Case03 emulator Jacobian uncertainty slices."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

CASE_DIR = Path(__file__).resolve().parent
ROOT = CASE_DIR.parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(CASE_DIR) not in sys.path:
    sys.path.insert(0, str(CASE_DIR))

from BayesCaliFramework.Simulator.gp_model import GPModelConfig  # noqa: E402
from BayesCaliFramework.Simulator.gp_training import ScalarEmulator, ScalarEmulatorConfig  # noqa: E402
from problem_definition import CASE03, eta_simulator, least_squares_pseudo_true, make_field_sobol_design, make_uniform_grid  # noqa: E402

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
    }
)

OUT_DIR = CASE_DIR / "outputs" / "figures"


def _generate_training_data(*, n_sim: int, seed: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    x_sim = make_field_sobol_design(
        int(n_sim),
        theta_bounds=CASE03.theta_bounds,
        seed=int(seed),
        dtype=torch.float64,
        device=device,
    )
    y_sim = eta_simulator(x_sim).reshape(-1, 1)
    return x_sim, y_sim


def _train_emulator(
    x_sim: torch.Tensor,
    y_sim: torch.Tensor,
    *,
    n_sim: int,
    device: torch.device,
    kernel: str,
    adam_steps: int,
    deterministic_noise: float,
) -> ScalarEmulator:
    gp_config = GPModelConfig(
        kernel=kernel,  # type: ignore[arg-type]
        matern_nu=2.5,
        use_ard=True,
        learn_noise=False,
        deterministic_noise=float(deterministic_noise),
        normalize_inputs=True,
        standardize_outputs=True,
        adam_steps=int(adam_steps),
    )
    return ScalarEmulator(
        ScalarEmulatorConfig(
            gp_config=gp_config,
            dtype=torch.float64,
            device=device,
            verbose=False,
        )
    ).fit(
        x_sim[: int(n_sim), 0:1],
        x_sim[: int(n_sim), 1:3],
        y_sim[: int(n_sim)],
    )


def _jacobian_norm_std_batched(emulator: ScalarEmulator, packed: np.ndarray, *, batch_size: int) -> np.ndarray:
    chunks: list[np.ndarray] = []
    dim_theta = 2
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
        variance_by_dim = diag.reshape(batch.shape[0], dim_theta).clamp_min(0.0)
        norm_std = torch.sqrt(torch.sum(variance_by_dim, dim=1))
        chunks.append(norm_std.detach().cpu().numpy().reshape(-1))
    return np.concatenate(chunks, axis=0)


def _x_averaged_uncertainty_surface(
    emulator: ScalarEmulator,
    *,
    theta1_grid: np.ndarray,
    theta2_grid: np.ndarray,
    x_slices: np.ndarray,
    grid_size: int,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    del grid_size
    theta1_mesh, theta2_mesh = np.meshgrid(theta1_grid, theta2_grid, indexing="xy")
    theta_points = np.column_stack([theta1_mesh.reshape(-1), theta2_mesh.reshape(-1)])
    surface = np.zeros((theta2_grid.size, theta1_grid.size), dtype=float)
    raw_std: list[np.ndarray] = []
    true_norms: list[np.ndarray] = []
    all_packed = np.vstack(
        [np.column_stack([np.full(theta_points.shape[0], float(x_value)), theta_points]) for x_value in x_slices]
    )
    all_packed_t = torch.as_tensor(all_packed.copy(), dtype=torch.float64, device=emulator.device)
    all_packed_t.requires_grad_(True)
    all_y = eta_simulator(all_packed_t).reshape(-1)
    all_grads = torch.autograd.grad(all_y.sum(), all_packed_t, create_graph=False)[0][:, 1:3]
    global_scale = max(float(torch.linalg.norm(all_grads, dim=1).max().detach().cpu().item()), 1e-12)

    for x_value in x_slices:
        packed = np.column_stack([np.full(theta_points.shape[0], float(x_value)), theta_points])
        jac_std = _jacobian_norm_std_batched(emulator, packed, batch_size=batch_size)

        packed_t = torch.as_tensor(packed.copy(), dtype=torch.float64, device=emulator.device)
        packed_t.requires_grad_(True)
        y = eta_simulator(packed_t).reshape(-1)
        grads = torch.autograd.grad(y.sum(), packed_t, create_graph=False)[0][:, 1:3]
        true_norm = torch.linalg.norm(grads, dim=1).detach().cpu().numpy().reshape(-1)

        surface += (100.0 * jac_std / global_scale).reshape(theta2_grid.size, theta1_grid.size)
        raw_std.append(jac_std)
        true_norms.append(true_norm)

    norm_std_percent = surface / float(x_slices.size)
    stacked_std = np.concatenate(raw_std, axis=0)
    metrics = {
        "mean_normalized_jacobian_std_percent": float(np.mean(norm_std_percent)),
        "max_normalized_jacobian_std_percent": float(np.max(norm_std_percent)),
        "mean_jacobian_norm_std": float(np.mean(stacked_std)),
        "max_jacobian_norm_std": float(np.max(stacked_std)),
        "max_true_tangent_norm": float(np.max(np.concatenate(true_norms, axis=0))),
    }
    return theta1_grid, theta2_grid, norm_std_percent, metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-sim-values", type=int, nargs="+", default=[16, 32, 64, 128])
    parser.add_argument("--seed", type=int, default=20260520)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--kernel", type=str, default="rbf", choices=["rbf", "matern"])
    parser.add_argument("--grid-size", type=int, default=32)
    parser.add_argument("--jacobian-batch-size", type=int, default=512)
    parser.add_argument("--clip-percent", type=float, default=35.0)
    parser.add_argument("--adam-steps", type=int, default=180)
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
    theta1_grid = np.linspace(CASE03.theta_bounds[0][0], CASE03.theta_bounds[0][1], int(args.grid_size))
    theta2_grid = np.linspace(CASE03.theta_bounds[1][0], CASE03.theta_bounds[1][1], int(args.grid_size))
    x_slices = make_uniform_grid(10, include_boundary=False, dtype=torch.float64, device=device).detach().cpu().numpy().reshape(-1)

    maps: list[tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]] = []
    training_designs: list[np.ndarray] = []
    for n_sim in n_values:
        print(f"[case03 jacobian uncertainty] train n_sim={n_sim} on {device}")
        x_sim, y_sim = _generate_training_data(n_sim=n_sim, seed=int(args.seed) + 10 * int(n_sim), device=device)
        training_designs.append(x_sim.detach().cpu().numpy())
        emulator = _train_emulator(
            x_sim,
            y_sim,
            n_sim=n_sim,
            device=device,
            kernel=args.kernel,
            adam_steps=int(args.adam_steps),
            deterministic_noise=float(args.emulator_nugget),
        )
        jac_surface = _x_averaged_uncertainty_surface(
            emulator,
            theta1_grid=theta1_grid,
            theta2_grid=theta2_grid,
            x_slices=x_slices,
            grid_size=int(args.grid_size),
            batch_size=int(args.jacobian_batch_size),
        )
        maps.append(jac_surface)
        metrics = jac_surface[3]
        print(
            f"  mean={metrics['mean_normalized_jacobian_std_percent']:.3e}% "
            f"max={metrics['max_normalized_jacobian_std_percent']:.3e}%"
        )

    upper = min(max(float(max(np.nanmax(item[2]) for item in maps)), 1e-10), float(args.clip_percent))
    levels = np.linspace(0.0, upper, 42)
    fig_width = max(6.8, 2.25 * len(n_values) + 0.55)
    fig = plt.figure(figsize=(fig_width, 3.25))
    grid = fig.add_gridspec(2, len(n_values), height_ratios=[0.080, 1.0], hspace=0.005, wspace=0.12)
    axes = [fig.add_subplot(grid[1, i]) for i in range(len(n_values))]
    contour = None
    letters = "abcdefghijklmnopqrstuvwxyz"
    for idx, (ax, n_sim, item, train) in enumerate(zip(axes, n_values, maps, training_designs)):
        theta1_grid_i, theta2_grid_i, uncertainty_map, _ = item
        contour = ax.contourf(
            theta1_grid_i,
            theta2_grid_i,
            np.clip(uncertainty_map, levels[0], levels[-1]),
            levels=levels,
            cmap="magma",
            extend="max",
        )
        ax.scatter(train[:, 1], train[:, 2], s=10, facecolors="white", edgecolors="black", linewidths=0.45)
        ax.scatter([float(pseudo_theta[0])], [float(pseudo_theta[1])], s=40, marker="X", color="#000000", linewidths=0.0, zorder=5)
        ax.set_box_aspect(1)
        ax.set_xlabel(fr"$\theta_1$" + "\n" + fr"({letters[idx]}) $m={int(n_sim)}$")
        ax.set_xlim(*CASE03.theta_bounds[0])
        ax.set_ylim(*CASE03.theta_bounds[1])
        ax.tick_params(axis="both", labelsize=9.2, width=0.75, length=3.2)
        if idx == 0:
            ax.set_ylabel(r"$\theta_2$")
        else:
            ax.tick_params(labelleft=False)

    if contour is not None:
        cax = fig.add_subplot(grid[0, :])
        cbar = fig.colorbar(contour, cax=cax, orientation="horizontal")
        cbar.set_ticks(np.linspace(0.0, upper, 5))
        cbar.ax.xaxis.set_ticks_position("top")
        cbar.ax.xaxis.set_label_position("top")
        cbar.ax.tick_params(labelsize=9.0, width=0.75, length=3.0, pad=2.0)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "_".join(str(value) for value in n_values)
    path = OUT_DIR / f"case03_jacobian_uncertainty_map_nsim_{suffix}.svg"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {path}")


if __name__ == "__main__":
    main()
