# -*- coding: utf-8 -*-
"""Plot Case04 theta-averaged emulator mean error maps over the spatial domain."""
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

from case04_run_utils import (  # noqa: E402
    DEFAULT_FIELD_DOE_DIR,
    DEFAULT_TRAINING_SIZES,
    load_field_training_set,
    resolve_device,
    train_field_emulator,
)
from problem_definition import (  # noqa: E402
    CASE04,
    DEFAULT_DT,
    DEFAULT_GRID_SIZE,
    DEFAULT_N_STEPS,
    THETA_BOUNDS,
    gray_scott_solve,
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


def _theta_sobol_design(n: int, *, seed: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    if int(n) <= 0:
        raise ValueError("n must be positive")
    engine = torch.quasirandom.SobolEngine(4, scramble=True, seed=int(seed))
    unit = engine.draw(int(n)).to(dtype=dtype, device=device)
    bounds = torch.as_tensor(THETA_BOUNDS, dtype=dtype, device=device)
    return bounds[:, 0] + (bounds[:, 1] - bounds[:, 0]) * unit


def _spatial_shape(field_points: torch.Tensor) -> tuple[np.ndarray, np.ndarray, int]:
    points = field_points.detach().cpu().numpy()
    x1_values = np.unique(np.round(points[:, 0], 14))
    x2_values = np.unique(np.round(points[:, 1], 14))
    if x1_values.size * x2_values.size != points.shape[0] or x1_values.size != x2_values.size:
        raise ValueError("field_points must be a square tensor-product spatial grid")
    return x1_values, x2_values, int(x1_values.size)


def _projected_spatial_samples(
    x1_grid: np.ndarray,
    x2_grid: np.ndarray,
    *,
    stride: int,
) -> tuple[np.ndarray, np.ndarray]:
    stride = max(1, int(stride))
    sample_x1 = x1_grid[::stride]
    sample_x2 = x2_grid[::stride]
    xx, yy = np.meshgrid(sample_x1, sample_x2, indexing="xy")
    return xx.reshape(-1), yy.reshape(-1)


def _emulator_error_map(
    emulator,
    *,
    theta_eval: torch.Tensor,
    field_points: torch.Tensor,
    n_grid: int,
    n_steps: int,
    dt: float,
    theta_batch_size: int,
) -> tuple[np.ndarray, dict[str, float]]:
    field_dim = int(field_points.shape[0])
    accumulated = np.zeros(field_dim, dtype=float)
    raw_errors: list[np.ndarray] = []
    response_scale = 0.0

    for start in range(0, int(theta_eval.shape[0]), int(theta_batch_size)):
        stop = min(start + int(theta_batch_size), int(theta_eval.shape[0]))
        theta_batch = theta_eval[start:stop]
        pred = emulator.mean(theta_batch).detach().cpu().numpy().reshape(theta_batch.shape[0], field_dim)
        true = (
            gray_scott_solve(
                theta_batch,
                physical=False,
                n_grid=int(n_grid),
                n_steps=int(n_steps),
                dt=float(dt),
                dtype=theta_batch.dtype,
                device=theta_batch.device,
            )
            .detach()
            .cpu()
            .numpy()
            .reshape(theta_batch.shape[0], field_dim)
        )
        abs_error = np.abs(pred - true)
        accumulated += np.sum(abs_error, axis=0)
        raw_errors.append(abs_error.reshape(-1))
        response_scale = max(response_scale, float(np.max(np.abs(true))))

    response_scale = max(response_scale, 1e-12)
    mean_percent = 100.0 * accumulated / float(theta_eval.shape[0]) / response_scale
    stacked_abs = np.concatenate(raw_errors, axis=0)
    metrics = {
        "mean_normalized_abs_error_percent": float(np.mean(mean_percent)),
        "max_normalized_abs_error_percent": float(np.max(mean_percent)),
        "rmse": float(np.sqrt(np.mean(stacked_abs**2))),
        "max_abs_error": float(np.max(stacked_abs)),
        "response_scale": float(response_scale),
    }
    return mean_percent, metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-sim-values", type=int, nargs="+", default=list(DEFAULT_TRAINING_SIZES))
    parser.add_argument("--doe-seed", type=int, default=2026061401)
    parser.add_argument("--theta-samples", type=int, default=32)
    parser.add_argument("--theta-seed", type=int, default=20260620)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--cuda-memory-fraction", type=float, default=0.8)
    parser.add_argument("--kernel", type=str, default="matern", choices=["rbf", "matern"])
    parser.add_argument("--matern-nu", type=float, default=2.5)
    parser.add_argument("--gp-adam-steps", type=int, default=260)
    parser.add_argument("--gp-adam-lr", type=float, default=0.03)
    parser.add_argument("--pca-energy-threshold", type=float, default=0.999)
    parser.add_argument("--pca-components", type=int, default=None)
    parser.add_argument("--no-standardize-field", action="store_true")
    parser.add_argument("--theta-batch-size", type=int, default=4)
    parser.add_argument("--clip-percent", type=float, default=6.0)
    parser.add_argument("--sample-grid-stride", type=int, default=4)
    parser.add_argument("--emulator-nugget", type=float, default=CASE04.emulator_nugget)
    parser.add_argument("--doe-dir", type=Path, default=DEFAULT_FIELD_DOE_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = resolve_device(str(args.device), cuda_memory_fraction=float(args.cuda_memory_fraction))
    n_values = [int(value) for value in args.n_sim_values]
    if len(n_values) < 2:
        raise ValueError("provide at least two n_sim values")

    theta_eval = _theta_sobol_design(
        int(args.theta_samples),
        seed=int(args.theta_seed),
        dtype=torch.float64,
        device=device,
    )
    observation_points = (
        make_observation_points(CASE04.n_observations, dtype=torch.float64, device=device)
        .detach()
        .cpu()
        .numpy()
    )

    maps: list[tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float], tuple[np.ndarray, np.ndarray]]] = []
    for n_sim in n_values:
        print(f"[case04 emulator error] train n_sim={n_sim} on {device}")
        field_data = load_field_training_set(
            doe_dir=Path(args.doe_dir),
            seed=int(args.doe_seed),
            n_sim=int(n_sim),
            dtype=torch.float64,
            device=device,
        )
        emulator = train_field_emulator(
            theta_train=field_data["theta_train"],
            field_train=field_data["field_train"],
            field_points=field_data["field_points"],
            kernel=str(args.kernel),
            matern_nu=float(args.matern_nu),
            adam_steps=int(args.gp_adam_steps),
            adam_lr=float(args.gp_adam_lr),
            emulator_nugget=float(args.emulator_nugget),
            energy_threshold=float(args.pca_energy_threshold),
            n_components=args.pca_components,
            standardize_field=not bool(args.no_standardize_field),
            dtype=torch.float64,
            device=device,
            verbose=False,
        )
        x1_grid, x2_grid, grid_size = _spatial_shape(field_data["field_points"])
        error_values, metrics = _emulator_error_map(
            emulator,
            theta_eval=theta_eval,
            field_points=field_data["field_points"],
            n_grid=int(field_data.get("grid_size", DEFAULT_GRID_SIZE)),
            n_steps=int(field_data.get("n_steps", DEFAULT_N_STEPS)),
            dt=float(field_data.get("dt", DEFAULT_DT)),
            theta_batch_size=int(args.theta_batch_size),
        )
        sample_xy = _projected_spatial_samples(x1_grid, x2_grid, stride=int(args.sample_grid_stride))
        maps.append((x1_grid, x2_grid, error_values.reshape(grid_size, grid_size), metrics, sample_xy))
        print(
            f"  mean={metrics['mean_normalized_abs_error_percent']:.3e}% "
            f"max={metrics['max_normalized_abs_error_percent']:.3e}%"
        )

    upper = min(max(float(max(np.nanmax(item[2]) for item in maps)), 1e-10), float(args.clip_percent))
    levels = np.linspace(0.0, upper, 42)

    fig_width = max(6.8, 2.25 * len(n_values) + 0.55)
    fig = plt.figure(figsize=(fig_width, 3.25))
    grid = fig.add_gridspec(2, len(n_values), height_ratios=[0.080, 1.0], hspace=0.005, wspace=0.12)
    axes = [fig.add_subplot(grid[1, i]) for i in range(len(n_values))]
    contour = None
    letters = "abcdefghijklmnopqrstuvwxyz"
    for idx, (ax, n_sim, item) in enumerate(zip(axes, n_values, maps)):
        x1_grid, x2_grid, error_map, _, sample_xy = item
        contour = ax.contourf(
            x1_grid,
            x2_grid,
            np.clip(error_map, levels[0], levels[-1]),
            levels=levels,
            cmap="coolwarm",
            extend="max",
        )
        ax.scatter(
            sample_xy[0],
            sample_xy[1],
            s=2.2,
            facecolors="white",
            edgecolors="black",
            linewidths=0.12,
            alpha=0.65,
            zorder=5,
        )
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
        ax.set_box_aspect(1)
        ax.set_xlabel(fr"$x_1$" + "\n" + fr"({letters[idx]}) $m={int(n_sim)}$")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.tick_params(axis="both", labelsize=9.2, width=0.75, length=3.2)
        if idx == 0:
            ax.set_ylabel(r"$x_2$")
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
    path = OUT_DIR / f"case04_emulator_error_map_nsim_{suffix}.svg"
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=260, bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {path}")


if __name__ == "__main__":
    main()
