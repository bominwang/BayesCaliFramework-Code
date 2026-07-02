# -*- coding: utf-8 -*-
"""Plot Case02 emulator Jacobian uncertainty maps."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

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
from problem_definition import (  # noqa: E402
    CASE02,
    deta_dtheta_simulator,
    eta_simulator,
    make_field_sobol_design,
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
REFERENCE_THETA_VALUES = (1.0, 2.0)


def _jsonable(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return _jsonable(value.detach().cpu().numpy())
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def _generate_nested_training_data(
    *,
    n_max: int,
    seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Deterministic simulator: no artificial simulator-output noise.
    X_sim = make_field_sobol_design(
        int(n_max),
        theta_bounds=CASE02.theta_bounds,
        seed=int(seed),
        dtype=torch.float64,
        device=device,
    )
    y_sim = eta_simulator(X_sim).reshape(-1, 1)
    return X_sim, y_sim


def _train_emulator(
    X_sim: torch.Tensor,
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
        X_sim[: int(n_sim), 0:1],
        X_sim[: int(n_sim), 1:2],
        y_sim[: int(n_sim)],
    )


def _jacobian_std_batched(
    emulator: ScalarEmulator,
    x_theta: np.ndarray,
    *,
    batch_size: int,
) -> np.ndarray:
    std_chunks: list[np.ndarray] = []
    for start in range(0, x_theta.shape[0], int(batch_size)):
        stop = min(start + int(batch_size), x_theta.shape[0])
        batch = x_theta[start:stop]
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
        std_chunks.append(torch.sqrt(diag.clamp_min(0.0)).detach().cpu().numpy().reshape(-1))
    return np.concatenate(std_chunks, axis=0)


def _build_jacobian_uncertainty_map(
    emulator: ScalarEmulator,
    *,
    grid_size: int,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    x_values = np.linspace(0.0, 1.0, int(grid_size))
    theta_values = np.linspace(CASE02.theta_bounds[0], CASE02.theta_bounds[1], int(grid_size))
    xx, tt = np.meshgrid(x_values, theta_values, indexing="xy")
    eval_x_theta = np.column_stack([xx.reshape(-1), tt.reshape(-1)])

    eval_tensor = torch.as_tensor(eval_x_theta.copy(), dtype=torch.float64, device=emulator.device)
    true_jacobian = deta_dtheta_simulator(eval_tensor).detach().cpu().numpy().reshape(-1)
    jacobian_std = _jacobian_std_batched(emulator, eval_x_theta, batch_size=batch_size)

    scale = max(float(np.max(np.abs(true_jacobian))), 1e-12)
    normalized_std_percent = 100.0 * jacobian_std / scale
    uncertainty_map = normalized_std_percent.reshape(xx.shape)
    metrics = {
        "max_jacobian_std": float(np.max(jacobian_std)),
        "mean_jacobian_std": float(np.mean(jacobian_std)),
        "max_normalized_jacobian_std_percent": float(np.max(normalized_std_percent)),
        "mean_normalized_jacobian_std_percent": float(np.mean(normalized_std_percent)),
        "global_true_jacobian_scale": float(scale),
    }
    return xx, tt, uncertainty_map, metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-sim-values", type=int, nargs="+", default=[16, 32, 64, 128])
    parser.add_argument("--seed", type=int, default=20260516)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--kernel", type=str, default="matern", choices=["rbf", "matern"])
    parser.add_argument("--grid-size", type=int, default=100)
    parser.add_argument("--jacobian-batch-size", type=int, default=192)
    parser.add_argument("--clip-percent", type=float, default=30.0)
    parser.add_argument("--adam-steps", type=int, default=300)
    parser.add_argument("--emulator-nugget", type=float, default=CASE02.emulator_nugget)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    device = torch.device(args.device)
    n_values = [int(v) for v in args.n_sim_values]
    if len(n_values) != 4:
        raise ValueError("This case02 diagnostic expects exactly four n_sim values.")

    X_sim, y_sim = _generate_nested_training_data(
        n_max=max(n_values),
        seed=int(args.seed),
        device=device,
    )

    maps: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    results: list[dict[str, Any]] = []
    for n_sim in n_values:
        print(f"[Case02 Jacobian GP] training nested Sobol n_sim={n_sim} on {device}")
        emulator = _train_emulator(
            X_sim,
            y_sim,
            n_sim=n_sim,
            device=device,
            kernel=args.kernel,
            adam_steps=int(args.adam_steps),
            deterministic_noise=float(args.emulator_nugget),
        )
        xx, tt, uncertainty_map, metrics = _build_jacobian_uncertainty_map(
            emulator,
            grid_size=int(args.grid_size),
            batch_size=int(args.jacobian_batch_size),
        )
        maps.append((xx, tt, uncertainty_map))
        result = {
            "n_sim": int(n_sim),
            "seed": int(args.seed),
            "design": "nested_scrambled_sobol_prefix",
            "kernel": args.kernel,
            "grid_size": int(args.grid_size),
            "emulator_nugget": float(args.emulator_nugget),
            **metrics,
        }
        results.append(result)
        print(
            f"  mean_norm_jac_std={metrics['mean_normalized_jacobian_std_percent']:.4e}%, "
            f"max_norm_jac_std={metrics['max_normalized_jacobian_std_percent']:.4e}%"
        )

    upper_level = min(
        max(float(max(np.nanmax(m[2]) for m in maps)), 1e-10),
        float(args.clip_percent),
    )
    levels = np.linspace(0.0, upper_level, 42)

    fig_width = max(6.8, 2.25 * len(n_values) + 0.55)
    fig = plt.figure(figsize=(fig_width, 3.25))
    grid = fig.add_gridspec(2, len(n_values), height_ratios=[0.080, 1.0], hspace=0.005, wspace=0.12)
    axes = [fig.add_subplot(grid[1, i]) for i in range(len(n_values))]
    contour = None
    letters = "abcdefghijklmnopqrstuvwxyz"
    theta_ticks = [CASE02.theta_bounds[0], 1.0, 2.0, CASE02.theta_bounds[1]]
    for idx, (ax, n_sim, item) in enumerate(zip(axes, n_values, maps)):
        xx, tt, uncertainty_map = item
        contour = ax.contourf(
            xx,
            tt,
            np.clip(uncertainty_map, levels[0], levels[-1]),
            levels=levels,
            cmap="magma",
            extend="max",
        )
        for theta_ref in REFERENCE_THETA_VALUES:
            ax.axhline(
                float(theta_ref),
                color="white",
                linestyle=(0, (2.4, 1.6)),
                linewidth=1.15,
                alpha=1.0,
                zorder=4,
            )
        train = X_sim[: int(n_sim)].detach().cpu().numpy()
        ax.scatter(
            train[:, 0],
            train[:, 1],
            s=13,
            facecolors="white",
            edgecolors="black",
            linewidths=0.55,
            zorder=5,
        )
        ax.set_box_aspect(1)
        ax.set_xlabel(fr"$x$" + "\n" + fr"({letters[idx]}) $m={int(n_sim)}$")
        ax.set_xticks([0.0, 0.5, 1.0])
        ax.set_yticks(theta_ticks)
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(CASE02.theta_bounds[0], CASE02.theta_bounds[1])
        ax.tick_params(axis="both", labelsize=9.2, width=0.75, length=3.2)
        if idx > 0:
            ax.tick_params(labelleft=False)
    axes[0].set_ylabel(r"$\theta$")

    if contour is not None:
        cax = fig.add_subplot(grid[0, :])
        cbar = fig.colorbar(contour, cax=cax, orientation="horizontal")
        cbar.set_ticks(np.linspace(0.0, upper_level, 5))
        cbar.ax.xaxis.set_ticks_position("top")
        cbar.ax.xaxis.set_label_position("top")
        cbar.ax.tick_params(labelsize=9.0, width=0.75, length=3.0, pad=2.0)
        # cbar.set_label(r"posterior s.d. of $\partial_\theta\eta$ (% of max true tangent)", labelpad=4)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    figure_path = OUT_DIR / "case02_jacobian_uncertainty_map_nsim_16_32_64_128.svg"
    fig.savefig(figure_path, bbox_inches="tight")
    plt.close(fig)

    metrics_path = OUT_DIR / "case02_jacobian_uncertainty_map_nsim_16_32_64_128_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(_jsonable({"results": results, "figure_path": str(figure_path)}), f, indent=2)
    print(figure_path)
    print(f"metrics: {metrics_path}")


if __name__ == "__main__":
    main()
