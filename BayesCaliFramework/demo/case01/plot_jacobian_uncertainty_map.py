# -*- coding: utf-8 -*-
"""Plot demo Case01 emulator Jacobian uncertainty maps."""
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
from problem_definition import CASE01, deta_dtheta_simulator, eta_simulator, make_field_sobol_design  # noqa: E402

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
REFERENCE_THETA_VALUES = (0.0, 1.0)


def _generate_nested_training_data(*, n_max: int, seed: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    x_sim = make_field_sobol_design(
        int(n_max),
        theta_bounds=CASE01.theta_bounds,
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
        x_sim[: int(n_sim), 1:2],
        y_sim[: int(n_sim)],
    )


def _jacobian_std_batched(emulator: ScalarEmulator, x_theta: np.ndarray, *, batch_size: int) -> np.ndarray:
    chunks: list[np.ndarray] = []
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
        chunks.append(torch.sqrt(diag.clamp_min(0.0)).detach().cpu().numpy().reshape(-1))
    return np.concatenate(chunks, axis=0)


def _build_uncertainty_map(
    emulator: ScalarEmulator,
    *,
    grid_size: int,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    x_values = np.linspace(0.0, 1.0, int(grid_size))
    theta_values = np.linspace(CASE01.theta_bounds[0], CASE01.theta_bounds[1], int(grid_size))
    xx, tt = np.meshgrid(x_values, theta_values, indexing="xy")
    eval_x_theta = np.column_stack([xx.reshape(-1), tt.reshape(-1)])

    eval_tensor = torch.as_tensor(eval_x_theta.copy(), dtype=torch.float64, device=emulator.device)
    true_jacobian = deta_dtheta_simulator(eval_tensor).detach().cpu().numpy().reshape(-1)
    jac_std = _jacobian_std_batched(emulator, eval_x_theta, batch_size=batch_size)
    scale = max(float(np.max(np.abs(true_jacobian))), 1e-12)
    norm_std_percent = 100.0 * jac_std / scale
    metrics = {
        "mean_normalized_jacobian_std_percent": float(np.mean(norm_std_percent)),
        "max_normalized_jacobian_std_percent": float(np.max(norm_std_percent)),
        "mean_jacobian_std": float(np.mean(jac_std)),
        "max_jacobian_std": float(np.max(jac_std)),
    }
    return xx, tt, norm_std_percent.reshape(xx.shape), metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-sim-values", type=int, nargs="+", default=[8, 16, 32, 64])
    parser.add_argument("--seed", type=int, default=20260520)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--kernel", type=str, default="rbf", choices=["rbf", "matern"])
    parser.add_argument("--grid-size", type=int, default=90)
    parser.add_argument("--jacobian-batch-size", type=int, default=160)
    parser.add_argument("--clip-percent", type=float, default=30.0)
    parser.add_argument("--adam-steps", type=int, default=160)
    parser.add_argument("--emulator-nugget", type=float, default=CASE01.emulator_nugget)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if str(args.device).startswith("cuda") and not torch.cuda.is_available():
        print("[case04] CUDA requested but unavailable, falling back to CPU.")
        args.device = "cpu"
    device = torch.device(args.device)
    n_values = [int(value) for value in args.n_sim_values]
    if len(n_values) < 2:
        raise ValueError("provide at least two n_sim values")

    x_sim, y_sim = _generate_nested_training_data(n_max=max(n_values), seed=int(args.seed), device=device)

    maps: list[tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]] = []
    for n_sim in n_values:
        print(f"[jacobian uncertainty] train n_sim={n_sim} on {device}")
        emulator = _train_emulator(
            x_sim,
            y_sim,
            n_sim=n_sim,
            device=device,
            kernel=args.kernel,
            adam_steps=int(args.adam_steps),
            deterministic_noise=float(args.emulator_nugget),
        )
        xx, tt, uncertainty_map, metrics = _build_uncertainty_map(
            emulator,
            grid_size=int(args.grid_size),
            batch_size=int(args.jacobian_batch_size),
        )
        maps.append((xx, tt, uncertainty_map, metrics))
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
    theta_ticks = [CASE01.theta_bounds[0], 0.0, 0.5, 1.0, CASE01.theta_bounds[1]]
    for idx, (ax, n_sim, item) in enumerate(zip(axes, n_values, maps)):
        xx, tt, uncertainty_map, _ = item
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
        train = x_sim[: int(n_sim)].detach().cpu().numpy()
        ax.scatter(train[:, 0], train[:, 1], s=13, facecolors="white", edgecolors="black", linewidths=0.55)
        ax.set_box_aspect(1)
        ax.set_xlabel(fr"$x$" + "\n" + fr"({letters[idx]}) $m={int(n_sim)}$")
        ax.set_xticks([0.0, 0.5, 1.0])
        ax.set_yticks(theta_ticks)
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(*CASE01.theta_bounds)
        ax.tick_params(axis="both", labelsize=9.2, width=0.75, length=3.2)
        if idx > 0:
            ax.tick_params(labelleft=False)
    axes[0].set_ylabel(r"$\theta$")

    if contour is not None:
        cax = fig.add_subplot(grid[0, :])
        cbar = fig.colorbar(contour, cax=cax, orientation="horizontal")
        cbar.set_ticks(np.linspace(0.0, upper, 5))
        cbar.ax.xaxis.set_ticks_position("top")
        cbar.ax.xaxis.set_label_position("top")
        cbar.ax.tick_params(labelsize=9.0, width=0.75, length=3.0, pad=2.0)
        # cbar.set_label(r"posterior s.d. of $\partial_\theta\eta$ (% of max true tangent)", labelpad=4)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "_".join(str(value) for value in n_values)
    path = OUT_DIR / f"case01_jacobian_uncertainty_map_nsim_{suffix}.svg"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {path}")


if __name__ == "__main__":
    main()
