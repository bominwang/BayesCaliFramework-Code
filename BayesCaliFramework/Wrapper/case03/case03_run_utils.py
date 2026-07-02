# -*- coding: utf-8 -*-
"""Shared utilities for demo Case03 calibration runners."""
from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import gaussian_kde

from BayesCaliFramework.Simulator.gp_model import GPModelConfig
from BayesCaliFramework.Simulator.gp_training import ScalarEmulator, ScalarEmulatorConfig
from problem_definition import (
    CASE03,
    DEFAULT_OBSERVATION_NOISE_STD,
    EMULATOR_NUGGET,
    eta_simulator,
    make_field_sobol_design,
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
        "axes.unicode_minus": False,
        "svg.fonttype": "none",
    }
)

CASE_LABEL = "case03_mit_boiling"
METHOD_COLORS = {
    "KOH": "#d62728",
    "SKOH": "#ff7f0e",
    "OKOH": "#9467bd",
    "RTKOH-POGC": "#1f77b4",
}
CASE03_L2_THETA = np.asarray([-0.33857265, 1.5, 0.71652410], dtype=float)
CASE03_L2_NEAR_RIDGE = np.asarray(
    [
        [-0.33850851, 1.30, 0.75876272],
        [-0.33854008, 1.40, 0.73708290],
        [-0.33855693, 1.45, 0.72667274],
        [-0.33857265, 1.50, 0.71652410],
    ],
    dtype=float,
)
STD_SERIES = {
    "KOH": [
        (r"$\mathrm{total}$", "std_total", "#7f0000", "-"),
        (r"$\mathrm{state}$", "std_parameter", "#b2182b", "--"),
        (r"$\mathrm{emulator}$", "std_emulator", "#ef3b2c", "-."),
        (r"$\mathrm{discrepancy}$", "std_discrepancy", "#fb6a4a", ":"),
    ],
    "SKOH": [
        (r"$\mathrm{total}$", "std_total", "#7f3b08", "-"),
        (r"$\mathrm{state}$", "std_parameter", "#b35806", "--"),
        (r"$\mathrm{emulator}$", "std_emulator", "#f1a340", "-."),
        (r"$\mathrm{discrepancy}$", "std_discrepancy", "#fdb863", ":"),
    ],
    "OKOH": [
        (r"$\mathrm{total}$", "std_total", "#3f007d", "-"),
        (r"$\mathrm{state}$", "std_parameter", "#6a51a3", "--"),
        (r"$\mathrm{discrepancy}$", "std_discrepancy", "#9e9ac8", ":"),
        (r"$\mathrm{emulator}$", "std_emulator", "#cbc9e2", "-."),
    ],
    "RTKOH-POGC": [
        (r"$\mathrm{total}$", "std_total", "#08306b", "-"),
        (r"$\mathrm{state}$", "std_parameter", "#2171b5", "--"),
        (r"$\mathrm{discrepancy}$", "std_discrepancy", "#6baed6", ":"),
        (r"$\mathrm{emulator}$", "std_emulator", "#9ecae1", "-."),
    ],
}


def set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def resolve_device(device_name: str) -> torch.device:
    if str(device_name).startswith("cuda") and not torch.cuda.is_available():
        print("[case03] CUDA requested but unavailable, falling back to CPU.")
        return torch.device("cpu")
    return torch.device(device_name)


def make_run_seeds(base_seed: int, n_obs: int, n_sim: int) -> dict[str, int]:
    run_seed = int(base_seed + 1000 * int(n_obs) + 10 * int(n_sim))
    return {
        "base_seed": int(base_seed),
        "run_seed": run_seed,
        "data_seed": run_seed,
        "emulator_seed": run_seed,
        "inference_seed": run_seed,
        "prediction_seed": run_seed,
    }


def artifact_payload(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, np.ndarray):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): artifact_payload(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [artifact_payload(v) for v in value]
    return value


def save_artifact(path: Path, payload: dict[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(artifact_payload(payload), path)
    return str(path)


def method_slug(method_label: str) -> str:
    return str(method_label).strip().lower().replace("-", "_").replace(" ", "_")


def generate_simulator_data(n_sim: int, seed: int, device: torch.device) -> dict[str, np.ndarray]:
    X_sim = make_field_sobol_design(
        int(n_sim),
        theta_bounds=CASE03.theta_bounds,
        seed=int(seed),
        dtype=torch.float64,
        device=device,
    )
    y_sim = eta_simulator(X_sim).reshape(-1, 1)
    return {
        "X_sim": X_sim.detach().cpu().numpy(),
        "x_sim": X_sim[:, 0:1].detach().cpu().numpy(),
        "theta_sim": X_sim[:, 1:4].detach().cpu().numpy(),
        "y_sim": y_sim.detach().cpu().numpy(),
    }


def generate_field_data(n_obs: int, device: torch.device) -> dict[str, np.ndarray]:
    x_all = torch.as_tensor(CASE03.observation_x, dtype=torch.float64, device=device).reshape(-1, 1)
    y_all = torch.as_tensor(CASE03.observation_y, dtype=torch.float64, device=device).reshape(-1, 1)
    n = min(int(n_obs), int(x_all.shape[0]))
    x_obs = x_all[:n]
    y_obs = y_all[:n]
    return {
        "x_obs": x_obs.detach().cpu().numpy(),
        "y_obs": y_obs.detach().cpu().numpy(),
        "y_true": y_obs.detach().cpu().numpy(),
        "noise": np.zeros(tuple(y_obs.shape), dtype=float),
    }


def observation_noise_variance(
    y_obs: np.ndarray | torch.Tensor,
    *,
    obs_noise_std: float = DEFAULT_OBSERVATION_NOISE_STD,
    relative: bool = True,
) -> float:
    values = np.asarray(y_obs.detach().cpu().numpy() if isinstance(y_obs, torch.Tensor) else y_obs, dtype=float)
    if relative:
        scale = max(float(np.mean(np.abs(values))), 1.0)
        return float((float(obs_noise_std) * scale) ** 2)
    return float(float(obs_noise_std) ** 2)


def train_scalar_emulator(
    *,
    n_sim: int,
    seed: int,
    device: torch.device,
    kernel: str,
    adam_steps: int,
    emulator_nugget: float = EMULATOR_NUGGET,
    verbose: bool = False,
) -> tuple[ScalarEmulator, dict[str, np.ndarray]]:
    set_seed(int(seed))
    sim_data = generate_simulator_data(int(n_sim), int(seed), device)
    gp_config = GPModelConfig(
        kernel=kernel,  # type: ignore[arg-type]
        matern_nu=2.5,
        use_ard=True,
        learn_noise=False,
        deterministic_noise=float(emulator_nugget),
        normalize_inputs=True,
        standardize_outputs=True,
        adam_steps=int(adam_steps),
    )
    emulator = ScalarEmulator(
        ScalarEmulatorConfig(
            gp_config=gp_config,
            dtype=torch.float64,
            device=device,
            verbose=bool(verbose),
        )
    ).fit(
        torch.as_tensor(sim_data["x_sim"], dtype=torch.float64, device=device),
        torch.as_tensor(sim_data["theta_sim"], dtype=torch.float64, device=device),
        torch.as_tensor(sim_data["y_sim"], dtype=torch.float64, device=device),
    )
    return emulator, sim_data


def nominal_reference_curve(x_eval: torch.Tensor) -> np.ndarray:
    theta = torch.as_tensor(CASE03.theta_nominal, dtype=x_eval.dtype, device=x_eval.device)
    return eta_simulator(pack_x_theta(x_eval, theta)).detach().cpu().numpy().reshape(-1, 1)


def theta_metrics(theta_samples: np.ndarray) -> dict[str, float]:
    samples = np.asarray(theta_samples, dtype=float).reshape(-1, 3)
    samples = samples[np.all(np.isfinite(samples), axis=1)]
    nominal = np.asarray(CASE03.theta_nominal, dtype=float).reshape(3)
    if samples.size == 0:
        return {"theta_sample_count": 0.0}
    mean = np.mean(samples, axis=0)
    std = np.std(samples, axis=0)
    return {
        "theta_sample_count": float(samples.shape[0]),
        "theta1_mean": float(mean[0]),
        "theta2_mean": float(mean[1]),
        "theta3_mean": float(mean[2]),
        "theta1_std": float(std[0]),
        "theta2_std": float(std[1]),
        "theta3_std": float(std[2]),
        "posterior_mean_distance_to_nominal": float(np.linalg.norm(mean - nominal)),
    }


def prediction_metrics(
    *,
    prediction: dict[str, Any],
    pred_obs: dict[str, Any],
    field: dict[str, np.ndarray],
    reference: np.ndarray,
) -> dict[str, float]:
    mean = np.asarray(prediction["mean"], dtype=float).reshape(-1)
    ref = np.asarray(reference, dtype=float).reshape(-1)
    obs_mean = np.asarray(pred_obs["mean"], dtype=float).reshape(-1)
    obs = np.asarray(field["y_obs"], dtype=float).reshape(-1)
    std = np.asarray(prediction["std"], dtype=float).reshape(-1)
    return {
        "reference_curve_rmse": float(np.sqrt(np.mean((mean - ref) ** 2))),
        "reference_curve_relative_rmse": float(np.sqrt(np.mean((mean - ref) ** 2)) / max(float(np.mean(np.abs(ref))), 1.0)),
        "observation_rmse": float(np.sqrt(np.mean((obs_mean - obs) ** 2))),
        "observation_relative_rmse": float(np.sqrt(np.mean((obs_mean - obs) ** 2)) / max(float(np.mean(np.abs(obs))), 1.0)),
        "prediction_mean_std": float(np.mean(std)),
    }


def discrepancy_posterior_metrics(posterior: dict[str, Any]) -> dict[str, float]:
    mean = np.asarray(posterior["mean"], dtype=float).reshape(-1)
    std = np.asarray(posterior["std"], dtype=float).reshape(-1)
    return {
        "discrepancy_mean_abs": float(np.mean(np.abs(mean))),
        "discrepancy_max_abs": float(np.max(np.abs(mean))),
        "discrepancy_mean_std": float(np.mean(std)),
    }


def _flat_numpy(value: Any) -> np.ndarray:
    return np.asarray(value, dtype=float).reshape(-1)


def _style_axes(ax: plt.Axes, *, xlabel: str, ylabel: str) -> None:
    ax.set_xlabel(xlabel, fontname="Times New Roman", fontsize=10)
    ax.set_ylabel(ylabel, fontname="Times New Roman", fontsize=10)
    ax.tick_params(axis="both", labelsize=8.5)
    for tick_label in [*ax.get_xticklabels(), *ax.get_yticklabels()]:
        tick_label.set_fontname("Times New Roman")
        tick_label.set_fontsize(8.5)
    ax.grid(True, color="#dedede", linewidth=0.5, alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_prediction(
    *,
    method_label: str,
    field: dict[str, np.ndarray],
    out_dir: Path,
    n_obs: int,
    n_sim: int,
    seed: int,
    x_eval: torch.Tensor,
    reference: np.ndarray,
    prediction: dict[str, Any],
) -> str:
    color = METHOD_COLORS.get(method_label, "#1f77b4")
    x_np = x_eval.detach().cpu().numpy().reshape(-1)
    mean = _flat_numpy(prediction["mean"])
    std = _flat_numpy(prediction.get("std_total", prediction["std"]))
    del reference

    fig, ax = plt.subplots(figsize=(3.35, 2.6))
    fig.subplots_adjust(left=0.18, right=0.97, bottom=0.18, top=0.96)
    ax.plot(x_np, mean, color=color, linewidth=1.65)
    ax.fill_between(x_np, mean - 1.96 * std, mean + 1.96 * std, color=color, alpha=0.18, linewidth=0.0)
    ax.scatter(
        field["x_obs"].reshape(-1),
        field["y_obs"].reshape(-1),
        s=18,
        facecolors="white",
        edgecolors="black",
        linewidths=0.65,
        zorder=5,
    )
    ax.set_xlim(*CASE03.x_bounds)
    _style_axes(ax, xlabel=r"$\Delta T_{\mathrm{sup}}$", ylabel=r"$q''$")

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    path = fig_dir / f"case03_{method_slug(method_label)}_prediction_nobs{int(n_obs):03d}_nsim{int(n_sim):03d}_seed{int(seed)}.svg"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def plot_discrepancy(
    *,
    method_label: str,
    out_dir: Path,
    n_obs: int,
    n_sim: int,
    seed: int,
    x_eval: torch.Tensor,
    posterior: dict[str, Any],
) -> str:
    color = METHOD_COLORS.get(method_label, "#1f77b4")
    x_np = x_eval.detach().cpu().numpy().reshape(-1)
    mean = _flat_numpy(posterior["mean"])
    std = _flat_numpy(posterior.get("std_total", posterior["std"]))

    fig, ax = plt.subplots(figsize=(3.35, 2.6))
    fig.subplots_adjust(left=0.18, right=0.97, bottom=0.18, top=0.96)
    ax.axhline(0.0, color="0.35", linewidth=1.0, linestyle=":")
    ax.plot(x_np, mean, color=color, linewidth=1.65)
    ax.fill_between(x_np, mean - 1.96 * std, mean + 1.96 * std, color=color, alpha=0.18, linewidth=0.0)
    ax.set_xlim(*CASE03.x_bounds)
    _style_axes(ax, xlabel=r"$\Delta T_{\mathrm{sup}}$", ylabel=r"$\delta$")

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    path = fig_dir / f"case03_{method_slug(method_label)}_discrepancy_nobs{int(n_obs):03d}_nsim{int(n_sim):03d}_seed{int(seed)}.svg"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def plot_std_decomposition(
    *,
    method_label: str,
    out_dir: Path,
    n_obs: int,
    n_sim: int,
    seed: int,
    x_eval: torch.Tensor,
    prediction: dict[str, Any],
) -> str:
    x_np = x_eval.detach().cpu().numpy().reshape(-1)
    series = STD_SERIES.get(method_label, STD_SERIES["RTKOH-POGC"])
    fig, ax = plt.subplots(figsize=(3.35, 2.6))
    fig.subplots_adjust(left=0.18, right=0.97, bottom=0.18, top=0.96)
    for label, key, color, linestyle in series:
        if key in prediction:
            ax.plot(x_np, _flat_numpy(prediction[key]), color=color, linestyle=linestyle, linewidth=1.45, label=label)
    ax.set_xlim(*CASE03.x_bounds)
    ax.set_ylim(bottom=0.0)
    _style_axes(ax, xlabel=r"$\Delta T_{\mathrm{sup}}$", ylabel=r"$\mathrm{STD}$")
    ax.legend(frameon=False, fontsize=6.5, loc="upper right", prop={"family": "Times New Roman", "size": 6.5})

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    path = fig_dir / f"case03_{method_slug(method_label)}_std_decomposition_nobs{int(n_obs):03d}_nsim{int(n_sim):03d}_seed{int(seed)}.svg"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def plot_theta_kde(
    *,
    theta_samples: np.ndarray,
    method_label: str,
    out_dir: Path,
    n_obs: int,
    n_sim: int,
    seed: int,
    kde_bw: float,
) -> str:
    samples = np.asarray(theta_samples, dtype=float).reshape(-1, 3)
    samples = samples[np.all(np.isfinite(samples), axis=1)]
    color = METHOD_COLORS.get(method_label, "#1f77b4")
    fig, axes = plt.subplots(3, 3, figsize=(5.45, 5.2))
    fig.subplots_adjust(left=0.12, right=0.985, bottom=0.11, top=0.985, wspace=0.08, hspace=0.08)

    theta_grids = [
        np.linspace(CASE03.theta_bounds[idx][0], CASE03.theta_bounds[idx][1], 180)
        for idx in range(3)
    ]
    labels = [r"$\theta_1$", r"$\theta_2$", r"$\theta_3$"]
    l2_color = "black"

    for row in range(3):
        for col in range(3):
            ax = axes[row, col]
            if row < col:
                ax.set_axis_off()
                continue

            x_lower, x_upper = CASE03.theta_bounds[col]
            ax.set_xlim(x_lower, x_upper)

            if row == col:
                grid = theta_grids[col]
                if samples.shape[0] >= 3:
                    try:
                        kde = gaussian_kde(samples[:, col], bw_method=float(kde_bw))
                        density = kde(grid)
                        ax.plot(grid, density, color=color, linewidth=1.45)
                        ax.fill_between(grid, 0.0, density, color=color, alpha=0.17, linewidth=0.0)
                    except Exception:
                        ax.hist(samples[:, col], bins=28, range=(x_lower, x_upper), density=True, color=color, alpha=0.22)
                elif samples.shape[0] > 0:
                    ax.hist(samples[:, col], bins=12, range=(x_lower, x_upper), density=True, color=color, alpha=0.22)
                ax.axvline(CASE03_L2_THETA[col], color=l2_color, linewidth=0.75, linestyle="--", alpha=0.82)
                ax.set_ylim(bottom=0.0)
            else:
                y_lower, y_upper = CASE03.theta_bounds[row]
                ax.set_ylim(y_lower, y_upper)
                if samples.shape[0] >= 8:
                    try:
                        xx, yy = np.meshgrid(theta_grids[col], theta_grids[row], indexing="xy")
                        kde = gaussian_kde(samples[:, [col, row]].T, bw_method=float(kde_bw))
                        density = kde(np.vstack([xx.reshape(-1), yy.reshape(-1)])).reshape(xx.shape)
                        if np.isfinite(density).any() and float(np.nanmax(density)) > 0.0:
                            levels = np.linspace(0.0, float(np.nanmax(density)), 10)[1:]
                            ax.contourf(xx, yy, density, levels=levels, cmap="Greys", alpha=0.50)
                            ax.contour(xx, yy, density, levels=levels[::2], colors="0.35", linewidths=0.45, alpha=0.75)
                    except Exception:
                        pass
                if samples.shape[0] > 0:
                    stride = max(1, samples.shape[0] // 900)
                    ax.scatter(
                        samples[::stride, col],
                        samples[::stride, row],
                        s=8,
                        color=color,
                        alpha=0.22,
                        linewidths=0.0,
                    )
                ax.plot(
                    CASE03_L2_NEAR_RIDGE[:, col],
                    CASE03_L2_NEAR_RIDGE[:, row],
                    color=l2_color,
                    linewidth=0.75,
                    alpha=0.86,
                )
                ax.scatter(
                    [CASE03_L2_THETA[col]],
                    [CASE03_L2_THETA[row]],
                    s=24,
                    marker="o",
                    facecolors="none",
                    edgecolors=l2_color,
                    linewidths=0.75,
                    zorder=6,
                )

            ax.tick_params(axis="both", labelsize=7.2)
            for tick_label in [*ax.get_xticklabels(), *ax.get_yticklabels()]:
                tick_label.set_fontname("Times New Roman")
                tick_label.set_fontsize(7.2)
            ax.grid(True, color="#dedede", linewidth=0.45, alpha=0.72)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            if row < 2:
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel(labels[col], fontname="Times New Roman", fontsize=10)
            if col > 0:
                ax.tick_params(labelleft=False)
            elif row > 0:
                ax.set_ylabel(labels[row], fontname="Times New Roman", fontsize=10)
            elif row == col:
                ax.set_ylabel(r"$p(\theta)$", fontname="Times New Roman", fontsize=10)

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    path = fig_dir / f"case03_{method_slug(method_label)}_theta_kde_nobs{int(n_obs):03d}_nsim{int(n_sim):03d}_seed{int(seed)}.svg"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return str(path)


__all__ = [
    "CASE03",
    "CASE_LABEL",
    "EMULATOR_NUGGET",
    "DEFAULT_OBSERVATION_NOISE_STD",
    "discrepancy_posterior_metrics",
    "generate_field_data",
    "generate_simulator_data",
    "make_run_seeds",
    "make_uniform_grid",
    "nominal_reference_curve",
    "observation_noise_variance",
    "plot_discrepancy",
    "plot_prediction",
    "plot_std_decomposition",
    "plot_theta_kde",
    "prediction_metrics",
    "resolve_device",
    "save_artifact",
    "set_seed",
    "theta_metrics",
    "train_scalar_emulator",
]
