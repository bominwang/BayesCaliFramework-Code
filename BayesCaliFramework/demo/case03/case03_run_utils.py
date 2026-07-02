# -*- coding: utf-8 -*-
"""Shared utilities for demo Case03 calibration runners."""
from __future__ import annotations

import json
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
    TRUE_THETA,
    eta_simulator,
    eta_truth,
    least_squares_pseudo_true,
    make_field_sobol_design,
    make_observation_points,
    make_uniform_grid,
    pack_x_theta,
)

plt.rcParams.update(
    {
        "font.family": "Times New Roman",
        "mathtext.fontset": "stix",
        "axes.unicode_minus": False,
        "svg.fonttype": "none",
    }
)


METHOD_COLORS = {
    "KOH": "#d62728",
    "SKOH": "#ff7f0e",
    "OKOH": "#9467bd",
    "RTKOH": "#2ca02c",
    "RTKOH-POGC": "#1f77b4",
    "RTKOH-Angular": "#0072b2",
}

CASE_LABEL = "case03_tangent_confounded_two_parameter"
_PSEUDO_TRUE_CACHE: np.ndarray | None = None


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


def pseudo_true_theta_np() -> np.ndarray:
    global _PSEUDO_TRUE_CACHE
    if _PSEUDO_TRUE_CACHE is None:
        _PSEUDO_TRUE_CACHE = least_squares_pseudo_true().detach().cpu().numpy().reshape(2)
    return _PSEUDO_TRUE_CACHE.copy()


def pseudo_residual(x_eval: torch.Tensor) -> torch.Tensor:
    x = torch.as_tensor(x_eval, dtype=torch.float64, device=x_eval.device)
    theta = torch.as_tensor(pseudo_true_theta_np(), dtype=x.dtype, device=x.device)
    return eta_truth(x).reshape(-1) - eta_simulator(pack_x_theta(x, theta)).reshape(-1)


def jsonable(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return jsonable(value.detach().cpu().numpy())
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    return value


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


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(jsonable(payload), handle, indent=2)


def save_artifact(path: Path, payload: dict[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(artifact_payload(payload), path)
    return str(path)


def summarize_prediction_tensors(
    *,
    mean_samples: torch.Tensor,
    residual_variance_samples: torch.Tensor,
    include_obs_noise: bool = False,
    obs_noise_var: float = 0.0,
) -> dict[str, np.ndarray]:
    mean_samples = torch.as_tensor(mean_samples, dtype=torch.float64)
    residual_variance_samples = torch.as_tensor(residual_variance_samples, dtype=torch.float64)
    if mean_samples.ndim != 2:
        raise ValueError("mean_samples must have shape [n_samples, n_pred]")
    if residual_variance_samples.shape != mean_samples.shape:
        raise ValueError("residual_variance_samples shape must match mean_samples")
    pred_mean = torch.mean(mean_samples, dim=0)
    var_state = torch.var(mean_samples, dim=0, unbiased=False)
    var_conditional = torch.mean(torch.clamp(residual_variance_samples, min=0.0), dim=0)
    var_obs = torch.full_like(var_state, float(obs_noise_var)) if include_obs_noise else torch.zeros_like(var_state)
    var_total = torch.clamp(var_state + var_conditional + var_obs, min=0.0)
    std = torch.sqrt(var_total)
    return {
        "mean": pred_mean.detach().cpu().numpy(),
        "var": var_total.detach().cpu().numpy(),
        "var_total": var_total.detach().cpu().numpy(),
        "std": std.detach().cpu().numpy(),
        "std_total": std.detach().cpu().numpy(),
        "ci_lower": (pred_mean - 1.96 * std).detach().cpu().numpy(),
        "ci_upper": (pred_mean + 1.96 * std).detach().cpu().numpy(),
        "var_state": torch.clamp(var_state, min=0.0).detach().cpu().numpy(),
        "std_state": torch.sqrt(torch.clamp(var_state, min=0.0)).detach().cpu().numpy(),
        "var_conditional": torch.clamp(var_conditional, min=0.0).detach().cpu().numpy(),
        "std_conditional": torch.sqrt(torch.clamp(var_conditional, min=0.0)).detach().cpu().numpy(),
        "var_obs_noise": var_obs.detach().cpu().numpy(),
        "samples": mean_samples.detach().cpu().numpy(),
    }


def method_slug(method_label: str) -> str:
    return str(method_label).strip().lower().replace("-", "_").replace(" ", "_")


def make_result_index(result: dict[str, Any]) -> dict[str, Any]:
    keys = [
        "schema_version",
        "method",
        "case",
        "n_observations",
        "n_simulator_samples",
        "n_projection_points",
        "tangent_projection_samples",
        "tangent_projection_max_samples",
        "tangent_integration_rule",
        "tangent_marginalization",
        "geometry_closure",
        "geometry_active_rank",
        "seed",
        "base_seed",
        "seeds",
        "config",
        "device",
        "theta_bounds",
        "obs_noise_std",
        "calibration_metrics",
        "prediction_metrics",
        "discrepancy_posterior_metrics",
        "posterior_summary",
        "discrepancy_hyperparameters",
        "projection_diagnostics",
        "geometry_diagnostics",
        "elapsed_sec",
        "artifact_path",
        "prediction_figure_path",
        "discrepancy_figure_path",
        "theta_kde_figure_path",
    ]
    return {key: result[key] for key in keys if key in result}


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
        "theta_sim": X_sim[:, 1:3].detach().cpu().numpy(),
        "y_sim": y_sim.detach().cpu().numpy(),
    }


def generate_field_data(
    n_obs: int,
    seed: int,
    device: torch.device,
    *,
    obs_noise_std: float,
) -> dict[str, np.ndarray]:
    x_obs = make_observation_points(int(n_obs), dtype=torch.float64, device=device)
    y_true = eta_truth(x_obs).reshape(-1, 1)
    rng = np.random.default_rng(int(seed))
    noise = rng.normal(0.0, float(obs_noise_std), size=tuple(y_true.shape))
    y_obs = y_true.detach().cpu().numpy() + noise
    return {
        "x_obs": x_obs.detach().cpu().numpy(),
        "y_true": y_true.detach().cpu().numpy(),
        "noise": noise,
        "y_obs": y_obs,
    }


def train_scalar_emulator(
    *,
    n_sim: int,
    seed: int,
    device: torch.device,
    kernel: str,
    adam_steps: int,
    emulator_nugget: float,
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


def summary_value(summary: dict[str, Any], primary: str, fallback: str | None = None) -> np.ndarray:
    if primary in summary:
        return np.asarray(summary[primary], dtype=float).reshape(-1)
    if fallback is not None and fallback in summary:
        return np.asarray(summary[fallback], dtype=float).reshape(-1)
    return np.asarray([], dtype=float)


def theta_metrics(theta_samples: np.ndarray) -> dict[str, float]:
    samples = np.asarray(theta_samples, dtype=float).reshape(-1, 2)
    samples = samples[np.all(np.isfinite(samples), axis=1)]
    true_theta = np.asarray(TRUE_THETA, dtype=float).reshape(2)
    pseudo_theta = pseudo_true_theta_np()
    if samples.size == 0:
        return {"theta_sample_count": 0.0}
    mean = np.mean(samples, axis=0)
    std = np.std(samples, axis=0)
    return {
        "theta_sample_count": float(samples.shape[0]),
        "theta1_mean": float(mean[0]),
        "theta2_mean": float(mean[1]),
        "theta1_std": float(std[0]),
        "theta2_std": float(std[1]),
        "posterior_mean_distance_to_true": float(np.linalg.norm(mean - true_theta)),
        "posterior_mean_distance_to_pseudo_true": float(np.linalg.norm(mean - pseudo_theta)),
        "mass_within_0p20_true": float(np.mean(np.linalg.norm(samples - true_theta.reshape(1, 2), axis=1) <= 0.20)),
        "mass_within_0p20_pseudo_true": float(np.mean(np.linalg.norm(samples - pseudo_theta.reshape(1, 2), axis=1) <= 0.20)),
    }


def prediction_metrics(
    model: Any,
    x_eval: torch.Tensor,
    y_truth: np.ndarray,
    n_samples: int,
    *,
    prediction: dict[str, Any] | None = None,
) -> dict[str, float]:
    pred = prediction if prediction is not None else model.predict_with_uncertainty(x_eval, n_samples=int(n_samples))
    mean = np.asarray(pred["mean"], dtype=float).reshape(-1)
    truth = np.asarray(y_truth, dtype=float).reshape(-1)
    error = mean - truth
    std = np.asarray(pred["std"], dtype=float).reshape(-1)
    return {
        "prediction_rmse": float(np.sqrt(np.mean(error**2))),
        "prediction_mae": float(np.mean(np.abs(error))),
        "prediction_max_abs": float(np.max(np.abs(error))),
        "prediction_mean_std": float(np.mean(std)),
    }


def _theta_subset(theta_samples: np.ndarray, n_samples: int, *, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    samples = np.asarray(theta_samples, dtype=float).reshape(-1, 2)
    samples = samples[np.all(np.isfinite(samples), axis=1)]
    if samples.shape[0] == 0:
        raise ValueError("theta_samples is empty")
    if int(n_samples) < samples.shape[0]:
        indices = np.linspace(0, samples.shape[0] - 1, int(n_samples)).round().astype(int)
        samples = samples[indices]
    return torch.as_tensor(samples, dtype=dtype, device=device)


def discrepancy_posterior_along_x(
    *,
    model: Any,
    method_label: str,
    theta_samples: np.ndarray,
    x_eval: torch.Tensor,
    n_samples: int,
) -> dict[str, np.ndarray]:
    """Moment-matched posterior of the discrepancy process along the x axis."""
    theta = _theta_subset(theta_samples, int(n_samples), dtype=model.dtype, device=model.device)
    x_target = x_eval.to(dtype=model.dtype, device=model.device)
    method = method_label.upper()

    if method in {"KOH", "SKOH"}:
        if model.discrepancy is None:
            mean_samples = torch.zeros(theta.shape[0], x_target.shape[0], dtype=model.dtype, device=model.device)
            var_samples = torch.zeros_like(mean_samples)
        else:
            residuals = model.y_field[:, 0].reshape(1, -1) - model.observation_adapter.mean_batch(theta)
            mean_samples, var_samples = model.discrepancy.predict_batch(
                model.X_obs,
                residuals,
                x_target,
                model.obs_noise_var,
            )
    elif method in {"OKOH", "RTKOH", "RTKOH-POGC"}:
        mean_rows: list[torch.Tensor] = []
        var_rows: list[torch.Tensor] = []
        for row in theta:
            posterior = model.discrepancy.posterior_discrepancy(x_target, row)
            mean_rows.append(posterior.mean.reshape(-1))
            var_rows.append(torch.clamp(torch.diagonal(posterior.covariance), min=0.0).reshape(-1))
        mean_samples = torch.stack(mean_rows, dim=0)
        var_samples = torch.stack(var_rows, dim=0)
    else:
        raise ValueError(f"unsupported method for discrepancy posterior: {method_label}")

    return summarize_prediction_tensors(
        mean_samples=mean_samples,
        residual_variance_samples=var_samples,
        include_obs_noise=False,
        obs_noise_var=0.0,
    )


def discrepancy_posterior_metrics(
    x_eval: torch.Tensor,
    posterior: dict[str, Any],
) -> dict[str, float]:
    mean = np.asarray(posterior["mean"], dtype=float).reshape(-1)
    truth = pseudo_residual(x_eval).detach().cpu().numpy().reshape(-1)
    error = mean - truth
    std = np.asarray(posterior["std"], dtype=float).reshape(-1)
    return {
        "discrepancy_rmse": float(np.sqrt(np.mean(error**2))),
        "discrepancy_mae": float(np.mean(np.abs(error))),
        "discrepancy_max_abs": float(np.max(np.abs(error))),
        "discrepancy_mean_std": float(np.mean(std)),
    }


def plot_discrepancy_posterior(
    *,
    method_label: str,
    out_dir: Path,
    n_obs: int,
    n_sim: int,
    seed: int,
    x_eval: torch.Tensor,
    posterior: dict[str, Any],
) -> str:
    x_np = x_eval.detach().cpu().numpy().reshape(-1)
    mean = np.asarray(posterior["mean"], dtype=float).reshape(-1)
    if "ci_lower" in posterior and "ci_upper" in posterior:
        lower = np.asarray(posterior["ci_lower"], dtype=float).reshape(-1)
        upper = np.asarray(posterior["ci_upper"], dtype=float).reshape(-1)
    else:
        std = np.asarray(posterior.get("std_total", posterior["std"]), dtype=float).reshape(-1)
        lower = mean - 1.96 * std
        upper = mean + 1.96 * std
    truth = pseudo_residual(x_eval).detach().cpu().numpy().reshape(-1)
    color = METHOD_COLORS.get(method_label, "#1f77b4")

    fig, ax = plt.subplots(figsize=(6.3, 3.05))
    ax.plot(x_np, truth, color="black", linewidth=1.8)
    ax.plot(x_np, mean, color=color, linewidth=1.8)
    ax.fill_between(x_np, lower, upper, color=color, alpha=0.18, linewidth=0.0)
    ax.axhline(0.0, color="0.45", linewidth=0.7)
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$\delta(x)$")
    ax.set_xlim(*CASE03.x_bounds)
    ax.grid(True, color="#d9d9d9", linewidth=0.7, alpha=0.75)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    path = fig_dir / f"case03_{method_slug(method_label)}_discrepancy_posterior_nobs{int(n_obs):03d}_nsim{int(n_sim):03d}_seed{int(seed)}.svg"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def plot_theta_kde(
    *,
    theta_samples: np.ndarray,
    summary: dict[str, Any],
    method_label: str,
    out_dir: Path,
    n_obs: int,
    n_sim: int,
    seed: int,
    kde_bw: float,
) -> str:
    del summary
    samples = np.asarray(theta_samples, dtype=float).reshape(-1, 2)
    samples = samples[np.all(np.isfinite(samples), axis=1)]
    bounds = CASE03.theta_bounds
    theta1_grid = np.linspace(bounds[0][0], bounds[0][1], 160)
    theta2_grid = np.linspace(bounds[1][0], bounds[1][1], 160)
    xx, yy = np.meshgrid(theta1_grid, theta2_grid, indexing="xy")
    density = None
    if samples.shape[0] >= 6:
        try:
            kde = gaussian_kde(samples.T, bw_method=float(kde_bw))
            density = kde(np.vstack([xx.reshape(-1), yy.reshape(-1)])).reshape(xx.shape)
        except Exception:
            density = None

    color = METHOD_COLORS.get(method_label, "#1f77b4")
    pseudo_theta = pseudo_true_theta_np()
    fig = plt.figure(figsize=(4.25, 4.05))
    grid = fig.add_gridspec(
        2,
        2,
        width_ratios=(4.0, 1.05),
        height_ratios=(1.05, 4.0),
        left=0.14,
        right=0.96,
        bottom=0.13,
        top=0.96,
        wspace=0.04,
        hspace=0.04,
    )
    ax_top = fig.add_subplot(grid[0, 0])
    ax = fig.add_subplot(grid[1, 0], sharex=ax_top)
    ax_right = fig.add_subplot(grid[1, 1], sharey=ax)

    if density is not None and np.isfinite(density).any() and float(np.nanmax(density)) > 0.0:
        levels = np.linspace(0.0, float(np.nanmax(density)), 12)[1:]
        ax.contourf(xx, yy, density, levels=levels, cmap="Greys", alpha=0.55)
        ax.contour(xx, yy, density, levels=levels[::2], colors="0.35", linewidths=0.55, alpha=0.75)
    if samples.shape[0] > 0:
        stride = max(1, samples.shape[0] // 1200)
        ax.scatter(samples[::stride, 0], samples[::stride, 1], s=9, color=color, alpha=0.22, linewidths=0.0)
    ax.scatter([pseudo_theta[0]], [pseudo_theta[1]], s=38, marker="X", color="#c44e52", zorder=5)

    if samples.shape[0] >= 3:
        try:
            kde1 = gaussian_kde(samples[:, 0], bw_method=float(kde_bw))
            density1 = kde1(theta1_grid)
            ax_top.plot(theta1_grid, density1, color=color, linewidth=1.45)
            ax_top.fill_between(theta1_grid, 0.0, density1, color=color, alpha=0.16, linewidth=0.0)
        except Exception:
            ax_top.hist(samples[:, 0], bins=28, range=bounds[0], density=True, color=color, alpha=0.18)
        try:
            kde2 = gaussian_kde(samples[:, 1], bw_method=float(kde_bw))
            density2 = kde2(theta2_grid)
            ax_right.plot(density2, theta2_grid, color=color, linewidth=1.45)
            ax_right.fill_betweenx(theta2_grid, 0.0, density2, color=color, alpha=0.16, linewidth=0.0)
        except Exception:
            ax_right.hist(samples[:, 1], bins=28, range=bounds[1], density=True, orientation="horizontal", color=color, alpha=0.18)
    elif samples.shape[0] > 0:
        ax_top.hist(samples[:, 0], bins=12, range=bounds[0], density=True, color=color, alpha=0.18)
        ax_right.hist(samples[:, 1], bins=12, range=bounds[1], density=True, orientation="horizontal", color=color, alpha=0.18)

    ax_top.axvline(pseudo_theta[0], color="#c44e52", linewidth=0.85, linestyle="--", alpha=0.85)
    ax_right.axhline(pseudo_theta[1], color="#c44e52", linewidth=0.85, linestyle="--", alpha=0.85)
    ax.set_xlabel(r"$\theta_1$", fontname="Times New Roman", fontsize=10)
    ax.set_ylabel(r"$\theta_2$", fontname="Times New Roman", fontsize=10)
    ax.set_xlim(*bounds[0])
    ax.set_ylim(*bounds[1])
    ax.grid(True, color="#d9d9d9", linewidth=0.65, alpha=0.72)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", labelsize=8.0)
    for tick_label in [*ax.get_xticklabels(), *ax.get_yticklabels()]:
        tick_label.set_fontname("Times New Roman")
        tick_label.set_fontsize(8.0)
    ax_top.set_axis_off()
    ax_right.set_axis_off()
    ax_top.set_ylim(bottom=0.0)
    ax_right.set_xlim(left=0.0)

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    path = fig_dir / f"case03_{method_slug(method_label)}_theta_kde_nobs{int(n_obs):03d}_nsim{int(n_sim):03d}_seed{int(seed)}.svg"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def plot_prediction(
    *,
    model: Any,
    method_label: str,
    field: dict[str, np.ndarray],
    out_dir: Path,
    n_obs: int,
    n_sim: int,
    seed: int,
    n_samples: int,
    x_eval: torch.Tensor | None = None,
    prediction: dict[str, Any] | None = None,
) -> str:
    if x_eval is None:
        x_eval = make_uniform_grid(401, dtype=model.dtype, device=model.device)
    pred = prediction if prediction is not None else model.predict_with_uncertainty(x_eval, n_samples=int(n_samples))
    x_np = x_eval.detach().cpu().numpy().reshape(-1)
    mean = np.asarray(pred["mean"], dtype=float).reshape(-1)
    if "ci_lower" in pred and "ci_upper" in pred:
        lower = np.asarray(pred["ci_lower"], dtype=float).reshape(-1)
        upper = np.asarray(pred["ci_upper"], dtype=float).reshape(-1)
    else:
        std = np.asarray(pred.get("std_total", pred["std"]), dtype=float).reshape(-1)
        lower = mean - 1.96 * std
        upper = mean + 1.96 * std
    truth = eta_truth(x_eval).detach().cpu().numpy().reshape(-1)
    pseudo_theta = torch.as_tensor(pseudo_true_theta_np(), dtype=torch.float64, device=x_eval.device)
    y_pseudo = eta_simulator(pack_x_theta(x_eval, pseudo_theta)).detach().cpu().numpy().reshape(-1)
    color = METHOD_COLORS.get(method_label, "#1f77b4")

    fig, ax = plt.subplots(figsize=(6.3, 3.7))
    ax.plot(x_np, truth, color="black", linewidth=2.0)
    ax.plot(x_np, mean, color=color, linewidth=2.0)
    ax.fill_between(x_np, lower, upper, color=color, alpha=0.18, linewidth=0.0)
    ax.plot(x_np, y_pseudo, color="0.55", linewidth=1.0, linestyle="--")
    ax.scatter(
        field["x_obs"].reshape(-1),
        field["y_obs"].reshape(-1),
        s=30,
        facecolors="white",
        edgecolors="black",
        linewidths=0.8,
        zorder=5,
    )
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$y(x)$")
    ax.set_xlim(*CASE03.x_bounds)
    ax.grid(True, color="#d9d9d9", linewidth=0.7, alpha=0.75)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    path = fig_dir / f"case03_{method_slug(method_label)}_prediction_nobs{int(n_obs):03d}_nsim{int(n_sim):03d}_seed{int(seed)}.svg"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return str(path)
