# -*- coding: utf-8 -*-
"""Shared utilities for demo Case02 runners."""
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
    CASE02,
    deterministic_l2_mismatch,
    eta_simulator,
    eta_truth,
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
CASE_LABEL = "case02_poisson_fourier_bimodal"
_PSEUDO_TRUE_CACHE: float | None = None
_PSEUDO_TRUE_VALUES_CACHE: np.ndarray | None = None


def _prediction_interval(prediction: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = np.asarray(prediction["mean"], dtype=float).reshape(-1)
    if "ci_lower" in prediction and "ci_upper" in prediction:
        lower = np.asarray(prediction["ci_lower"], dtype=float).reshape(-1)
        upper = np.asarray(prediction["ci_upper"], dtype=float).reshape(-1)
    else:
        std = np.asarray(prediction.get("std_total", prediction["std"]), dtype=float).reshape(-1)
        lower = mean - 1.96 * std
        upper = mean + 1.96 * std
    return mean, lower, upper


def pseudo_true_theta_values(n_grid: int = 3001) -> np.ndarray:
    """Return all grid-resolved L2 pseudo-true theta values.

    Case02 has two equivalent L2 minimizers at theta=1 and theta=2.  The
    residual reference uses the smaller minimizer for deterministic plotting.
    """
    global _PSEUDO_TRUE_VALUES_CACHE
    if _PSEUDO_TRUE_VALUES_CACHE is None:
        lower, upper = CASE02.theta_bounds
        theta_grid = torch.linspace(float(lower), float(upper), int(n_grid), dtype=torch.float64)
        mismatch = deterministic_l2_mismatch(theta_grid).detach().cpu()
        best = float(torch.min(mismatch).item())
        tol = max(1e-10, 1e-8 * max(abs(best), 1.0))
        candidates = theta_grid[torch.abs(mismatch - best) <= tol].detach().cpu().numpy()
        if candidates.size == 0:
            candidates = np.asarray([float(theta_grid[int(torch.argmin(mismatch))].item())], dtype=float)
        _PSEUDO_TRUE_VALUES_CACHE = np.unique(np.round(candidates.astype(float), decimals=12))
    return _PSEUDO_TRUE_VALUES_CACHE.copy()


def pseudo_true_theta_float() -> float:
    global _PSEUDO_TRUE_CACHE
    if _PSEUDO_TRUE_CACHE is None:
        _PSEUDO_TRUE_CACHE = float(np.min(pseudo_true_theta_values()))
    return float(_PSEUDO_TRUE_CACHE)


def pseudo_residual(x_eval: torch.Tensor) -> torch.Tensor:
    x = torch.as_tensor(x_eval, dtype=torch.float64, device=x_eval.device)
    theta = torch.full_like(x, pseudo_true_theta_float())
    return eta_truth(x).reshape(-1) - eta_simulator(pack_x_theta(x, theta)).reshape(-1)


def set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def resolve_device(device_name: str) -> torch.device:
    if str(device_name).startswith("cuda") and not torch.cuda.is_available():
        print("[case02] CUDA requested but unavailable, falling back to CPU.")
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


def method_slug(method_label: str) -> str:
    return str(method_label).strip().lower().replace("-", "_").replace(" ", "_")


def make_result_index(result: dict[str, Any]) -> dict[str, Any]:
    keys = [
        "schema_version",
        "method",
        "case",
        "n_observations",
        "n_simulator_samples",
        "seed",
        "base_seed",
        "seeds",
        "config",
        "device",
        "theta_bounds",
        "pseudo_true_theta",
        "pseudo_true_theta_candidates",
        "obs_noise_std",
        "mode_metrics",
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
        "std_decomposition_figure_path",
    ]
    return {key: result[key] for key in keys if key in result}


def generate_simulator_data(n_sim: int, seed: int, device: torch.device) -> dict[str, np.ndarray]:
    X_sim = make_field_sobol_design(
        int(n_sim),
        theta_bounds=CASE02.theta_bounds,
        seed=int(seed),
        dtype=torch.float64,
        device=device,
    )
    y_sim = eta_simulator(X_sim).reshape(-1, 1)
    return {
        "X_sim": X_sim.detach().cpu().numpy(),
        "x_sim": X_sim[:, 0:1].detach().cpu().numpy(),
        "theta_sim": X_sim[:, 1:2].detach().cpu().numpy(),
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


def bounded_logit_kde_density(
    samples: np.ndarray,
    grid: np.ndarray,
    *,
    lower: float,
    upper: float,
    bw_method: float,
) -> np.ndarray | None:
    samples = np.asarray(samples, dtype=float).reshape(-1)
    samples = samples[np.isfinite(samples)]
    if samples.size < 3:
        return None
    eps = 1e-6
    width = float(upper - lower)
    clipped = np.clip(samples, lower + eps * width, upper - eps * width)
    z = np.clip((clipped - lower) / width, eps, 1.0 - eps)
    u = np.log(z / (1.0 - z))
    try:
        kde = gaussian_kde(u, bw_method=bw_method)
    except Exception:
        return None

    zg = np.clip((np.asarray(grid, dtype=float) - lower) / width, eps, 1.0 - eps)
    ug = np.log(zg / (1.0 - zg))
    density_u = kde(ug)
    return density_u / (width * zg * (1.0 - zg))


def summary_value(summary: dict[str, Any], primary: str, fallback: str | None = None) -> np.ndarray:
    if primary in summary:
        return np.asarray(summary[primary], dtype=float).reshape(-1)
    if fallback is not None and fallback in summary:
        return np.asarray(summary[fallback], dtype=float).reshape(-1)
    return np.asarray([], dtype=float)


def mode_metrics(theta_samples: np.ndarray, split: float = CASE02.mode_split) -> dict[str, float]:
    samples = np.asarray(theta_samples, dtype=float).reshape(-1)
    samples = samples[np.isfinite(samples)]
    if samples.size == 0:
        return {
            "mode_split": float(split),
            "left_mode_weight": float("nan"),
            "right_mode_weight": float("nan"),
            "theta_sample_count": 0.0,
        }
    left = samples < float(split)
    right = ~left
    return {
        "mode_split": float(split),
        "left_mode_weight": float(np.mean(left)),
        "right_mode_weight": float(np.mean(right)),
        "left_mode_mean": float(np.mean(samples[left])) if np.any(left) else float("nan"),
        "right_mode_mean": float(np.mean(samples[right])) if np.any(right) else float("nan"),
        "theta_sample_count": float(samples.size),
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


def discrepancy_posterior_metrics(
    x_eval: torch.Tensor,
    posterior: dict[str, Any],
) -> dict[str, float]:
    mean = np.asarray(posterior["mean"], dtype=float).reshape(-1)
    truth = pseudo_residual(x_eval).detach().cpu().numpy().reshape(-1)
    error = mean - truth
    std = np.asarray(posterior.get("std_total", posterior["std"]), dtype=float).reshape(-1)
    return {
        "discrepancy_rmse": float(np.sqrt(np.mean(error**2))),
        "discrepancy_mae": float(np.mean(np.abs(error))),
        "discrepancy_max_abs": float(np.max(np.abs(error))),
        "discrepancy_mean_std": float(np.mean(std)),
        "pseudo_true_theta": pseudo_true_theta_float(),
    }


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
    samples = np.asarray(theta_samples, dtype=float).reshape(-1)
    samples = samples[np.isfinite(samples)]
    lower, upper = CASE02.theta_bounds
    theta_grid = np.linspace(lower, upper, 900)
    density = bounded_logit_kde_density(
        samples,
        theta_grid,
        lower=float(lower),
        upper=float(upper),
        bw_method=float(kde_bw),
    )

    ci_lower = summary_value(summary, "theta_ci_lower", "ci_lower")
    ci_upper = summary_value(summary, "theta_ci_upper", "ci_upper")
    median = summary_value(summary, "theta_median", "median")
    median_value = float(median[0]) if median.size else float(np.median(samples))

    color = METHOD_COLORS.get(method_label, "#1f77b4")
    fig, ax = plt.subplots(figsize=(6.1, 3.5))
    if density is not None and np.isfinite(density).any() and float(np.nanmax(density)) > 0.0:
        ax.plot(theta_grid, density, color=color, linewidth=2.0, label=f"{method_label} KDE")
        ax.fill_between(theta_grid, 0.0, density, color=color, alpha=0.16, linewidth=0.0)
        ymax = float(np.nanmax(density))
    else:
        ax.hist(samples, bins=30, range=(lower, upper), density=True, color=color, alpha=0.24)
        ymax = float(ax.get_ylim()[1])

    mismatch = deterministic_l2_mismatch(torch.as_tensor(theta_grid, dtype=torch.float64)).detach().cpu().numpy()
    mismatch = mismatch / max(float(np.nanmax(mismatch)), 1e-12)
    ax2 = ax.twinx()
    ax2.plot(theta_grid, mismatch, color="0.55", linewidth=1.0, linestyle="--", label=r"$L^2$ mismatch")
    ax2.set_ylabel("normalized mismatch", color="0.35")
    ax2.tick_params(axis="y", colors="0.35")
    ax2.spines["top"].set_visible(False)

    if ci_lower.size and ci_upper.size:
        ax.axvspan(float(ci_lower[0]), float(ci_upper[0]), color="0.4", alpha=0.08, linewidth=0.0)
    ax.axvline(float(median_value), color="black", linewidth=1.15, label="median")
    ax.axvline(float(CASE02.mode_split), color="0.2", linestyle=":", linewidth=1.0, label="mode split")

    ax.set_xlabel(r"$\theta$")
    ax.set_ylabel("posterior density")
    ax.set_xlim(float(lower), float(upper))
    ax.set_ylim(bottom=0.0)
    ax.grid(True, color="#d9d9d9", linewidth=0.7, alpha=0.75)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    path = fig_dir / f"case02_{method_slug(method_label)}_theta_kde_nobs{int(n_obs):03d}_nsim{int(n_sim):03d}_seed{int(seed)}.svg"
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
    mean, lower, upper = _prediction_interval(pred)
    truth = eta_truth(x_eval).detach().cpu().numpy().reshape(-1)
    color = METHOD_COLORS.get(method_label, "#1f77b4")

    fig, ax = plt.subplots(figsize=(6.3, 3.7))
    ax.plot(x_np, truth, color="black", linewidth=2.0, label=r"$\zeta(x)$")
    ax.plot(x_np, mean, color=color, linewidth=2.0, label=method_label)
    ax.fill_between(x_np, lower, upper, color=color, alpha=0.18, linewidth=0.0)
    ax.scatter(
        field["x_obs"].reshape(-1),
        field["y_obs"].reshape(-1),
        s=30,
        facecolors="white",
        edgecolors="black",
        linewidths=0.8,
        zorder=5,
        label=r"$y^{obs}$",
    )

    for theta_ref, style in [(1.0, ":"), (2.0, "--")]:
        y_ref = eta_simulator(pack_x_theta(x_eval, torch.full_like(x_eval, theta_ref))).detach().cpu().numpy().reshape(-1)
        ax.plot(x_np, y_ref, color="0.65", linewidth=0.9, linestyle=style, alpha=0.9)

    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$y(x)$")
    ax.set_xlim(0.0, 1.0)
    ax.grid(True, color="#d9d9d9", linewidth=0.7, alpha=0.75)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=9)

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    path = fig_dir / f"case02_{method_slug(method_label)}_prediction_nobs{int(n_obs):03d}_nsim{int(n_sim):03d}_seed{int(seed)}.svg"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return str(path)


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
    mean, lower, upper = _prediction_interval(posterior)
    truth = pseudo_residual(x_eval).detach().cpu().numpy().reshape(-1)
    color = METHOD_COLORS.get(method_label, "#1f77b4")

    fig, ax = plt.subplots(figsize=(6.3, 3.05))
    ax.plot(x_np, truth, color="black", linewidth=1.8)
    ax.plot(x_np, mean, color=color, linewidth=1.8)
    ax.fill_between(x_np, lower, upper, color=color, alpha=0.18, linewidth=0.0)
    ax.axhline(0.0, color="0.45", linewidth=0.7)
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$\delta(x)$")
    ax.set_xlim(*CASE02.x_bounds)
    ax.grid(True, color="#d9d9d9", linewidth=0.7, alpha=0.75)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    path = fig_dir / f"case02_{method_slug(method_label)}_discrepancy_nobs{int(n_obs):03d}_nsim{int(n_sim):03d}_seed{int(seed)}.svg"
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
    palettes = {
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
    series = palettes.get(method_label, palettes["RTKOH-POGC"])

    fig, ax = plt.subplots(figsize=(3.35, 2.6))
    fig.subplots_adjust(left=0.16, right=0.97, bottom=0.17, top=0.96)
    for label, key, color, linestyle in series:
        if key not in prediction:
            continue
        ax.plot(
            x_np,
            np.asarray(prediction[key], dtype=float).reshape(-1),
            color=color,
            linestyle=linestyle,
            linewidth=1.45,
            label=label,
        )
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$\mathrm{STD}$")
    ax.set_xlim(*CASE02.x_bounds)
    ax.set_ylim(bottom=0.0)
    ax.grid(True, color="#dedede", linewidth=0.5, alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="upper right", prop={"family": "Times New Roman", "size": 6.5})

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    path = fig_dir / f"case02_{method_slug(method_label)}_std_decomposition_nobs{int(n_obs):03d}_nsim{int(n_sim):03d}_seed{int(seed)}.svg"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def plot_geometry_diagnostics(
    *,
    method_label: str,
    out_dir: Path,
    n_obs: int,
    n_sim: int,
    seed: int,
    x_eval: torch.Tensor,
    prediction: dict[str, Any],
) -> str | None:
    del method_label
    series = [
        (r"$|\Delta K_{\mathrm{geom}}|$", "geometry_correction_abs_mean", "#08306b", "-"),
        (r"$\Delta K_{\mathrm{geom}}^{+}$", "geometry_correction_positive_mean", "#2171b5", "--"),
        (r"$\Delta K_{\mathrm{geom}}^{-}$", "geometry_correction_negative_mean", "#6baed6", ":"),
    ]
    available = [(label, key, color, linestyle) for label, key, color, linestyle in series if key in prediction]
    if not available:
        return None

    x_np = x_eval.detach().cpu().numpy().reshape(-1)
    fig, ax = plt.subplots(figsize=(3.35, 2.6))
    fig.subplots_adjust(left=0.16, right=0.97, bottom=0.17, top=0.96)
    for label, key, color, linestyle in available:
        ax.plot(
            x_np,
            np.asarray(prediction[key], dtype=float).reshape(-1),
            color=color,
            linestyle=linestyle,
            linewidth=1.35,
            label=label,
        )
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$\Delta K_{\mathrm{geom}}$")
    ax.set_xlim(*CASE02.x_bounds)
    ax.set_ylim(bottom=0.0)
    ax.grid(True, color="#dedede", linewidth=0.5, alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="upper right", prop={"family": "Times New Roman", "size": 6.2})

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    path = fig_dir / f"case02_rtkoh_pogc_geometry_diagnostics_nobs{int(n_obs):03d}_nsim{int(n_sim):03d}_seed{int(seed)}.svg"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return str(path)
