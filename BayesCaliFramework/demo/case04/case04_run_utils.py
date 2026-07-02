# -*- coding: utf-8 -*-
"""Shared utilities for Case04 calibration runners."""
from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

from BayesCaliFramework.Simulator.gp_model import GPModelConfig
from BayesCaliFramework.Simulator.gp_training import FieldEmulator, FieldEmulatorConfig
from problem_definition import (
    CASE04,
    DEFAULT_DT,
    DEFAULT_GRID_SIZE,
    DEFAULT_N_STEPS,
    OBS_NOISE_STD,
    THETA_BOUNDS,
    TRUE_THETA,
    eta_simulator,
    eta_truth,
    least_squares_pseudo_true,
    make_observation_points,
    make_uniform_grid,
    pack_x_theta,
)

CASE_LABEL = "case04_gray_scott_pde"
DEFAULT_FIELD_DOE_DIR = Path(__file__).resolve().parent / "outputs" / "field_doe"
DEFAULT_FIELD_DOE_SEEDS = (2026061401, 2026061402, 2026061403, 2026061404, 2026061405)
DEFAULT_TRAINING_SIZES = (32, 64, 128, 256)
THETA_COLUMNS = ("D_u", "D_v", "F", "k")
REFERENCE_PROJECTION_THETA = (0.15665, 0.08053, 0.04109, 0.05985)
_PSEUDO_TRUE_CACHE: np.ndarray | None = None


def set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def resolve_device(device_name: str, cuda_memory_fraction: float | None = 0.8) -> torch.device:
    if str(device_name).startswith("cuda") and not torch.cuda.is_available():
        print("[case04] CUDA requested but unavailable, falling back to CPU.")
        return torch.device("cpu")
    device = torch.device(device_name)
    if device.type == "cuda":
        fraction = cuda_memory_fraction
        if fraction is None:
            env_fraction = os.environ.get("CASE04_CUDA_MEMORY_FRACTION")
            fraction = float(env_fraction) if env_fraction else None
        if fraction is not None:
            value = float(fraction)
            if value <= 0.0:
                return device
            if value > 1.0:
                raise ValueError("--cuda-memory-fraction must be in (0, 1], or <=0 to disable.")
            device_index = torch.cuda.current_device() if device.index is None else int(device.index)
            torch.cuda.set_device(device_index)
            torch.cuda.set_per_process_memory_fraction(value, device=device_index)
            props = torch.cuda.get_device_properties(device_index)
            limit_gb = props.total_memory * value / (1024**3)
            print(f"[case04] CUDA:{device_index} memory fraction limited to {value:.2f} (~{limit_gb:.2f} GiB).")
    return device


def make_run_seeds(base_seed: int, doe_seed: int, n_sim: int) -> dict[str, int]:
    run_seed = int(base_seed + (int(doe_seed) % 100000) + 10 * int(n_sim))
    return {
        "base_seed": int(base_seed),
        "doe_seed": int(doe_seed),
        "run_seed": run_seed,
        "observation_seed": run_seed + 101,
        "emulator_seed": run_seed + 202,
        "inference_seed": run_seed + 303,
        "prediction_seed": run_seed + 404,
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
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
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
        return {str(key): artifact_payload(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [artifact_payload(item) for item in value]
    return value


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jsonable(payload), indent=2), encoding="utf-8")


def save_artifact(path: Path, payload: dict[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(artifact_payload(payload), path)
    return str(path)


def field_doe_path(doe_dir: Path, seed: int, n_sim: int) -> Path:
    return Path(doe_dir) / f"case04_field_doe_seed{int(seed)}_n{int(n_sim):03d}.npz"


def load_field_training_set(
    *,
    doe_dir: Path,
    seed: int,
    n_sim: int,
    dtype: torch.dtype,
    device: torch.device,
) -> dict[str, Any]:
    path = field_doe_path(Path(doe_dir), int(seed), int(n_sim))
    if not path.exists():
        raise FileNotFoundError(
            f"missing Case04 field DoE file: {path}. "
            "Run generate_fixed_field_training_sets.py first."
        )
    data = np.load(path, allow_pickle=False)
    theta_train = torch.as_tensor(data["theta_train"], dtype=dtype, device=device)
    field_train = torch.as_tensor(data["field_train"], dtype=dtype, device=device)
    field_points = torch.as_tensor(data["field_points"], dtype=dtype, device=device)
    return {
        "path": path,
        "theta_train": theta_train,
        "field_train": field_train,
        "field_points": field_points,
        "seed": int(np.asarray(data["seed"]).item()),
        "n_sim": int(np.asarray(data["n_sim"]).item()),
        "grid_size": int(np.asarray(data["grid_size"]).item()),
        "n_steps": int(np.asarray(data["n_steps"]).item()),
        "dt": float(np.asarray(data["dt"]).item()),
        "theta_bounds": np.asarray(data["theta_bounds"], dtype=float),
    }


def generate_observation_data(
    *,
    n_obs: int,
    seed: int,
    dtype: torch.dtype,
    device: torch.device,
    obs_noise_std: float = OBS_NOISE_STD,
) -> dict[str, np.ndarray]:
    x_obs = make_observation_points(int(n_obs), dtype=dtype, device=device)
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


def train_field_emulator(
    *,
    theta_train: torch.Tensor,
    field_train: torch.Tensor,
    field_points: torch.Tensor,
    kernel: str,
    matern_nu: float,
    adam_steps: int,
    adam_lr: float,
    emulator_nugget: float,
    energy_threshold: float,
    n_components: int | None,
    standardize_field: bool,
    dtype: torch.dtype,
    device: torch.device,
    verbose: bool,
) -> FieldEmulator:
    gp_config = GPModelConfig(
        kernel=kernel,  # type: ignore[arg-type]
        matern_nu=float(matern_nu),
        use_ard=True,
        learn_noise=False,
        deterministic_noise=float(emulator_nugget),
        normalize_inputs=True,
        standardize_outputs=True,
        adam_steps=int(adam_steps),
        adam_lr=float(adam_lr),
    )
    emulator = FieldEmulator(
        FieldEmulatorConfig(
            reduction_method="pca",
            n_components=n_components,
            energy_threshold=float(energy_threshold),
            standardize_field=bool(standardize_field),
            gp_config=gp_config,
            dtype=dtype,
            device=device,
            verbose=bool(verbose),
        )
    )
    return emulator.fit(theta_train, field_train, field_points=field_points)


def pseudo_true_theta_np(*, recompute: bool = False) -> np.ndarray:
    global _PSEUDO_TRUE_CACHE
    if not recompute:
        return np.asarray(REFERENCE_PROJECTION_THETA, dtype=float).copy()
    if _PSEUDO_TRUE_CACHE is None:
        _PSEUDO_TRUE_CACHE = least_squares_pseudo_true().detach().cpu().numpy().reshape(4)
    return _PSEUDO_TRUE_CACHE.copy()


def residual_at_projection(x_eval: torch.Tensor) -> torch.Tensor:
    theta = torch.as_tensor(pseudo_true_theta_np(), dtype=x_eval.dtype, device=x_eval.device)
    return eta_truth(x_eval).reshape(-1) - eta_simulator(pack_x_theta(x_eval, theta)).reshape(-1)


def theta_metrics(theta_samples: np.ndarray) -> dict[str, float]:
    samples = np.asarray(theta_samples, dtype=float).reshape(-1, 4)
    samples = samples[np.all(np.isfinite(samples), axis=1)]
    if samples.size == 0:
        return {"theta_sample_count": 0.0}

    true_theta = np.asarray(TRUE_THETA, dtype=float).reshape(4)
    pseudo_theta = pseudo_true_theta_np()
    bounds = np.asarray(THETA_BOUNDS, dtype=float)
    widths = bounds[:, 1] - bounds[:, 0]
    mean = np.mean(samples, axis=0)
    std = np.std(samples, axis=0)
    norm_dist_true = np.linalg.norm((mean - true_theta) / widths)
    norm_dist_pseudo = np.linalg.norm((mean - pseudo_theta) / widths)
    result: dict[str, float] = {
        "theta_sample_count": float(samples.shape[0]),
        "posterior_mean_distance_to_true": float(np.linalg.norm(mean - true_theta)),
        "posterior_mean_distance_to_projection": float(np.linalg.norm(mean - pseudo_theta)),
        "posterior_mean_normalized_distance_to_true": float(norm_dist_true),
        "posterior_mean_normalized_distance_to_projection": float(norm_dist_pseudo),
    }
    for idx, name in enumerate(THETA_COLUMNS):
        result[f"{name}_mean"] = float(mean[idx])
        result[f"{name}_std"] = float(std[idx])
    normalized_to_projection = np.linalg.norm((samples - pseudo_theta.reshape(1, 4)) / widths.reshape(1, 4), axis=1)
    result["mass_within_0p25_normalized_projection"] = float(np.mean(normalized_to_projection <= 0.25))
    result["mass_within_0p50_normalized_projection"] = float(np.mean(normalized_to_projection <= 0.50))
    return result


def prediction_metrics(
    *,
    prediction: dict[str, Any],
    x_eval: torch.Tensor,
    y_truth: np.ndarray | None = None,
) -> dict[str, float]:
    truth = eta_truth(x_eval).detach().cpu().numpy().reshape(-1) if y_truth is None else np.asarray(y_truth).reshape(-1)
    mean = np.asarray(prediction["mean"], dtype=float).reshape(-1)
    std = np.asarray(prediction["std"], dtype=float).reshape(-1)
    error = mean - truth
    return {
        "prediction_rmse": float(np.sqrt(np.mean(error**2))),
        "prediction_mae": float(np.mean(np.abs(error))),
        "prediction_max_abs": float(np.max(np.abs(error))),
        "prediction_mean_std": float(np.mean(std)),
    }


def make_prediction_grid(
    n_grid: int,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    return make_uniform_grid(int(n_grid), include_boundary=True, dtype=dtype, device=device)


__all__ = [
    "CASE04",
    "CASE_LABEL",
    "DEFAULT_DT",
    "DEFAULT_FIELD_DOE_DIR",
    "DEFAULT_FIELD_DOE_SEEDS",
    "DEFAULT_GRID_SIZE",
    "DEFAULT_N_STEPS",
    "DEFAULT_TRAINING_SIZES",
    "REFERENCE_PROJECTION_THETA",
    "THETA_COLUMNS",
    "artifact_payload",
    "field_doe_path",
    "generate_observation_data",
    "jsonable",
    "load_field_training_set",
    "make_prediction_grid",
    "make_run_seeds",
    "prediction_metrics",
    "pseudo_true_theta_np",
    "residual_at_projection",
    "resolve_device",
    "save_artifact",
    "set_seed",
    "theta_metrics",
    "train_field_emulator",
    "write_json",
]
