# -*- coding: utf-8 -*-
"""Run AngularRTKOH on Case04 with a PCA-GP FieldEmulator."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

CASE_DIR = Path(__file__).resolve().parent
ROOT = CASE_DIR.parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(CASE_DIR) not in sys.path:
    sys.path.insert(0, str(CASE_DIR))

from BayesCaliFramework.Discrepancy import KOHDiscrepancyConfig  # noqa: E402
from BayesCaliFramework.Wrapper import AngularRTKOH  # noqa: E402
from case04_run_utils import (  # noqa: E402
    CASE04,
    CASE_LABEL,
    DEFAULT_FIELD_DOE_DIR,
    DEFAULT_FIELD_DOE_SEEDS,
    DEFAULT_TRAINING_SIZES,
    THETA_COLUMNS,
    generate_observation_data,
    load_field_training_set,
    make_prediction_grid,
    make_run_seeds,
    prediction_metrics,
    pseudo_true_theta_np,
    resolve_device,
    save_artifact,
    set_seed,
    theta_metrics,
    train_field_emulator,
    write_json,
)

OUT_DIR = CASE_DIR / "outputs" / "angular_rtkoh"
METHOD_LABEL = "RTKOH-Angular"


def _as_array(value: Any) -> np.ndarray:
    return np.asarray(value, dtype=float)


def _compact_numeric(value: Any) -> dict[str, Any] | float | str | None:
    try:
        array = _as_array(value)
    except Exception:
        if isinstance(value, (str, int, float, bool)) or value is None:
            return value
        return str(type(value).__name__)
    if array.ndim == 0:
        return float(array)
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        return {"shape": list(array.shape), "finite_count": 0}
    return {
        "shape": list(array.shape),
        "min": float(np.min(finite)),
        "max": float(np.max(finite)),
        "mean": float(np.mean(finite)),
    }


def _compact_emulator_summary(summary: dict[str, Any]) -> dict[str, Any]:
    compact = {key: value for key, value in summary.items() if key != "gp_hyperparameters"}
    hyper = summary.get("gp_hyperparameters")
    if isinstance(hyper, dict):
        compact["gp_hyperparameters"] = {
            key: _compact_numeric(value)
            for key, value in hyper.items()
        }
    return compact


def _clean_nonfinite(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return _clean_nonfinite(value.detach().cpu().numpy())
    if isinstance(value, np.ndarray):
        return [_clean_nonfinite(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return _clean_nonfinite(value.item())
    if isinstance(value, float):
        return None if not np.isfinite(value) else value
    if isinstance(value, dict):
        return {str(key): _clean_nonfinite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean_nonfinite(item) for item in value]
    return value


def _outputscale_bounds(value: list[float] | None) -> tuple[float, float] | None:
    if value is None:
        return None
    if len(value) != 2:
        raise ValueError("outputscale bounds must contain exactly two values")
    lower, upper = float(value[0]), float(value[1])
    if not (0.0 < lower < upper):
        raise ValueError("outputscale bounds must satisfy 0 < lower < upper")
    return lower, upper


def _state_samples(model: AngularRTKOH) -> np.ndarray | None:
    if model.calibrator is None:
        return None
    return model.calibrator.get_samples().detach().cpu().numpy()


def _outputscale_samples(model: AngularRTKOH) -> np.ndarray | None:
    if model.calibrator is None:
        return None
    return model.calibrator.get_outputscale_samples_numpy()


def _build_model(
    *,
    emulator: Any,
    x_obs: torch.Tensor,
    y_field: torch.Tensor,
    args: argparse.Namespace,
    device: torch.device,
) -> AngularRTKOH:
    return AngularRTKOH(
        emulator=emulator,
        theta_prior=list(CASE04.theta_bounds),
        y_field=y_field,
        X_obs=x_obs,
        obs_noise_var=float(args.obs_noise_std) ** 2,
        discrepancy_config=KOHDiscrepancyConfig(
            kernel=args.discrepancy_kernel,
            matern_nu=2.5,
            ard=True,
            mean_type="zero",
            dtype=emulator.dtype,
            device=device,
        ),
        use_discrepancy=True,
        projection_ridge=float(args.projection_ridge),
        pinv_rcond=float(args.pinv_rcond),
        outputscale_bounds=_outputscale_bounds(args.outputscale_bounds),
        scale_prior=args.scale_prior,
        scale_prior_pilot_samples=int(args.scale_prior_pilot_samples),
        scale_prior_elite_fraction=float(args.scale_prior_elite_fraction),
        scale_prior_geometry_samples=int(args.scale_prior_geometry_samples),
        scale_prior_tail_probability=float(args.scale_prior_tail_probability),
        scale_prior_tail_scale=float(args.scale_prior_tail_scale),
        precision_eig_rtol=float(args.precision_eig_rtol),
        effective_dimension_rtol=float(args.effective_dimension_rtol),
        use_quadrature_weights=bool(args.use_quadrature_weights),
        use_sgasp_scaling=bool(args.use_sgasp_scaling),
        sgasp_scale_mode=args.sgasp_scale_mode,
        lambda_scale=args.lambda_scale,
        lambda_ratio_bounds=(float(args.lambda_ratio_lower), float(args.lambda_ratio_upper)),
    )


def _run_one(n_sim: int, doe_seed: int, args: argparse.Namespace, device: torch.device) -> dict[str, Any]:
    seeds = make_run_seeds(int(args.seed), int(doe_seed), int(n_sim))
    set_seed(int(seeds["run_seed"]))

    field_data = load_field_training_set(
        doe_dir=Path(args.doe_dir),
        seed=int(doe_seed),
        n_sim=int(n_sim),
        dtype=torch.float64,
        device=device,
    )
    set_seed(int(seeds["emulator_seed"]))
    emulator = train_field_emulator(
        theta_train=field_data["theta_train"],
        field_train=field_data["field_train"],
        field_points=field_data["field_points"],
        kernel=args.kernel,
        matern_nu=float(args.matern_nu),
        adam_steps=int(args.gp_adam_steps),
        adam_lr=float(args.gp_adam_lr),
        emulator_nugget=float(args.emulator_nugget),
        energy_threshold=float(args.pca_energy_threshold),
        n_components=args.pca_components,
        standardize_field=not args.no_standardize_field,
        dtype=torch.float64,
        device=device,
        verbose=args.verbose,
    )

    field = generate_observation_data(
        n_obs=int(args.n_observations),
        seed=int(seeds["observation_seed"]),
        dtype=torch.float64,
        device=device,
        obs_noise_std=float(args.obs_noise_std),
    )
    x_obs = torch.as_tensor(field["x_obs"], dtype=torch.float64, device=device)
    y_field = torch.as_tensor(field["y_obs"], dtype=torch.float64, device=device)
    model = _build_model(emulator=emulator, x_obs=x_obs, y_field=y_field, args=args, device=device)

    quadrature_points = None
    if args.quadrature_grid_size is not None:
        quadrature_points = make_prediction_grid(
            int(args.quadrature_grid_size),
            dtype=torch.float64,
            device=device,
        )

    start = time.perf_counter()
    model.fit(
        n_quadrature=None if args.n_quadrature is None else int(args.n_quadrature),
        quadrature_points=quadrature_points,
        n_particles=int(args.n_particles),
        n_mh_steps=int(args.n_mh_steps),
        initial_beta=float(args.initial_beta),
        target_cov=float(args.target_cov),
        adapt_beta=not args.no_adapt_beta,
        proposal_type=args.proposal_type,
        mcmc_verbose=args.verbose,
        seed=int(seeds["inference_seed"]),
    )
    elapsed_sec = time.perf_counter() - start

    theta_samples = model.posterior_samples()
    summary = model.posterior_summary()
    pred: dict[str, Any] | None = None
    pred_metrics: dict[str, float] | None = None
    x_eval_np: np.ndarray | None = None
    y_truth_eval: np.ndarray | None = None
    if not args.skip_prediction:
        set_seed(int(seeds["prediction_seed"]))
        x_eval = make_prediction_grid(int(args.prediction_grid_size), dtype=torch.float64, device=device)
        y_truth_eval = CASE04.truth_at(x_eval).detach().cpu().numpy().reshape(-1, 1)
        pred = model.predict_with_uncertainty(
            x_eval,
            n_samples=min(int(args.prediction_samples), int(theta_samples.shape[0])),
            include_obs_noise=bool(args.prediction_include_obs_noise),
        )
        pred_metrics = prediction_metrics(prediction=pred, x_eval=x_eval, y_truth=y_truth_eval)
        x_eval_np = x_eval.detach().cpu().numpy()

    projection_diag: dict[str, Any] | None = None
    if not args.skip_projection_diagnostics:
        try:
            projection_diag = model.projection_diagnostics()
        except Exception as exc:
            projection_diag = {"error": str(exc)}
    projection_diag = _clean_nonfinite(projection_diag)

    emulator_summary = emulator.summary()
    discrepancy_hyperparameters = _clean_nonfinite(model.discrepancy_hyperparameters())
    result = {
        "schema_version": 1,
        "method": METHOD_LABEL,
        "wrapper": "AngularRTKOH",
        "emulator": "FieldEmulator-PCA-GP",
        "case": CASE_LABEL,
        "n_observations": int(args.n_observations),
        "n_simulator_samples": int(n_sim),
        "doe_seed": int(doe_seed),
        "seed": int(seeds["run_seed"]),
        "base_seed": int(args.seed),
        "seeds": seeds,
        "config": vars(args).copy(),
        "device": str(device),
        "theta_columns": list(THETA_COLUMNS),
        "theta_bounds": [list(item) for item in CASE04.theta_bounds],
        "true_theta": list(CASE04.true_theta),
        "projection_theta": pseudo_true_theta_np(recompute=bool(args.recompute_projection)),
        "obs_noise_std": float(args.obs_noise_std),
        "closure": "angular_second_moment",
        "use_sgasp_scaling": bool(args.use_sgasp_scaling),
        "sgasp_scale_mode": args.sgasp_scale_mode,
        "lambda_scale": args.lambda_scale,
        "field_doe_path": str(field_data["path"]),
        "field_doe_metadata": {
            "grid_size": int(field_data["grid_size"]),
            "field_dim": int(field_data["field_train"].shape[1]),
            "n_steps": int(field_data["n_steps"]),
            "dt": float(field_data["dt"]),
        },
        "emulator_summary": emulator_summary,
        "emulator_summary_compact": _compact_emulator_summary(emulator_summary),
        "discrepancy_hyperparameters": discrepancy_hyperparameters,
        "projection_diagnostics": projection_diag,
        "posterior_summary": summary,
        "calibration_metrics": theta_metrics(theta_samples),
        "prediction_metrics": pred_metrics,
        "elapsed_sec": float(elapsed_sec),
        "X_obs": field["x_obs"],
        "y_obs": field["y_obs"],
        "y_true_obs": field["y_true"],
        "theta_train": field_data["theta_train"].detach().cpu().numpy(),
        "field_train_shape": list(field_data["field_train"].shape),
        "field_points": field_data["field_points"].detach().cpu().numpy(),
        "theta_samples": theta_samples,
        "state_samples": _state_samples(model),
        "outputscale_samples": _outputscale_samples(model),
        "quadrature_points": None if quadrature_points is None else quadrature_points.detach().cpu().numpy(),
        "x_eval": x_eval_np,
        "y_truth_eval": y_truth_eval,
        "prediction": pred,
    }

    run_tag = "quick_" if bool(getattr(args, "quick", False)) else ""
    artifact_path = OUT_DIR / (
        f"case04_angular_rtkoh_{run_tag}nobs{int(args.n_observations):03d}_"
        f"nsim{int(n_sim):03d}_doeseed{int(doe_seed)}.pt"
    )
    result["artifact_path"] = save_artifact(artifact_path, result)

    index_path = OUT_DIR / (
        f"case04_angular_rtkoh_{run_tag}nobs{int(args.n_observations):03d}_"
        f"nsim{int(n_sim):03d}_doeseed{int(doe_seed)}.json"
    )
    write_json(
        index_path,
        {
            key: result[key]
            for key in (
                "schema_version",
                "method",
                "wrapper",
                "emulator",
                "case",
                "n_observations",
                "n_simulator_samples",
                "doe_seed",
                "seed",
                "seeds",
                "config",
                "device",
                "theta_columns",
                "theta_bounds",
                "true_theta",
                "projection_theta",
                "obs_noise_std",
                "closure",
                "use_sgasp_scaling",
                "sgasp_scale_mode",
                "lambda_scale",
                "field_doe_path",
                "field_doe_metadata",
                "emulator_summary_compact",
                "discrepancy_hyperparameters",
                "projection_diagnostics",
                "posterior_summary",
                "calibration_metrics",
                "prediction_metrics",
                "elapsed_sec",
                "artifact_path",
            )
        },
    )
    result["index_path"] = str(index_path)
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--doe-dir", type=Path, default=DEFAULT_FIELD_DOE_DIR)
    parser.add_argument("--doe-seeds", type=int, nargs="+", default=list(DEFAULT_FIELD_DOE_SEEDS))
    parser.add_argument("--n-sim", type=int, nargs="+", default=list(DEFAULT_TRAINING_SIZES))
    parser.add_argument("--seed", type=int, default=20260614)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--cuda-memory-fraction", type=float, default=0.8)
    parser.add_argument("--n-observations", type=int, default=CASE04.n_observations)
    parser.add_argument("--obs-noise-std", type=float, default=CASE04.obs_noise_std)
    parser.add_argument("--emulator-nugget", type=float, default=CASE04.emulator_nugget)
    parser.add_argument("--kernel", type=str, default="matern", choices=["rbf", "matern"])
    parser.add_argument("--matern-nu", type=float, default=2.5)
    parser.add_argument("--gp-adam-steps", type=int, default=260)
    parser.add_argument("--gp-adam-lr", type=float, default=0.03)
    parser.add_argument("--pca-energy-threshold", type=float, default=0.999)
    parser.add_argument("--pca-components", type=int, default=None)
    parser.add_argument("--no-standardize-field", action="store_true")
    parser.add_argument("--discrepancy-kernel", type=str, default="rbf", choices=["rbf", "matern"])
    parser.add_argument("--n-quadrature", type=int, default=None)
    parser.add_argument("--quadrature-grid-size", type=int, default=None)
    parser.add_argument("--projection-ridge", type=float, default=1e-8)
    parser.add_argument("--pinv-rcond", type=float, default=1e-10)
    parser.add_argument("--outputscale-bounds", type=float, nargs=2, default=None)
    parser.add_argument("--scale-prior", type=str, default="pc")
    parser.add_argument("--scale-prior-pilot-samples", type=int, default=128)
    parser.add_argument("--scale-prior-elite-fraction", type=float, default=0.2)
    parser.add_argument("--scale-prior-geometry-samples", type=int, default=16)
    parser.add_argument("--scale-prior-tail-probability", type=float, default=0.1)
    parser.add_argument("--scale-prior-tail-scale", type=float, default=1.0)
    parser.add_argument("--precision-eig-rtol", type=float, default=1.0e-10)
    parser.add_argument("--effective-dimension-rtol", type=float, default=1.0e-8)
    parser.add_argument("--use-quadrature-weights", action="store_true")
    parser.add_argument("--use-sgasp-scaling", action="store_true")
    parser.add_argument("--sgasp-scale-mode", type=str, default="ratio", choices=["kernel", "ratio"])
    parser.add_argument("--lambda-scale", type=float, default=None)
    parser.add_argument("--lambda-ratio-lower", type=float, default=1.0e-4)
    parser.add_argument("--lambda-ratio-upper", type=float, default=1.0e4)
    parser.add_argument("--n-particles", type=int, default=400)
    parser.add_argument("--n-mh-steps", type=int, default=5)
    parser.add_argument("--initial-beta", type=float, default=0.20)
    parser.add_argument("--target-cov", type=float, default=1.0)
    parser.add_argument("--proposal-type", type=str, default="hybrid_mixture")
    parser.add_argument("--prediction-grid-size", type=int, default=24)
    parser.add_argument("--prediction-samples", type=int, default=80)
    parser.add_argument("--prediction-include-obs-noise", action="store_true")
    parser.add_argument("--skip-prediction", action="store_true")
    parser.add_argument("--skip-projection-diagnostics", action="store_true")
    parser.add_argument("--recompute-projection", action="store_true")
    parser.add_argument("--no-adapt-beta", action="store_true")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def run_angular_rtkoh_case04(args: argparse.Namespace | None = None) -> list[dict[str, Any]]:
    if args is None:
        args = parse_args()
    if args.quick:
        args.doe_seeds = [int(args.doe_seeds[0])]
        args.n_sim = [int(args.n_sim[0])]
        args.n_particles = min(int(args.n_particles), 32)
        args.n_mh_steps = min(int(args.n_mh_steps), 1)
        args.prediction_grid_size = min(int(args.prediction_grid_size), 8)
        args.prediction_samples = min(int(args.prediction_samples), 8)
        args.gp_adam_steps = min(int(args.gp_adam_steps), 20)
        args.scale_prior_pilot_samples = min(int(args.scale_prior_pilot_samples), 24)
        args.scale_prior_geometry_samples = min(int(args.scale_prior_geometry_samples), 4)

    device = resolve_device(args.device, args.cuda_memory_fraction)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    for doe_seed in args.doe_seeds:
        for n_sim in args.n_sim:
            print(
                f"[{METHOD_LABEL}] case04, n_obs={int(args.n_observations)}, "
                f"n_sim={int(n_sim)}, doe_seed={int(doe_seed)}, "
                "closure=angular_second_moment, "
                f"sgasp_scaling={int(bool(args.use_sgasp_scaling))}, "
                f"sgasp_mode={args.sgasp_scale_mode}, device={device}"
            )
            result = _run_one(int(n_sim), int(doe_seed), args, device)
            metrics = result["calibration_metrics"]
            pred_metrics = result.get("prediction_metrics") or {}
            theta_mean = [
                metrics.get(f"{name}_mean", np.nan)
                for name in THETA_COLUMNS
            ]
            diag = result.get("projection_diagnostics") or {}
            print(
                "  theta_mean="
                f"({theta_mean[0]:.5f}, {theta_mean[1]:.5f}, {theta_mean[2]:.5f}, {theta_mean[3]:.5f}), "
                f"dist_proj={metrics.get('posterior_mean_normalized_distance_to_projection', np.nan):.4f}, "
                f"rmse={pred_metrics.get('prediction_rmse', np.nan):.4e}, "
                f"closure_trace={float(diag.get('shrinkage_trace', float('nan'))):.3f}, "
                f"elapsed={float(result['elapsed_sec']):.2f}s, "
                f"artifact={result['artifact_path']}"
            )
            results.append(result)
    return results


def main() -> None:
    run_angular_rtkoh_case04(parse_args())


if __name__ == "__main__":
    main()
