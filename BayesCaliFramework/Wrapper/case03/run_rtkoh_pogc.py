# -*- coding: utf-8 -*-
"""Run POGC-RTKOH on demo Case03."""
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

from BayesCaliFramework.Wrapper import RTKOHPOGC  # noqa: E402
from case03_run_utils import (  # noqa: E402
    CASE03,
    CASE_LABEL,
    DEFAULT_OBSERVATION_NOISE_STD,
    EMULATOR_NUGGET,
    discrepancy_posterior_metrics,
    generate_field_data,
    make_run_seeds,
    make_uniform_grid,
    nominal_reference_curve,
    observation_noise_variance,
    plot_discrepancy,
    plot_prediction,
    plot_std_decomposition,
    plot_theta_kde,
    prediction_metrics,
    resolve_device,
    save_artifact,
    set_seed,
    theta_metrics,
    train_scalar_emulator,
)

OUT_DIR = CASE_DIR / "outputs" / "rtkoh_pogc"
METHOD_LABEL = "RTKOH-POGC"
DEFAULT_N_OBS = len(CASE03.observation_x)


def _prediction_geometry_diagnostics(prediction: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in prediction.items() if key.startswith("geometry_")}


def _run_one(n_obs: int, n_sim: int, args: argparse.Namespace, device: torch.device) -> dict[str, Any]:
    seeds = make_run_seeds(args.seed, n_obs, n_sim)
    run_seed = int(seeds["run_seed"])
    set_seed(run_seed)

    emulator, sim_data = train_scalar_emulator(
        n_sim=int(n_sim),
        seed=run_seed,
        device=device,
        kernel=args.emulator_kernel,
        adam_steps=int(args.emulator_adam_steps),
        emulator_nugget=EMULATOR_NUGGET,
        verbose=args.verbose,
    )
    field = generate_field_data(int(n_obs), device)
    X_obs = torch.as_tensor(field["x_obs"], dtype=emulator.dtype, device=device)
    y_field = torch.as_tensor(field["y_obs"], dtype=emulator.dtype, device=device)
    obs_noise_var = observation_noise_variance(
        field["y_obs"],
        obs_noise_std=float(args.obs_noise_std),
        relative=not args.absolute_obs_noise,
    )

    model = RTKOHPOGC(
        emulator=emulator,
        theta_prior=list(CASE03.theta_bounds),
        y_field=y_field,
        X_obs=X_obs,
        obs_noise_var=float(obs_noise_var),
        discrepancy_kernel=args.discrepancy_kernel,
        discrepancy_matern_nu=2.5,
        discrepancy_ard=True,
        standardize_discrepancy_inputs=True,
        default_discrepancy_lengthscale=float(args.discrepancy_lengthscale),
        tangent_integration_rule=args.tangent_integration_rule,
        geometry_closure=args.geometry_closure,
        geometry_active_rank=args.geometry_active_rank,
        adaptive_mixture=False,
        adaptive_loglik_tol=float(args.adaptive_loglik_tol),
        theta_eval_workers=args.theta_eval_workers,
        theta_eval_min_batch=int(args.theta_eval_min_batch),
    )

    start = time.perf_counter()
    model.fit(
        discrepancy_lengthscale=float(args.discrepancy_lengthscale),
        include_emulator_value_uncertainty=not args.no_emulator_value_uncertainty,
        include_emulator_gradient_uncertainty=not args.no_emulator_gradient_uncertainty,
        adaptive_mixture=False,
        adaptive_loglik_tol=float(args.adaptive_loglik_tol),
        theta_eval_workers=args.theta_eval_workers,
        theta_eval_min_batch=int(args.theta_eval_min_batch),
        n_particles=int(args.n_particles),
        n_mh_steps=int(args.n_mh_steps),
        initial_beta=float(args.initial_beta),
        target_cov=float(args.target_cov),
        adapt_beta=not args.no_adapt_beta,
        mcmc_verbose=args.verbose,
        seed=run_seed,
        geometry_update_samples=int(args.geometry_update_samples),
        resampling_method=args.resampling_method,
        proposal_type=args.proposal_type,
        likelihood_batch_chunk_size=int(args.likelihood_batch_chunk_size),
        verbose=args.verbose,
    )
    elapsed_sec = time.perf_counter() - start

    summary = model.posterior_summary()
    theta_samples = model.theta_samples()
    state_samples = model.posterior_state_samples()
    sigma_delta2_samples = model.sigma_delta2_samples()
    x_eval = make_uniform_grid(int(args.prediction_grid_size), dtype=model.dtype, device=device)
    reference = nominal_reference_curve(x_eval)
    n_pred = min(int(args.prediction_samples), int(theta_samples.shape[0]))
    pred = model.predict_with_uncertainty(
        x_eval,
        n_samples=n_pred,
        include_geometry_diagnostics=bool(args.include_geometry_diagnostics),
    )
    pred_obs = model.predict_with_uncertainty(X_obs, n_samples=n_pred)
    discrepancy_pred = model.predict_discrepancy_with_uncertainty(x_eval, n_samples=n_pred)
    discrepancy_hyperparameters = model.discrepancy_hyperparameters()

    result = {
        "schema_version": 1,
        "method": METHOD_LABEL,
        "case": CASE_LABEL,
        "n_observations": int(n_obs),
        "n_simulator_samples": int(n_sim),
        "simulator_design": "sobol",
        "n_projection_points": int(discrepancy_hyperparameters.get("projection_points", 0)),
        "likelihood_batch_chunk_size": int(args.likelihood_batch_chunk_size),
        "prediction_grid_size": int(args.prediction_grid_size),
        "likelihood_batch_fast_path": bool(args.emulator_kernel == "rbf"),
        "tangent_integration_rule": args.tangent_integration_rule,
        "geometry_closure": args.geometry_closure,
        "geometry_active_rank": args.geometry_active_rank,
        "seed": int(run_seed),
        "base_seed": int(args.seed),
        "seeds": seeds,
        "config": vars(args).copy(),
        "device": str(device),
        "theta_bounds": [list(item) for item in CASE03.theta_bounds],
        "obs_noise_std": float(args.obs_noise_std),
        "obs_noise_relative": bool(not args.absolute_obs_noise),
        "obs_noise_var": float(obs_noise_var),
        "calibration_metrics": theta_metrics(theta_samples),
        "prediction_metrics": prediction_metrics(prediction=pred, pred_obs=pred_obs, field=field, reference=reference),
        "discrepancy_posterior_metrics": discrepancy_posterior_metrics(discrepancy_pred),
        "posterior_summary": summary,
        "discrepancy_hyperparameters": discrepancy_hyperparameters,
        "method_report": model.method_report(),
        "geometry_diagnostics": _prediction_geometry_diagnostics(pred),
        "elapsed_sec": float(elapsed_sec),
        "X_obs": field["x_obs"],
        "y_obs": field["y_obs"],
        "X_sim": sim_data["X_sim"],
        "x_sim": sim_data["x_sim"],
        "theta_sim": sim_data["theta_sim"],
        "y_sim": sim_data["y_sim"],
        "x_eval": x_eval.detach().cpu().numpy(),
        "y_reference_eval": reference,
        "theta_samples": theta_samples,
        "state_samples": state_samples,
        "sigma_delta2_samples": sigma_delta2_samples,
        "prediction": pred,
        "prediction_at_observations": pred_obs,
        "discrepancy_prediction": discrepancy_pred,
    }
    result["prediction_figure_path"] = plot_prediction(
        method_label=METHOD_LABEL,
        field=field,
        out_dir=OUT_DIR,
        n_obs=int(n_obs),
        n_sim=int(n_sim),
        seed=int(run_seed),
        x_eval=x_eval,
        reference=reference,
        prediction=pred,
    )
    result["discrepancy_figure_path"] = plot_discrepancy(
        method_label=METHOD_LABEL,
        out_dir=OUT_DIR,
        n_obs=int(n_obs),
        n_sim=int(n_sim),
        seed=int(run_seed),
        x_eval=x_eval,
        posterior=discrepancy_pred,
    )
    result["theta_kde_figure_path"] = plot_theta_kde(
        theta_samples=theta_samples,
        method_label=METHOD_LABEL,
        out_dir=OUT_DIR,
        n_obs=int(n_obs),
        n_sim=int(n_sim),
        seed=int(run_seed),
        kde_bw=float(args.kde_bw),
    )
    result["std_decomposition_figure_path"] = plot_std_decomposition(
        method_label=METHOD_LABEL,
        out_dir=OUT_DIR,
        n_obs=int(n_obs),
        n_sim=int(n_sim),
        seed=int(run_seed),
        x_eval=x_eval,
        prediction=pred,
    )
    artifact_path = OUT_DIR / f"case03_rtkoh_pogc_nobs{int(n_obs):03d}_nsim{int(n_sim):03d}_seed{int(run_seed)}.pt"
    result["artifact_path"] = save_artifact(artifact_path, result)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-observations", type=int, nargs="+", default=[DEFAULT_N_OBS])
    parser.add_argument("--n-sim", type=int, nargs="+", default=[32, 64, 128, 256])
    parser.add_argument("--seed", type=int, default=20260520)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--obs-noise-std", type=float, default=DEFAULT_OBSERVATION_NOISE_STD)
    parser.add_argument("--absolute-obs-noise", action="store_true")
    parser.add_argument("--emulator-kernel", type=str, default="rbf", choices=["rbf", "matern"])
    parser.add_argument("--emulator-adam-steps", type=int, default=80)
    parser.add_argument("--discrepancy-kernel", type=str, default="rbf", choices=["rbf", "matern"])
    parser.add_argument("--discrepancy-lengthscale", type=float, default=0.5)
    parser.add_argument("--tangent-integration-rule", type=str, default="paired_cubature", choices=["sobol", "moment_sobol", "paired_cubature"])
    parser.add_argument("--geometry-closure", type=str, default="auto", choices=["auto", "full", "active_tail", "active_tail_hybrid"])
    parser.add_argument("--geometry-active-rank", type=int, default=None)
    parser.add_argument("--adaptive-loglik-tol", type=float, default=0.1)
    parser.add_argument("--theta-eval-workers", type=str, default="auto")
    parser.add_argument("--theta-eval-min-batch", type=int, default=4)
    parser.add_argument("--n-particles", type=int, default=800)
    parser.add_argument("--n-mh-steps", type=int, default=5)
    parser.add_argument("--initial-beta", type=float, default=0.25)
    parser.add_argument("--target-cov", type=float, default=1.1)
    parser.add_argument("--proposal-type", type=str, default="global_gaussian", choices=["global_gaussian", "hybrid_mixture"])
    parser.add_argument("--likelihood-batch-chunk-size", type=int, default=32)
    parser.add_argument("--prediction-grid-size", type=int, default=301)
    parser.add_argument("--prediction-samples", type=int, default=80)
    parser.add_argument("--geometry-update-samples", type=int, default=16)
    parser.add_argument("--resampling-method", type=str, default="systematic")
    parser.add_argument("--kde-bw", type=float, default=0.25)
    parser.add_argument("--no-emulator-value-uncertainty", action="store_true")
    parser.add_argument("--no-emulator-gradient-uncertainty", action="store_true")
    parser.add_argument("--include-geometry-diagnostics", action="store_true")
    parser.add_argument("--no-adapt-beta", action="store_true")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.quick:
        args.n_sim = [min(int(args.n_sim[0]), 16)]
        args.emulator_adam_steps = min(int(args.emulator_adam_steps), 25)
        args.n_particles = min(int(args.n_particles), 48)
        args.n_mh_steps = min(int(args.n_mh_steps), 2)
        args.prediction_grid_size = min(int(args.prediction_grid_size), 121)
        args.prediction_samples = min(int(args.prediction_samples), 24)
        args.geometry_update_samples = min(int(args.geometry_update_samples), 8)

    device = resolve_device(args.device)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for n_obs in args.n_observations:
        for n_sim in args.n_sim:
            print(
                f"[{METHOD_LABEL}] n_obs={int(n_obs)}, n_sim={int(n_sim)}, "
                f"design=sobol, closure={args.geometry_closure}, device={device}"
            )
            result = _run_one(int(n_obs), int(n_sim), args, device)
            metrics = result["calibration_metrics"]
            print(
                f"  theta_mean=({metrics.get('theta1_mean', np.nan):.3f}, "
                f"{metrics.get('theta2_mean', np.nan):.3f}, "
                f"{metrics.get('theta3_mean', np.nan):.3f}), "
                f"obs_rmse={result['prediction_metrics']['observation_rmse']:.4e}, "
                f"elapsed={result['elapsed_sec']:.2f}s, "
                f"artifact={result['artifact_path']}"
            )


if __name__ == "__main__":
    main()
