# -*- coding: utf-8 -*-
"""Run hierarchical OKOH on demo Case02."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

CASE_DIR = Path(__file__).resolve().parent
ROOT = CASE_DIR.parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(CASE_DIR) not in sys.path:
    sys.path.insert(0, str(CASE_DIR))

from BayesCaliFramework.Discrepancy import KOHDiscrepancyConfig  # noqa: E402
from BayesCaliFramework.Wrapper import OKOH  # noqa: E402
from case02_run_utils import (  # noqa: E402
    CASE_LABEL,
    CASE02,
    discrepancy_posterior_metrics,
    generate_field_data,
    make_run_seeds,
    make_uniform_grid,
    mode_metrics,
    plot_discrepancy_posterior,
    plot_prediction,
    plot_std_decomposition,
    plot_theta_kde,
    prediction_metrics,
    pseudo_true_theta_float,
    pseudo_true_theta_values,
    resolve_device,
    save_artifact,
    set_seed,
    train_scalar_emulator,
)

OUT_DIR = CASE_DIR / "outputs" / "okoh"
METHOD_LABEL = "OKOH"


def _posterior_state_samples(model: OKOH) -> object:
    if model.calibrator is None:
        raise RuntimeError("call fit() before requesting state samples")
    return model.calibrator.get_samples().detach().cpu().numpy()


def _outputscale_samples(model: OKOH) -> object:
    if model.calibrator is None:
        raise RuntimeError("call fit() before requesting outputscale samples")
    return model.calibrator.get_outputscale_samples_numpy()


def _run_one(n_obs: int, args: argparse.Namespace, device: torch.device) -> dict:
    seeds = make_run_seeds(args.seed, n_obs, args.n_sim)
    run_seed = int(seeds["run_seed"])
    set_seed(run_seed)

    emulator, sim_data = train_scalar_emulator(
        n_sim=int(args.n_sim),
        seed=run_seed,
        device=device,
        kernel=args.emulator_kernel,
        adam_steps=int(args.emulator_adam_steps),
        emulator_nugget=CASE02.emulator_nugget,
        verbose=args.verbose,
    )
    field = generate_field_data(int(n_obs), run_seed, device, obs_noise_std=float(args.obs_noise_std))

    X_obs = torch.as_tensor(field["x_obs"], dtype=emulator.dtype, device=device)
    y_field = torch.as_tensor(field["y_obs"], dtype=emulator.dtype, device=device)
    outputscale_bounds = None
    if args.outputscale_lower is not None or args.outputscale_upper is not None:
        if args.outputscale_lower is None or args.outputscale_upper is None:
            raise ValueError("--outputscale-lower and --outputscale-upper must be supplied together")
        outputscale_bounds = (float(args.outputscale_lower), float(args.outputscale_upper))

    model = OKOH(
        emulator=emulator,
        theta_prior=[CASE02.theta_bounds],
        y_field=y_field,
        X_obs=X_obs,
        obs_noise_var=float(args.obs_noise_std) ** 2,
        discrepancy_config=KOHDiscrepancyConfig(
            kernel="rbf",
            matern_nu=2.5,
            ard=True,
            mean_type="zero",
            dtype=emulator.dtype,
            device=device,
        ),
        projection_ridge=float(args.projection_ridge),
        pinv_rcond=float(args.pinv_rcond),
        outputscale_bounds=outputscale_bounds,
    )

    start = time.perf_counter()
    model.fit(
        n_quadrature=args.n_quadrature,
        n_particles=int(args.n_particles),
        n_mh_steps=int(args.n_mh_steps),
        initial_beta=float(args.initial_beta),
        target_cov=float(args.target_cov),
        adapt_beta=not args.no_adapt_beta,
        proposal_type=args.proposal_type,
        mcmc_verbose=args.verbose,
        seed=run_seed,
    )
    elapsed_sec = time.perf_counter() - start

    summary = model.posterior_summary()
    theta_samples = model.posterior_samples()
    state_samples = _posterior_state_samples(model)
    outputscale_samples = _outputscale_samples(model)
    x_eval = make_uniform_grid(401, dtype=model.dtype, device=device)
    y_truth = CASE02.truth_at(x_eval).detach().cpu().numpy().reshape(-1, 1)
    n_pred = min(int(args.prediction_samples), int(theta_samples.shape[0]))
    pred = model.predict_with_uncertainty(x_eval, n_samples=n_pred)
    discrepancy_pred = model.predict_discrepancy_with_uncertainty(x_eval, n_samples=n_pred)

    result = {
        "schema_version": 1,
        "method": METHOD_LABEL,
        "case": CASE_LABEL,
        "n_observations": int(n_obs),
        "n_simulator_samples": int(args.n_sim),
        "simulator_design": "sobol",
        "n_quadrature": int(model.discrepancy.n_quadrature) if model.discrepancy is not None else None,
        "seed": int(run_seed),
        "base_seed": int(args.seed),
        "seeds": seeds,
        "config": vars(args).copy(),
        "device": str(device),
        "theta_bounds": list(CASE02.theta_bounds),
        "pseudo_true_theta": pseudo_true_theta_float(),
        "pseudo_true_theta_candidates": pseudo_true_theta_values(),
        "obs_noise_std": float(args.obs_noise_std),
        "mode_metrics": mode_metrics(theta_samples),
        "prediction_metrics": prediction_metrics(model, x_eval, y_truth, n_pred, prediction=pred),
        "discrepancy_posterior_metrics": discrepancy_posterior_metrics(x_eval, discrepancy_pred),
        "posterior_summary": summary,
        "discrepancy_hyperparameters": model.discrepancy_hyperparameters(),
        "projection_diagnostics": model.projection_diagnostics(),
        "elapsed_sec": float(elapsed_sec),
        "X_obs": field["x_obs"],
        "y_obs": field["y_obs"],
        "y_true_obs": field["y_true"],
        "X_sim": sim_data["X_sim"],
        "x_sim": sim_data["x_sim"],
        "theta_sim": sim_data["theta_sim"],
        "y_sim": sim_data["y_sim"],
        "x_eval": x_eval.detach().cpu().numpy(),
        "y_truth_eval": y_truth,
        "theta_samples": theta_samples,
        "state_samples": state_samples,
        "outputscale_samples": outputscale_samples,
        "prediction": pred,
        "discrepancy_prediction": discrepancy_pred,
        "prediction_figure_path": plot_prediction(
            model=model,
            method_label=METHOD_LABEL,
            field=field,
            out_dir=OUT_DIR,
            n_obs=int(n_obs),
            n_sim=int(args.n_sim),
            seed=int(run_seed),
            n_samples=n_pred,
            x_eval=x_eval,
            prediction=pred,
        ),
        "discrepancy_figure_path": plot_discrepancy_posterior(
            method_label=METHOD_LABEL,
            out_dir=OUT_DIR,
            n_obs=int(n_obs),
            n_sim=int(args.n_sim),
            seed=int(run_seed),
            x_eval=x_eval,
            posterior=discrepancy_pred,
        ),
        "theta_kde_figure_path": plot_theta_kde(
            theta_samples=theta_samples,
            summary=summary,
            method_label=METHOD_LABEL,
            out_dir=OUT_DIR,
            n_obs=int(n_obs),
            n_sim=int(args.n_sim),
            seed=int(run_seed),
            kde_bw=float(args.kde_bw),
        ),
        "std_decomposition_figure_path": plot_std_decomposition(
            method_label=METHOD_LABEL,
            out_dir=OUT_DIR,
            n_obs=int(n_obs),
            n_sim=int(args.n_sim),
            seed=int(run_seed),
            x_eval=x_eval,
            prediction=pred,
        ),
    }
    artifact_path = OUT_DIR / f"case02_okoh_nobs{int(n_obs):03d}_nsim{int(args.n_sim):03d}_seed{int(run_seed)}.pt"
    result["artifact_path"] = save_artifact(artifact_path, result)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-observations", type=int, nargs="+", default=[CASE02.n_observations])
    parser.add_argument("--seed", type=int, default=20260520)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--n-sim", type=int, default=CASE02.n_simulator_samples)
    parser.add_argument("--obs-noise-std", type=float, default=CASE02.obs_noise_std)
    parser.add_argument("--emulator-kernel", type=str, default="rbf", choices=["rbf", "matern"])
    parser.add_argument("--emulator-adam-steps", type=int, default=80)
    parser.add_argument("--n-quadrature", type=int, default=None)
    parser.add_argument("--projection-ridge", type=float, default=1e-8)
    parser.add_argument("--pinv-rcond", type=float, default=1e-10)
    parser.add_argument("--outputscale-lower", type=float, default=None)
    parser.add_argument("--outputscale-upper", type=float, default=None)
    parser.add_argument("--n-particles", type=int, default=800)
    parser.add_argument("--n-mh-steps", type=int, default=5)
    parser.add_argument("--initial-beta", type=float, default=0.25)
    parser.add_argument("--target-cov", type=float, default=1.1)
    parser.add_argument("--proposal-type", type=str, default="global_gaussian", choices=["global_gaussian", "hybrid_mixture"])
    parser.add_argument("--prediction-samples", type=int, default=120)
    parser.add_argument("--kde-bw", type=float, default=0.25)
    parser.add_argument("--no-adapt-beta", action="store_true")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.quick:
        args.n_sim = min(int(args.n_sim), 24)
        args.emulator_adam_steps = min(int(args.emulator_adam_steps), 35)
        args.n_particles = min(int(args.n_particles), 80)
        args.n_mh_steps = min(int(args.n_mh_steps), 2)
        args.prediction_samples = min(int(args.prediction_samples), 24)
        if args.n_quadrature is not None:
            args.n_quadrature = min(int(args.n_quadrature), 32)

    device = resolve_device(args.device)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for n_obs in args.n_observations:
        print(f"[{METHOD_LABEL}] n_obs={int(n_obs)}, n_sim={int(args.n_sim)}, device={device}")
        result = _run_one(int(n_obs), args, device)
        metrics = result["mode_metrics"]
        print(
            f"  mode_weights=({metrics['left_mode_weight']:.3f}, {metrics['right_mode_weight']:.3f}), "
            f"rmse={result['prediction_metrics']['prediction_rmse']:.4e}, "
            f"elapsed={result['elapsed_sec']:.2f}s, "
            f"artifact={result['artifact_path']}"
        )


if __name__ == "__main__":
    main()
