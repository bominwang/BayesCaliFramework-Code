# -*- coding: utf-8 -*-
"""Run MICE mutual-information active learning with AngularRTKOH on demo Case03."""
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

from BayesCaliFramework.ActiveLearning import select_pogc_mice_points  # noqa: E402
from BayesCaliFramework.Simulator.gp_model import GPModelConfig  # noqa: E402
from BayesCaliFramework.Simulator.gp_training import ScalarEmulator, ScalarEmulatorConfig  # noqa: E402
from case03_run_utils import (  # noqa: E402
    CASE_LABEL,
    CASE03,
    discrepancy_posterior_metrics,
    generate_field_data,
    make_run_seeds,
    make_uniform_grid,
    plot_theta_kde,
    prediction_metrics,
    resolve_device,
    save_artifact,
    set_seed,
    theta_metrics,
)
from problem_definition import eta_simulator  # noqa: E402
from run_al_okoh import (  # noqa: E402
    _configure_cuda_memory_limit,
    _empty_cuda_cache,
    _initial_simulator_tensors,
    _to_numpy,
)
from run_angular_rtkoh import (  # noqa: E402
    _build_model,
    _outputscale_samples,
    _posterior_state_samples,
    _save_constraint_spectrum_figure,
    _save_discrepancy_figure,
    _save_prediction_figure,
    _save_std_decomposition_figure,
)

OUT_DIR = CASE_DIR / "outputs" / "al_mice_angular_rtkoh"
METHOD_LABEL = "AL-RTKOH-Angular-MICE"


def _run_out_dir(args: argparse.Namespace) -> Path:
    tag = str(getattr(args, "output_tag", "") or "").strip().strip("_")
    return OUT_DIR if not tag else OUT_DIR / tag


def _fit_emulator_from_tensors(
    *,
    x_sim: torch.Tensor,
    theta_sim: torch.Tensor,
    y_sim: torch.Tensor,
    args: argparse.Namespace,
    device: torch.device,
    seed: int,
) -> ScalarEmulator:
    set_seed(int(seed))
    gp_config = GPModelConfig(
        kernel=args.emulator_kernel,  # type: ignore[arg-type]
        matern_nu=2.5,
        use_ard=True,
        learn_noise=False,
        deterministic_noise=float(CASE03.emulator_nugget),
        normalize_inputs=True,
        standardize_outputs=True,
        adam_steps=int(args.emulator_adam_steps),
    )
    return ScalarEmulator(
        ScalarEmulatorConfig(
            gp_config=gp_config,
            dtype=torch.float64,
            device=device,
            verbose=bool(args.verbose),
        )
    ).fit(x_sim, theta_sim, y_sim)


def _fit_angular(
    *,
    emulator: ScalarEmulator,
    field: dict[str, np.ndarray],
    args: argparse.Namespace,
    device: torch.device,
    seed: int,
):
    x_obs = torch.as_tensor(field["x_obs"], dtype=emulator.dtype, device=device)
    y_field = torch.as_tensor(field["y_obs"], dtype=emulator.dtype, device=device)
    model = _build_model(emulator=emulator, X_obs=x_obs, y_field=y_field, args=args, device=device)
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
        seed=int(seed),
    )
    return model, time.perf_counter() - start


def _select_new_points(
    *,
    model: Any,
    x_sim: torch.Tensor,
    theta_sim: torch.Tensor,
    batch_size: int,
    args: argparse.Namespace,
    seed: int,
):
    include_gradient_target = not bool(args.no_mice_gradient_target)
    jacobian_x_target = None
    if include_gradient_target:
        if model.discrepancy is None or model.discrepancy.quadrature_points is None:
            raise RuntimeError("AngularRTKOH MICE gradient target requires fitted quadrature_points")
        jacobian_x_target = model.discrepancy.quadrature_points
    return select_pogc_mice_points(
        emulator=model.emulator,
        theta_samples=model.posterior_samples(),
        x_bounds=[CASE03.x_bounds],
        n_x_target=int(args.mice_n_x_target),
        jacobian_x_target=jacobian_x_target,
        n_jacobian_x_target=None if int(args.mice_n_jacobian_x_target) <= 0 else int(args.mice_n_jacobian_x_target),
        n_x_candidates=None if int(args.al_n_x_candidates) <= 0 else int(args.al_n_x_candidates),
        max_theta_candidates=None if int(args.al_max_theta_candidates) <= 0 else int(args.al_max_theta_candidates),
        candidate_pairing=args.al_candidate_pairing,
        n_candidates=int(args.al_n_candidates),
        max_theta_targets=None if int(args.mice_max_theta_targets) <= 0 else int(args.mice_max_theta_targets),
        max_target_points=None if int(args.mice_max_target_points) <= 0 else int(args.mice_max_target_points),
        max_jacobian_target_points=(
            None if int(args.mice_max_jacobian_target_points) <= 0 else int(args.mice_max_jacobian_target_points)
        ),
        batch_size=int(batch_size),
        sampler=args.al_sampler,
        candidate_chunk_size=int(args.al_candidate_chunk_size),
        existing_inputs=torch.cat([x_sim, theta_sim], dim=1),
        exclude_training_inputs=True,
        exclusion_radius=float(args.al_exclusion_radius),
        observation_noise=0.0,
        target_regularization=float(args.mice_target_regularization),
        relative_target_regularization=float(args.mice_relative_target_regularization),
        jitter=float(args.mice_jitter),
        seed=int(seed),
        include_gradient_uncertainty=include_gradient_target,
    )


def _compact_stage(
    *,
    stage: int,
    n_sim: int,
    theta_samples: np.ndarray,
    model: Any,
    elapsed_sec: float,
    x_sim: torch.Tensor,
    theta_sim: torch.Tensor,
    y_sim: torch.Tensor,
    x_eval: torch.Tensor,
    y_truth: np.ndarray,
    n_prediction_samples: int,
) -> dict[str, Any]:
    n_pred = min(int(n_prediction_samples), int(theta_samples.shape[0]))
    prediction = model.predict_with_uncertainty(x_eval, n_samples=n_pred)
    discrepancy_prediction = model.predict_discrepancy_with_uncertainty(x_eval, n_samples=n_pred)
    return {
        "stage": int(stage),
        "n_simulator_samples": int(n_sim),
        "elapsed_sec": float(elapsed_sec),
        "training_data": {
            "X_sim": np.concatenate(
                [x_sim.detach().cpu().numpy(), theta_sim.detach().cpu().numpy()],
                axis=1,
            ),
            "x_sim": x_sim.detach().cpu().numpy(),
            "theta_sim": theta_sim.detach().cpu().numpy(),
            "y_sim": y_sim.detach().cpu().numpy(),
        },
        "posterior": {
            "theta_samples": theta_samples,
            "state_samples": _posterior_state_samples(model),
            "outputscale_samples": _outputscale_samples(model),
            "summary": model.posterior_summary(),
            "calibration_metrics": theta_metrics(theta_samples),
        },
        "prediction_grid": {
            "x_eval": x_eval.detach().cpu().numpy(),
            "y_truth": y_truth,
            "n_prediction_samples": int(n_pred),
            "prediction": prediction,
            "discrepancy_prediction": discrepancy_prediction,
            "metrics": prediction_metrics(model, x_eval, y_truth, n_pred, prediction=prediction),
            "discrepancy_metrics": discrepancy_posterior_metrics(x_eval, discrepancy_prediction),
        },
        "posterior_summary": model.posterior_summary(),
        "calibration_metrics": theta_metrics(theta_samples),
        "discrepancy_hyperparameters": model.discrepancy_hyperparameters(),
        "projection_diagnostics": model.projection_diagnostics(),
    }


def _mice_curve(history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    curve: list[dict[str, Any]] = []
    for item in history:
        selected = item.get("selected")
        if selected is None:
            continue
        scores = np.asarray(selected["scores"], dtype=float).reshape(-1)
        inputs = np.asarray(selected["inputs"], dtype=float).reshape(-1, 3)
        theta = inputs[:, 1:3]
        curve.append(
            {
                "stage": int(item["stage"]),
                "n_simulator_samples": int(item["n_simulator_samples"]),
                "selected_scores": scores,
                "selected_x": inputs[:, 0],
                "selected_theta": theta,
                "selected_theta1": theta[:, 0],
                "selected_theta2": theta[:, 1],
            }
        )
    return curve


def _save_stage_checkpoint(
    *,
    out_dir: Path,
    stage: int,
    n_obs: int,
    seed: int,
    record: dict[str, Any],
    x_sim: torch.Tensor,
    theta_sim: torch.Tensor,
    y_sim: torch.Tensor,
) -> str:
    checkpoint_dir = out_dir / "stage_checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    path = checkpoint_dir / (
        f"case03_al_mice_angular_rtkoh_stage{int(stage):03d}_nobs{int(n_obs):03d}"
        f"_nsim{int(x_sim.shape[0]):03d}_seed{int(seed)}.pt"
    )
    payload = {
        "method": METHOD_LABEL,
        "case": CASE_LABEL,
        "stage": int(stage),
        "n_observations": int(n_obs),
        "seed": int(seed),
        "record": record,
        "current_training_data": {
            "X_sim": np.concatenate(
                [x_sim.detach().cpu().numpy(), theta_sim.detach().cpu().numpy()],
                axis=1,
            ),
            "x_sim": x_sim.detach().cpu().numpy(),
            "theta_sim": theta_sim.detach().cpu().numpy(),
            "y_sim": y_sim.detach().cpu().numpy(),
        },
    }
    return save_artifact(path, payload)


def _run_one(n_obs: int, args: argparse.Namespace, device: torch.device) -> dict[str, Any]:
    if int(args.initial_sim) < 2:
        raise ValueError("--initial-sim must be at least 2 for GP training")
    if int(args.max_sim) < int(args.initial_sim):
        raise ValueError("--max-sim must be >= --initial-sim")
    if int(args.batch_size) <= 0:
        raise ValueError("--batch-size must be positive")

    seeds = make_run_seeds(args.seed, int(n_obs), int(args.initial_sim))
    run_seed = int(seeds["run_seed"])
    set_seed(run_seed)
    run_out_dir = _run_out_dir(args)
    run_out_dir.mkdir(parents=True, exist_ok=True)

    x_sim, theta_sim, y_sim = _initial_simulator_tensors(
        n_initial=int(args.initial_sim),
        seed=run_seed,
        device=device,
    )
    field = generate_field_data(int(n_obs), run_seed, device, obs_noise_std=float(args.obs_noise_std))
    stage_x_eval = make_uniform_grid(int(args.stage_prediction_grid_size), dtype=torch.float64, device=device)
    stage_y_truth = CASE03.truth_at(stage_x_eval).detach().cpu().numpy().reshape(-1, 1)

    history: list[dict[str, Any]] = []
    final_model = None
    final_theta_samples: np.ndarray | None = None
    stage = 0
    total_start = time.perf_counter()

    while True:
        current_n = int(x_sim.shape[0])
        stage_seed = run_seed + 101 * int(stage)
        emulator = _fit_emulator_from_tensors(
            x_sim=x_sim,
            theta_sim=theta_sim,
            y_sim=y_sim,
            args=args,
            device=device,
            seed=stage_seed,
        )
        model, fit_elapsed = _fit_angular(
            emulator=emulator,
            field=field,
            args=args,
            device=device,
            seed=stage_seed,
        )
        theta_samples = model.posterior_samples()
        record = _compact_stage(
            stage=stage,
            n_sim=current_n,
            theta_samples=theta_samples,
            model=model,
            elapsed_sec=fit_elapsed,
            x_sim=x_sim,
            theta_sim=theta_sim,
            y_sim=y_sim,
            x_eval=stage_x_eval,
            y_truth=stage_y_truth,
            n_prediction_samples=int(args.prediction_samples),
        )

        final_model = model
        final_theta_samples = theta_samples
        if current_n >= int(args.max_sim):
            record["selected"] = None
            record["stop_reason"] = "max_sim_reached"
            record["stage_checkpoint_path"] = _save_stage_checkpoint(
                out_dir=run_out_dir,
                stage=stage,
                n_obs=int(n_obs),
                seed=run_seed,
                record=record,
                x_sim=x_sim,
                theta_sim=theta_sim,
                y_sim=y_sim,
            )
            history.append(record)
            break

        current_batch_size = min(int(args.batch_size), int(args.max_sim) - current_n)
        acquisition = _select_new_points(
            model=model,
            x_sim=x_sim,
            theta_sim=theta_sim,
            batch_size=current_batch_size,
            args=args,
            seed=run_seed + 1009 + stage,
        )
        record["mice"] = acquisition.as_numpy()
        selected_count = int(acquisition.selected_scores.shape[0])
        if float(args.mice_abs_tol) > 0.0:
            selected_count = int(
                torch.sum(acquisition.selected_scores.detach() > float(args.mice_abs_tol)).detach().cpu().item()
            )
        record["mice_stop_metrics"] = {
            "best_mutual_information": float(acquisition.selected_scores[0].detach().cpu().item()),
            "absolute_tolerance": float(args.mice_abs_tol),
            "selected_count_after_tolerance": int(selected_count),
        }
        if selected_count <= 0:
            record["selected"] = None
            record["candidate_if_continued"] = {
                "x": _to_numpy(acquisition.selected_x),
                "theta": _to_numpy(acquisition.selected_theta),
                "inputs": _to_numpy(acquisition.selected_inputs),
                "scores": _to_numpy(acquisition.selected_scores),
                "indices": _to_numpy(acquisition.selected_indices),
                "acquisition_metadata": acquisition.metadata,
            }
            record["stop_reason"] = "mice_tolerance_reached"
            record["stage_checkpoint_path"] = _save_stage_checkpoint(
                out_dir=run_out_dir,
                stage=stage,
                n_obs=int(n_obs),
                seed=run_seed,
                record=record,
                x_sim=x_sim,
                theta_sim=theta_sim,
                y_sim=y_sim,
            )
            history.append(record)
            break

        selected_inputs = acquisition.selected_inputs[:selected_count].to(dtype=torch.float64, device=device)
        selected_y = eta_simulator(selected_inputs).reshape(-1, 1)
        selected_x = acquisition.selected_x[:selected_count].to(dtype=torch.float64, device=device)
        selected_theta = acquisition.selected_theta[:selected_count].to(dtype=torch.float64, device=device)
        record["selected"] = {
            "x": _to_numpy(selected_x),
            "theta": _to_numpy(selected_theta),
            "inputs": _to_numpy(selected_inputs),
            "y": _to_numpy(selected_y),
            "scores": _to_numpy(acquisition.selected_scores[:selected_count]),
            "indices": _to_numpy(acquisition.selected_indices[:selected_count]),
            "acquisition_metadata": acquisition.metadata,
        }
        x_sim = torch.cat([x_sim, selected_x], dim=0)
        theta_sim = torch.cat([theta_sim, selected_theta], dim=0)
        y_sim = torch.cat([y_sim, selected_y], dim=0)
        record["stage_checkpoint_path"] = _save_stage_checkpoint(
            out_dir=run_out_dir,
            stage=stage,
            n_obs=int(n_obs),
            seed=run_seed,
            record=record,
            x_sim=x_sim,
            theta_sim=theta_sim,
            y_sim=y_sim,
        )
        history.append(record)

        selected_np = selected_inputs.detach().cpu().numpy()
        selected_preview = ", ".join(
            f"({float(row[0]):.4f}, {float(row[1]):.4f}, {float(row[2]):.4f})" for row in selected_np
        )
        print(
            f"  [AL-MICE-AngularRTKOH] stage={stage:02d}, n_sim={current_n:03d}, "
            f"score={float(acquisition.selected_scores[0].detach().cpu().item()):.4e}, "
            f"next=[{selected_preview}]"
        )
        del acquisition, emulator
        _empty_cuda_cache(device)
        stage += 1

    assert final_model is not None and final_theta_samples is not None
    x_eval = make_uniform_grid(401, dtype=final_model.dtype, device=device)
    y_truth = CASE03.truth_at(x_eval).detach().cpu().numpy().reshape(-1, 1)
    n_pred = min(int(args.prediction_samples), int(final_theta_samples.shape[0]))
    pred = final_model.predict_with_uncertainty(x_eval, n_samples=n_pred)
    discrepancy_pred = final_model.predict_discrepancy_with_uncertainty(x_eval, n_samples=n_pred)
    projection_diagnostics = final_model.projection_diagnostics()
    elapsed_sec = time.perf_counter() - total_start
    output_tag = str(getattr(args, "output_tag", "") or "").strip().strip("_")
    output_suffix = "" if not output_tag else f"_{output_tag}"

    result: dict[str, Any] = {
        "schema_version": 1,
        "method": METHOD_LABEL,
        "wrapper": "AngularRTKOH",
        "case": CASE_LABEL,
        "active_learning": {
            "acquisition": "mice_type_mutual_information",
            "initial_sim": int(args.initial_sim),
            "max_sim": int(args.max_sim),
            "batch_size": int(args.batch_size),
            "n_candidates": int(args.al_n_candidates),
            "n_x_candidates": int(args.al_n_x_candidates),
            "max_theta_candidates": int(args.al_max_theta_candidates),
            "candidate_pairing": args.al_candidate_pairing,
            "n_x_target": int(args.mice_n_x_target),
            "n_jacobian_x_target": int(args.mice_n_jacobian_x_target),
            "max_theta_targets": int(args.mice_max_theta_targets),
            "max_target_points": int(args.mice_max_target_points),
            "max_jacobian_target_points": int(args.mice_max_jacobian_target_points),
            "include_gradient_uncertainty": not bool(args.no_mice_gradient_target),
            "mice_abs_tol": float(args.mice_abs_tol),
            "candidate_chunk_size": int(args.al_candidate_chunk_size),
            "sampler": args.al_sampler,
            "exclusion_radius": float(args.al_exclusion_radius),
            "target_regularization": float(args.mice_target_regularization),
            "relative_target_regularization": float(args.mice_relative_target_regularization),
            "jitter": float(args.mice_jitter),
            "output_tag": output_tag,
        },
        "n_observations": int(n_obs),
        "n_simulator_samples": int(x_sim.shape[0]),
        "simulator_design": "sobol_initial_mice_active",
        "n_quadrature": int(final_model.discrepancy.n_quadrature) if final_model.discrepancy is not None else None,
        "seed": int(run_seed),
        "base_seed": int(args.seed),
        "seeds": seeds,
        "config": vars(args).copy(),
        "device": str(device),
        "theta_bounds": [list(item) for item in CASE03.theta_bounds],
        "x_bounds": list(CASE03.x_bounds),
        "obs_noise_std": float(args.obs_noise_std),
        "closure": "angular_second_moment",
        "calibration_metrics": theta_metrics(final_theta_samples),
        "prediction_metrics": prediction_metrics(final_model, x_eval, y_truth, n_pred, prediction=pred),
        "discrepancy_posterior_metrics": discrepancy_posterior_metrics(x_eval, discrepancy_pred),
        "posterior_summary": final_model.posterior_summary(),
        "discrepancy_hyperparameters": final_model.discrepancy_hyperparameters(),
        "projection_diagnostics": projection_diagnostics,
        "elapsed_sec": float(elapsed_sec),
        "history": history,
        "mice_curve": _mice_curve(history),
        "X_obs": field["x_obs"],
        "y_obs": field["y_obs"],
        "y_true_obs": field["y_true"],
        "X_sim": np.concatenate([x_sim.detach().cpu().numpy(), theta_sim.detach().cpu().numpy()], axis=1),
        "x_sim": x_sim.detach().cpu().numpy(),
        "theta_sim": theta_sim.detach().cpu().numpy(),
        "y_sim": y_sim.detach().cpu().numpy(),
        "x_eval": x_eval.detach().cpu().numpy(),
        "y_truth_eval": y_truth,
        "theta_samples": final_theta_samples,
        "state_samples": _posterior_state_samples(final_model),
        "outputscale_samples": _outputscale_samples(final_model),
        "prediction": pred,
        "discrepancy_prediction": discrepancy_pred,
        "prediction_figure_path": _save_prediction_figure(
            field=field,
            x_eval=x_eval,
            y_truth=y_truth,
            prediction=pred,
            out_dir=run_out_dir,
            n_obs=int(n_obs),
            n_sim=int(x_sim.shape[0]),
            seed=int(run_seed),
        ),
        "discrepancy_figure_path": _save_discrepancy_figure(
            x_eval=x_eval,
            discrepancy=discrepancy_pred,
            out_dir=run_out_dir,
            n_obs=int(n_obs),
            n_sim=int(x_sim.shape[0]),
            seed=int(run_seed),
        ),
        "theta_kde_figure_path": plot_theta_kde(
            theta_samples=final_theta_samples,
            summary=final_model.posterior_summary(),
            method_label="RTKOH-Angular",
            out_dir=run_out_dir,
            n_obs=int(n_obs),
            n_sim=int(x_sim.shape[0]),
            seed=int(run_seed),
            kde_bw=float(args.kde_bw),
        ),
        "std_decomposition_figure_path": _save_std_decomposition_figure(
            x_eval=x_eval,
            prediction=pred,
            out_dir=run_out_dir,
            n_obs=int(n_obs),
            n_sim=int(x_sim.shape[0]),
            seed=int(run_seed),
        ),
    }
    spectrum_path = _save_constraint_spectrum_figure(
        diagnostics=projection_diagnostics,
        out_dir=run_out_dir,
        n_obs=int(n_obs),
        n_sim=int(x_sim.shape[0]),
        seed=int(run_seed),
    )
    if spectrum_path is not None:
        result["constraint_spectrum_figure_path"] = spectrum_path

    artifact_path = run_out_dir / (
        f"case03_al_mice_angular_rtkoh_nobs{int(n_obs):03d}_ninit{int(args.initial_sim):03d}"
        f"_nstop{int(x_sim.shape[0]):03d}_seed{int(run_seed)}{output_suffix}.pt"
    )
    result["artifact_path"] = save_artifact(artifact_path, result)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-observations", type=int, nargs="+", default=[CASE03.n_observations])
    parser.add_argument("--seed", type=int, default=20260520)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--cuda-memory-fraction", type=float, default=0.8)
    parser.add_argument("--initial-sim", type=int, default=8)
    parser.add_argument("--max-sim", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--obs-noise-std", type=float, default=CASE03.obs_noise_std)
    parser.add_argument("--emulator-kernel", type=str, default="rbf", choices=["rbf", "matern"])
    parser.add_argument("--emulator-adam-steps", type=int, default=80)
    parser.add_argument("--discrepancy-kernel", type=str, default="rbf", choices=["rbf", "matern"])
    parser.add_argument("--n-quadrature", type=int, default=None)
    parser.add_argument("--projection-ridge", type=float, default=1e-8)
    parser.add_argument("--pinv-rcond", type=float, default=1e-10)
    parser.add_argument("--precision-eig-rtol", type=float, default=1.0e-10)
    parser.add_argument("--effective-dimension-rtol", type=float, default=1.0e-8)
    parser.add_argument("--use-quadrature-weights", action="store_true")
    parser.add_argument("--use-sgasp-scaling", action="store_true")
    parser.add_argument("--sgasp-scale-mode", type=str, default="ratio", choices=["kernel", "ratio"])
    parser.add_argument("--lambda-scale", type=float, default=None)
    parser.add_argument("--lambda-ratio-lower", type=float, default=1.0e-4)
    parser.add_argument("--lambda-ratio-upper", type=float, default=1.0e4)
    parser.add_argument("--outputscale-lower", type=float, default=None)
    parser.add_argument("--outputscale-upper", type=float, default=None)
    parser.add_argument("--n-particles", type=int, default=800)
    parser.add_argument("--n-mh-steps", type=int, default=5)
    parser.add_argument("--initial-beta", type=float, default=0.25)
    parser.add_argument("--target-cov", type=float, default=1.1)
    parser.add_argument("--proposal-type", type=str, default="global_gaussian", choices=["global_gaussian", "hybrid_mixture"])
    parser.add_argument("--prediction-samples", type=int, default=120)
    parser.add_argument("--kde-bw", type=float, default=0.25)
    parser.add_argument("--al-n-candidates", type=int, default=1024)
    parser.add_argument("--al-n-x-candidates", type=int, default=256)
    parser.add_argument("--al-max-theta-candidates", type=int, default=256)
    parser.add_argument("--al-candidate-pairing", type=str, default="random", choices=["random", "cartesian"])
    parser.add_argument("--al-candidate-chunk-size", type=int, default=32)
    parser.add_argument("--al-sampler", type=str, default="sobol", choices=["sobol", "random"])
    parser.add_argument("--al-exclusion-radius", type=float, default=1e-8)
    parser.add_argument("--mice-n-x-target", type=int, default=64)
    parser.add_argument("--mice-n-jacobian-x-target", type=int, default=0)
    parser.add_argument("--mice-max-theta-targets", type=int, default=64)
    parser.add_argument("--mice-max-target-points", type=int, default=1536)
    parser.add_argument("--mice-max-jacobian-target-points", type=int, default=1536)
    parser.add_argument("--mice-abs-tol", type=float, default=0.0)
    parser.add_argument("--mice-target-regularization", type=float, default=1e-10)
    parser.add_argument("--mice-relative-target-regularization", type=float, default=1e-8)
    parser.add_argument("--mice-jitter", type=float, default=1e-10)
    parser.add_argument("--stage-prediction-grid-size", type=int, default=401)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--output-tag", type=str, default="")
    parser.add_argument("--no-mice-gradient-target", action="store_true")
    parser.add_argument("--no-adapt-beta", action="store_true")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    global OUT_DIR
    args = parse_args()
    if args.quick:
        args.max_sim = min(int(args.max_sim), int(args.initial_sim) + int(args.batch_size))
        args.emulator_adam_steps = min(int(args.emulator_adam_steps), 25)
        args.n_particles = min(int(args.n_particles), 40)
        args.n_mh_steps = min(int(args.n_mh_steps), 1)
        args.prediction_samples = min(int(args.prediction_samples), 16)
        if args.n_quadrature is None:
            args.n_quadrature = 16
        else:
            args.n_quadrature = min(int(args.n_quadrature), 16)
        args.al_n_candidates = min(int(args.al_n_candidates), 96)
        args.al_n_x_candidates = min(int(args.al_n_x_candidates), 32) if int(args.al_n_x_candidates) > 0 else 0
        args.al_max_theta_candidates = min(int(args.al_max_theta_candidates), 24)
        args.al_candidate_chunk_size = min(int(args.al_candidate_chunk_size), 16)
        args.mice_n_x_target = min(int(args.mice_n_x_target), 16)
        args.mice_max_theta_targets = min(int(args.mice_max_theta_targets), 16)
        args.mice_max_target_points = min(int(args.mice_max_target_points), 256)
        args.mice_max_jacobian_target_points = min(int(args.mice_max_jacobian_target_points), 256)

    device = resolve_device(args.device)
    _configure_cuda_memory_limit(device, args.cuda_memory_fraction)
    if args.output_dir is not None:
        OUT_DIR = Path(args.output_dir)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for n_obs in args.n_observations:
        print(
            f"[{METHOD_LABEL}] n_obs={int(n_obs)}, "
            f"n_sim={int(args.initial_sim)}->max{int(args.max_sim)}, device={device}"
        )
        result = _run_one(int(n_obs), args, device)
        metrics = result["calibration_metrics"]
        diag = result["projection_diagnostics"]
        print(
            f"  theta_mean=({metrics.get('theta1_mean', np.nan):.3f}, "
            f"{metrics.get('theta2_mean', np.nan):.3f}), "
            f"rmse={result['prediction_metrics']['prediction_rmse']:.4e}, "
            f"closure_trace={float(diag.get('shrinkage_trace', float('nan'))):.3f}, "
            f"elapsed={result['elapsed_sec']:.2f}s, artifact={result['artifact_path']}"
        )


if __name__ == "__main__":
    main()
