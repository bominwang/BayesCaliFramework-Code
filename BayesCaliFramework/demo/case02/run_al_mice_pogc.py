# -*- coding: utf-8 -*-
"""Run MICE mutual-information active learning with POGC-RTKOH on demo Case02."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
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
from BayesCaliFramework.Wrapper import RTKOHPOGC  # noqa: E402
from case02_run_utils import (  # noqa: E402
    CASE02,
    CASE_LABEL,
    discrepancy_posterior_metrics,
    generate_field_data,
    make_run_seeds,
    make_uniform_grid,
    mode_metrics,
    plot_discrepancy_posterior,
    plot_geometry_diagnostics,
    plot_prediction,
    plot_std_decomposition,
    plot_theta_kde,
    prediction_metrics,
    pseudo_true_theta_float,
    pseudo_true_theta_values,
    resolve_device,
    save_artifact,
    set_seed,
)
from problem_definition import eta_simulator, make_field_sobol_design  # noqa: E402

OUT_DIR = CASE_DIR / "outputs" / "al_mice_pogc"
METHOD_LABEL = "AL-RTKOH-POGC-MICE"


def _configure_gpu_memory_fraction(device: torch.device, fraction: float) -> None:
    if device.type != "cuda" or float(fraction) <= 0.0:
        return
    device_index = 0 if device.index is None else int(device.index)
    torch.cuda.set_per_process_memory_fraction(float(fraction), device=device_index)


def _to_numpy(value: torch.Tensor | np.ndarray | float | int | None) -> Any:
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return value


def _prediction_geometry_diagnostics(prediction: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in prediction.items() if key.startswith("geometry_")}


def _run_out_dir(args: argparse.Namespace) -> Path:
    tag = str(getattr(args, "output_tag", "") or "").strip().strip("_")
    return OUT_DIR if not tag else OUT_DIR / tag


def _initial_simulator_tensors(
    *,
    n_initial: int,
    seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    design = make_field_sobol_design(
        int(n_initial),
        theta_bounds=CASE02.theta_bounds,
        seed=int(seed),
        dtype=torch.float64,
        device=device,
    )
    values = eta_simulator(design).reshape(-1, 1)
    return design[:, 0:1], design[:, 1:2], values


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
        deterministic_noise=float(CASE02.emulator_nugget),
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


def _fit_pogc(
    *,
    emulator: ScalarEmulator,
    field: dict[str, np.ndarray],
    args: argparse.Namespace,
    device: torch.device,
    seed: int,
) -> tuple[RTKOHPOGC, float]:
    x_obs = torch.as_tensor(field["x_obs"], dtype=emulator.dtype, device=device)
    y_field = torch.as_tensor(field["y_obs"], dtype=emulator.dtype, device=device)
    model = RTKOHPOGC(
        emulator=emulator,
        theta_prior=[CASE02.theta_bounds],
        y_field=y_field,
        X_obs=x_obs,
        obs_noise_var=float(args.obs_noise_std) ** 2,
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
        n_projection_points=None if int(args.n_projection_points) <= 0 else int(args.n_projection_points),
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
        seed=int(seed),
        geometry_update_samples=int(args.geometry_update_samples),
        resampling_method=args.resampling_method,
        proposal_type=args.proposal_type,
        likelihood_batch_chunk_size=int(args.likelihood_batch_chunk_size),
        verbose=args.verbose,
    )
    return model, time.perf_counter() - start


def _save_stage_acquisition_figure(
    *,
    emulator: ScalarEmulator,
    theta_samples: np.ndarray,
    x_sim: torch.Tensor,
    theta_sim: torch.Tensor,
    selected_x: torch.Tensor | None,
    selected_theta: torch.Tensor | None,
    out_dir: Path,
    stage: int,
    n_obs: int,
    n_sim: int,
    seed: int,
) -> str:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    x_grid = torch.linspace(
        float(CASE02.x_bounds[0]),
        float(CASE02.x_bounds[1]),
        100,
        dtype=emulator.dtype,
        device=emulator.device,
    )
    theta_grid = torch.linspace(
        float(CASE02.theta_bounds[0]),
        float(CASE02.theta_bounds[1]),
        140,
        dtype=emulator.dtype,
        device=emulator.device,
    )
    xx, tt = torch.meshgrid(x_grid, theta_grid, indexing="ij")
    with torch.no_grad():
        _, std = emulator.predict(xx.reshape(-1, 1), tt.reshape(-1, 1), return_std=True)
    std_map = std.reshape(x_grid.numel(), theta_grid.numel()).detach().cpu().numpy().T
    x_np = x_grid.detach().cpu().numpy()
    theta_np = theta_grid.detach().cpu().numpy()
    theta_flat = np.asarray(theta_samples, dtype=float).reshape(-1)
    theta_flat = theta_flat[np.isfinite(theta_flat)]

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.25), constrained_layout=True)
    ax_post, ax_design = axes
    if theta_flat.size >= 3 and float(np.std(theta_flat)) > 1e-12:
        sns.kdeplot(x=theta_flat, ax=ax_post, color="0.1", linewidth=1.7, fill=True, alpha=0.18)
    else:
        ax_post.hist(theta_flat, bins=12, color="0.72", edgecolor="0.2")
    ax_post.axvline(float(CASE02.mode_split), color="0.25", linestyle=":", linewidth=1.0)
    ax_post.set_xlim(float(CASE02.theta_bounds[0]), float(CASE02.theta_bounds[1]))
    ax_post.set_xlabel(r"$\theta$")
    ax_post.set_ylabel("Density")

    mesh = ax_design.pcolormesh(x_np, theta_np, std_map, shading="auto", cmap="viridis")
    fig.colorbar(mesh, ax=ax_design, label="Emulator std")
    ax_design.scatter(
        x_sim.detach().cpu().numpy().reshape(-1),
        theta_sim.detach().cpu().numpy().reshape(-1),
        s=30,
        facecolors="none",
        edgecolors="black",
        linewidths=1.0,
    )
    if selected_x is not None and selected_theta is not None and selected_x.numel() > 0:
        ax_design.scatter(
            selected_x.detach().cpu().numpy().reshape(-1),
            selected_theta.detach().cpu().numpy().reshape(-1),
            s=48,
            facecolors="none",
            edgecolors="red",
            linewidths=1.45,
        )
    ax_design.set_xlim(float(CASE02.x_bounds[0]), float(CASE02.x_bounds[1]))
    ax_design.set_ylim(float(CASE02.theta_bounds[0]), float(CASE02.theta_bounds[1]))
    ax_design.set_xlabel(r"$x$")
    ax_design.set_ylabel(r"$\theta$")

    path = fig_dir / (
        f"case02_al_mice_pogc_stage{int(stage):03d}_nobs{int(n_obs):03d}"
        f"_nsim{int(n_sim):03d}_seed{int(seed)}.svg"
    )
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def _select_new_points(
    *,
    model: RTKOHPOGC,
    x_sim: torch.Tensor,
    theta_sim: torch.Tensor,
    batch_size: int,
    args: argparse.Namespace,
    seed: int,
):
    include_gradient_target = not bool(args.no_mice_gradient_target)
    jacobian_x_target = None
    if include_gradient_target:
        if model.discrepancy is None or model.discrepancy.projection_points is None:
            raise RuntimeError("POGC MICE gradient target requires fitted discrepancy projection_points")
        jacobian_x_target = model.discrepancy.projection_points
    return select_pogc_mice_points(
        emulator=model.emulator,
        theta_samples=model.posterior_samples(),
        x_bounds=[CASE02.x_bounds],
        n_x_target=int(args.mice_n_x_target),
        jacobian_x_target=jacobian_x_target,
        n_jacobian_x_target=None if args.mice_n_jacobian_x_target <= 0 else int(args.mice_n_jacobian_x_target),
        n_x_candidates=None if args.al_n_x_candidates <= 0 else int(args.al_n_x_candidates),
        max_theta_candidates=None if args.al_max_theta_candidates <= 0 else int(args.al_max_theta_candidates),
        candidate_pairing=args.al_candidate_pairing,
        n_candidates=int(args.al_n_candidates),
        max_theta_targets=None if args.mice_max_theta_targets <= 0 else int(args.mice_max_theta_targets),
        max_target_points=None if args.mice_max_target_points <= 0 else int(args.mice_max_target_points),
        max_jacobian_target_points=(
            None if args.mice_max_jacobian_target_points <= 0 else int(args.mice_max_jacobian_target_points)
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
    model: RTKOHPOGC,
    elapsed_sec: float,
    x_sim: torch.Tensor,
    theta_sim: torch.Tensor,
    y_sim: torch.Tensor,
    x_eval: torch.Tensor,
    y_truth: np.ndarray,
    n_prediction_samples: int,
) -> dict[str, Any]:
    n_pred = min(int(n_prediction_samples), int(theta_samples.shape[0]))
    prediction = model.predict_with_uncertainty(
        x_eval,
        n_samples=n_pred,
        include_geometry_diagnostics=True,
    )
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
            "state_samples": model.posterior_state_samples(),
            "sigma_delta2_samples": model.sigma_delta2_samples(),
            "summary": model.posterior_summary(),
            "mode_metrics": mode_metrics(theta_samples),
        },
        "prediction_grid": {
            "x_eval": x_eval.detach().cpu().numpy(),
            "y_truth": y_truth,
            "n_prediction_samples": int(n_pred),
            "prediction": prediction,
            "discrepancy_prediction": discrepancy_prediction,
            "metrics": prediction_metrics(model, x_eval, y_truth, n_pred, prediction=prediction),
            "discrepancy_metrics": discrepancy_posterior_metrics(x_eval, discrepancy_prediction),
            "geometry_diagnostics": _prediction_geometry_diagnostics(prediction),
        },
        "posterior_summary": model.posterior_summary(),
        "mode_metrics": mode_metrics(theta_samples),
        "discrepancy_hyperparameters": model.discrepancy_hyperparameters(),
        "method_report": model.method_report(),
    }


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
        f"case02_al_mice_pogc_stage{int(stage):03d}_nobs{int(n_obs):03d}"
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


def _mice_curve(history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    curve: list[dict[str, Any]] = []
    for item in history:
        selected = item.get("selected")
        if selected is None:
            continue
        scores = np.asarray(selected["scores"], dtype=float).reshape(-1)
        inputs = np.asarray(selected["inputs"], dtype=float).reshape(-1, 2)
        curve.append(
            {
                "stage": int(item["stage"]),
                "n_simulator_samples": int(item["n_simulator_samples"]),
                "selected_scores": scores,
                "selected_x": inputs[:, 0],
                "selected_theta": inputs[:, 1],
            }
        )
    return curve


def _run_one(n_obs: int, args: argparse.Namespace, device: torch.device) -> dict[str, Any]:
    if int(args.initial_sim) < 2:
        raise ValueError("--initial-sim must be at least 2 for GP training")
    if int(args.max_sim) < int(args.initial_sim):
        raise ValueError("--max-sim must be >= --initial-sim")
    if int(args.batch_size) <= 0:
        raise ValueError("--batch-size must be positive")

    seeds = make_run_seeds(args.seed, n_obs, args.initial_sim)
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
    stage_y_truth = CASE02.truth_at(stage_x_eval).detach().cpu().numpy().reshape(-1, 1)

    history: list[dict[str, Any]] = []
    final_model: RTKOHPOGC | None = None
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
        model, fit_elapsed = _fit_pogc(
            emulator=emulator,
            field=field,
            args=args,
            device=device,
            seed=stage_seed,
        )
        theta_samples = model.theta_samples()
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
            record["stage_acquisition_figure_path"] = _save_stage_acquisition_figure(
                emulator=emulator,
                theta_samples=theta_samples,
                x_sim=x_sim,
                theta_sim=theta_sim,
                selected_x=None,
                selected_theta=None,
                out_dir=run_out_dir,
                stage=stage,
                n_obs=int(n_obs),
                n_sim=current_n,
                seed=int(run_seed),
            )
            record["stage_checkpoint_path"] = _save_stage_checkpoint(
                out_dir=run_out_dir,
                stage=stage,
                n_obs=int(n_obs),
                seed=int(run_seed),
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
            record["stage_acquisition_figure_path"] = _save_stage_acquisition_figure(
                emulator=emulator,
                theta_samples=theta_samples,
                x_sim=x_sim,
                theta_sim=theta_sim,
                selected_x=None,
                selected_theta=None,
                out_dir=run_out_dir,
                stage=stage,
                n_obs=int(n_obs),
                n_sim=current_n,
                seed=int(run_seed),
            )
            record["stage_checkpoint_path"] = _save_stage_checkpoint(
                out_dir=run_out_dir,
                stage=stage,
                n_obs=int(n_obs),
                seed=int(run_seed),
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
        record["stage_acquisition_figure_path"] = _save_stage_acquisition_figure(
            emulator=emulator,
            theta_samples=theta_samples,
            x_sim=x_sim,
            theta_sim=theta_sim,
            selected_x=selected_x,
            selected_theta=selected_theta,
            out_dir=run_out_dir,
            stage=stage,
            n_obs=int(n_obs),
            n_sim=current_n,
            seed=int(run_seed),
        )

        x_sim = torch.cat([x_sim, selected_x], dim=0)
        theta_sim = torch.cat([theta_sim, selected_theta], dim=0)
        y_sim = torch.cat([y_sim, selected_y], dim=0)
        record["stage_checkpoint_path"] = _save_stage_checkpoint(
            out_dir=run_out_dir,
            stage=stage,
            n_obs=int(n_obs),
            seed=int(run_seed),
            record=record,
            x_sim=x_sim,
            theta_sim=theta_sim,
            y_sim=y_sim,
        )
        history.append(record)

        selected_np = selected_inputs.detach().cpu().numpy()
        selected_preview = ", ".join(f"({float(x):.4f}, {float(theta):.4f})" for x, theta in selected_np)
        print(
            f"  [AL-MICE-POGC] stage={stage:02d}, n_sim={current_n:03d}, "
            f"score={float(acquisition.selected_scores[0].detach().cpu().item()):.4e}, "
            f"next=[{selected_preview}]"
        )
        stage += 1

    assert final_model is not None and final_theta_samples is not None
    x_eval = make_uniform_grid(401, dtype=final_model.dtype, device=device)
    y_truth = CASE02.truth_at(x_eval).detach().cpu().numpy().reshape(-1, 1)
    n_pred = min(int(args.prediction_samples), int(final_theta_samples.shape[0]))
    pred = final_model.predict_with_uncertainty(
        x_eval,
        n_samples=n_pred,
        include_geometry_diagnostics=True,
    )
    discrepancy_pred = final_model.predict_discrepancy_with_uncertainty(x_eval, n_samples=n_pred)
    prediction_geometry = _prediction_geometry_diagnostics(pred)
    discrepancy_hyperparameters = final_model.discrepancy_hyperparameters()
    elapsed_sec = time.perf_counter() - total_start
    output_tag = str(getattr(args, "output_tag", "") or "").strip().strip("_")
    output_suffix = "" if not output_tag else f"_{output_tag}"

    result: dict[str, Any] = {
        "schema_version": 1,
        "method": METHOD_LABEL,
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
            "max_theta_targets": int(args.mice_max_theta_targets),
            "max_target_points": int(args.mice_max_target_points),
            "n_jacobian_x_target": int(args.mice_n_jacobian_x_target),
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
        "n_projection_points": int(discrepancy_hyperparameters.get("projection_points", 0))
        if discrepancy_hyperparameters is not None
        else None,
        "likelihood_batch_chunk_size": int(args.likelihood_batch_chunk_size),
        "likelihood_batch_fast_path": bool(args.emulator_kernel in {"rbf", "matern"}),
        "tangent_integration_rule": args.tangent_integration_rule,
        "geometry_closure": args.geometry_closure,
        "geometry_active_rank": args.geometry_active_rank,
        "seed": int(run_seed),
        "base_seed": int(args.seed),
        "seeds": seeds,
        "config": vars(args).copy(),
        "device": str(device),
        "theta_bounds": list(CASE02.theta_bounds),
        "x_bounds": list(CASE02.x_bounds),
        "pseudo_true_theta": pseudo_true_theta_float(),
        "pseudo_true_theta_candidates": pseudo_true_theta_values(),
        "obs_noise_std": float(args.obs_noise_std),
        "mode_metrics": mode_metrics(final_theta_samples),
        "prediction_metrics": prediction_metrics(final_model, x_eval, y_truth, n_pred, prediction=pred),
        "discrepancy_posterior_metrics": discrepancy_posterior_metrics(x_eval, discrepancy_pred),
        "posterior_summary": final_model.posterior_summary(),
        "discrepancy_hyperparameters": discrepancy_hyperparameters,
        "method_report": final_model.method_report(),
        "geometry_diagnostics": prediction_geometry,
        "elapsed_sec": float(elapsed_sec),
        "history": history,
        "mice_curve": _mice_curve(history),
        "X_obs": field["x_obs"],
        "y_obs": field["y_obs"],
        "y_true_obs": field["y_true"],
        "X_sim": np.concatenate(
            [x_sim.detach().cpu().numpy(), theta_sim.detach().cpu().numpy()],
            axis=1,
        ),
        "x_sim": x_sim.detach().cpu().numpy(),
        "theta_sim": theta_sim.detach().cpu().numpy(),
        "y_sim": y_sim.detach().cpu().numpy(),
        "x_eval": x_eval.detach().cpu().numpy(),
        "y_truth_eval": y_truth,
        "theta_samples": final_theta_samples,
        "state_samples": final_model.posterior_state_samples(),
        "sigma_delta2_samples": final_model.sigma_delta2_samples(),
        "prediction": pred,
        "discrepancy_prediction": discrepancy_pred,
        "prediction_figure_path": plot_prediction(
            model=final_model,
            method_label=METHOD_LABEL,
            field=field,
            out_dir=run_out_dir,
            n_obs=int(n_obs),
            n_sim=int(x_sim.shape[0]),
            seed=int(run_seed),
            n_samples=n_pred,
            x_eval=x_eval,
            prediction=pred,
        ),
        "discrepancy_figure_path": plot_discrepancy_posterior(
            method_label=METHOD_LABEL,
            out_dir=run_out_dir,
            n_obs=int(n_obs),
            n_sim=int(x_sim.shape[0]),
            seed=int(run_seed),
            x_eval=x_eval,
            posterior=discrepancy_pred,
        ),
        "theta_kde_figure_path": plot_theta_kde(
            theta_samples=final_theta_samples,
            summary=final_model.posterior_summary(),
            method_label=METHOD_LABEL,
            out_dir=run_out_dir,
            n_obs=int(n_obs),
            n_sim=int(x_sim.shape[0]),
            seed=int(run_seed),
            kde_bw=float(args.kde_bw),
        ),
        "std_decomposition_figure_path": plot_std_decomposition(
            method_label=METHOD_LABEL,
            out_dir=run_out_dir,
            n_obs=int(n_obs),
            n_sim=int(x_sim.shape[0]),
            seed=int(run_seed),
            x_eval=x_eval,
            prediction=pred,
        ),
    }
    geometry_path = plot_geometry_diagnostics(
        method_label=METHOD_LABEL,
        out_dir=run_out_dir,
        n_obs=int(n_obs),
        n_sim=int(x_sim.shape[0]),
        seed=int(run_seed),
        x_eval=x_eval,
        prediction=pred,
    )
    if geometry_path is not None:
        result["geometry_diagnostics_figure_path"] = geometry_path

    artifact_path = run_out_dir / (
        f"case02_al_mice_pogc_nobs{int(n_obs):03d}_ninit{int(args.initial_sim):03d}"
        f"_nstop{int(x_sim.shape[0]):03d}_seed{int(run_seed)}{output_suffix}.pt"
    )
    result["artifact_path"] = save_artifact(artifact_path, result)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-observations", type=int, nargs="+", default=[CASE02.n_observations])
    parser.add_argument("--seed", type=int, default=20260520)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--gpu-memory-fraction", type=float, default=0.8)
    parser.add_argument("--initial-sim", type=int, default=16)
    parser.add_argument("--max-sim", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=3)
    parser.add_argument("--obs-noise-std", type=float, default=CASE02.obs_noise_std)
    parser.add_argument("--emulator-kernel", type=str, default="matern", choices=["rbf", "matern"])
    parser.add_argument("--emulator-adam-steps", type=int, default=80)
    parser.add_argument("--discrepancy-kernel", type=str, default="rbf", choices=["rbf", "matern"])
    parser.add_argument("--discrepancy-lengthscale", type=float, default=0.5)
    parser.add_argument("--n-projection-points", type=int, default=32)
    parser.add_argument("--tangent-integration-rule", type=str, default="paired_cubature", choices=["sobol", "moment_sobol", "paired_cubature"])
    parser.add_argument("--geometry-closure", type=str, default="active_tail_hybrid", choices=["auto", "full", "active_tail", "active_tail_hybrid"])
    parser.add_argument("--geometry-active-rank", type=int, default=4)
    parser.add_argument("--adaptive-loglik-tol", type=float, default=0.1)
    parser.add_argument("--theta-eval-workers", type=str, default="auto")
    parser.add_argument("--theta-eval-min-batch", type=int, default=4)
    parser.add_argument("--n-particles", type=int, default=800)
    parser.add_argument("--n-mh-steps", type=int, default=5)
    parser.add_argument("--initial-beta", type=float, default=0.25)
    parser.add_argument("--target-cov", type=float, default=1.1)
    parser.add_argument("--proposal-type", type=str, default="global_gaussian", choices=["global_gaussian", "hybrid_mixture"])
    parser.add_argument("--likelihood-batch-chunk-size", type=int, default=32)
    parser.add_argument("--prediction-samples", type=int, default=120)
    parser.add_argument("--geometry-update-samples", type=int, default=24)
    parser.add_argument("--resampling-method", type=str, default="systematic")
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
    parser.add_argument("--output-tag", type=str, default="")
    parser.add_argument("--no-emulator-value-uncertainty", action="store_true")
    parser.add_argument("--no-emulator-gradient-uncertainty", action="store_true")
    parser.add_argument("--no-mice-gradient-target", action="store_true")
    parser.add_argument("--no-adapt-beta", action="store_true")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.quick:
        args.max_sim = min(int(args.max_sim), int(args.initial_sim) + int(args.batch_size))
        args.emulator_adam_steps = min(int(args.emulator_adam_steps), 35)
        args.n_particles = min(int(args.n_particles), 80)
        args.n_mh_steps = min(int(args.n_mh_steps), 2)
        args.prediction_samples = min(int(args.prediction_samples), 24)
        args.geometry_update_samples = min(int(args.geometry_update_samples), 8)
        args.n_projection_points = min(int(args.n_projection_points), 16)
        args.al_n_candidates = min(int(args.al_n_candidates), 160)
        args.al_n_x_candidates = min(int(args.al_n_x_candidates), 48) if int(args.al_n_x_candidates) > 0 else 0
        args.al_max_theta_candidates = min(int(args.al_max_theta_candidates), 40)
        args.al_candidate_chunk_size = min(int(args.al_candidate_chunk_size), 16)
        args.mice_n_x_target = min(int(args.mice_n_x_target), 20)
        args.mice_max_theta_targets = min(int(args.mice_max_theta_targets), 24)
        args.mice_max_target_points = min(int(args.mice_max_target_points), 384)
        args.mice_max_jacobian_target_points = min(int(args.mice_max_jacobian_target_points), 384)

    device = resolve_device(args.device)
    _configure_gpu_memory_fraction(device, float(args.gpu_memory_fraction))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for n_obs in args.n_observations:
        print(
            f"[{METHOD_LABEL}] n_obs={int(n_obs)}, "
            f"n_sim={int(args.initial_sim)}->max{int(args.max_sim)}, "
            f"closure={args.geometry_closure}, device={device}"
        )
        result = _run_one(int(n_obs), args, device)
        print(
            f"  final_mode_weights=({result['mode_metrics']['left_mode_weight']:.3f}, "
            f"{result['mode_metrics']['right_mode_weight']:.3f}), "
            f"rmse={result['prediction_metrics']['prediction_rmse']:.4e}, "
            f"elapsed={result['elapsed_sec']:.2f}s, artifact={result['artifact_path']}"
        )


if __name__ == "__main__":
    main()
