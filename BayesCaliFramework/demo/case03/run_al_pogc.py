# -*- coding: utf-8 -*-
"""Run WIMSE active learning with POGC-RTKOH on demo Case03."""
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

from BayesCaliFramework.ActiveLearning import select_joint_wimse_points  # noqa: E402
from BayesCaliFramework.Simulator.gp_model import GPModelConfig  # noqa: E402
from BayesCaliFramework.Simulator.gp_training import ScalarEmulator, ScalarEmulatorConfig  # noqa: E402
from BayesCaliFramework.Wrapper import RTKOHPOGC  # noqa: E402
from case03_run_utils import (  # noqa: E402
    CASE_LABEL,
    CASE03,
    discrepancy_posterior_metrics,
    generate_field_data,
    make_field_sobol_design,
    make_run_seeds,
    make_uniform_grid,
    prediction_metrics,
    resolve_device,
    save_artifact,
    set_seed,
    theta_metrics,
    plot_theta_kde,
)
from problem_definition import eta_simulator  # noqa: E402
from run_rtkoh_pogc import (  # noqa: E402
    _prediction_geometry_diagnostics,
    _save_discrepancy_figure,
    _save_geometry_diagnostics_figure,
    _save_prediction_figure,
    _save_std_decomposition_figure,
)

OUT_DIR = CASE_DIR / "outputs" / "al_pogc"
METHOD_LABEL = "AL-RTKOH-POGC-WIMSE"


def _theta_eval_workers_arg(value: str) -> int | str:
    value = str(value).strip()
    if value in {"auto", "serial"}:
        return value
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("theta_eval_workers must be a positive integer, 'auto', or 'serial'") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("theta_eval_workers must be positive")
    return parsed


def _to_numpy(value: torch.Tensor | np.ndarray | float | int | None) -> Any:
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    if isinstance(value, np.ndarray):
        return value
    return value


def _configure_cuda_memory_limit(device: torch.device, fraction: float | None) -> None:
    if device.type != "cuda" or fraction is None:
        return
    fraction = float(fraction)
    if fraction <= 0.0:
        return
    if fraction > 1.0:
        raise ValueError("--cuda-memory-fraction must be in (0, 1], or <=0 to disable")
    device_index = torch.cuda.current_device() if device.index is None else int(device.index)
    torch.cuda.set_device(device_index)
    torch.cuda.set_per_process_memory_fraction(fraction, device=device_index)
    props = torch.cuda.get_device_properties(device_index)
    limit_gb = props.total_memory * fraction / (1024**3)
    print(f"[case03] CUDA:{device_index} memory fraction limited to {fraction:.2f} (~{limit_gb:.2f} GiB).")


def _empty_cuda_cache(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _initial_simulator_tensors(
    *,
    n_initial: int,
    seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    design = make_field_sobol_design(
        int(n_initial),
        theta_bounds=CASE03.theta_bounds,
        seed=int(seed),
        dtype=torch.float64,
        device=device,
    )
    values = eta_simulator(design).reshape(-1, 1)
    return design[:, 0:1], design[:, 1:3], values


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
        theta_prior=list(CASE03.theta_bounds),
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


def _target_points(
    *,
    mode: str,
    x_obs: torch.Tensor,
    args: argparse.Namespace,
    device: torch.device,
) -> torch.Tensor | None:
    if mode == "obs":
        return x_obs
    if mode == "uniform":
        return make_uniform_grid(int(args.al_n_x_target), dtype=torch.float64, device=device)
    if mode == "sobol":
        return None
    raise ValueError("--al-target-mode must be obs, uniform, or sobol")


def _select_new_points(
    *,
    emulator: ScalarEmulator,
    theta_samples: np.ndarray,
    x_obs: torch.Tensor,
    x_sim: torch.Tensor,
    theta_sim: torch.Tensor,
    batch_size: int,
    args: argparse.Namespace,
    device: torch.device,
    seed: int,
):
    x_target = _target_points(mode=args.al_target_mode, x_obs=x_obs, args=args, device=device)
    return select_joint_wimse_points(
        emulator=emulator,
        theta_samples=theta_samples,
        theta_bounds=list(CASE03.theta_bounds),
        x_bounds=[CASE03.x_bounds],
        x_target=x_target,
        n_candidates=int(args.al_n_candidates),
        n_x_target=int(args.al_n_x_target),
        max_theta_targets=None if args.al_max_theta_targets <= 0 else int(args.al_max_theta_targets),
        max_target_points=None if args.al_max_target_points <= 0 else int(args.al_max_target_points),
        batch_size=int(batch_size),
        sampler=args.al_sampler,
        candidate_chunk_size=int(args.al_candidate_chunk_size),
        existing_inputs=torch.cat([x_sim, theta_sim], dim=1),
        exclude_training_inputs=True,
        exclusion_radius=float(args.al_exclusion_radius),
        observation_noise=0.0,
        jitter=float(args.al_jitter),
        seed=int(seed),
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
            "geometry_diagnostics": _prediction_geometry_diagnostics(prediction),
        },
        "posterior_summary": model.posterior_summary(),
        "calibration_metrics": theta_metrics(theta_samples),
        "discrepancy_hyperparameters": model.discrepancy_hyperparameters(),
        "method_report": model.method_report(),
    }


def _wimse_curve(history: list[dict[str, Any]]) -> list[dict[str, Any]]:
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


def _checkpoint_dir(args: argparse.Namespace) -> Path:
    if args.checkpoint_dir is None:
        return OUT_DIR / "checkpoints"
    return Path(args.checkpoint_dir)


def _checkpoint_stem(n_obs: int, args: argparse.Namespace, run_seed: int) -> str:
    return (
        f"case03_al_pogc_nobs{int(n_obs):03d}_ninit{int(args.initial_sim):03d}"
        f"_seed{int(run_seed)}"
    )


def _latest_checkpoint_path(n_obs: int, args: argparse.Namespace, run_seed: int) -> Path:
    return _checkpoint_dir(args) / f"{_checkpoint_stem(n_obs, args, run_seed)}_latest.pt"


def _stage_checkpoint_path(
    n_obs: int,
    args: argparse.Namespace,
    run_seed: int,
    *,
    stage: int,
    n_sim: int,
) -> Path:
    return _checkpoint_dir(args) / (
        f"{_checkpoint_stem(n_obs, args, run_seed)}_stage{int(stage):03d}_nsim{int(n_sim):03d}.pt"
    )


def _torch_load(path: Path) -> dict[str, Any]:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _save_al_checkpoint(
    *,
    n_obs: int,
    args: argparse.Namespace,
    device: torch.device,
    seeds: dict[str, int],
    run_seed: int,
    field: dict[str, np.ndarray],
    x_sim: torch.Tensor,
    theta_sim: torch.Tensor,
    y_sim: torch.Tensor,
    history: list[dict[str, Any]],
    resume_stage: int,
    elapsed_sec: float,
    stop_reason: str | None,
) -> str | None:
    if bool(args.no_checkpoint):
        return None

    current_n = int(x_sim.shape[0])
    latest_path = _latest_checkpoint_path(int(n_obs), args, int(run_seed))
    checkpoint: dict[str, Any] = {
        "schema_version": 1,
        "checkpoint_type": "active_learning_state",
        "method": METHOD_LABEL,
        "case": CASE_LABEL,
        "n_observations": int(n_obs),
        "n_simulator_samples": current_n,
        "resume_stage": int(resume_stage),
        "last_recorded_stage": int(history[-1]["stage"]) if history else None,
        "stop_reason": stop_reason,
        "seed": int(run_seed),
        "base_seed": int(args.seed),
        "seeds": seeds,
        "config": vars(args).copy(),
        "device": str(device),
        "theta_bounds": [list(item) for item in CASE03.theta_bounds],
        "x_bounds": list(CASE03.x_bounds),
        "obs_noise_std": float(args.obs_noise_std),
        "elapsed_sec": float(elapsed_sec),
        "history": history,
        "wimse_curve": _wimse_curve(history),
        "field": field,
        "X_obs": field["x_obs"],
        "y_obs": field["y_obs"],
        "y_true_obs": field["y_true"],
        "obs_noise": field["noise"],
        "X_sim": np.concatenate(
            [x_sim.detach().cpu().numpy(), theta_sim.detach().cpu().numpy()],
            axis=1,
        ),
        "x_sim": x_sim.detach().cpu().numpy(),
        "theta_sim": theta_sim.detach().cpu().numpy(),
        "y_sim": y_sim.detach().cpu().numpy(),
    }
    checkpoint["checkpoint_path"] = str(latest_path)
    save_artifact(latest_path, checkpoint)

    if bool(args.keep_stage_checkpoints):
        stage_path = _stage_checkpoint_path(
            int(n_obs),
            args,
            int(run_seed),
            stage=int(history[-1]["stage"]) if history else int(resume_stage),
            n_sim=current_n,
        )
        stage_checkpoint = checkpoint.copy()
        stage_checkpoint["checkpoint_path"] = str(stage_path)
        stage_checkpoint["latest_checkpoint_path"] = str(latest_path)
        save_artifact(stage_path, stage_checkpoint)

    return str(latest_path)


def _load_al_checkpoint(
    path: Path,
    *,
    n_obs: int,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    checkpoint = _torch_load(Path(path))
    if checkpoint.get("method") != METHOD_LABEL:
        raise ValueError(f"Checkpoint method mismatch: {checkpoint.get('method')} != {METHOD_LABEL}")
    if checkpoint.get("case") != CASE_LABEL:
        raise ValueError(f"Checkpoint case mismatch: {checkpoint.get('case')} != {CASE_LABEL}")
    if int(checkpoint.get("n_observations", -1)) != int(n_obs):
        raise ValueError(
            f"Checkpoint n_observations={checkpoint.get('n_observations')} does not match requested {int(n_obs)}"
        )

    saved_config = checkpoint.get("config", {})
    if int(saved_config.get("initial_sim", args.initial_sim)) != int(args.initial_sim):
        raise ValueError("Checkpoint initial_sim does not match --initial-sim")
    if int(saved_config.get("seed", args.seed)) != int(args.seed):
        raise ValueError("Checkpoint seed does not match --seed")
    if abs(float(saved_config.get("obs_noise_std", args.obs_noise_std)) - float(args.obs_noise_std)) > 1e-15:
        raise ValueError("Checkpoint obs_noise_std does not match --obs-noise-std")

    history = list(checkpoint.get("history", []))
    if "resume_stage" in checkpoint:
        resume_stage = int(checkpoint["resume_stage"])
    elif history:
        last_stage = int(history[-1].get("stage", -1))
        resume_stage = last_stage if history[-1].get("selected") is None else last_stage + 1
    else:
        resume_stage = 0
    history = [item for item in history if int(item.get("stage", -1)) < resume_stage]

    field = checkpoint.get("field")
    if field is None:
        field = {
            "x_obs": checkpoint["X_obs"],
            "y_obs": checkpoint["y_obs"],
            "y_true": checkpoint["y_true_obs"],
            "noise": checkpoint.get("obs_noise", np.zeros_like(checkpoint["y_obs"])),
        }
    field = {str(key): np.asarray(value) for key, value in field.items()}

    return {
        "seeds": dict(checkpoint.get("seeds", make_run_seeds(args.seed, n_obs, args.initial_sim))),
        "run_seed": int(checkpoint.get("seed", make_run_seeds(args.seed, n_obs, args.initial_sim)["run_seed"])),
        "x_sim": torch.as_tensor(checkpoint["x_sim"], dtype=torch.float64, device=device),
        "theta_sim": torch.as_tensor(checkpoint["theta_sim"], dtype=torch.float64, device=device),
        "y_sim": torch.as_tensor(checkpoint["y_sim"], dtype=torch.float64, device=device),
        "field": field,
        "history": history,
        "resume_stage": int(resume_stage),
        "elapsed_sec": float(checkpoint.get("elapsed_sec", 0.0)),
    }


def _run_one(n_obs: int, args: argparse.Namespace, device: torch.device) -> dict[str, Any]:
    if int(args.initial_sim) < 2:
        raise ValueError("--initial-sim must be at least 2 for GP training")
    if int(args.max_sim) < int(args.initial_sim):
        raise ValueError("--max-sim must be >= --initial-sim")
    if int(args.batch_size) <= 0:
        raise ValueError("--batch-size must be positive")

    previous_elapsed = 0.0
    if args.resume_from is not None:
        restored = _load_al_checkpoint(Path(args.resume_from), n_obs=int(n_obs), args=args, device=device)
        seeds = restored["seeds"]
        run_seed = int(restored["run_seed"])
        set_seed(run_seed)
        x_sim = restored["x_sim"]
        theta_sim = restored["theta_sim"]
        y_sim = restored["y_sim"]
        field = restored["field"]
        history = restored["history"]
        stage = int(restored["resume_stage"])
        previous_elapsed = float(restored["elapsed_sec"])
        print(
            f"  [checkpoint] resumed from {args.resume_from}, "
            f"next_stage={stage}, n_sim={int(x_sim.shape[0])}"
        )
    else:
        seeds = make_run_seeds(args.seed, n_obs, args.initial_sim)
        run_seed = int(seeds["run_seed"])
        set_seed(run_seed)
        x_sim, theta_sim, y_sim = _initial_simulator_tensors(
            n_initial=int(args.initial_sim),
            seed=run_seed,
            device=device,
        )
        field = generate_field_data(int(n_obs), run_seed, device, obs_noise_std=float(args.obs_noise_std))
        history: list[dict[str, Any]] = []
        stage = 0

    x_obs = torch.as_tensor(field["x_obs"], dtype=torch.float64, device=device)
    stage_x_eval = make_uniform_grid(int(args.stage_prediction_grid_size), dtype=torch.float64, device=device)
    stage_y_truth = CASE03.truth_at(stage_x_eval).detach().cpu().numpy().reshape(-1, 1)

    final_model: RTKOHPOGC | None = None
    final_emulator: ScalarEmulator | None = None
    final_theta_samples: np.ndarray | None = None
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
        final_emulator = emulator
        final_theta_samples = theta_samples
        if current_n >= int(args.max_sim):
            record["selected"] = None
            record["stop_reason"] = "max_sim_reached"
            history.append(record)
            _save_al_checkpoint(
                n_obs=int(n_obs),
                args=args,
                device=device,
                seeds=seeds,
                run_seed=run_seed,
                field=field,
                x_sim=x_sim,
                theta_sim=theta_sim,
                y_sim=y_sim,
                history=history,
                resume_stage=stage,
                elapsed_sec=previous_elapsed + time.perf_counter() - total_start,
                stop_reason="max_sim_reached",
            )
            break

        current_batch_size = min(int(args.batch_size), int(args.max_sim) - current_n)
        acquisition = _select_new_points(
            emulator=emulator,
            theta_samples=theta_samples,
            x_obs=x_obs,
            x_sim=x_sim,
            theta_sim=theta_sim,
            batch_size=current_batch_size,
            args=args,
            device=device,
            seed=run_seed + 1009 + stage,
        )
        stop_by_wimse = (
            (
                float(args.wimse_var_tol) > 0.0
                and float(acquisition.metadata["current_integrated_variance"]) <= float(args.wimse_var_tol)
            )
            or float(acquisition.metadata["best_one_step_reduction"]) <= float(args.wimse_abs_tol)
            or float(acquisition.metadata["relative_one_step_reduction"]) <= float(args.wimse_rel_tol)
        )
        record["wimse"] = acquisition.as_numpy()
        record["wimse_stop_metrics"] = {
            "current_integrated_variance": acquisition.metadata["current_integrated_variance"],
            "best_one_step_reduction": acquisition.metadata["best_one_step_reduction"],
            "relative_one_step_reduction": acquisition.metadata["relative_one_step_reduction"],
            "relative_batch_reduction": acquisition.metadata["relative_batch_reduction"],
            "variance_tolerance": float(args.wimse_var_tol),
            "absolute_tolerance": float(args.wimse_abs_tol),
            "relative_tolerance": float(args.wimse_rel_tol),
        }
        if stop_by_wimse:
            record["selected"] = None
            record["candidate_if_continued"] = {
                "x": _to_numpy(acquisition.selected_x),
                "theta": _to_numpy(acquisition.selected_theta),
                "inputs": _to_numpy(acquisition.selected_inputs),
                "scores": _to_numpy(acquisition.selected_scores),
                "indices": _to_numpy(acquisition.selected_indices),
                "acquisition_metadata": acquisition.metadata,
            }
            record["stop_reason"] = "wimse_tolerance_reached"
            history.append(record)
            _save_al_checkpoint(
                n_obs=int(n_obs),
                args=args,
                device=device,
                seeds=seeds,
                run_seed=run_seed,
                field=field,
                x_sim=x_sim,
                theta_sim=theta_sim,
                y_sim=y_sim,
                history=history,
                resume_stage=stage,
                elapsed_sec=previous_elapsed + time.perf_counter() - total_start,
                stop_reason="wimse_tolerance_reached",
            )
            break

        selected_inputs = acquisition.selected_inputs.to(dtype=torch.float64, device=device)
        selected_y = eta_simulator(selected_inputs).reshape(-1, 1)
        x_sim = torch.cat([x_sim, acquisition.selected_x.to(dtype=torch.float64, device=device)], dim=0)
        theta_sim = torch.cat([theta_sim, acquisition.selected_theta.to(dtype=torch.float64, device=device)], dim=0)
        y_sim = torch.cat([y_sim, selected_y], dim=0)
        record["selected"] = {
            "x": _to_numpy(acquisition.selected_x),
            "theta": _to_numpy(acquisition.selected_theta),
            "inputs": _to_numpy(acquisition.selected_inputs),
            "y": _to_numpy(selected_y),
            "scores": _to_numpy(acquisition.selected_scores),
            "indices": _to_numpy(acquisition.selected_indices),
            "acquisition_metadata": acquisition.metadata,
        }
        history.append(record)
        checkpoint_path = _save_al_checkpoint(
            n_obs=int(n_obs),
            args=args,
            device=device,
            seeds=seeds,
            run_seed=run_seed,
            field=field,
            x_sim=x_sim,
            theta_sim=theta_sim,
            y_sim=y_sim,
            history=history,
            resume_stage=stage + 1,
            elapsed_sec=previous_elapsed + time.perf_counter() - total_start,
            stop_reason=None,
        )
        theta_next = acquisition.selected_theta.detach().cpu().numpy().reshape(-1, 2)[0]
        print(
            f"  [AL-POGC] stage={stage:02d}, n_sim={current_n:03d}, "
            f"score={float(acquisition.selected_scores[0].detach().cpu().item()):.4e}, "
            f"next=({float(acquisition.selected_x[0, 0].detach().cpu().item()):.4f}, "
            f"{float(theta_next[0]):.4f}, {float(theta_next[1]):.4f})"
        )
        if args.verbose and checkpoint_path is not None:
            print(f"    checkpoint={checkpoint_path}")
        final_model = None
        final_emulator = None
        final_theta_samples = None
        del model, emulator, acquisition
        _empty_cuda_cache(device)
        stage += 1

    assert final_model is not None and final_emulator is not None and final_theta_samples is not None
    x_eval = make_uniform_grid(401, dtype=final_model.dtype, device=device)
    y_truth = CASE03.truth_at(x_eval).detach().cpu().numpy().reshape(-1, 1)
    n_pred = min(int(args.prediction_samples), int(final_theta_samples.shape[0]))
    pred = final_model.predict_with_uncertainty(
        x_eval,
        n_samples=n_pred,
        include_geometry_diagnostics=True,
    )
    discrepancy_pred = final_model.predict_discrepancy_with_uncertainty(x_eval, n_samples=n_pred)
    prediction_geometry = _prediction_geometry_diagnostics(pred)
    state_samples = final_model.posterior_state_samples()
    sigma_delta2_samples = final_model.sigma_delta2_samples()
    discrepancy_hyperparameters = final_model.discrepancy_hyperparameters()
    elapsed_sec = previous_elapsed + time.perf_counter() - total_start

    result: dict[str, Any] = {
        "schema_version": 1,
        "method": METHOD_LABEL,
        "case": CASE_LABEL,
        "active_learning": {
            "acquisition": "posterior_weighted_joint_wimse",
            "initial_sim": int(args.initial_sim),
            "max_sim": int(args.max_sim),
            "wimse_var_tol": float(args.wimse_var_tol),
            "wimse_abs_tol": float(args.wimse_abs_tol),
            "wimse_rel_tol": float(args.wimse_rel_tol),
            "batch_size": int(args.batch_size),
            "target_mode": args.al_target_mode,
            "n_candidates": int(args.al_n_candidates),
            "max_theta_targets": int(args.al_max_theta_targets),
            "max_target_points": int(args.al_max_target_points),
            "candidate_chunk_size": int(args.al_candidate_chunk_size),
        },
        "n_observations": int(n_obs),
        "n_simulator_samples": int(x_sim.shape[0]),
        "simulator_design": "sobol_initial_wimse_active",
        "n_projection_points": int(discrepancy_hyperparameters.get("projection_points", 0))
        if discrepancy_hyperparameters is not None
        else None,
        "likelihood_batch_chunk_size": int(args.likelihood_batch_chunk_size),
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
        "x_bounds": list(CASE03.x_bounds),
        "obs_noise_std": float(args.obs_noise_std),
        "calibration_metrics": theta_metrics(final_theta_samples),
        "prediction_metrics": prediction_metrics(final_model, x_eval, y_truth, n_pred, prediction=pred),
        "discrepancy_posterior_metrics": discrepancy_posterior_metrics(x_eval, discrepancy_pred),
        "posterior_summary": final_model.posterior_summary(),
        "discrepancy_hyperparameters": discrepancy_hyperparameters,
        "method_report": final_model.method_report(),
        "geometry_diagnostics": prediction_geometry,
        "elapsed_sec": float(elapsed_sec),
        "history": history,
        "wimse_curve": _wimse_curve(history),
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
        "state_samples": state_samples,
        "sigma_delta2_samples": sigma_delta2_samples,
        "prediction": pred,
        "discrepancy_prediction": discrepancy_pred,
        "prediction_figure_path": _save_prediction_figure(
            field=field,
            x_eval=x_eval,
            y_truth=y_truth,
            prediction=pred,
            out_dir=OUT_DIR,
            n_obs=int(n_obs),
            n_sim=int(x_sim.shape[0]),
            seed=int(run_seed),
        ),
        "discrepancy_figure_path": _save_discrepancy_figure(
            x_eval=x_eval,
            discrepancy=discrepancy_pred,
            out_dir=OUT_DIR,
            n_obs=int(n_obs),
            n_sim=int(x_sim.shape[0]),
            seed=int(run_seed),
        ),
        "theta_kde_figure_path": plot_theta_kde(
            theta_samples=final_theta_samples,
            summary=final_model.posterior_summary(),
            method_label=METHOD_LABEL,
            out_dir=OUT_DIR,
            n_obs=int(n_obs),
            n_sim=int(x_sim.shape[0]),
            seed=int(run_seed),
            kde_bw=float(args.kde_bw),
        ),
        "std_decomposition_figure_path": _save_std_decomposition_figure(
            x_eval=x_eval,
            prediction=pred,
            out_dir=OUT_DIR,
            n_obs=int(n_obs),
            n_sim=int(x_sim.shape[0]),
            seed=int(run_seed),
        ),
    }
    geometry_path = _save_geometry_diagnostics_figure(
        x_eval=x_eval,
        prediction=pred,
        out_dir=OUT_DIR,
        n_obs=int(n_obs),
        n_sim=int(x_sim.shape[0]),
        seed=int(run_seed),
    )
    if geometry_path is not None:
        result["geometry_diagnostics_figure_path"] = geometry_path

    artifact_path = OUT_DIR / (
        f"case03_al_pogc_nobs{int(n_obs):03d}_ninit{int(args.initial_sim):03d}"
        f"_nstop{int(x_sim.shape[0]):03d}_seed{int(run_seed)}.pt"
    )
    result["artifact_path"] = save_artifact(artifact_path, result)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-observations", type=int, nargs="+", default=[CASE03.n_observations])
    parser.add_argument("--seed", type=int, default=20260520)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--cuda-memory-fraction", type=float, default=0.8)
    parser.add_argument("--initial-sim", type=int, default=16)
    parser.add_argument("--max-sim", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--wimse-var-tol", type=float, default=0.0)
    parser.add_argument("--wimse-abs-tol", type=float, default=1e-6)
    parser.add_argument("--wimse-rel-tol", type=float, default=1e-3)
    parser.add_argument("--obs-noise-std", type=float, default=CASE03.obs_noise_std)
    parser.add_argument("--emulator-kernel", type=str, default="matern", choices=["rbf", "matern"])
    parser.add_argument("--emulator-adam-steps", type=int, default=80)
    parser.add_argument("--discrepancy-kernel", type=str, default="rbf", choices=["rbf", "matern"])
    parser.add_argument("--discrepancy-lengthscale", type=float, default=0.5)
    parser.add_argument("--tangent-integration-rule", type=str, default="paired_cubature", choices=["sobol", "moment_sobol", "paired_cubature"])
    parser.add_argument("--geometry-closure", type=str, default="auto", choices=["auto", "full", "active_tail", "active_tail_hybrid"])
    parser.add_argument("--geometry-active-rank", type=int, default=None)
    parser.add_argument("--adaptive-loglik-tol", type=float, default=0.1)
    parser.add_argument("--theta-eval-workers", type=_theta_eval_workers_arg, default="auto")
    parser.add_argument("--theta-eval-min-batch", type=int, default=4)
    parser.add_argument("--n-particles", type=int, default=800)
    parser.add_argument("--n-mh-steps", type=int, default=5)
    parser.add_argument("--initial-beta", type=float, default=0.25)
    parser.add_argument("--target-cov", type=float, default=1.1)
    parser.add_argument("--proposal-type", type=str, default="global_gaussian", choices=["global_gaussian", "hybrid_mixture"])
    parser.add_argument("--likelihood-batch-chunk-size", type=int, default=128)
    parser.add_argument("--prediction-samples", type=int, default=160)
    parser.add_argument("--geometry-update-samples", type=int, default=24)
    parser.add_argument("--resampling-method", type=str, default="systematic")
    parser.add_argument("--kde-bw", type=float, default=0.25)
    parser.add_argument("--al-target-mode", type=str, default="obs", choices=["obs", "uniform", "sobol"])
    parser.add_argument("--al-n-candidates", type=int, default=2048)
    parser.add_argument("--al-n-x-target", type=int, default=64)
    parser.add_argument("--al-max-theta-targets", type=int, default=128)
    parser.add_argument("--al-max-target-points", type=int, default=2048)
    parser.add_argument("--al-candidate-chunk-size", type=int, default=64)
    parser.add_argument("--al-sampler", type=str, default="sobol", choices=["sobol", "random"])
    parser.add_argument("--al-exclusion-radius", type=float, default=1e-8)
    parser.add_argument("--al-jitter", type=float, default=1e-10)
    parser.add_argument("--stage-prediction-grid-size", type=int, default=401)
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--resume-from", type=Path, default=None)
    parser.add_argument("--keep-stage-checkpoints", action="store_true")
    parser.add_argument("--no-checkpoint", action="store_true")
    parser.add_argument("--no-emulator-value-uncertainty", action="store_true")
    parser.add_argument("--no-emulator-gradient-uncertainty", action="store_true")
    parser.add_argument("--no-adapt-beta", action="store_true")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    global OUT_DIR
    args = parse_args()
    if args.quick:
        args.max_sim = min(int(args.max_sim), int(args.initial_sim) + 2 * int(args.batch_size))
        args.emulator_adam_steps = min(int(args.emulator_adam_steps), 35)
        args.n_particles = min(int(args.n_particles), 80)
        args.n_mh_steps = min(int(args.n_mh_steps), 2)
        args.prediction_samples = min(int(args.prediction_samples), 24)
        args.geometry_update_samples = min(int(args.geometry_update_samples), 8)
        args.al_n_candidates = min(int(args.al_n_candidates), 256)
        args.al_max_theta_targets = min(int(args.al_max_theta_targets), 48)
        args.al_max_target_points = min(int(args.al_max_target_points), 384)
        args.al_candidate_chunk_size = min(int(args.al_candidate_chunk_size), 32)

    device = resolve_device(args.device)
    _configure_cuda_memory_limit(device, args.cuda_memory_fraction)
    if args.output_dir is not None:
        OUT_DIR = Path(args.output_dir)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for n_obs in args.n_observations:
        print(
            f"[{METHOD_LABEL}] n_obs={int(n_obs)}, "
            f"n_sim={int(args.initial_sim)}->max{int(args.max_sim)}, "
            f"closure={args.geometry_closure}, device={device}"
        )
        result = _run_one(int(n_obs), args, device)
        metrics = result["calibration_metrics"]
        print(
            f"  theta_mean=({metrics.get('theta1_mean', np.nan):.3f}, "
            f"{metrics.get('theta2_mean', np.nan):.3f}), "
            f"rmse={result['prediction_metrics']['prediction_rmse']:.4e}, "
            f"elapsed={result['elapsed_sec']:.2f}s, artifact={result['artifact_path']}"
        )


if __name__ == "__main__":
    main()
