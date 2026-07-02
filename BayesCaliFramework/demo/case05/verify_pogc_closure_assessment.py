# -*- coding: utf-8 -*-
"""Assess the POGC covariance-level closure against sampled RTKOH corrections.

This script is intended for the manuscript Section 4.3 diagnostic. It does not
run posterior inference. For each selected case, training size, design seed, and
projection-induced calibration target, it compares the deterministic POGC
covariance correction evaluated on the experimental inputs with the Monte Carlo
average of sampled hard-orthogonal corrections induced by emulator-Jacobian
posterior draws.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

CASE_DIR = Path(__file__).resolve().parent
PACKAGE_ROOT = CASE_DIR.parents[2]
PROJECT_DIR = CASE_DIR.parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from BayesCaliFramework.Discrepancy import KOHDiscrepancyConfig  # noqa: E402
from BayesCaliFramework.Discrepancy.gp_kernel import symmetrize  # noqa: E402
from BayesCaliFramework.Wrapper import AngularRTKOH  # noqa: E402

OUT_DIR = CASE_DIR / "outputs" / "pogc_closure_assessment"
SCALAR_CASES = {"case01", "case02", "case03"}
CASE_FOLDERS = {
    "case01": PROJECT_DIR / "demo" / "case01",
    "case02": PROJECT_DIR / "demo" / "case02",
    "case03": PROJECT_DIR / "demo" / "case03",
    "case04": PROJECT_DIR / "demo" / "case04",
}
DEFAULT_SCALAR_SEEDS = [20260520, 20260521, 20260522, 20260523, 20260524]


@dataclass
class PreparedCase:
    case_id: str
    label: str
    model: AngularRTKOH
    targets: list[np.ndarray]
    n_obs: int
    n_sim: int
    design_seed: int
    run_seed: int
    target_source: str
    elapsed_prepare_sec: float


def _jsonable(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return _jsonable(value.detach().cpu().numpy())
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(payload), indent=2), encoding="utf-8")


def _import_case_utils(case_id: str) -> ModuleType:
    """Import a case run_utils module without leaking its problem_definition."""
    case_dir = CASE_FOLDERS[case_id]
    module_path = case_dir / f"{case_id}_run_utils.py"
    if not module_path.exists():
        raise FileNotFoundError(f"missing run_utils module: {module_path}")

    old_path = list(sys.path)
    old_problem = sys.modules.pop("problem_definition", None)
    unique_name = f"case05_{case_id}_run_utils"
    sys.modules.pop(unique_name, None)
    try:
        sys.path.insert(0, str(case_dir))
        spec = importlib.util.spec_from_file_location(unique_name, module_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot import {module_path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[unique_name] = module
        spec.loader.exec_module(module)
        return module
    finally:
        if old_problem is not None:
            sys.modules["problem_definition"] = old_problem
        else:
            sys.modules.pop("problem_definition", None)
        sys.path = old_path


def _local_minima_1d(
    mismatch_fn: Any,
    bounds: tuple[float, float],
    *,
    n_theta: int = 5001,
    n_grid: int = 2001,
) -> list[float]:
    theta_grid = torch.linspace(float(bounds[0]), float(bounds[1]), int(n_theta), dtype=torch.float64)
    mismatch = torch.as_tensor(mismatch_fn(theta_grid, n_grid=int(n_grid)), dtype=torch.float64).detach().cpu()
    values = mismatch.numpy().reshape(-1)
    theta_np = theta_grid.numpy().reshape(-1)
    indices: list[int] = []
    for idx in range(1, len(values) - 1):
        if values[idx] <= values[idx - 1] and values[idx] <= values[idx + 1]:
            indices.append(idx)
    if not indices:
        indices = [int(np.argmin(values))]
    return [float(theta_np[idx]) for idx in indices]


def _projection_targets(case_id: str, utils: ModuleType) -> tuple[list[np.ndarray], str]:
    if case_id == "case01":
        targets = _local_minima_1d(
            utils.deterministic_l2_mismatch,
            tuple(float(v) for v in utils.CASE01.theta_bounds),
        )
        return [np.asarray([value], dtype=float) for value in targets], "grid_local_minima"
    if case_id == "case02":
        return [np.asarray([1.0], dtype=float), np.asarray([2.0], dtype=float)], "analytic_equal_l2_minima"
    if case_id == "case03":
        return [np.asarray(utils.pseudo_true_theta_np(), dtype=float).reshape(-1)], "deterministic_l2_projection"
    if case_id == "case04":
        return [np.asarray(utils.pseudo_true_theta_np(recompute=False), dtype=float).reshape(-1)], "reference_l2_projection"
    raise ValueError(f"unsupported case_id: {case_id}")


def _outputscale_bounds(lower: float | None, upper: float | None) -> tuple[float, float] | None:
    if lower is None and upper is None:
        return None
    if lower is None or upper is None:
        raise ValueError("outputscale lower and upper bounds must be supplied together")
    if not (0.0 < float(lower) < float(upper)):
        raise ValueError("outputscale bounds must satisfy 0 < lower < upper")
    return float(lower), float(upper)


def _build_scalar_model(
    *,
    case_id: str,
    utils: ModuleType,
    n_sim: int,
    design_seed: int,
    args: argparse.Namespace,
    device: torch.device,
) -> PreparedCase:
    start = time.perf_counter()
    spec = getattr(utils, case_id.upper())
    n_obs = int(spec.n_observations)
    seeds = utils.make_run_seeds(int(design_seed), n_obs, int(n_sim))
    run_seed = int(seeds["run_seed"])
    utils.set_seed(run_seed)
    emulator, _ = utils.train_scalar_emulator(
        n_sim=int(n_sim),
        seed=run_seed,
        device=device,
        kernel=str(args.scalar_emulator_kernel),
        adam_steps=int(args.scalar_adam_steps),
        emulator_nugget=float(spec.emulator_nugget),
        verbose=bool(args.verbose),
    )
    field = utils.generate_field_data(
        n_obs,
        run_seed,
        device,
        obs_noise_std=float(spec.obs_noise_std),
    )
    X_obs = torch.as_tensor(field["x_obs"], dtype=emulator.dtype, device=device)
    y_field = torch.as_tensor(field["y_obs"], dtype=emulator.dtype, device=device)
    if case_id in {"case01", "case02"}:
        theta_prior = [tuple(float(v) for v in spec.theta_bounds)]
    else:
        theta_prior = [tuple(float(v) for v in item) for item in spec.theta_bounds]

    model = AngularRTKOH(
        emulator=emulator,
        theta_prior=theta_prior,
        y_field=y_field,
        X_obs=X_obs,
        obs_noise_var=float(spec.obs_noise_std) ** 2,
        discrepancy_config=KOHDiscrepancyConfig(
            kernel=str(args.discrepancy_kernel),
            matern_nu=2.5,
            ard=True,
            mean_type="zero",
            dtype=emulator.dtype,
            device=device,
        ),
        use_discrepancy=True,
        projection_ridge=float(args.projection_ridge),
        pinv_rcond=float(args.pinv_rcond),
        outputscale_bounds=_outputscale_bounds(args.outputscale_lower, args.outputscale_upper),
        precision_eig_rtol=float(args.precision_eig_rtol),
        effective_dimension_rtol=float(args.effective_dimension_rtol),
        use_quadrature_weights=bool(args.use_quadrature_weights),
    )
    model.fit_discrepancy(
        n_quadrature=None if args.n_quadrature is None else int(args.n_quadrature),
        seed=run_seed,
    )
    targets, target_source = _projection_targets(case_id, utils)
    label = getattr(utils, "CASE_LABEL", f"{case_id}_closure_assessment")
    return PreparedCase(
        case_id=case_id,
        label=str(label),
        model=model,
        targets=targets,
        n_obs=n_obs,
        n_sim=int(n_sim),
        design_seed=int(design_seed),
        run_seed=run_seed,
        target_source=target_source,
        elapsed_prepare_sec=time.perf_counter() - start,
    )


def _build_case04_model(
    *,
    utils: ModuleType,
    n_sim: int,
    doe_seed: int,
    args: argparse.Namespace,
    device: torch.device,
) -> PreparedCase:
    start = time.perf_counter()
    seeds = utils.make_run_seeds(int(args.case04_seed), int(doe_seed), int(n_sim))
    utils.set_seed(int(seeds["run_seed"]))
    field_data = utils.load_field_training_set(
        doe_dir=Path(args.case04_doe_dir),
        seed=int(doe_seed),
        n_sim=int(n_sim),
        dtype=torch.float64,
        device=device,
    )
    utils.set_seed(int(seeds["emulator_seed"]))
    emulator = utils.train_field_emulator(
        theta_train=field_data["theta_train"],
        field_train=field_data["field_train"],
        field_points=field_data["field_points"],
        kernel=str(args.case04_kernel),
        matern_nu=float(args.case04_matern_nu),
        adam_steps=int(args.case04_adam_steps),
        adam_lr=float(args.case04_adam_lr),
        emulator_nugget=float(utils.CASE04.emulator_nugget),
        energy_threshold=float(args.case04_pca_energy_threshold),
        n_components=args.case04_pca_components,
        standardize_field=not bool(args.case04_no_standardize_field),
        dtype=torch.float64,
        device=device,
        verbose=bool(args.verbose),
    )
    field = utils.generate_observation_data(
        n_obs=int(utils.CASE04.n_observations),
        seed=int(seeds["observation_seed"]),
        dtype=torch.float64,
        device=device,
        obs_noise_std=float(utils.CASE04.obs_noise_std),
    )
    X_obs = torch.as_tensor(field["x_obs"], dtype=torch.float64, device=device)
    y_field = torch.as_tensor(field["y_obs"], dtype=torch.float64, device=device)
    model = AngularRTKOH(
        emulator=emulator,
        theta_prior=[tuple(float(v) for v in item) for item in utils.CASE04.theta_bounds],
        y_field=y_field,
        X_obs=X_obs,
        obs_noise_var=float(utils.CASE04.obs_noise_std) ** 2,
        discrepancy_config=KOHDiscrepancyConfig(
            kernel=str(args.discrepancy_kernel),
            matern_nu=2.5,
            ard=True,
            mean_type="zero",
            dtype=torch.float64,
            device=device,
        ),
        use_discrepancy=True,
        projection_ridge=float(args.projection_ridge),
        pinv_rcond=float(args.pinv_rcond),
        precision_eig_rtol=float(args.precision_eig_rtol),
        effective_dimension_rtol=float(args.effective_dimension_rtol),
        use_quadrature_weights=bool(args.use_quadrature_weights),
    )

    quadrature_points = None
    if args.case04_quadrature_grid_size is not None:
        quadrature_points = utils.make_prediction_grid(
            int(args.case04_quadrature_grid_size),
            dtype=torch.float64,
            device=device,
        )
    model.fit_discrepancy(
        n_quadrature=None if args.n_quadrature is None else int(args.n_quadrature),
        quadrature_points=quadrature_points,
        seed=int(seeds["inference_seed"]),
    )
    targets, target_source = _projection_targets("case04", utils)
    return PreparedCase(
        case_id="case04",
        label=str(utils.CASE_LABEL),
        model=model,
        targets=targets,
        n_obs=int(utils.CASE04.n_observations),
        n_sim=int(n_sim),
        design_seed=int(doe_seed),
        run_seed=int(seeds["run_seed"]),
        target_source=target_source,
        elapsed_prepare_sec=time.perf_counter() - start,
    )


def _sample_jacobian_realizations(
    jacobian_mean: torch.Tensor,
    jacobian_covariance: torch.Tensor,
    *,
    n_samples: int,
    seed: int,
) -> torch.Tensor:
    mean = torch.as_tensor(jacobian_mean)
    covariance = symmetrize(torch.as_tensor(jacobian_covariance, dtype=mean.dtype, device=mean.device))
    flat_mean = mean.reshape(-1)
    eigvals, eigvecs = torch.linalg.eigh(covariance)
    eigvals = torch.clamp(eigvals, min=0.0)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    z = torch.randn((int(n_samples), flat_mean.numel()), generator=generator, dtype=mean.dtype).to(mean.device)
    factor = eigvecs * torch.sqrt(eigvals).reshape(1, -1)
    samples_flat = flat_mean.reshape(1, -1) + z @ factor.T
    return samples_flat.reshape(int(n_samples), mean.shape[0], mean.shape[1])


def _correction_from_operator(w_field: torch.Tensor, operator: torch.Tensor) -> torch.Tensor:
    correction = w_field @ operator @ w_field.T
    return symmetrize(correction)


def _batch_correction_from_operator(w_field: torch.Tensor, operator: torch.Tensor) -> torch.Tensor:
    correction = (
        w_field.reshape(1, w_field.shape[0], w_field.shape[1])
        @ operator
        @ w_field.T.reshape(1, w_field.shape[1], w_field.shape[0])
    )
    return symmetrize(correction)


def _evaluate_target(
    prepared: PreparedCase,
    *,
    theta_np: np.ndarray,
    target_index: int,
    s_values: list[int],
    base_seed: int,
) -> list[dict[str, Any]]:
    model = prepared.model
    discrepancy = model.discrepancy
    if discrepancy is None:
        raise RuntimeError("discrepancy was not initialized")
    if discrepancy.lengthscale is None:
        raise RuntimeError("discrepancy lengthscale is not initialized")

    theta = torch.as_tensor(theta_np, dtype=model.dtype, device=model.device).reshape(1, -1)
    geometry = discrepancy._geometry_posterior_batch(theta)
    jacobian_mean = torch.as_tensor(geometry.jacobian_mean, dtype=model.dtype, device=model.device)[0]
    jacobian_covariance = symmetrize(
        torch.as_tensor(geometry.jacobian_covariance, dtype=model.dtype, device=model.device)[0]
    )
    W, w_field, _, W_chol = discrepancy._active_kernel_blocks(
        lengthscale=discrepancy.lengthscale,
        projection_ridge=discrepancy.projection_ridge,
    )
    pogc_operator, _, pogc_rank, pogc_shrinkage, pogc_trace, pogc_target, _ = (
        discrepancy._angular_projection_operator_batch(
            jacobian_mean.reshape(1, discrepancy.n_quadrature, discrepancy.dim_theta),
            jacobian_covariance.reshape(
                1,
                discrepancy.n_quadrature * discrepancy.dim_theta,
                discrepancy.n_quadrature * discrepancy.dim_theta,
            ),
            W,
            W_chol,
        )
    )
    pogc_correction = _correction_from_operator(w_field, pogc_operator[0])
    max_s = max(int(value) for value in s_values)
    jacobian_samples = _sample_jacobian_realizations(
        jacobian_mean,
        jacobian_covariance,
        n_samples=max_s,
        seed=int(base_seed),
    )
    zero_cov = torch.zeros(
        (
            max_s,
            discrepancy.n_quadrature * discrepancy.dim_theta,
            discrepancy.n_quadrature * discrepancy.dim_theta,
        ),
        dtype=model.dtype,
        device=model.device,
    )
    hard_operator, _, hard_rank, _, _, _, _ = discrepancy._angular_projection_operator_batch(
        jacobian_samples,
        zero_cov,
        W,
        W_chol,
    )
    hard_corrections = _batch_correction_from_operator(w_field, hard_operator)

    records: list[dict[str, Any]] = []
    denom_floor = torch.finfo(model.dtype).eps
    for s_value in sorted(set(int(value) for value in s_values)):
        sampled_average = symmetrize(torch.mean(hard_corrections[:s_value], dim=0))
        numerator = torch.linalg.norm(pogc_correction - sampled_average, ord="fro")
        denominator = torch.clamp(torch.linalg.norm(sampled_average, ord="fro"), min=denom_floor)
        centered = hard_corrections[:s_value] - sampled_average.reshape(1, *sampled_average.shape)
        mc_se_proxy = torch.sqrt(torch.mean(torch.linalg.norm(centered, dim=(1, 2)).square()) / float(s_value))
        records.append(
            {
                "case": prepared.case_id,
                "case_label": prepared.label,
                "n_observations": int(prepared.n_obs),
                "n_sim": int(prepared.n_sim),
                "design_seed": int(prepared.design_seed),
                "run_seed": int(prepared.run_seed),
                "target_index": int(target_index),
                "theta": theta_np.reshape(-1).astype(float).tolist(),
                "target_source": prepared.target_source,
                "S": int(s_value),
                "relative_frobenius_error": float((numerator / denominator).detach().cpu().item()),
                "pogc_correction_norm": float(torch.linalg.norm(pogc_correction, ord="fro").detach().cpu().item()),
                "sampled_average_correction_norm": float(denominator.detach().cpu().item()),
                "mc_se_proxy": float((mc_se_proxy / denominator).detach().cpu().item()),
                "pogc_projection_rank": int(pogc_rank[0].detach().cpu().item()),
                "sampled_rank_mean": float(torch.mean(hard_rank[:s_value].to(dtype=model.dtype)).detach().cpu().item()),
                "pogc_shrinkage_trace": float(pogc_trace[0].detach().cpu().item()),
                "pogc_effective_target": float(pogc_target[0].detach().cpu().item()),
                "pogc_shrinkage_max": float(torch.max(pogc_shrinkage[0]).detach().cpu().item()),
                "n_quadrature": int(discrepancy.n_quadrature),
                "dim_theta": int(discrepancy.dim_theta),
                "prepare_elapsed_sec": float(prepared.elapsed_prepare_sec),
            }
        )
    return records


def _case_n_sim_values(case_id: str, args: argparse.Namespace) -> list[int]:
    mapping = {
        "case01": args.case01_n_sim,
        "case02": args.case02_n_sim,
        "case03": args.case03_n_sim,
        "case04": args.case04_n_sim,
    }
    return [int(value) for value in mapping[case_id]]


def _aggregate_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, int, int], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[(str(record["case"]), int(record["n_sim"]), int(record["S"]))].append(record)

    summary: list[dict[str, Any]] = []
    for (case_id, n_sim, s_value), rows in sorted(groups.items()):
        errors = np.asarray([float(row["relative_frobenius_error"]) for row in rows], dtype=float)
        se_proxy = np.asarray([float(row["mc_se_proxy"]) for row in rows], dtype=float)
        summary.append(
            {
                "case": case_id,
                "n_sim": int(n_sim),
                "S": int(s_value),
                "count": int(errors.size),
                "mean_relative_frobenius_error": float(np.mean(errors)),
                "std_relative_frobenius_error": float(np.std(errors, ddof=1)) if errors.size > 1 else 0.0,
                "median_relative_frobenius_error": float(np.median(errors)),
                "max_relative_frobenius_error": float(np.max(errors)),
                "mean_mc_se_proxy": float(np.mean(se_proxy)),
            }
        )
    return summary


def _write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    rows = list(rows)
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _jsonable(row.get(key)) for key in fieldnames})


def _plot_summary(summary: list[dict[str, Any]], path: Path) -> str | None:
    if not summary:
        return None
    cases = sorted({str(row["case"]) for row in summary})
    s_values = sorted({int(row["S"]) for row in summary})
    fig, axes = plt.subplots(1, len(cases), figsize=(3.0 * len(cases), 2.45), squeeze=False)
    cmap = plt.get_cmap("viridis")
    max_value = max(float(row["mean_relative_frobenius_error"]) for row in summary)
    max_value = max(max_value, 1e-12)
    for ax, case_id in zip(axes[0], cases):
        n_values = sorted({int(row["n_sim"]) for row in summary if row["case"] == case_id})
        matrix = np.full((len(n_values), len(s_values)), np.nan, dtype=float)
        for row in summary:
            if row["case"] != case_id:
                continue
            i = n_values.index(int(row["n_sim"]))
            j = s_values.index(int(row["S"]))
            matrix[i, j] = float(row["mean_relative_frobenius_error"])
        image = ax.imshow(matrix, aspect="auto", cmap=cmap, vmin=0.0, vmax=max_value)
        ax.set_title(case_id)
        ax.set_xticks(np.arange(len(s_values)))
        ax.set_xticklabels([str(value) for value in s_values])
        ax.set_yticks(np.arange(len(n_values)))
        ax.set_yticklabels([str(value) for value in n_values])
        ax.set_xlabel(r"$S$")
        ax.set_ylabel(r"$m$")
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                if np.isfinite(matrix[i, j]):
                    ax.text(j, i, f"{matrix[i, j]:.2e}", ha="center", va="center", fontsize=7.0, color="white")
    fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.84, label=r"$E_{\Lambda}(S)$")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    png_path = path.with_suffix(".png")
    fig.savefig(png_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", default=["case01", "case02", "case03", "case04"], choices=list(CASE_FOLDERS))
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--scalar-seeds", type=int, nargs="+", default=DEFAULT_SCALAR_SEEDS)
    parser.add_argument("--case01-n-sim", type=int, nargs="+", default=[8, 16, 32, 64])
    parser.add_argument("--case02-n-sim", type=int, nargs="+", default=[16, 32, 64, 128])
    parser.add_argument("--case03-n-sim", type=int, nargs="+", default=[16, 32, 64, 128])
    parser.add_argument("--case04-n-sim", type=int, nargs="+", default=[32, 64, 128, 256])
    parser.add_argument("--case04-doe-seeds", type=int, nargs="+", default=[2026061401, 2026061402, 2026061403, 2026061404, 2026061405])
    parser.add_argument("--case04-doe-dir", type=Path, default=CASE_FOLDERS["case04"] / "outputs" / "field_doe")
    parser.add_argument("--case04-seed", type=int, default=20260614)
    parser.add_argument("--S-values", "--s-values", dest="s_values", type=int, nargs="+", default=[5, 10, 50, 100, 200])
    parser.add_argument("--scalar-emulator-kernel", type=str, default="rbf", choices=["rbf", "matern"])
    parser.add_argument("--scalar-adam-steps", type=int, default=80)
    parser.add_argument("--case04-kernel", type=str, default="matern", choices=["rbf", "matern"])
    parser.add_argument("--case04-matern-nu", type=float, default=2.5)
    parser.add_argument("--case04-adam-steps", type=int, default=260)
    parser.add_argument("--case04-adam-lr", type=float, default=0.03)
    parser.add_argument("--case04-pca-energy-threshold", type=float, default=0.999)
    parser.add_argument("--case04-pca-components", type=int, default=None)
    parser.add_argument("--case04-no-standardize-field", action="store_true")
    parser.add_argument("--case04-quadrature-grid-size", type=int, default=None)
    parser.add_argument("--discrepancy-kernel", type=str, default="rbf", choices=["rbf", "matern"])
    parser.add_argument("--n-quadrature", type=int, default=None)
    parser.add_argument("--projection-ridge", type=float, default=1e-8)
    parser.add_argument("--pinv-rcond", type=float, default=1e-10)
    parser.add_argument("--precision-eig-rtol", type=float, default=1.0e-10)
    parser.add_argument("--effective-dimension-rtol", type=float, default=1.0e-8)
    parser.add_argument("--use-quadrature-weights", action="store_true")
    parser.add_argument("--outputscale-lower", type=float, default=None)
    parser.add_argument("--outputscale-upper", type=float, default=None)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--skip-figure", action="store_true")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def _apply_quick_mode(args: argparse.Namespace) -> None:
    if not args.quick:
        return
    args.cases = [str(args.cases[0])]
    args.scalar_seeds = [int(args.scalar_seeds[0])]
    args.case04_doe_seeds = [int(args.case04_doe_seeds[0])]
    args.case01_n_sim = [min(int(args.case01_n_sim[0]), 8)]
    args.case02_n_sim = [min(int(args.case02_n_sim[0]), 16)]
    args.case03_n_sim = [min(int(args.case03_n_sim[0]), 16)]
    args.case04_n_sim = [min(int(args.case04_n_sim[0]), 32)]
    args.scalar_adam_steps = min(int(args.scalar_adam_steps), 20)
    args.case04_adam_steps = min(int(args.case04_adam_steps), 20)
    args.s_values = [min(max(int(value), 2), 10) for value in args.s_values[:1]]
    if args.n_quadrature is None:
        args.n_quadrature = 16
    else:
        args.n_quadrature = min(int(args.n_quadrature), 16)


def run(args: argparse.Namespace) -> dict[str, Any]:
    _apply_quick_mode(args)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    s_values = sorted(set(int(value) for value in args.s_values))
    if not s_values or min(s_values) <= 0:
        raise ValueError("S-values must be positive")
    records: list[dict[str, Any]] = []
    started = time.perf_counter()

    for case_id in args.cases:
        case_id = str(case_id)
        utils = _import_case_utils(case_id)
        if case_id in SCALAR_CASES:
            device = utils.resolve_device(str(args.device))
            for n_sim in _case_n_sim_values(case_id, args):
                for design_seed in [int(value) for value in args.scalar_seeds]:
                    print(f"[{case_id}] prepare n_sim={n_sim}, seed={design_seed}, device={device}", flush=True)
                    prepared = _build_scalar_model(
                        case_id=case_id,
                        utils=utils,
                        n_sim=int(n_sim),
                        design_seed=int(design_seed),
                        args=args,
                        device=device,
                    )
                    for target_index, theta_np in enumerate(prepared.targets):
                        seed = int(prepared.run_seed + 1000003 * (target_index + 1) + max(s_values))
                        target_records = _evaluate_target(
                            prepared,
                            theta_np=theta_np,
                            target_index=target_index,
                            s_values=s_values,
                            base_seed=seed,
                        )
                        records.extend(target_records)
                        latest = target_records[-1]
                        print(
                            f"  target={target_index}, theta={np.asarray(theta_np).round(6).tolist()}, "
                            f"E(S={latest['S']})={latest['relative_frobenius_error']:.4e}",
                            flush=True,
                        )
        elif case_id == "case04":
            device = utils.resolve_device(str(args.device), cuda_memory_fraction=0.8)
            for n_sim in _case_n_sim_values(case_id, args):
                for doe_seed in [int(value) for value in args.case04_doe_seeds]:
                    print(f"[case04] prepare n_sim={n_sim}, doe_seed={doe_seed}, device={device}", flush=True)
                    prepared = _build_case04_model(
                        utils=utils,
                        n_sim=int(n_sim),
                        doe_seed=int(doe_seed),
                        args=args,
                        device=device,
                    )
                    for target_index, theta_np in enumerate(prepared.targets):
                        seed = int(prepared.run_seed + 1000003 * (target_index + 1) + max(s_values))
                        target_records = _evaluate_target(
                            prepared,
                            theta_np=theta_np,
                            target_index=target_index,
                            s_values=s_values,
                            base_seed=seed,
                        )
                        records.extend(target_records)
                        latest = target_records[-1]
                        print(
                            f"  target={target_index}, theta={np.asarray(theta_np).round(6).tolist()}, "
                            f"E(S={latest['S']})={latest['relative_frobenius_error']:.4e}",
                            flush=True,
                        )
        else:
            raise ValueError(f"unsupported case: {case_id}")

    summary = _aggregate_records(records)
    records_csv = out_dir / "pogc_closure_assessment_records.csv"
    summary_csv = out_dir / "pogc_closure_assessment_summary.csv"
    _write_csv(records_csv, records)
    _write_csv(summary_csv, summary)
    figure_path = None
    if not args.skip_figure:
        figure_path = _plot_summary(summary, out_dir / "pogc_closure_assessment_heatmap.svg")

    payload = {
        "schema_version": 1,
        "purpose": "POGC covariance-level closure assessment against sampled RTKOH hard corrections",
        "metric": "relative Frobenius norm between POGC correction and sampled hard-correction average",
        "config": vars(args).copy(),
        "elapsed_sec": float(time.perf_counter() - started),
        "records_csv": str(records_csv),
        "summary_csv": str(summary_csv),
        "figure_path": figure_path,
        "summary": summary,
    }
    summary_json = out_dir / "pogc_closure_assessment_summary.json"
    _write_json(summary_json, payload)
    payload["summary_json"] = str(summary_json)
    return payload


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    payload = run(args)
    print(f"[done] records: {payload['records_csv']}")
    print(f"[done] summary: {payload['summary_json']}")
    if payload.get("figure_path"):
        print(f"[done] figure: {payload['figure_path']}")


if __name__ == "__main__":
    main()
