# -*- coding: utf-8 -*-
"""Plot Case01 POGC closure discrepancy E_Lambda over the parameter-grid index."""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

CASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = CASE_DIR.parents[1]
PACKAGE_ROOT = CASE_DIR.parents[2]
CASE01_DIR = PROJECT_DIR / "demo" / "case01"
for path in (PACKAGE_ROOT, CASE01_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from BayesCaliFramework.Discrepancy import KOHDiscrepancyConfig  # noqa: E402
from BayesCaliFramework.Discrepancy.gp_kernel import symmetrize  # noqa: E402
from BayesCaliFramework.Wrapper import AngularRTKOH  # noqa: E402
from case01_run_utils import (  # noqa: E402
    CASE01,
    deterministic_l2_mismatch,
    generate_field_data,
    make_run_seeds,
    resolve_device,
    set_seed,
    train_scalar_emulator,
)

OUT_DIR = CASE_DIR / "outputs" / "case01_pogc_metric_theta_sweep"
DEFAULT_SEEDS = [20260520, 20260521, 20260522, 20260523, 20260524]

plt.rcParams.update(
    {
        "font.family": "Times New Roman",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif", "serif"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Times New Roman",
        "mathtext.it": "Times New Roman:italic",
        "mathtext.bf": "Times New Roman:bold",
        "svg.fonttype": "none",
        "axes.unicode_minus": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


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
    return value


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(payload), indent=2), encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _local_minima_1d(n_theta: int = 5001, n_grid: int = 2001) -> list[float]:
    theta_grid = torch.linspace(*CASE01.theta_bounds, int(n_theta), dtype=torch.float64)
    mismatch = deterministic_l2_mismatch(theta_grid, n_grid=int(n_grid)).detach().cpu().numpy().reshape(-1)
    theta_np = theta_grid.numpy().reshape(-1)
    indices: list[int] = []
    for idx in range(1, mismatch.size - 1):
        if mismatch[idx] <= mismatch[idx - 1] and mismatch[idx] <= mismatch[idx + 1]:
            indices.append(idx)
    if not indices:
        indices = [int(np.argmin(mismatch))]
    return [float(theta_np[idx]) for idx in indices]


def _build_model(
    *,
    n_sim: int,
    base_seed: int,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[AngularRTKOH, dict[str, int]]:
    seeds = make_run_seeds(int(base_seed), int(CASE01.n_observations), int(n_sim))
    run_seed = int(seeds["run_seed"])
    set_seed(run_seed)
    emulator, _ = train_scalar_emulator(
        n_sim=int(n_sim),
        seed=run_seed,
        device=device,
        kernel=str(args.emulator_kernel),
        adam_steps=int(args.adam_steps),
        emulator_nugget=float(CASE01.emulator_nugget),
        verbose=bool(args.verbose),
    )
    field = generate_field_data(
        int(CASE01.n_observations),
        run_seed,
        device,
        obs_noise_std=float(CASE01.obs_noise_std),
    )
    X_obs = torch.as_tensor(field["x_obs"], dtype=emulator.dtype, device=device)
    y_field = torch.as_tensor(field["y_obs"], dtype=emulator.dtype, device=device)
    model = AngularRTKOH(
        emulator=emulator,
        theta_prior=[CASE01.theta_bounds],
        y_field=y_field,
        X_obs=X_obs,
        obs_noise_var=float(CASE01.obs_noise_std) ** 2,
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
        precision_eig_rtol=float(args.precision_eig_rtol),
        effective_dimension_rtol=float(args.effective_dimension_rtol),
        use_quadrature_weights=bool(args.use_quadrature_weights),
    )
    model.fit_discrepancy(
        n_quadrature=None if args.n_quadrature is None else int(args.n_quadrature),
        seed=run_seed,
    )
    return model, seeds


def _batched_correction_from_operator(w_field: torch.Tensor, operator: torch.Tensor) -> torch.Tensor:
    correction = (
        w_field.reshape(1, w_field.shape[0], w_field.shape[1])
        @ operator
        @ w_field.T.reshape(1, w_field.shape[1], w_field.shape[0])
    )
    return symmetrize(correction)


def _sample_hard_corrections_case01(
    *,
    jacobian_mean: torch.Tensor,
    jacobian_covariance: torch.Tensor,
    W: torch.Tensor,
    w_field: torch.Tensor,
    standard_normals: torch.Tensor,
) -> torch.Tensor:
    """Return hard correction matrices [B, S, n_obs, n_obs] for dim_theta=1."""
    batch, n_quad = int(jacobian_mean.shape[0]), int(jacobian_mean.shape[1])
    eigvals, eigvecs = torch.linalg.eigh(symmetrize(jacobian_covariance))
    eigvals = torch.clamp(eigvals, min=0.0)
    factor = eigvecs * torch.sqrt(eigvals).reshape(batch, 1, n_quad)
    z = torch.as_tensor(standard_normals, dtype=jacobian_mean.dtype, device=jacobian_mean.device)
    if z.ndim != 2 or z.shape[1] != n_quad:
        raise ValueError(f"standard_normals must have shape [S, {n_quad}], got {tuple(z.shape)}")
    n_samples = int(z.shape[0])
    samples = jacobian_mean.reshape(batch, 1, n_quad) + torch.einsum("sr,bnr->bsn", z, factor)

    denom = torch.einsum("bsn,nm,bsm->bs", samples, W, samples)
    denom = torch.clamp(denom, min=torch.finfo(jacobian_mean.dtype).tiny)
    projected = torch.einsum("on,bsn->bso", w_field, samples)
    corrections = torch.einsum("bso,bsp->bsop", projected, projected) / denom.reshape(batch, int(n_samples), 1, 1)
    return symmetrize(corrections)


def _evaluate_theta_grid(
    model: AngularRTKOH,
    theta_grid: np.ndarray,
    *,
    s_values: list[int],
    chunk_size: int,
    seed: int,
) -> dict[int, np.ndarray]:
    discrepancy = model.discrepancy
    if discrepancy is None or discrepancy.lengthscale is None:
        raise RuntimeError("AngularRTKOH discrepancy is not initialized")
    if discrepancy.dim_theta != 1:
        raise ValueError("this script is specialized for Case01 with dim_theta=1")

    W, w_field, _, W_chol = discrepancy._active_kernel_blocks(
        lengthscale=discrepancy.lengthscale,
        projection_ridge=discrepancy.projection_ridge,
    )
    theta_tensor = torch.as_tensor(theta_grid.reshape(-1, 1), dtype=model.dtype, device=model.device)
    max_s = max(int(value) for value in s_values)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    standard_normals = torch.randn(
        (max_s, int(discrepancy.n_quadrature)),
        generator=generator,
        dtype=model.dtype,
    ).to(device=model.device)
    errors = {
        int(value): np.empty((theta_tensor.shape[0],), dtype=float)
        for value in s_values
    }
    denom_floor = torch.finfo(model.dtype).eps

    for start in range(0, theta_tensor.shape[0], int(chunk_size)):
        stop = min(start + int(chunk_size), theta_tensor.shape[0])
        theta_chunk = theta_tensor[start:stop]
        geometry = discrepancy._geometry_posterior_batch(theta_chunk)
        jacobian_mean = torch.as_tensor(geometry.jacobian_mean, dtype=model.dtype, device=model.device)
        jacobian_mean = jacobian_mean[..., 0]
        jacobian_covariance = symmetrize(
            torch.as_tensor(geometry.jacobian_covariance, dtype=model.dtype, device=model.device)
        )
        batch = int(theta_chunk.shape[0])
        pogc_operator = discrepancy._angular_projection_operator_batch(
            jacobian_mean.reshape(batch, discrepancy.n_quadrature, 1),
            jacobian_covariance,
            W,
            W_chol,
        )[0]
        pogc_correction = _batched_correction_from_operator(w_field, pogc_operator)
        hard_corrections = _sample_hard_corrections_case01(
            jacobian_mean=jacobian_mean,
            jacobian_covariance=jacobian_covariance,
            W=W,
            w_field=w_field,
            standard_normals=standard_normals,
        )
        for s_value in s_values:
            sampled_average = symmetrize(torch.mean(hard_corrections[:, : int(s_value)], dim=1))
            numerator = torch.linalg.norm((pogc_correction - sampled_average).reshape(batch, -1), dim=1)
            denominator = torch.clamp(
                torch.linalg.norm(sampled_average.reshape(batch, -1), dim=1),
                min=denom_floor,
            )
            errors[int(s_value)][start:stop] = (numerator / denominator).detach().cpu().numpy()
    return errors


def _plot_metric(
    *,
    theta_grid: np.ndarray,
    error_cube: dict[int, dict[int, np.ndarray]],
    s_values: list[int],
    n_sim_values: list[int],
    out_dir: Path,
) -> dict[str, str]:
    color_levels = ["#0072b2", "#d55e00", "#009e73", "#4d4d4d"]
    line_styles = ["-", "--", "-.", ":"]
    letters = ["a", "b", "c", "d"]
    x_index = np.arange(1, int(theta_grid.size) + 1)
    y_upper = 0.0
    y_positive_min = np.inf
    for n_sim in n_sim_values:
        for s_value in s_values:
            values = np.sort(error_cube[int(n_sim)][int(s_value)], axis=1)[:, ::-1]
            mean = np.nanmean(values, axis=0)
            lower = np.nanpercentile(values, 25.0, axis=0)
            upper = np.nanpercentile(values, 75.0, axis=0)
            positive = mean[np.isfinite(mean) & (mean > 0.0)]
            if positive.size:
                y_positive_min = min(y_positive_min, float(np.nanmin(positive)))
            band_positive = lower[np.isfinite(lower) & (lower > 0.0)]
            if band_positive.size:
                y_positive_min = min(y_positive_min, float(np.nanmin(band_positive)))
            candidate = float(np.nanmax(np.maximum(mean, upper)))
            if np.isfinite(candidate):
                y_upper = max(y_upper, candidate)
    y_floor = max(1.0e-5, 0.5 * y_positive_min) if np.isfinite(y_positive_min) else 1.0e-5
    y_upper = 1.25 * y_upper if y_upper > 0.0 else 1.0
    y_lower_log = float(np.floor(np.log10(y_floor)))
    y_upper_log = float(np.ceil(np.log10(y_upper)))

    fig, axes = plt.subplots(1, 4, figsize=(7.25, 2.45), sharex=True, sharey=True)
    axes_flat = np.asarray(axes).reshape(-1)

    for panel_idx, (ax, n_sim) in enumerate(zip(axes_flat, n_sim_values)):
        for s_idx, s_value in enumerate(s_values):
            values = np.sort(error_cube[int(n_sim)][int(s_value)], axis=1)[:, ::-1]
            mean = np.nanmean(values, axis=0)
            lower = np.nanpercentile(values, 25.0, axis=0)
            upper = np.nanpercentile(values, 75.0, axis=0)
            if len(s_values) <= len(color_levels):
                color = color_levels[s_idx]
            else:
                color = plt.cm.Blues(0.30 + 0.60 * s_idx / max(1, len(s_values) - 1))
            line_style = line_styles[s_idx % len(line_styles)]
            mean_plot = np.log10(np.clip(mean, y_floor, None))
            lower = np.log10(np.clip(lower, y_floor, None))
            upper = np.log10(np.clip(upper, y_floor, None))
            ax.plot(
                x_index,
                mean_plot,
                color=color,
                linestyle=line_style,
                linewidth=1.55,
                label=fr"$S={int(s_value)}$",
            )
            ax.fill_between(
                x_index,
                lower,
                upper,
                color=color,
                alpha=0.13,
                linewidth=0.0,
            )
        ax.text(
            0.5,
            -0.32,
            fr"({letters[panel_idx]}) $m={int(n_sim)}$",
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=10.0,
        )
        ax.set_xlim(float(x_index[0]), float(x_index[-1]))
        ax.set_ylim(y_lower_log, y_upper_log)
        ax.set_yticks(np.arange(y_lower_log, y_upper_log + 1.0, 1.0))
        ax.grid(True, which="major", color="#dedede", linewidth=0.5, alpha=0.82)
        ax.tick_params(axis="both", labelsize=9.0)
        ax.set_xticks([1, max(1, int(theta_grid.size // 2)), int(theta_grid.size)])
        if panel_idx == 0:
            ax.set_ylabel(r"$\log_{10}(E_{\Lambda})$", fontsize=10.5)
        else:
            ax.set_ylabel("")
            ax.tick_params(axis="y", left=False, labelleft=False)
            ax.spines["left"].set_visible(False)
        ax.set_xlabel("Index", fontsize=10.0)

    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.subplots_adjust(left=0.074, right=0.99, bottom=0.34, top=0.96, wspace=0.32)
    out_dir.mkdir(parents=True, exist_ok=True)
    svg_path = out_dir / "case01_pogc_metric_theta_sweep.svg"
    png_path = out_dir / "case01_pogc_metric_theta_sweep.png"
    pdf_path = out_dir / "case01_pogc_metric_theta_sweep.pdf"
    fig.savefig(svg_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=220, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    legend_fig, legend_ax = plt.subplots(figsize=(3.65, 0.45))
    legend_ax.axis("off")
    legend_fig.legend(
        handles,
        labels,
        loc="center",
        ncol=len(s_values),
        frameon=False,
        fontsize=9.2,
        handlelength=2.8,
        columnspacing=1.35,
    )
    legend_svg_path = out_dir / "case01_pogc_metric_theta_sweep_legend.svg"
    legend_png_path = out_dir / "case01_pogc_metric_theta_sweep_legend.png"
    legend_pdf_path = out_dir / "case01_pogc_metric_theta_sweep_legend.pdf"
    legend_fig.savefig(legend_svg_path, bbox_inches="tight", pad_inches=0.02)
    legend_fig.savefig(legend_png_path, dpi=220, bbox_inches="tight", pad_inches=0.02)
    legend_fig.savefig(legend_pdf_path, bbox_inches="tight", pad_inches=0.02)
    plt.close(legend_fig)
    return {
        "svg": str(svg_path),
        "png": str(png_path),
        "pdf": str(pdf_path),
        "legend_svg": str(legend_svg_path),
        "legend_png": str(legend_png_path),
        "legend_pdf": str(legend_pdf_path),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--theta-grid-size", type=int, default=800)
    parser.add_argument("--n-sim-values", type=int, nargs="+", default=[8, 16, 32, 64])
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--S-values", "--s-values", dest="s_values", type=int, nargs="+", default=[10, 50, 100, 200])
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--emulator-kernel", type=str, default="rbf", choices=["rbf", "matern"])
    parser.add_argument("--adam-steps", type=int, default=80)
    parser.add_argument("--discrepancy-kernel", type=str, default="rbf", choices=["rbf", "matern"])
    parser.add_argument("--n-quadrature", type=int, default=None)
    parser.add_argument("--projection-ridge", type=float, default=1e-8)
    parser.add_argument("--pinv-rcond", type=float, default=1e-10)
    parser.add_argument("--precision-eig-rtol", type=float, default=1.0e-10)
    parser.add_argument("--effective-dimension-rtol", type=float, default=1.0e-8)
    parser.add_argument("--use-quadrature-weights", action="store_true")
    parser.add_argument("--chunk-size", type=int, default=80)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def _apply_quick_mode(args: argparse.Namespace) -> None:
    if not args.quick:
        return
    args.theta_grid_size = min(int(args.theta_grid_size), 80)
    args.n_sim_values = [int(args.n_sim_values[0])]
    args.seeds = [int(args.seeds[0])]
    args.s_values = [min(max(int(args.s_values[0]), 2), 10)]
    args.adam_steps = min(int(args.adam_steps), 20)
    args.chunk_size = min(int(args.chunk_size), 40)
    if args.n_quadrature is None:
        args.n_quadrature = 16
    else:
        args.n_quadrature = min(int(args.n_quadrature), 16)


def run(args: argparse.Namespace) -> dict[str, Any]:
    _apply_quick_mode(args)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(str(args.device))
    theta_grid = np.linspace(
        float(CASE01.theta_bounds[0]),
        float(CASE01.theta_bounds[1]),
        int(args.theta_grid_size),
    )
    s_values = sorted({int(value) for value in args.s_values})
    n_sim_values = [int(value) for value in args.n_sim_values]
    seeds = [int(value) for value in args.seeds]
    projection_targets = _local_minima_1d()
    records: list[dict[str, Any]] = []
    error_cube: dict[int, dict[int, np.ndarray]] = {}
    start_all = time.perf_counter()

    for n_sim in n_sim_values:
        error_cube[n_sim] = {
            s_value: np.empty((len(seeds), theta_grid.size), dtype=float)
            for s_value in s_values
        }
        for seed_idx, base_seed in enumerate(seeds):
            print(f"[case01 theta sweep] m={n_sim}, repeat={seed_idx + 1}/{len(seeds)}, seed={base_seed}, device={device}")
            start = time.perf_counter()
            model, run_seeds = _build_model(n_sim=n_sim, base_seed=base_seed, args=args, device=device)
            errors = _evaluate_theta_grid(
                model,
                theta_grid,
                s_values=s_values,
                chunk_size=int(args.chunk_size),
                seed=int(run_seeds["run_seed"]) + 1009,
            )
            elapsed = time.perf_counter() - start
            for s_value in s_values:
                curve = errors[s_value]
                error_cube[n_sim][s_value][seed_idx, :] = curve
                records.append(
                    {
                        "n_sim": int(n_sim),
                        "base_seed": int(base_seed),
                        "run_seed": int(run_seeds["run_seed"]),
                        "S": int(s_value),
                        "mean_E_lambda": float(np.mean(curve)),
                        "median_E_lambda": float(np.median(curve)),
                        "max_E_lambda": float(np.max(curve)),
                        "theta_grid_size": int(theta_grid.size),
                        "elapsed_sec": float(elapsed),
                    }
                )
            best_msg = ", ".join(
                f"S={s}: mean={np.mean(errors[s]):.4e}" for s in s_values
            )
            print(f"  completed in {elapsed:.2f}s; {best_msg}", flush=True)

    figure_paths = _plot_metric(
        theta_grid=theta_grid,
        error_cube=error_cube,
        s_values=s_values,
        n_sim_values=n_sim_values,
        out_dir=out_dir,
    )
    npz_path = out_dir / "case01_pogc_metric_theta_sweep_data.npz"
    np.savez_compressed(
        npz_path,
        theta_grid=theta_grid,
        parameter_grid_index=np.arange(1, int(theta_grid.size) + 1),
        n_sim_values=np.asarray(n_sim_values, dtype=int),
        seeds=np.asarray(seeds, dtype=int),
        s_values=np.asarray(s_values, dtype=int),
        projection_targets=np.asarray(projection_targets, dtype=float),
        **{
            f"errors_m{int(n_sim)}_S{int(s_value)}": error_cube[int(n_sim)][int(s_value)]
            for n_sim in n_sim_values
            for s_value in s_values
        },
    )
    csv_path = out_dir / "case01_pogc_metric_theta_sweep_summary.csv"
    _write_csv(csv_path, records)
    payload = {
        "schema_version": 1,
        "case": "case01",
        "metric": "E_Lambda(S; theta)",
        "theta_grid_size": int(theta_grid.size),
        "n_sim_values": n_sim_values,
        "seeds": seeds,
        "s_values": s_values,
        "projection_targets": projection_targets,
        "config": vars(args).copy(),
        "figure_paths": figure_paths,
        "data_path": str(npz_path),
        "summary_csv": str(csv_path),
        "elapsed_sec": float(time.perf_counter() - start_all),
        "records": records,
    }
    json_path = out_dir / "case01_pogc_metric_theta_sweep_summary.json"
    _write_json(json_path, payload)
    payload["summary_json"] = str(json_path)
    return payload


def main(argv: list[str] | None = None) -> None:
    payload = run(parse_args(argv))
    print(f"[done] svg: {payload['figure_paths']['svg']}")
    print(f"[done] png: {payload['figure_paths']['png']}")
    print(f"[done] data: {payload['data_path']}")
    print(f"[done] summary: {payload['summary_json']}")


if __name__ == "__main__":
    main()
