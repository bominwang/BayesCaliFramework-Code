# -*- coding: utf-8 -*-
"""Plot sorted random-tangent second-moment closure diagnostics."""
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
PACKAGE_ROOT = CASE_DIR.parents[2]
if str(CASE_DIR) not in sys.path:
    sys.path.insert(0, str(CASE_DIR))
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

import verify_pogc_closure_assessment as base  # noqa: E402
from BayesCaliFramework.Discrepancy.gp_kernel import symmetrize  # noqa: E402

OUT_DIR = CASE_DIR / "outputs" / "pogc_qmetric_index_sweep"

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


def _theta_bounds(case_id: str, utils: Any) -> np.ndarray:
    spec = getattr(utils, case_id.upper())
    bounds = np.asarray(spec.theta_bounds, dtype=float)
    if bounds.ndim == 1:
        bounds = bounds.reshape(1, 2)
    if bounds.ndim != 2 or bounds.shape[1] != 2:
        raise ValueError(f"invalid theta bounds for {case_id}: {bounds}")
    return bounds


def _theta_candidates(
    *,
    case_id: str,
    utils: Any,
    n_points: int,
    seed: int,
) -> np.ndarray:
    bounds = _theta_bounds(case_id, utils)
    dim_theta = int(bounds.shape[0])
    if dim_theta == 1:
        return np.linspace(bounds[0, 0], bounds[0, 1], int(n_points), dtype=float).reshape(-1, 1)
    engine = torch.quasirandom.SobolEngine(dimension=dim_theta, scramble=True, seed=int(seed))
    unit = engine.draw(int(n_points)).cpu().numpy()
    lower = bounds[:, 0].reshape(1, dim_theta)
    upper = bounds[:, 1].reshape(1, dim_theta)
    return lower + (upper - lower) * unit


def _whitened_operator_from_unwhitened(operator: torch.Tensor, W_chol: torch.Tensor) -> torch.Tensor:
    return symmetrize(
        W_chol.T.reshape(1, W_chol.shape[0], W_chol.shape[1])
        @ operator
        @ W_chol.reshape(1, W_chol.shape[0], W_chol.shape[1])
    )


def _sample_hard_projectors(
    *,
    jacobian_mean: torch.Tensor,
    jacobian_covariance: torch.Tensor,
    W_chol: torch.Tensor,
    standard_normals: torch.Tensor,
    pinv_rcond: float,
) -> torch.Tensor:
    batch, n_quad, dim_theta = (
        int(jacobian_mean.shape[0]),
        int(jacobian_mean.shape[1]),
        int(jacobian_mean.shape[2]),
    )
    flat_dim = n_quad * dim_theta
    flat_mean = jacobian_mean.reshape(batch, flat_dim)
    covariance = symmetrize(jacobian_covariance)
    eigvals, eigvecs = torch.linalg.eigh(covariance)
    eigvals = torch.clamp(eigvals, min=0.0)
    factor = eigvecs * torch.sqrt(eigvals).reshape(batch, 1, flat_dim)
    z = torch.as_tensor(standard_normals, dtype=jacobian_mean.dtype, device=jacobian_mean.device)
    if z.ndim != 2 or z.shape[1] != flat_dim:
        raise ValueError(f"standard_normals must have shape [S, {flat_dim}], got {tuple(z.shape)}")

    n_samples = int(z.shape[0])
    samples_flat = flat_mean.reshape(batch, 1, flat_dim) + torch.einsum("sr,bnr->bsn", z, factor)
    samples = samples_flat.reshape(batch, n_samples, n_quad, dim_theta)
    whitened = torch.einsum("mn,bsnp->bsmp", W_chol.T, samples)
    gram = symmetrize(torch.einsum("bsni,bsnj->bsij", whitened, whitened))
    gram_pinv = torch.linalg.pinv(gram, rtol=float(pinv_rcond), hermitian=True)
    projectors = torch.einsum("bsni,bsij,bsmj->bsnm", whitened, gram_pinv, whitened)
    return symmetrize(projectors)


def _evaluate_theta_candidates(
    prepared: base.PreparedCase,
    theta_candidates: np.ndarray,
    *,
    s_values: list[int],
    chunk_size: int,
    seed: int,
    pinv_rcond: float,
) -> dict[str, dict[int, np.ndarray]]:
    model = prepared.model
    discrepancy = model.discrepancy
    if discrepancy is None or discrepancy.lengthscale is None:
        raise RuntimeError("AngularRTKOH discrepancy is not initialized")

    W, _, _, W_chol = discrepancy._active_kernel_blocks(
        lengthscale=discrepancy.lengthscale,
        projection_ridge=discrepancy.projection_ridge,
    )
    theta_tensor = torch.as_tensor(theta_candidates, dtype=model.dtype, device=model.device)
    max_s = max(int(value) for value in s_values)
    flat_dim = int(discrepancy.n_quadrature) * int(discrepancy.dim_theta)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    standard_normals = torch.randn((max_s, flat_dim), generator=generator, dtype=model.dtype).to(model.device)
    metrics = {
        "E_2M": {int(value): np.empty((theta_tensor.shape[0],), dtype=float) for value in s_values},
        "D_2M": {int(value): np.empty((theta_tensor.shape[0],), dtype=float) for value in s_values},
    }
    denom_floor = torch.finfo(model.dtype).eps

    for start in range(0, theta_tensor.shape[0], int(chunk_size)):
        stop = min(start + int(chunk_size), theta_tensor.shape[0])
        theta_chunk = theta_tensor[start:stop]
        geometry = discrepancy._geometry_posterior_batch(theta_chunk)
        jacobian_mean = torch.as_tensor(geometry.jacobian_mean, dtype=model.dtype, device=model.device)
        jacobian_covariance = symmetrize(
            torch.as_tensor(geometry.jacobian_covariance, dtype=model.dtype, device=model.device)
        )
        batch_size = int(theta_chunk.shape[0])
        pogc_operator = discrepancy._angular_projection_operator_batch(
            jacobian_mean.reshape(batch_size, discrepancy.n_quadrature, discrepancy.dim_theta),
            jacobian_covariance,
            W,
            W_chol,
        )[0]
        pogc_projector = _whitened_operator_from_unwhitened(pogc_operator, W_chol)
        hard_projectors = _sample_hard_projectors(
            jacobian_mean=jacobian_mean,
            jacobian_covariance=jacobian_covariance,
            W_chol=W_chol,
            standard_normals=standard_normals,
            pinv_rcond=float(pinv_rcond),
        )
        for s_value in s_values:
            sampled = hard_projectors[:, : int(s_value)]
            sampled_average = symmetrize(torch.mean(sampled, dim=1))
            denominator = torch.clamp(
                torch.linalg.norm(sampled_average.reshape(batch_size, -1), dim=1),
                min=denom_floor,
            )
            closure_numerator = torch.linalg.norm((pogc_projector - sampled_average).reshape(batch_size, -1), dim=1)
            centered = sampled - sampled_average.reshape(batch_size, 1, sampled_average.shape[1], sampled_average.shape[2])
            centered_norm2 = torch.linalg.norm(centered.reshape(batch_size, int(s_value), -1), dim=2).square()
            if int(s_value) > 1:
                dispersion = torch.sqrt(torch.sum(centered_norm2, dim=1) / float(int(s_value) - 1))
            else:
                dispersion = torch.zeros_like(denominator)
            metrics["E_2M"][int(s_value)][start:stop] = (closure_numerator / denominator).detach().cpu().numpy()
            metrics["D_2M"][int(s_value)][start:stop] = (dispersion / denominator).detach().cpu().numpy()
    return metrics


def _plot_case_metric(
    *,
    case_id: str,
    metric_cube: dict[str, dict[int, dict[int, np.ndarray]]],
    metric_name: str,
    s_values: list[int],
    n_sim_values: list[int],
    grid_size: int,
    out_dir: Path,
) -> dict[str, str]:
    line_styles = {
        5: {"label": r"$S=5$", "color": "#4D4D4D", "linestyle": (0, (1.2, 1.2))},
        10: {"label": r"$S=10$", "color": "#0072B2", "linestyle": "-"},
        50: {"label": r"$S=50$", "color": "#D55E00", "linestyle": "--"},
        100: {"label": r"$S=100$", "color": "#009E73", "linestyle": "-."},
        200: {"label": r"$S=200$", "color": "#CC79A7", "linestyle": ":"},
    }
    letters = ["a", "b", "c", "d"]
    x_index = np.arange(1, int(grid_size) + 1)

    y_upper = 0.0
    y_positive_min = np.inf
    for n_sim in n_sim_values:
        for s_value in s_values:
            values = np.sort(metric_cube[metric_name][int(n_sim)][int(s_value)], axis=1)[:, ::-1]
            mean = np.nanmean(values, axis=0)
            lower = np.nanpercentile(values, 25.0, axis=0)
            upper = np.nanpercentile(values, 75.0, axis=0)
            positive = np.concatenate(
                [
                    mean[np.isfinite(mean) & (mean > 0.0)],
                    lower[np.isfinite(lower) & (lower > 0.0)],
                ]
            )
            if positive.size:
                y_positive_min = min(y_positive_min, float(np.nanmin(positive)))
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
        for s_value in s_values:
            style = line_styles.get(
                int(s_value),
                {"label": fr"$S={int(s_value)}$", "color": "#4D4D4D", "linestyle": "-"},
            )
            values = np.sort(metric_cube[metric_name][int(n_sim)][int(s_value)], axis=1)[:, ::-1]
            mean = np.nanmean(values, axis=0)
            lower = np.nanpercentile(values, 25.0, axis=0)
            upper = np.nanpercentile(values, 75.0, axis=0)
            ax.plot(
                x_index,
                np.log10(np.clip(mean, y_floor, None)),
                color=style["color"],
                linestyle=style["linestyle"],
                linewidth=1.55,
                label=str(style["label"]),
            )
            ax.fill_between(
                x_index,
                np.log10(np.clip(lower, y_floor, None)),
                np.log10(np.clip(upper, y_floor, None)),
                color=style["color"],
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
        ax.set_xticks([1, max(1, int(grid_size // 2)), int(grid_size)])
        ax.grid(True, which="major", color="#dedede", linewidth=0.5, alpha=0.82)
        ax.tick_params(axis="both", labelsize=9.0)
        if panel_idx == 0:
            if metric_name == "E_2M":
                ax.set_ylabel(r"$\log_{10}(E_{2\mathrm{M}})$", fontsize=10.5)
            else:
                ax.set_ylabel(r"$\log_{10}(D_{2\mathrm{M}})$", fontsize=10.5)
        else:
            ax.set_ylabel("")
            ax.tick_params(axis="y", left=False, labelleft=False)
            ax.spines["left"].set_visible(False)
        ax.set_xlabel("Index", fontsize=10.0)

    fig.subplots_adjust(left=0.074, right=0.99, bottom=0.34, top=0.96, wspace=0.32)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{case_id}_pogc_qmetric_{metric_name.lower()}_index_sweep"
    svg_path = out_dir / f"{prefix}.svg"
    png_path = out_dir / f"{prefix}.png"
    pdf_path = out_dir / f"{prefix}.pdf"
    fig.savefig(svg_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=220, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    handles, labels = axes_flat[0].get_legend_handles_labels()
    legend_fig, legend_ax = plt.subplots(figsize=(2.75, 0.45))
    legend_ax.axis("off")
    legend_fig.legend(
        handles,
        labels,
        loc="center",
        ncol=max(1, len(labels)),
        frameon=False,
        fontsize=9.2,
        handlelength=2.8,
        columnspacing=1.35,
    )
    legend_svg_path = out_dir / f"{prefix}_legend.svg"
    legend_png_path = out_dir / f"{prefix}_legend.png"
    legend_pdf_path = out_dir / f"{prefix}_legend.pdf"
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


def _case_n_sim_values(case_id: str, args: argparse.Namespace) -> list[int]:
    mapping = {
        "case01": args.case01_n_sim,
        "case02": args.case02_n_sim,
        "case03": args.case03_n_sim,
        "case04": args.case04_n_sim,
    }
    return [int(value) for value in mapping[case_id]]


def _case_seeds(case_id: str, args: argparse.Namespace) -> list[int]:
    if case_id == "case04":
        return [int(value) for value in args.case04_doe_seeds]
    return [int(value) for value in args.scalar_seeds]


def _build_prepared_case(
    *,
    case_id: str,
    utils: Any,
    n_sim: int,
    seed: int,
    args: argparse.Namespace,
    device: torch.device,
) -> base.PreparedCase:
    if case_id == "case04":
        return base._build_case04_model(
            utils=utils,
            n_sim=int(n_sim),
            doe_seed=int(seed),
            args=args,
            device=device,
        )
    return base._build_scalar_model(
        case_id=case_id,
        utils=utils,
        n_sim=int(n_sim),
        design_seed=int(seed),
        args=args,
        device=device,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", default=["case02", "case03", "case04"], choices=["case01", "case02", "case03", "case04"])
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--grid-size", type=int, default=800)
    parser.add_argument("--grid-seed", type=int, default=20260622)
    parser.add_argument("--scalar-seeds", type=int, nargs="+", default=base.DEFAULT_SCALAR_SEEDS)
    parser.add_argument("--case01-n-sim", type=int, nargs="+", default=[8, 16, 32, 64])
    parser.add_argument("--case02-n-sim", type=int, nargs="+", default=[16, 32, 64, 128])
    parser.add_argument("--case03-n-sim", type=int, nargs="+", default=[16, 32, 64, 128])
    parser.add_argument("--case04-n-sim", type=int, nargs="+", default=[32, 64, 128, 256])
    parser.add_argument("--case04-doe-seeds", type=int, nargs="+", default=[2026061401, 2026061402, 2026061403, 2026061404, 2026061405])
    parser.add_argument("--case04-doe-dir", type=Path, default=base.CASE_FOLDERS["case04"] / "outputs" / "field_doe")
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
    parser.add_argument("--chunk-size", type=int, default=40)
    parser.add_argument("--case04-chunk-size", type=int, default=8)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def _apply_quick_mode(args: argparse.Namespace) -> None:
    if not args.quick:
        return
    args.cases = [str(args.cases[0])]
    args.grid_size = min(int(args.grid_size), 64)
    args.scalar_seeds = [int(args.scalar_seeds[0])]
    args.case04_doe_seeds = [int(args.case04_doe_seeds[0])]
    args.case01_n_sim = [min(int(args.case01_n_sim[0]), 8)]
    args.case02_n_sim = [min(int(args.case02_n_sim[0]), 16)]
    args.case03_n_sim = [min(int(args.case03_n_sim[0]), 16)]
    args.case04_n_sim = [min(int(args.case04_n_sim[0]), 32)]
    args.s_values = [min(max(int(args.s_values[0]), 2), 10)]
    args.scalar_adam_steps = min(int(args.scalar_adam_steps), 20)
    args.case04_adam_steps = min(int(args.case04_adam_steps), 20)
    args.chunk_size = min(int(args.chunk_size), 16)
    args.case04_chunk_size = min(int(args.case04_chunk_size), 4)
    if args.n_quadrature is None:
        args.n_quadrature = 16
    else:
        args.n_quadrature = min(int(args.n_quadrature), 16)


def run(args: argparse.Namespace) -> dict[str, Any]:
    _apply_quick_mode(args)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    s_values = sorted({int(value) for value in args.s_values})
    if not s_values:
        raise ValueError("at least one S value is required")
    payload: dict[str, Any] = {
        "schema_version": 2,
        "purpose": "sorted POGC random-tangent second-moment closure diagnostics",
        "config": vars(args).copy(),
        "cases": {},
    }
    started = time.perf_counter()

    for case_id in [str(value) for value in args.cases]:
        utils = base._import_case_utils(case_id)
        if case_id == "case04":
            device = utils.resolve_device(str(args.device), cuda_memory_fraction=0.8)
        else:
            device = utils.resolve_device(str(args.device))
        theta_candidates = _theta_candidates(
            case_id=case_id,
            utils=utils,
            n_points=int(args.grid_size),
            seed=int(args.grid_seed) + 1009 * int(case_id[-2:]),
        )
        n_sim_values = _case_n_sim_values(case_id, args)
        seeds = _case_seeds(case_id, args)
        metric_cube: dict[str, dict[int, dict[int, np.ndarray]]] = {
            "E_2M": {},
            "D_2M": {},
        }
        rows: list[dict[str, Any]] = []
        case_started = time.perf_counter()
        for n_sim in n_sim_values:
            for metric_name in metric_cube:
                metric_cube[metric_name][int(n_sim)] = {
                    int(s_value): np.empty((len(seeds), int(args.grid_size)), dtype=float)
                    for s_value in s_values
                }
            for seed_idx, seed in enumerate(seeds):
                print(
                    f"[{case_id} index sweep] m={n_sim}, repeat={seed_idx + 1}/{len(seeds)}, "
                    f"seed={seed}, device={device}",
                    flush=True,
                )
                prepared = _build_prepared_case(
                    case_id=case_id,
                    utils=utils,
                    n_sim=int(n_sim),
                    seed=int(seed),
                    args=args,
                    device=device,
                )
                chunk_size = int(args.case04_chunk_size) if case_id == "case04" else int(args.chunk_size)
                metrics = _evaluate_theta_candidates(
                    prepared,
                    theta_candidates,
                    s_values=s_values,
                    chunk_size=chunk_size,
                    seed=int(prepared.run_seed) + 1009 + max(s_values),
                    pinv_rcond=float(args.pinv_rcond),
                )
                for s_value in s_values:
                    for metric_name in ["E_2M", "D_2M"]:
                        curve = metrics[metric_name][int(s_value)]
                        metric_cube[metric_name][int(n_sim)][int(s_value)][seed_idx, :] = curve
                        rows.append(
                            {
                                "case": case_id,
                                "metric": metric_name,
                                "n_sim": int(n_sim),
                                "seed": int(seed),
                                "run_seed": int(prepared.run_seed),
                                "S": int(s_value),
                                "mean": float(np.mean(curve)),
                                "median": float(np.median(curve)),
                                "max": float(np.max(curve)),
                                "grid_size": int(args.grid_size),
                            }
                        )
                print(
                    "  "
                    + ", ".join(
                        f"S={s}: E2M={np.mean(metrics['E_2M'][s]):.4e}, D2M={np.mean(metrics['D_2M'][s]):.4e}"
                        for s in s_values
                    ),
                    flush=True,
                )

        case_dir = out_dir / case_id
        case_dir.mkdir(parents=True, exist_ok=True)
        figure_paths = {
            "E_2M": _plot_case_metric(
                case_id=case_id,
                metric_cube=metric_cube,
                metric_name="E_2M",
                s_values=s_values,
                n_sim_values=n_sim_values,
                grid_size=int(args.grid_size),
                out_dir=case_dir,
            ),
            "D_2M": _plot_case_metric(
                case_id=case_id,
                metric_cube=metric_cube,
                metric_name="D_2M",
                s_values=s_values,
                n_sim_values=n_sim_values,
                grid_size=int(args.grid_size),
                out_dir=case_dir,
            ),
        }
        npz_path = case_dir / f"{case_id}_pogc_qmetric_index_sweep_data.npz"
        np.savez_compressed(
            npz_path,
            theta_candidates=theta_candidates,
            parameter_grid_index=np.arange(1, int(args.grid_size) + 1),
            n_sim_values=np.asarray(n_sim_values, dtype=int),
            seeds=np.asarray(seeds, dtype=int),
            s_values=np.asarray(s_values, dtype=int),
            **{
                f"{metric_name}_m{int(n_sim)}_S{int(s_value)}": metric_cube[metric_name][int(n_sim)][int(s_value)]
                for metric_name in ["E_2M", "D_2M"]
                for n_sim in n_sim_values
                for s_value in s_values
            },
        )
        csv_path = case_dir / f"{case_id}_pogc_qmetric_index_sweep_summary.csv"
        _write_csv(csv_path, rows)
        case_payload = {
            "case": case_id,
            "grid_size": int(args.grid_size),
            "n_sim_values": n_sim_values,
            "seeds": seeds,
            "s_values": s_values,
            "figure_paths": figure_paths,
            "data_path": str(npz_path),
            "summary_csv": str(csv_path),
            "elapsed_sec": float(time.perf_counter() - case_started),
            "rows": rows,
        }
        _write_json(case_dir / f"{case_id}_pogc_qmetric_index_sweep_summary.json", case_payload)
        payload["cases"][case_id] = case_payload

    payload["elapsed_sec"] = float(time.perf_counter() - started)
    summary_path = out_dir / "pogc_qmetric_index_sweep_summary.json"
    _write_json(summary_path, payload)
    payload["summary_json"] = str(summary_path)
    return payload


def main(argv: list[str] | None = None) -> None:
    payload = run(parse_args(argv))
    print(f"[done] summary: {payload['summary_json']}")
    for case_id, case_payload in payload["cases"].items():
        print(f"[done] {case_id}: {case_payload['figure_paths']['E_2M']['png']}")
        print(f"[done] {case_id}: {case_payload['figure_paths']['D_2M']['png']}")


if __name__ == "__main__":
    main()
