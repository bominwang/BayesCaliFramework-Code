# -*- coding: utf-8 -*-
"""Plot candidate Case04 diagnostics without modifying the formal benchmark."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import numpy as np
import torch

from problem_definition import DEFAULT_DT, THETA_BOUNDS, _bilinear_interpolate, make_observation_points
from scan_case04_identifiability import (
    PhysicalVariant,
    estimate_projection,
    nominal_theta,
    normalized_distance,
    solve_homogeneous_variant,
    solve_physical_variant,
)


plt.rcParams.update(
    {
        "font.family": "Times New Roman",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif", "serif"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Times New Roman",
        "mathtext.it": "Times New Roman:italic",
        "mathtext.bf": "Times New Roman:bold",
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "axes.unicode_minus": False,
        "font.size": 9.2,
        "axes.labelsize": 10.0,
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.2,
    }
)


PARAM_LABELS = [r"$D_u$", r"$D_v$", r"$F$", r"$k$"]


def candidate_variant() -> PhysicalVariant:
    return PhysicalVariant(
        "regime_F036_k058_feed005_amp0065_killm0008",
        feed_bias=0.0050,
        feed_amp=0.0065,
        kill_bias=-0.0008,
        kill_amp=0.0000,
        feed0=0.036,
        kill0=0.058,
    )


def _save_all(fig: plt.Figure, output_base: Path) -> list[Path]:
    output_base.parent.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for suffix, kwargs in {
        ".svg": {},
        ".pdf": {},
        ".png": {"dpi": 600},
    }.items():
        path = output_base.with_suffix(suffix)
        fig.savefig(path, bbox_inches="tight", **kwargs)
        saved.append(path)
    plt.close(fig)
    return saved


def _levels_from_data(data: np.ndarray, n_levels: int = 42) -> np.ndarray:
    lower = float(np.nanmin(data))
    upper = float(np.nanmax(data))
    if np.isclose(lower, upper):
        upper = lower + 1.0
    return np.linspace(lower, upper, int(n_levels))


def draw_cloud_map(
    data: np.ndarray,
    *,
    output_base: Path,
    cmap: str,
    levels: np.ndarray,
    tick_format: str = "%.2f",
) -> list[Path]:
    n_y, n_x = data.shape
    x = np.linspace(0.0, 1.0, n_x)
    y = np.linspace(0.0, 1.0, n_y)
    xx, yy = np.meshgrid(x, y, indexing="xy")

    fig = plt.figure(figsize=(3.45, 3.25))
    grid = fig.add_gridspec(1, 2, width_ratios=[1.0, 0.055], wspace=0.08)
    ax = fig.add_subplot(grid[0, 0])
    cax = fig.add_subplot(grid[0, 1])

    contour = ax.contourf(xx, yy, data, levels=levels, cmap=cmap)
    ax.set_box_aspect(1)
    ax.set_xlabel(r"$x_1$")
    ax.set_ylabel(r"$x_2$")
    ax.set_xticks([0.0, 0.5, 1.0])
    ax.set_yticks([0.0, 0.5, 1.0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.tick_params(axis="both", labelsize=9.2, width=0.75, length=3.2)

    cbar = fig.colorbar(contour, cax=cax, orientation="vertical")
    cbar.set_ticks(np.linspace(float(levels[0]), float(levels[-1]), 5))
    formatter = FormatStrFormatter(tick_format)
    cbar.ax.xaxis.set_major_formatter(formatter)
    cbar.ax.yaxis.set_major_formatter(formatter)
    cbar.ax.tick_params(labelsize=9.0, width=0.75, length=3.0, pad=2.0)
    return _save_all(fig, output_base)


def sensitivity_matrix(
    theta: np.ndarray,
    *,
    n_obs: int,
    n_grid: int,
    n_steps: int,
    dt: float,
    response: str,
    relative_step: float = 2.5e-3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    obs = make_observation_points(int(n_obs), dtype=torch.float64, device="cpu")
    theta = np.asarray(theta, dtype=float).reshape(4)
    bounds = np.asarray(THETA_BOUNDS, dtype=float)
    widths = bounds[:, 1] - bounds[:, 0]
    columns: list[np.ndarray] = []
    for j in range(4):
        step = float(relative_step) * widths[j]
        plus = theta.copy()
        minus = theta.copy()
        plus[j] = min(plus[j] + step, bounds[j, 1])
        minus[j] = max(minus[j] - step, bounds[j, 0])
        f_plus = solve_homogeneous_variant(plus, n_grid=n_grid, n_steps=n_steps, dt=dt, response=response)
        f_minus = solve_homogeneous_variant(minus, n_grid=n_grid, n_steps=n_steps, dt=dt, response=response)
        y_plus = interpolate_stacked_response(f_plus, obs)
        y_minus = interpolate_stacked_response(f_minus, obs)
        columns.append((y_plus - y_minus) / max(plus[j] - minus[j], np.finfo(float).eps))
    jac = np.column_stack(columns)
    jac_norm = jac * widths.reshape(1, 4)
    corr = np.corrcoef(jac_norm, rowvar=False)
    singular = np.linalg.svd(jac_norm, compute_uv=False)
    return jac_norm, corr, singular


def interpolate_stacked_response(field: torch.Tensor, x: torch.Tensor) -> np.ndarray:
    field_t = torch.as_tensor(field, dtype=x.dtype, device=x.device)
    if field_t.ndim == 2:
        return _bilinear_interpolate(field_t, x).detach().cpu().numpy().reshape(-1)
    if field_t.ndim == 3:
        values = [_bilinear_interpolate(field_t[idx], x).detach().cpu().numpy().reshape(-1) for idx in range(field_t.shape[0])]
        return np.concatenate(values, axis=0)
    raise ValueError(f"expected a 2-D field or stacked 3-D fields, got shape {tuple(field_t.shape)}")


def iter_time_fields(field: np.ndarray, time_steps: tuple[int, ...]) -> list[tuple[int, np.ndarray]]:
    if field.ndim == 2:
        return [(int(time_steps[0]), field)]
    if field.ndim == 3:
        return [(int(step), field[idx]) for idx, step in enumerate(time_steps)]
    raise ValueError(f"expected 2-D or 3-D field array, got shape {field.shape}")


def draw_correlation_matrix(corr: np.ndarray, *, output_base: Path) -> list[Path]:
    fig = plt.figure(figsize=(3.35, 3.05))
    grid = fig.add_gridspec(1, 2, width_ratios=[1.0, 0.06], wspace=0.08)
    ax = fig.add_subplot(grid[0, 0])
    cax = fig.add_subplot(grid[0, 1])
    image = ax.imshow(corr, cmap="coolwarm", vmin=-1.0, vmax=1.0, interpolation="nearest")
    ax.set_xticks(np.arange(4))
    ax.set_yticks(np.arange(4))
    ax.set_xticklabels(PARAM_LABELS)
    ax.set_yticklabels(PARAM_LABELS)
    ax.tick_params(axis="both", labelsize=9.2, width=0.75, length=0.0)
    for i in range(4):
        for j in range(4):
            value = float(corr[i, j])
            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=8.0,
                color="white" if abs(value) > 0.62 else "black",
            )
    cbar = fig.colorbar(image, cax=cax, orientation="vertical")
    cbar.set_ticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    cbar.ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    cbar.ax.tick_params(labelsize=8.8, width=0.75, length=3.0, pad=2.0)
    return _save_all(fig, output_base)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "outputs" / "candidate_diagnostics")
    parser.add_argument("--grid-size", type=int, default=64)
    parser.add_argument("--n-steps", type=int, default=450)
    parser.add_argument("--time-steps", type=int, nargs="+", default=None)
    parser.add_argument("--dt", type=float, default=DEFAULT_DT)
    parser.add_argument("--response", choices=["v", "u", "conversion", "mix05", "mix10"], default="v")
    parser.add_argument("--n-obs", type=int, default=64)
    parser.add_argument("--target-candidates", type=int, default=192)
    parser.add_argument("--target-seed", type=int, default=20260618)
    parser.add_argument("--target-max-local-evals", type=int, default=140)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    variant = candidate_variant()
    theta0 = nominal_theta(variant)
    scan_steps: int | tuple[int, ...] = tuple(int(value) for value in args.time_steps) if args.time_steps else int(args.n_steps)
    time_steps = tuple(sorted({int(value) for value in args.time_steps})) if args.time_steps else (int(args.n_steps),)
    theta_star, mismatch_star, mismatch_true = estimate_projection(
        variant,
        n_grid=int(args.grid_size),
        n_steps=scan_steps,
        dt=float(args.dt),
        response=str(args.response),
        n_candidates=int(args.target_candidates),
        seed=int(args.target_seed),
        refine=True,
        max_local_evals=int(args.target_max_local_evals),
    )

    physical = solve_physical_variant(
        variant,
        n_grid=int(args.grid_size),
        n_steps=scan_steps,
        dt=float(args.dt),
        response=str(args.response),
    ).detach().cpu().numpy()
    simulator_projection = solve_homogeneous_variant(
        theta_star,
        n_grid=int(args.grid_size),
        n_steps=scan_steps,
        dt=float(args.dt),
        response=str(args.response),
    ).detach().cpu().numpy()
    projection_residual = np.abs(physical - simulator_projection)

    jac_norm, corr, singular = sensitivity_matrix(
        theta_star,
        n_obs=int(args.n_obs),
        n_grid=int(args.grid_size),
        n_steps=scan_steps,
        dt=float(args.dt),
        response=str(args.response),
    )
    cond = float(singular[0] / singular[-1]) if singular[-1] > 0.0 else float("inf")
    corr_abs = np.abs(corr - np.eye(4))

    saved: list[Path] = []
    for step, field in iter_time_fields(physical, time_steps):
        saved.extend(
            draw_cloud_map(
                field,
                output_base=args.output_dir / f"case04_candidate_physical_response_y_t{step:04d}",
                cmap="coolwarm",
                levels=_levels_from_data(field),
            )
        )
    for step, field in iter_time_fields(projection_residual, time_steps):
        saved.extend(
            draw_cloud_map(
                field,
                output_base=args.output_dir / f"case04_candidate_projection_residual_t{step:04d}",
                cmap="magma",
                levels=_levels_from_data(field),
                tick_format="%.3f",
            )
        )
    saved.extend(
        draw_correlation_matrix(
            corr,
            output_base=args.output_dir / "case04_candidate_sensitivity_correlation",
        )
    )

    summary = {
        "variant": variant.name,
        "theta0": theta0.tolist(),
        "theta_star": [float(v) for v in theta_star],
        "target_distance_normalized": normalized_distance(theta_star, theta0),
        "mismatch_at_true": float(mismatch_true),
        "mismatch_at_projection": float(mismatch_star),
        "mismatch_gain_true_over_projection": float(mismatch_true / mismatch_star) if mismatch_star > 0 else float("inf"),
        "n_grid": int(args.grid_size),
        "time_steps": list(time_steps),
        "n_obs": int(args.n_obs),
        "response": str(args.response),
        "singular_values": [float(v) for v in singular],
        "condition_number": cond,
        "max_abs_correlation": float(np.nanmax(corr_abs)),
        "mean_abs_correlation": float(np.nanmean(corr_abs[np.triu_indices(4, k=1)])),
        "normalized_column_rms": [float(v) for v in np.sqrt(np.mean(jac_norm * jac_norm, axis=0))],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "case04_candidate_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    saved.append(summary_path)

    print(json.dumps(summary, indent=2))
    for path in saved:
        print(path)


if __name__ == "__main__":
    main()
