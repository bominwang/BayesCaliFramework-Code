# -*- coding: utf-8 -*-
"""Scan physically motivated Case04 variants for projection and identifiability.

This script does not modify the formal Case04 definition or saved calibration
results.  It keeps the four calibration parameters
theta=(D_u,D_v,F,k), but varies unresolved feed/removal components in the
physical PDE and reports whether the resulting projection target is separated
from the nominal parameter while remaining locally identifiable.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch

from problem_definition import (
    DEFAULT_DT,
    THETA_BOUNDS,
    TRUE_THETA,
    _bilinear_interpolate,
    _initial_condition,
    _laplacian_periodic,
    make_observation_points,
)


@dataclass(frozen=True)
class PhysicalVariant:
    name: str
    feed_bias: float
    feed_amp: float
    kill_bias: float
    kill_amp: float
    phase: float = 0.35
    du0: float = TRUE_THETA[0]
    dv0: float = TRUE_THETA[1]
    feed0: float = TRUE_THETA[2]
    kill0: float = TRUE_THETA[3]
    init_mode: str = "current"


def nominal_theta(variant: PhysicalVariant) -> np.ndarray:
    return np.asarray([variant.du0, variant.dv0, variant.feed0, variant.kill0], dtype=float)


def select_response(u: torch.Tensor, v: torch.Tensor, response: str) -> torch.Tensor:
    if response == "v":
        return v
    if response == "u":
        return u
    if response == "conversion":
        return 1.0 - u
    if response == "mix05":
        return v + 0.5 * (1.0 - u)
    if response == "mix10":
        return v + (1.0 - u)
    raise ValueError(f"unsupported response field: {response}")


def initial_condition_variant(
    n_grid: int,
    *,
    mode: str,
    dtype: torch.dtype,
    device: torch.device | str | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if mode == "current":
        return _initial_condition(int(n_grid), dtype=dtype, device=device)
    if mode != "multiscale":
        raise ValueError(f"unsupported initial-condition mode: {mode}")

    axis = torch.linspace(0.0, 1.0, int(n_grid), dtype=dtype, device=device)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    u = torch.ones((int(n_grid), int(n_grid)), dtype=dtype, device=device)
    v = torch.zeros_like(u)
    spots = [
        (0.25, 0.72, 0.055, 0.30, 0.18),
        (0.44, 0.38, 0.040, 0.26, 0.16),
        (0.68, 0.58, 0.070, 0.22, 0.13),
        (0.78, 0.22, 0.032, 0.20, 0.12),
        (0.18, 0.28, 0.045, 0.16, 0.09),
    ]
    for cx, cy, sigma, v_amp, u_drop in spots:
        r2 = (xx - cx) ** 2 + (yy - cy) ** 2
        bump = torch.exp(-r2 / (2.0 * sigma**2))
        u = u - u_drop * bump
        v = v + v_amp * bump
    pi = torch.as_tensor(math.pi, dtype=dtype, device=device)
    perturb = 0.012 * torch.sin(8.0 * pi * xx + 0.2) * torch.sin(6.0 * pi * yy - 0.45)
    v = torch.clamp(v + perturb, min=0.0)
    u = torch.clamp(u, min=0.0, max=1.1)
    return u, v


def _normalize_time_steps(n_steps: int | Iterable[int]) -> tuple[int, ...]:
    if isinstance(n_steps, (int, np.integer)):
        return (int(n_steps),)
    values = tuple(sorted({int(value) for value in n_steps}))
    if not values:
        raise ValueError("at least one time step is required")
    if values[0] <= 0:
        raise ValueError("time steps must be positive")
    return values


def feed_shape(n_grid: int, *, dtype: torch.dtype, device: torch.device | str | None, phase: float) -> torch.Tensor:
    axis = torch.linspace(0.0, 1.0, int(n_grid), dtype=dtype, device=device)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    pi = torch.as_tensor(math.pi, dtype=dtype, device=device)
    smooth = torch.sin(2.0 * pi * xx) * torch.sin(2.0 * pi * yy + float(phase))
    local = 0.45 * torch.exp(-((xx - 0.72) ** 2 + (yy - 0.28) ** 2) / 0.035)
    return smooth + local


def kill_shape(n_grid: int, *, dtype: torch.dtype, device: torch.device | str | None, phase: float) -> torch.Tensor:
    axis = torch.linspace(0.0, 1.0, int(n_grid), dtype=dtype, device=device)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    pi = torch.as_tensor(math.pi, dtype=dtype, device=device)
    smooth = torch.cos(2.0 * pi * xx - 0.4) * torch.sin(2.0 * pi * yy + float(phase))
    local = 0.35 * torch.exp(-((xx - 0.25) ** 2 + (yy - 0.74) ** 2) / 0.028)
    return smooth + local


def solve_physical_variant(
    variant: PhysicalVariant,
    *,
    n_grid: int,
    n_steps: int,
    dt: float,
    response: str,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    time_steps = _normalize_time_steps(n_steps)
    theta = torch.as_tensor(nominal_theta(variant), dtype=dtype, device=device).reshape(4)
    du, dv, feed, kill = theta
    u, v = initial_condition_variant(int(n_grid), mode=variant.init_mode, dtype=dtype, device=device)
    feed_field = feed + float(variant.feed_bias) + float(variant.feed_amp) * feed_shape(
        int(n_grid), dtype=dtype, device=device, phase=float(variant.phase)
    )
    kill_field = kill + float(variant.kill_bias) + float(variant.kill_amp) * kill_shape(
        int(n_grid), dtype=dtype, device=device, phase=float(variant.phase)
    )
    feed_field = torch.clamp(feed_field, min=0.0)
    kill_field = torch.clamp(kill_field, min=0.0)
    dt_t = torch.as_tensor(float(dt), dtype=dtype, device=device)
    outputs: list[torch.Tensor] = []
    for step_idx in range(1, int(time_steps[-1]) + 1):
        uvv = u * v.square()
        u_next = u + dt_t * (du * _laplacian_periodic(u) - uvv + feed_field * (1.0 - u))
        v_next = v + dt_t * (dv * _laplacian_periodic(v) + uvv - (feed_field + kill_field) * v)
        u = torch.clamp(u_next, min=0.0, max=1.25)
        v = torch.clamp(v_next, min=0.0, max=1.25)
        if step_idx in time_steps:
            outputs.append(select_response(u, v, response).detach().clone())
    if len(outputs) == 1:
        return outputs[0].detach().cpu()
    return torch.stack(outputs, dim=0).detach().cpu()


def solve_homogeneous_variant(
    theta: np.ndarray,
    *,
    n_grid: int,
    n_steps: int,
    dt: float,
    response: str,
    init_mode: str = "current",
    dtype: torch.dtype = torch.float64,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    time_steps = _normalize_time_steps(n_steps)
    theta_t = torch.as_tensor(theta, dtype=dtype, device=device).reshape(4)
    du, dv, feed, kill = theta_t
    u, v = initial_condition_variant(int(n_grid), mode=init_mode, dtype=dtype, device=device)
    dt_t = torch.as_tensor(float(dt), dtype=dtype, device=device)
    outputs: list[torch.Tensor] = []
    for step_idx in range(1, int(time_steps[-1]) + 1):
        uvv = u * v.square()
        u_next = u + dt_t * (du * _laplacian_periodic(u) - uvv + feed * (1.0 - u))
        v_next = v + dt_t * (dv * _laplacian_periodic(v) + uvv - (feed + kill) * v)
        u = torch.clamp(u_next, min=0.0, max=1.25)
        v = torch.clamp(v_next, min=0.0, max=1.25)
        if step_idx in time_steps:
            outputs.append(select_response(u, v, response).detach().clone())
    if len(outputs) == 1:
        return outputs[0].detach().cpu()
    return torch.stack(outputs, dim=0).detach().cpu()


def sobol_theta(n: int, *, seed: int) -> np.ndarray:
    bounds = np.asarray(THETA_BOUNDS, dtype=float)
    engine = torch.quasirandom.SobolEngine(4, scramble=True, seed=int(seed))
    unit = engine.draw(int(n)).detach().cpu().numpy()
    return bounds[:, 0] + unit * (bounds[:, 1] - bounds[:, 0])


def mismatch_to_field(
    theta: np.ndarray,
    physical_field: torch.Tensor,
    *,
    n_grid: int,
    n_steps: int,
    dt: float,
    response: str,
    init_mode: str = "current",
) -> float:
    sim = solve_homogeneous_variant(
        theta,
        n_grid=int(n_grid),
        n_steps=n_steps,
        dt=float(dt),
        response=response,
        init_mode=init_mode,
    )
    return float(torch.mean((physical_field - sim).square()).item())


def interpolate_response(field: torch.Tensor, x: torch.Tensor) -> np.ndarray:
    field_t = torch.as_tensor(field, dtype=x.dtype, device=x.device)
    if field_t.ndim == 2:
        return _bilinear_interpolate(field_t, x).detach().cpu().numpy().reshape(-1)
    if field_t.ndim == 3:
        values = [_bilinear_interpolate(field_t[idx], x).detach().cpu().numpy().reshape(-1) for idx in range(field_t.shape[0])]
        return np.concatenate(values, axis=0)
    raise ValueError(f"expected a 2-D field or stacked 3-D fields, got shape {tuple(field_t.shape)}")


def estimate_projection(
    variant: PhysicalVariant,
    *,
    n_grid: int,
    n_steps: int,
    dt: float,
    response: str,
    n_candidates: int,
    seed: int,
    refine: bool,
    max_local_evals: int,
) -> tuple[np.ndarray, float, float]:
    physical_field = solve_physical_variant(variant, n_grid=n_grid, n_steps=n_steps, dt=dt, response=response)
    true_theta = nominal_theta(variant)
    candidates = np.vstack([true_theta.reshape(1, 4), sobol_theta(n_candidates, seed=seed)])
    values = np.asarray(
        [
            mismatch_to_field(
                theta,
                physical_field,
                n_grid=n_grid,
                n_steps=n_steps,
                dt=dt,
                response=response,
                init_mode=variant.init_mode,
            )
            for theta in candidates
        ],
        dtype=float,
    )
    best_idx = int(np.argmin(values))
    best_theta = candidates[best_idx].copy()
    best_value = float(values[best_idx])
    true_value = float(values[0])

    if refine:
        try:
            from scipy.optimize import minimize
        except Exception:
            return best_theta, best_value, true_value

        bounds = np.asarray(THETA_BOUNDS, dtype=float)
        cache: dict[tuple[float, ...], float] = {}

        def objective(theta_np: np.ndarray) -> float:
            theta_np = np.asarray(theta_np, dtype=float)
            key = tuple(float(np.round(v, 9)) for v in theta_np)
            if key not in cache:
                cache[key] = mismatch_to_field(
                    theta_np,
                    physical_field,
                    n_grid=n_grid,
                    n_steps=n_steps,
                    dt=dt,
                    response=response,
                    init_mode=variant.init_mode,
                )
            return cache[key]

        for start_idx in np.argsort(values)[: min(4, len(values))]:
            result = minimize(
                objective,
                candidates[int(start_idx)],
                method="Powell",
                bounds=[tuple(row) for row in bounds],
                options={"maxfev": int(max_local_evals), "maxiter": int(max_local_evals), "xtol": 1e-5, "ftol": 1e-7},
            )
            if float(result.fun) < best_value:
                best_theta = np.asarray(result.x, dtype=float)
                best_value = float(result.fun)

    return best_theta, best_value, true_value


def normalized_distance(theta: np.ndarray, reference: np.ndarray) -> float:
    bounds = np.asarray(THETA_BOUNDS, dtype=float)
    widths = bounds[:, 1] - bounds[:, 0]
    return float(np.linalg.norm((np.asarray(theta) - np.asarray(reference)) / widths))


def sensitivity_diagnostics(
    theta: np.ndarray,
    *,
    n_obs: int,
    n_grid: int,
    n_steps: int,
    dt: float,
    relative_step: float = 2.5e-3,
    response: str = "v",
    init_mode: str = "current",
) -> dict[str, object]:
    obs = make_observation_points(int(n_obs), dtype=torch.float64, device="cpu")
    theta = np.asarray(theta, dtype=float).reshape(4)
    bounds = np.asarray(THETA_BOUNDS, dtype=float)
    widths = bounds[:, 1] - bounds[:, 0]
    columns = []
    for j in range(4):
        step = float(relative_step) * widths[j]
        plus = theta.copy()
        minus = theta.copy()
        plus[j] = min(plus[j] + step, bounds[j, 1])
        minus[j] = max(minus[j] - step, bounds[j, 0])
        f_plus = solve_homogeneous_variant(
            plus,
            n_grid=int(n_grid),
            n_steps=n_steps,
            dt=float(dt),
            response=response,
            init_mode=init_mode,
        )
        f_minus = solve_homogeneous_variant(
            minus,
            n_grid=int(n_grid),
            n_steps=n_steps,
            dt=float(dt),
            response=response,
            init_mode=init_mode,
        )
        y_plus = interpolate_response(f_plus, obs)
        y_minus = interpolate_response(f_minus, obs)
        columns.append((y_plus - y_minus) / max(plus[j] - minus[j], np.finfo(float).eps))
    jac = np.column_stack(columns)
    jac_norm = jac * widths.reshape(1, 4)
    singular = np.linalg.svd(jac_norm, compute_uv=False)
    cond = float(singular[0] / singular[-1]) if singular[-1] > 0.0 else float("inf")
    corr = np.corrcoef(jac_norm, rowvar=False)
    corr_abs = np.abs(corr - np.eye(4))
    return {
        "singular_values": [float(v) for v in singular],
        "condition_number": cond,
        "max_abs_correlation": float(np.nanmax(corr_abs)),
        "mean_abs_correlation": float(np.nanmean(corr_abs[np.triu_indices(4, k=1)])),
        "column_rms": [float(v) for v in np.sqrt(np.mean(jac_norm * jac_norm, axis=0))],
    }


def default_variants() -> list[PhysicalVariant]:
    return [
        PhysicalVariant("current_like", 0.0000, 0.0065, 0.0000, 0.0000),
        PhysicalVariant("feed_bias_003_amp_0065", 0.0030, 0.0065, 0.0000, 0.0000),
        PhysicalVariant("feed_bias_005_amp_0065", 0.0050, 0.0065, 0.0000, 0.0000),
        PhysicalVariant("feed_bias_005_amp_010", 0.0050, 0.0100, 0.0000, 0.0000),
        PhysicalVariant("feed_bias_007_amp_010", 0.0070, 0.0100, 0.0000, 0.0000),
        PhysicalVariant("feed005_kill0015", 0.0050, 0.0080, 0.0015, 0.0000),
        PhysicalVariant("feed005_killm0015", 0.0050, 0.0080, -0.0015, 0.0000),
        PhysicalVariant("feed004_killm0010", 0.0040, 0.0080, -0.0010, 0.0000),
        PhysicalVariant("feed004_killm0015", 0.0040, 0.0080, -0.0015, 0.0000),
        PhysicalVariant("feed005_killm0010", 0.0050, 0.0080, -0.0010, 0.0000),
        PhysicalVariant("feed005_killm0020", 0.0050, 0.0080, -0.0020, 0.0000),
        PhysicalVariant("feed006_killm0015", 0.0060, 0.0080, -0.0015, 0.0000),
        PhysicalVariant("feed005_amp0065_killm0015", 0.0050, 0.0065, -0.0015, 0.0000),
        PhysicalVariant("feed005_amp010_killm0015", 0.0050, 0.0100, -0.0015, 0.0000),
        PhysicalVariant("feed005_kill_spatial", 0.0050, 0.0080, 0.0000, 0.0015),
        PhysicalVariant("feed006_kill001_spatial", 0.0060, 0.0100, 0.0010, 0.0012),
        PhysicalVariant("feed006_killm001_spatial", 0.0060, 0.0100, -0.0010, 0.0012),
        PhysicalVariant("regime_F036_k058_feed007_amp010", 0.0070, 0.0100, 0.0000, 0.0000, feed0=0.036, kill0=0.058),
        PhysicalVariant("regime_F036_k058_feed004_amp0065", 0.0040, 0.0065, 0.0000, 0.0000, feed0=0.036, kill0=0.058),
        PhysicalVariant(
            "regime_F036_k058_feed004_amp0065_killm0008",
            0.0040,
            0.0065,
            -0.0008,
            0.0000,
            feed0=0.036,
            kill0=0.058,
        ),
        PhysicalVariant(
            "regime_F036_k058_feed004_amp0065_killm0012",
            0.0040,
            0.0065,
            -0.0012,
            0.0000,
            feed0=0.036,
            kill0=0.058,
        ),
        PhysicalVariant(
            "regime_F036_k058_feed004_amp0065_killp0008",
            0.0040,
            0.0065,
            0.0008,
            0.0000,
            feed0=0.036,
            kill0=0.058,
        ),
        PhysicalVariant(
            "regime_F036_k058_feed005_amp0065_killm0008",
            0.0050,
            0.0065,
            -0.0008,
            0.0000,
            feed0=0.036,
            kill0=0.058,
        ),
        PhysicalVariant(
            "multiscale_F036_k058_feed005_amp0065_killm0008",
            0.0050,
            0.0065,
            -0.0008,
            0.0000,
            feed0=0.036,
            kill0=0.058,
            init_mode="multiscale",
        ),
        PhysicalVariant(
            "multiscale_F036_k058_feed004_amp0065",
            0.0040,
            0.0065,
            0.0000,
            0.0000,
            feed0=0.036,
            kill0=0.058,
            init_mode="multiscale",
        ),
        PhysicalVariant(
            "multiscale_F040_k060_feed005_amp0065",
            0.0050,
            0.0065,
            0.0000,
            0.0000,
            feed0=0.040,
            kill0=0.060,
            init_mode="multiscale",
        ),
        PhysicalVariant("regime_F036_k058_feed005_amp008", 0.0050, 0.0080, 0.0000, 0.0000, feed0=0.036, kill0=0.058),
        PhysicalVariant("regime_F036_k058_feed006_amp008", 0.0060, 0.0080, 0.0000, 0.0000, feed0=0.036, kill0=0.058),
        PhysicalVariant("regime_F038_k058_feed006_amp008", 0.0060, 0.0080, 0.0000, 0.0000, feed0=0.038, kill0=0.058),
        PhysicalVariant("regime_F046_k060_feed007_amp010", 0.0070, 0.0100, 0.0000, 0.0000, feed0=0.046, kill0=0.060),
        PhysicalVariant("regime_F050_k062_feed007_amp010", 0.0070, 0.0100, 0.0000, 0.0000, feed0=0.050, kill0=0.062),
        PhysicalVariant(
            "regime_Du140_Dv070_feed007_amp010",
            0.0070,
            0.0100,
            0.0000,
            0.0000,
            du0=0.140,
            dv0=0.070,
            feed0=0.040,
            kill0=0.060,
        ),
        PhysicalVariant(
            "regime_Du180_Dv090_feed007_amp010",
            0.0070,
            0.0100,
            0.0000,
            0.0000,
            du0=0.180,
            dv0=0.090,
            feed0=0.040,
            kill0=0.060,
        ),
    ]


def write_outputs(rows: list[dict[str, object]], *, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "case04_identifiability_scan.json"
    csv_path = output_dir / "case04_identifiability_scan.csv"
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    fieldnames = list(rows[0].keys()) if rows else []
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def run_scan(args: argparse.Namespace) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    variants = default_variants()
    if args.variant:
        wanted = set(str(name) for name in args.variant)
        variants = [variant for variant in variants if variant.name in wanted]
        missing = sorted(wanted.difference({variant.name for variant in variants}))
        if missing:
            raise ValueError(f"unknown variant name(s): {missing}")
    if args.max_variants:
        variants = variants[: int(args.max_variants)]
    scan_steps: int | tuple[int, ...] = tuple(int(value) for value in args.time_steps) if args.time_steps else int(args.n_steps)
    for variant in variants:
        theta_star, mismatch_star, mismatch_true = estimate_projection(
            variant,
            n_grid=int(args.grid_size),
            n_steps=scan_steps,
            dt=float(args.dt),
            response=str(args.response),
            n_candidates=int(args.n_candidates),
            seed=int(args.seed),
            refine=bool(args.refine),
            max_local_evals=int(args.max_local_evals),
        )
        true_theta = nominal_theta(variant)
        target_distance = normalized_distance(theta_star, true_theta)
        gain = float(mismatch_true / mismatch_star) if mismatch_star > 0.0 else float("inf")
        for n_obs in args.n_obs:
            diag = sensitivity_diagnostics(
                theta_star,
                n_obs=int(n_obs),
                n_grid=int(args.grid_size),
                n_steps=scan_steps,
                dt=float(args.dt),
                response=str(args.response),
                init_mode=variant.init_mode,
            )
            row: dict[str, object] = {
                **asdict(variant),
                "response": str(args.response),
                "time_steps": json.dumps(list(_normalize_time_steps(scan_steps))),
                "n_obs": int(n_obs),
                "true_Du": float(true_theta[0]),
                "true_Dv": float(true_theta[1]),
                "true_F": float(true_theta[2]),
                "true_k": float(true_theta[3]),
                "theta_star_Du": float(theta_star[0]),
                "theta_star_Dv": float(theta_star[1]),
                "theta_star_F": float(theta_star[2]),
                "theta_star_k": float(theta_star[3]),
                "target_distance_normalized": target_distance,
                "mismatch_at_projection": float(mismatch_star),
                "mismatch_at_true": float(mismatch_true),
                "mismatch_gain_true_over_projection": gain,
                "condition_number": float(diag["condition_number"]),
                "max_abs_correlation": float(diag["max_abs_correlation"]),
                "mean_abs_correlation": float(diag["mean_abs_correlation"]),
                "singular_values": json.dumps(diag["singular_values"]),
                "column_rms": json.dumps(diag["column_rms"]),
            }
            rows.append(row)
            print(
                f"{variant.name:28s} nobs={int(n_obs):3d} "
                f"dist={target_distance:.3f} gain={gain:.2f} "
                f"cond={float(diag['condition_number']):.1f} "
                f"maxcorr={float(diag['max_abs_correlation']):.3f} "
                f"theta*=({theta_star[0]:.5f},{theta_star[1]:.5f},{theta_star[2]:.5f},{theta_star[3]:.5f})",
                flush=True,
            )
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid-size", type=int, default=32)
    parser.add_argument("--n-steps", type=int, default=450)
    parser.add_argument("--time-steps", type=int, nargs="+", default=None)
    parser.add_argument("--dt", type=float, default=DEFAULT_DT)
    parser.add_argument("--n-candidates", type=int, default=96)
    parser.add_argument("--seed", type=int, default=20260618)
    parser.add_argument("--n-obs", type=int, nargs="+", default=[36, 64, 100])
    parser.add_argument("--response", choices=["v", "u", "conversion", "mix05", "mix10"], default="v")
    parser.add_argument("--refine", action="store_true")
    parser.add_argument("--max-local-evals", type=int, default=80)
    parser.add_argument("--max-variants", type=int, default=0)
    parser.add_argument("--variant", action="append", default=None, help="Run only the named variant; repeatable.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "outputs" / "design_scan",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = run_scan(args)
    write_outputs(rows, output_dir=args.output_dir)
    print(f"saved {len(rows)} rows to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
