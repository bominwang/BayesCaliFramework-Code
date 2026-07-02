# -*- coding: utf-8 -*-
"""Generate nested PCA-GP field-training sets for Case04.

Unlike ``generate_fixed_doe_training_sets.py``, this script generates simulator
data in the form required by ``FieldEmulator``:

    theta_train -> field_train

where each simulator run returns the full final-time PDE field.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from problem_definition import (
    DEFAULT_DT,
    DEFAULT_GRID_SIZE,
    DEFAULT_N_STEPS,
    THETA_BOUNDS,
    gray_scott_solve,
    make_uniform_grid,
)


DEFAULT_TRAINING_SIZES = (32, 64, 128, 256)
DEFAULT_SEEDS = (2026061401, 2026061402, 2026061403, 2026061404, 2026061405)
THETA_COLUMNS = ("D_u", "D_v", "F", "k")


def jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return value


def make_theta_sobol_design(
    n: int,
    *,
    seed: int,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Return a scrambled Sobol design over the four-dimensional theta domain."""
    if int(n) <= 0:
        raise ValueError("n must be positive")
    engine = torch.quasirandom.SobolEngine(4, scramble=True, seed=int(seed))
    unit = engine.draw(int(n)).to(dtype=dtype, device=device)
    bounds = torch.as_tensor(THETA_BOUNDS, dtype=dtype, device=device)
    lower = bounds[:, 0]
    upper = bounds[:, 1]
    return lower + (upper - lower) * unit


def make_field_points(
    n_grid: int,
    *,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Return full-field coordinates in the same row-major order as field.ravel()."""
    return make_uniform_grid(int(n_grid), include_boundary=True, dtype=dtype, device=device)


def _save_npz(
    path: Path,
    *,
    theta_train: np.ndarray,
    field_train: np.ndarray,
    field_points: np.ndarray,
    seed: int,
    n_sim: int,
    n_grid: int,
    n_steps: int,
    dt: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        theta_train=theta_train,
        field_train=field_train,
        field_points=field_points,
        seed=np.asarray(seed, dtype=np.int64),
        n_sim=np.asarray(n_sim, dtype=np.int64),
        theta_columns=np.asarray(THETA_COLUMNS),
        theta_bounds=np.asarray(THETA_BOUNDS, dtype=float),
        grid_size=np.asarray(n_grid, dtype=np.int64),
        field_dim=np.asarray(field_train.shape[1], dtype=np.int64),
        n_steps=np.asarray(n_steps, dtype=np.int64),
        dt=np.asarray(dt, dtype=float),
    )


def generate_field_training_sets(
    *,
    output_dir: Path,
    training_sizes: tuple[int, ...],
    seeds: tuple[int, ...],
    n_grid: int = DEFAULT_GRID_SIZE,
    n_steps: int = DEFAULT_N_STEPS,
    dt: float = DEFAULT_DT,
    dtype: torch.dtype = torch.float64,
) -> list[dict[str, object]]:
    """Generate nested full-field training sets for all requested seeds."""
    if not training_sizes:
        raise ValueError("training_sizes cannot be empty")
    if sorted(training_sizes) != list(training_sizes):
        raise ValueError("training_sizes must be sorted in ascending order")

    max_n = int(max(training_sizes))
    output_dir.mkdir(parents=True, exist_ok=True)
    field_points = make_field_points(int(n_grid), dtype=dtype, device="cpu")
    field_points_np = field_points.detach().cpu().numpy()
    summary: list[dict[str, object]] = []

    for seed_index, seed in enumerate(seeds, start=1):
        print(
            f"[case04 field DoE] seed {seed_index}/{len(seeds)}: "
            f"{int(seed)}, max_n={max_n}, grid={int(n_grid)}x{int(n_grid)}"
        )
        theta_all = make_theta_sobol_design(max_n, seed=int(seed), dtype=dtype, device="cpu")
        field_rows: list[np.ndarray] = []
        for run_index, theta in enumerate(theta_all, start=1):
            field = gray_scott_solve(
                theta.reshape(1, 4),
                physical=False,
                n_grid=int(n_grid),
                n_steps=int(n_steps),
                dt=float(dt),
                dtype=dtype,
                device="cpu",
            )
            field_rows.append(field.reshape(-1).detach().cpu().numpy())
            if run_index == 1 or run_index == max_n or run_index % max(1, max_n // 8) == 0:
                print(f"  simulator run {run_index:4d}/{max_n}")

        theta_np = theta_all.detach().cpu().numpy()
        field_np = np.asarray(field_rows, dtype=np.float64)

        for n_sim in training_sizes:
            n_sim_int = int(n_sim)
            theta_subset = theta_np[:n_sim_int].copy()
            field_subset = field_np[:n_sim_int].copy()
            base_name = f"case04_field_doe_seed{int(seed)}_n{n_sim_int:03d}"
            npz_path = output_dir / f"{base_name}.npz"
            _save_npz(
                npz_path,
                theta_train=theta_subset,
                field_train=field_subset,
                field_points=field_points_np,
                seed=int(seed),
                n_sim=n_sim_int,
                n_grid=int(n_grid),
                n_steps=int(n_steps),
                dt=float(dt),
            )
            item = {
                "seed": int(seed),
                "n_sim": n_sim_int,
                "path": npz_path,
                "theta_shape": list(theta_subset.shape),
                "field_shape": list(field_subset.shape),
                "grid_size": int(n_grid),
                "n_steps": int(n_steps),
                "dt": float(dt),
                "field_min": float(np.min(field_subset)),
                "field_max": float(np.max(field_subset)),
                "field_mean": float(np.mean(field_subset)),
                "field_std": float(np.std(field_subset)),
            }
            summary.append(item)
            print(
                f"  saved n={n_sim_int:3d}: {npz_path.name} "
                f"field=[{item['field_min']:.4g}, {item['field_max']:.4g}]"
            )

    summary_path = output_dir / "case04_field_doe_summary.json"
    summary_path.write_text(json.dumps(jsonable(summary), indent=2), encoding="utf-8")
    print(f"[case04 field DoE] summary saved: {summary_path}")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "outputs" / "field_doe",
    )
    parser.add_argument("--training-sizes", type=int, nargs="+", default=list(DEFAULT_TRAINING_SIZES))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--grid-size", type=int, default=DEFAULT_GRID_SIZE)
    parser.add_argument("--n-steps", type=int, default=DEFAULT_N_STEPS)
    parser.add_argument("--dt", type=float, default=DEFAULT_DT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    training_sizes = tuple(int(value) for value in args.training_sizes)
    seeds = tuple(int(value) for value in args.seeds)
    if any(value <= 0 for value in training_sizes):
        raise ValueError("training sizes must be positive")
    if not seeds:
        raise ValueError("at least one seed is required")
    generate_field_training_sets(
        output_dir=args.output_dir,
        training_sizes=training_sizes,
        seeds=seeds,
        n_grid=int(args.grid_size),
        n_steps=int(args.n_steps),
        dt=float(args.dt),
    )


if __name__ == "__main__":
    main()
