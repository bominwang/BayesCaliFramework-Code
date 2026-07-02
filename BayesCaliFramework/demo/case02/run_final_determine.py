# -*- coding: utf-8 -*-
"""Run final deterministic Case02 comparison over methods, seeds, and budgets."""
from __future__ import annotations

import argparse
import json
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

import run_angular_rtkoh  # noqa: E402
import run_koh  # noqa: E402
import run_okoh  # noqa: E402
import run_skoh  # noqa: E402

from case02_run_utils import CASE02, resolve_device  # noqa: E402

OUT_DIR = CASE_DIR / "outputs" / "final_determine"
DEFAULT_SEEDS = [20260520, 20260521, 20260522, 20260523, 20260524]
DEFAULT_N_SIM = [16, 32, 64, 128]
DEFAULT_METHODS = ["koh", "sgasp", "okoh", "angular_rtkoh"]


def _jsonable(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        tensor = value.detach().cpu()
        if tensor.numel() == 1:
            return float(tensor.item())
        return tensor.tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(_jsonable(payload), handle, indent=2, ensure_ascii=False)


def _parse_module_args(module: Any, argv: list[str]) -> argparse.Namespace:
    try:
        return module.parse_args(argv)
    except TypeError:
        original_argv = sys.argv
        try:
            sys.argv = [str(Path(module.__file__).name), *argv]
            return module.parse_args()
        finally:
            sys.argv = original_argv


def _set_common_args(
    args: argparse.Namespace,
    *,
    seed: int,
    n_sim: int,
    device: torch.device,
    n_particles: int,
    n_mh_steps: int,
    prediction_samples: int,
    emulator_adam_steps: int,
) -> None:
    args.seed = int(seed)
    args.n_observations = [int(CASE02.n_observations)]
    args.n_sim = int(n_sim)
    args.device = str(device)
    args.n_particles = int(n_particles)
    args.n_mh_steps = int(n_mh_steps)
    args.prediction_samples = min(int(prediction_samples), int(n_particles))
    args.verbose = False
    args.quick = False
    if hasattr(args, "stage_timing"):
        args.stage_timing = False
    if hasattr(args, "emulator_adam_steps"):
        args.emulator_adam_steps = int(emulator_adam_steps)


def _run_method(
    *,
    method: str,
    module: Any,
    seed: int,
    n_sim: int,
    device: torch.device,
    n_particles: int,
    n_mh_steps: int,
    prediction_samples: int,
    emulator_adam_steps: int,
) -> dict[str, Any]:
    args = _parse_module_args(module, [])
    _set_common_args(
        args,
        seed=int(seed),
        n_sim=int(n_sim),
        device=device,
        n_particles=int(n_particles),
        n_mh_steps=int(n_mh_steps),
        prediction_samples=int(prediction_samples),
        emulator_adam_steps=int(emulator_adam_steps),
    )

    out_subdir = OUT_DIR / method
    module.OUT_DIR = out_subdir
    out_subdir.mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()
    result = module._run_one(int(CASE02.n_observations), args, device)
    total_elapsed = time.perf_counter() - start

    prediction = result.get("prediction_metrics", {})
    discrepancy = result.get("discrepancy_posterior_metrics", {})
    modes = result.get("mode_metrics", {})
    projection = result.get("projection_diagnostics", {})
    row = {
        "method": method,
        "method_label": result.get("method"),
        "seed": int(seed),
        "run_seed": int(result.get("seed", -1)),
        "n_observations": int(result.get("n_observations", CASE02.n_observations)),
        "n_simulator_samples": int(result.get("n_simulator_samples", n_sim)),
        "n_particles": int(n_particles),
        "n_mh_steps": int(n_mh_steps),
        "fit_elapsed_sec": float(result.get("elapsed_sec", float("nan"))),
        "total_elapsed_sec": float(total_elapsed),
        "left_mode_weight": modes.get("left_mode_weight"),
        "right_mode_weight": modes.get("right_mode_weight"),
        "left_mode_mean": modes.get("left_mode_mean"),
        "right_mode_mean": modes.get("right_mode_mean"),
        "prediction_rmse": prediction.get("prediction_rmse"),
        "prediction_mae": prediction.get("prediction_mae"),
        "prediction_mean_std": prediction.get("prediction_mean_std"),
        "discrepancy_rmse": discrepancy.get("discrepancy_rmse"),
        "artifact_path": result.get("artifact_path"),
        "closure": result.get("closure", projection.get("closure")),
        "shrinkage_trace": projection.get("shrinkage_trace"),
        "shrinkage_participation_ratio": projection.get("shrinkage_participation_ratio"),
        "projection_rank": projection.get("projection_rank"),
    }
    rmse = row["prediction_rmse"]
    rmse_text = "nan" if rmse is None else f"{float(rmse):.4e}"
    print(
        f"[case02 final] {method} seed={seed} m={n_sim} "
        f"mode=({row['left_mode_weight']}, {row['right_mode_weight']}) "
        f"rmse={rmse_text} fit={row['fit_elapsed_sec']:.2f}s "
        f"artifact={row['artifact_path']}",
        flush=True,
    )
    return row


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--n-sim", type=int, nargs="+", default=DEFAULT_N_SIM)
    parser.add_argument("--methods", type=str, nargs="+", default=DEFAULT_METHODS)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--n-particles", type=int, default=400)
    parser.add_argument("--n-mh-steps", type=int, default=5)
    parser.add_argument("--emulator-adam-steps", type=int, default=80)
    parser.add_argument("--prediction-samples", type=int, default=120)
    parser.add_argument("--summary-name", type=str, default="case02_final_determine_summary.json")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    device = resolve_device(args.device)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    method_modules = {
        "koh": run_koh,
        "skoh": run_skoh,
        "sgasp": run_skoh,
        "okoh": run_okoh,
        "angular_rtkoh": run_angular_rtkoh,
    }
    requested_methods = [str(method).lower() for method in args.methods]
    unknown = sorted(set(requested_methods) - set(method_modules))
    if unknown:
        raise ValueError(f"unknown methods: {unknown}")

    rows: list[dict[str, Any]] = []
    total_expected = len(args.seeds) * len(args.n_sim) * len(requested_methods)
    start_all = time.perf_counter()
    for seed in [int(value) for value in args.seeds]:
        for n_sim in [int(value) for value in args.n_sim]:
            for method in requested_methods:
                row = _run_method(
                    method=method,
                    module=method_modules[method],
                    seed=seed,
                    n_sim=n_sim,
                    device=device,
                    n_particles=int(args.n_particles),
                    n_mh_steps=int(args.n_mh_steps),
                    prediction_samples=int(args.prediction_samples),
                    emulator_adam_steps=int(args.emulator_adam_steps),
                )
                rows.append(row)
                _write_json(
                    OUT_DIR / "progress_summary.json",
                    {
                        "case": "case02",
                        "rows": rows,
                        "completed": len(rows),
                        "total_expected": total_expected,
                        "elapsed_sec": float(time.perf_counter() - start_all),
                    },
                )

    payload = {
        "case": "case02",
        "created_by": "run_final_determine.py",
        "seeds": [int(value) for value in args.seeds],
        "n_sim": [int(value) for value in args.n_sim],
        "methods": requested_methods,
        "n_observations": int(CASE02.n_observations),
        "n_particles": int(args.n_particles),
        "n_mh_steps": int(args.n_mh_steps),
        "emulator_adam_steps": int(args.emulator_adam_steps),
        "prediction_samples": int(args.prediction_samples),
        "device": str(device),
        "rows": rows,
        "elapsed_sec": float(time.perf_counter() - start_all),
    }
    summary_path = OUT_DIR / args.summary_name
    _write_json(summary_path, payload)
    print(f"[case02 final] summary={summary_path}", flush=True)


if __name__ == "__main__":
    main()
