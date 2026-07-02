# -*- coding: utf-8 -*-
"""Run final deterministic Case01 comparison over methods, seeds, and budgets."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable

import torch

CASE_DIR = Path(__file__).resolve().parent
ROOT = CASE_DIR.parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(CASE_DIR) not in sys.path:
    sys.path.insert(0, str(CASE_DIR))

import run_koh  # noqa: E402
import run_okoh  # noqa: E402
import run_skoh  # noqa: E402
import run_angular_rtkoh  # noqa: E402

from case01_run_utils import resolve_device  # noqa: E402

OUT_DIR = CASE_DIR / "outputs" / "final_determine"
DEFAULT_SEEDS = [20260520, 20260521, 20260522, 20260523, 20260524]
DEFAULT_N_SIM = [8, 16, 32, 64]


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
    try:
        import numpy as np

        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
    except Exception:
        pass
    return value


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(_jsonable(payload), handle, indent=2, ensure_ascii=False)


def _single_nsim_args(module: Any, argv: list[str]) -> argparse.Namespace:
    original_argv = sys.argv
    try:
        sys.argv = [str(Path(module.__file__).name), *argv]
        return module.parse_args()
    finally:
        sys.argv = original_argv


def _set_common(args: argparse.Namespace, *, seed: int, n_sim: int, device: str, n_particles: int, n_mh_steps: int) -> None:
    args.seed = int(seed)
    args.n_sim = int(n_sim)
    args.n_observations = [5]
    args.device = str(device)
    args.n_particles = int(n_particles)
    args.n_mh_steps = int(n_mh_steps)
    args.prediction_samples = min(int(getattr(args, "prediction_samples", 120)), int(n_particles))
    args.verbose = False
    args.quick = False


def _run_module_method(
    *,
    label: str,
    module: Any,
    args_factory: Callable[[list[str]], argparse.Namespace],
    argv: list[str],
    out_subdir: Path,
    seed: int,
    n_sim: int,
    device: torch.device,
    n_particles: int,
    n_mh_steps: int,
) -> dict[str, Any]:
    args = args_factory(argv)
    _set_common(
        args,
        seed=seed,
        n_sim=n_sim,
        device=str(device),
        n_particles=n_particles,
        n_mh_steps=n_mh_steps,
    )
    if label == "angular_rtkoh":
        args.n_sim = [int(n_sim)]
    module.OUT_DIR = out_subdir
    out_subdir.mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()
    if label == "angular_rtkoh":
        results = module.run_angular_rtkoh_case01(args)
        if len(results) != 1:
            raise RuntimeError(f"expected one Angular RTKOH result, got {len(results)}")
        result = results[0]
    else:
        result = module._run_one(5, args, device)
    total_elapsed = time.perf_counter() - start
    metrics = result.get("prediction_metrics", {})
    modes = result.get("mode_metrics", {})
    diag = result.get("projection_diagnostics", {})
    row = {
        "method": label,
        "seed": int(seed),
        "run_seed": int(result.get("seed", -1)),
        "n_observations": int(result.get("n_observations", 5)),
        "n_simulator_samples": int(result.get("n_simulator_samples", n_sim)),
        "n_particles": int(n_particles),
        "n_mh_steps": int(n_mh_steps),
        "fit_elapsed_sec": float(result.get("elapsed_sec", float("nan"))),
        "total_elapsed_sec": float(total_elapsed),
        "prediction_rmse": metrics.get("prediction_rmse"),
        "prediction_mae": metrics.get("prediction_mae"),
        "prediction_mean_std": metrics.get("prediction_mean_std"),
        "left_mode_weight": modes.get("left_mode_weight"),
        "right_mode_weight": modes.get("right_mode_weight"),
        "artifact_path": result.get("artifact_path"),
        "closure_model": diag.get("closure_model"),
        "closure": result.get("closure", diag.get("closure")),
        "shrinkage_trace": diag.get("shrinkage_trace"),
        "shrinkage_participation_ratio": diag.get("shrinkage_participation_ratio"),
        "projection_rank": diag.get("projection_rank"),
    }
    print(
        f"[final_determine] {label} seed={seed} n_sim={n_sim} "
        f"rmse={row['prediction_rmse']:.4e} fit={row['fit_elapsed_sec']:.2f}s "
        f"artifact={row['artifact_path']}",
        flush=True,
    )
    return row


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--n-sim", type=int, nargs="+", default=DEFAULT_N_SIM)
    parser.add_argument("--methods", type=str, nargs="+", default=["koh", "okoh", "skoh", "angular_rtkoh"])
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--n-particles", type=int, default=400)
    parser.add_argument("--n-mh-steps", type=int, default=5)
    parser.add_argument("--emulator-adam-steps", type=int, default=80)
    parser.add_argument("--prediction-samples", type=int, default=120)
    parser.add_argument("--summary-name", type=str, default="case01_final_determine_summary.json")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    device = resolve_device(args.device)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    method_specs: dict[str, tuple[Any, Callable[[list[str]], argparse.Namespace], list[str]]] = {
        "koh": (
            run_koh,
            lambda extra: _single_nsim_args(run_koh, extra),
            [
                "--device",
                str(device),
                "--n-particles",
                str(args.n_particles),
                "--n-mh-steps",
                str(args.n_mh_steps),
                "--prediction-samples",
                str(args.prediction_samples),
            ],
        ),
        "okoh": (
            run_okoh,
            lambda extra: _single_nsim_args(run_okoh, extra),
            [
                "--device",
                str(device),
                "--n-particles",
                str(args.n_particles),
                "--n-mh-steps",
                str(args.n_mh_steps),
                "--emulator-adam-steps",
                str(args.emulator_adam_steps),
                "--prediction-samples",
                str(args.prediction_samples),
            ],
        ),
        "skoh": (
            run_skoh,
            lambda extra: _single_nsim_args(run_skoh, extra),
            [
                "--device",
                str(device),
                "--n-particles",
                str(args.n_particles),
                "--n-mh-steps",
                str(args.n_mh_steps),
                "--emulator-adam-steps",
                str(args.emulator_adam_steps),
                "--prediction-samples",
                str(args.prediction_samples),
            ],
        ),
        "angular_rtkoh": (
            run_angular_rtkoh,
            lambda extra: run_angular_rtkoh.parse_args(extra),
            [
                "--device",
                str(device),
                "--n-particles",
                str(args.n_particles),
                "--n-mh-steps",
                str(args.n_mh_steps),
                "--emulator-adam-steps",
                str(args.emulator_adam_steps),
                "--prediction-samples",
                str(args.prediction_samples),
            ],
        ),
    }

    requested_methods = [str(method) for method in args.methods]
    unknown = sorted(set(requested_methods) - set(method_specs))
    if unknown:
        raise ValueError(f"unknown methods: {unknown}")

    rows: list[dict[str, Any]] = []
    start_all = time.perf_counter()
    for seed in [int(value) for value in args.seeds]:
        for n_sim in [int(value) for value in args.n_sim]:
            for method in requested_methods:
                module, args_factory, argv_base = method_specs[method]
                row = _run_module_method(
                    label=method,
                    module=module,
                    args_factory=args_factory,
                    argv=argv_base,
                    out_subdir=OUT_DIR / method,
                    seed=seed,
                    n_sim=n_sim,
                    device=device,
                    n_particles=int(args.n_particles),
                    n_mh_steps=int(args.n_mh_steps),
                )
                rows.append(row)
                _write_json(
                    OUT_DIR / "progress_summary.json",
                    {
                        "rows": rows,
                        "completed": len(rows),
                        "total_expected": len(args.seeds) * len(args.n_sim) * len(requested_methods),
                    },
                )

    payload = {
        "case": "case01_bimodal_inadequate_simulator",
        "created_by": "run_final_determine.py",
        "seeds": [int(value) for value in args.seeds],
        "n_sim": [int(value) for value in args.n_sim],
        "methods": requested_methods,
        "n_observations": 5,
        "n_particles": int(args.n_particles),
        "n_mh_steps": int(args.n_mh_steps),
        "device": str(device),
        "rows": rows,
        "elapsed_sec": float(time.perf_counter() - start_all),
    }
    summary_path = OUT_DIR / args.summary_name
    _write_json(summary_path, payload)
    print(f"[final_determine] summary={summary_path}", flush=True)


if __name__ == "__main__":
    main()
