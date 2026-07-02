# -*- coding: utf-8 -*-
"""Plot Case03 active-learning posterior KDE grids over selected stages."""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np
import torch
from scipy.stats import gaussian_kde

CASE_DIR = Path(__file__).resolve().parent
ROOT = CASE_DIR.parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(CASE_DIR) not in sys.path:
    sys.path.insert(0, str(CASE_DIR))

from problem_definition import CASE03  # noqa: E402
from case03_run_utils import pseudo_true_theta_np  # noqa: E402


AL_OKOH_DIR = CASE_DIR / "outputs" / "al_mice_okoh"
AL_ANGULAR_DIR = CASE_DIR / "outputs" / "al_mice_angular_rtkoh"
FIG_DIR = CASE_DIR / "outputs" / "figures" / "al_seed_stage_kde"

STAGES = list(range(1, 11))
METHODS = ["okoh", "angular_rtkoh"]
METHOD_TITLES = {
    "okoh": "OKOH",
    "angular_rtkoh": "RTKOH-Angular",
}
METHOD_COLORS = {
    "okoh": "#9467bd",
    "angular_rtkoh": "#0072b2",
}
CONTOUR_LEVELS = [0.25, 0.50, 0.75]
SEED_CONTOUR_COLOR = "0.48"
SEED_CONTOUR_LINEWIDTHS = [0.54, 0.60, 0.66]
SEED_CONTOUR_ALPHA = 0.58
MEAN_CONTOUR_LINEWIDTHS = [0.98, 1.08, 1.18]
MEAN_CONTOUR_HALO_WIDTH = 1.85
TEXT_FONT = "Times New Roman"

plt.rcParams.update(
    {
        "font.family": TEXT_FONT,
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif", "serif"],
        "mathtext.fontset": "custom",
        "mathtext.rm": TEXT_FONT,
        "mathtext.it": f"{TEXT_FONT}:italic",
        "mathtext.bf": f"{TEXT_FONT}:bold",
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "axes.unicode_minus": False,
        "axes.labelsize": 10.0,
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.2,
    }
)


def _load_artifact(path: Path) -> dict[str, Any]:
    try:
        data = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        data = torch.load(path, map_location="cpu")
    if not isinstance(data, dict) or "history" not in data:
        raise ValueError(f"Invalid AL artifact: {path}")
    return data


def _latest_finished_batch_id() -> str:
    logs = sorted((CASE_DIR / "outputs").glob("extra_seed_al_batch_*.log"), key=lambda p: p.stat().st_mtime, reverse=True)
    for path in logs:
        text = path.read_text(encoding="utf-8", errors="ignore")
        if "Batch finished." in text:
            match = re.search(r"extra_seed_al_batch_([0-9_]+)\.log$", path.name)
            if match:
                return match.group(1)
    return "06132341"


def _default_dirs(method: str, batch_id: str) -> list[Path]:
    if method == "okoh":
        dirs = [AL_OKOH_DIR / "init16_b2_al10_np400"]
        dirs.extend(sorted(AL_OKOH_DIR.glob(f"b{batch_id}_s*_al10")))
        return [path for path in dirs if path.exists()]
    if method == "angular_rtkoh":
        dirs = [AL_ANGULAR_DIR / "init16_b2_al10_np400_no_mice_grad"]
        dirs.extend(sorted(AL_ANGULAR_DIR.glob(f"b{batch_id}_s*_al10ng")))
        return [path for path in dirs if path.exists()]
    raise ValueError(f"unknown method: {method}")


def _artifact_paths(dirs: list[Path]) -> list[Path]:
    paths: list[Path] = []
    for directory in dirs:
        if not directory.exists():
            raise FileNotFoundError(f"Missing result directory: {directory}")
        paths.extend(sorted(directory.glob("*.pt")))
    if not paths:
        raise FileNotFoundError("No final .pt artifacts found in the requested directories.")
    return sorted(paths, key=lambda p: (_seed_from_path(p), p.name))


def _seed_from_path(path: Path) -> int:
    match = re.search(r"_seed(\d+)_", path.name)
    if match:
        return int(match.group(1))
    return 0


def _seed_label(data: dict[str, Any], path: Path) -> str:
    seed = data.get("seed")
    if seed is None:
        seeds = data.get("seeds")
        if isinstance(seeds, dict):
            seed = seeds.get("run_seed") or seeds.get("base_seed")
    if seed is None:
        seed = _seed_from_path(path)
    return str(seed)


def _stage_record(data: dict[str, Any], stage: int) -> dict[str, Any]:
    history = list(data.get("history", []))
    for record in history:
        if int(record.get("stage", -1)) == int(stage):
            return record
    if 0 <= int(stage) < len(history):
        return history[int(stage)]
    raise IndexError(f"Requested stage {stage}, but artifact only has {len(history)} history entries.")


def _stage_samples(data: dict[str, Any], stage: int) -> np.ndarray:
    record = _stage_record(data, stage)
    posterior = record.get("posterior", {})
    samples = posterior.get("theta_samples")
    if samples is None:
        raise KeyError(f"Stage {stage} has no posterior theta_samples.")
    samples_np = np.asarray(samples, dtype=float).reshape(-1, 2)
    return samples_np[np.all(np.isfinite(samples_np), axis=1)]


def _bounded_logit(samples: np.ndarray, bounds: tuple[tuple[float, float], tuple[float, float]]) -> np.ndarray:
    values = np.asarray(samples, dtype=float).reshape(-1, 2)
    out = np.empty_like(values)
    eps = 1.0e-8
    for index, (lower, upper) in enumerate(bounds):
        scaled = (values[:, index] - float(lower)) / (float(upper) - float(lower))
        scaled = np.clip(scaled, eps, 1.0 - eps)
        out[:, index] = np.log(scaled / (1.0 - scaled))
    return out


def _bounded_logit_grid(theta1_grid: np.ndarray, theta2_grid: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    bounds = CASE03.theta_bounds
    xx, yy = np.meshgrid(theta1_grid, theta2_grid, indexing="xy")
    points = np.column_stack([xx.reshape(-1), yy.reshape(-1)])
    transformed = _bounded_logit(points, bounds)
    return xx, yy, transformed.T


def _normalize_density(density: np.ndarray | None) -> np.ndarray | None:
    if density is None:
        return None
    density = np.asarray(density, dtype=float)
    density = np.where(np.isfinite(density), np.clip(density, min=0.0), 0.0)
    peak = float(np.nanmax(density))
    if not np.isfinite(peak) or peak <= 0.0:
        return None
    return density / peak


def _density_for_samples(
    samples: np.ndarray,
    grid_transformed: np.ndarray,
    grid_shape: tuple[int, int],
    *,
    kde_bw: float,
) -> np.ndarray | None:
    samples = np.asarray(samples, dtype=float).reshape(-1, 2)
    if samples.shape[0] < 8:
        return None
    try:
        transformed = _bounded_logit(samples, CASE03.theta_bounds)
        kde = gaussian_kde(transformed.T, bw_method=float(kde_bw))
        density = kde(grid_transformed).reshape(grid_shape)
        return _normalize_density(density)
    except Exception:
        return None


def _contour_levels(density: np.ndarray) -> list[float]:
    max_value = float(np.nanmax(density))
    if not np.isfinite(max_value) or max_value <= 0.0:
        return []
    return [level for level in CONTOUR_LEVELS if level < max_value]


def _linewidths_for_levels(levels: list[float], base_widths: list[float]) -> list[float]:
    return base_widths[: len(levels)]


def _add_contour_halo(contour: Any) -> None:
    contour.set_path_effects(
        [
            pe.Stroke(linewidth=MEAN_CONTOUR_HALO_WIDTH, foreground="white"),
            pe.Normal(),
        ]
    )


def _style_axes(ax: plt.Axes, *, show_ylabel: bool) -> None:
    bounds = CASE03.theta_bounds
    ax.set_xlim(float(bounds[0][0]), float(bounds[0][1]))
    ax.set_ylim(float(bounds[1][0]), float(bounds[1][1]))
    ax.set_xlabel(r"$\theta_1$")
    if show_ylabel:
        ax.set_ylabel(r"$\theta_2$")
    else:
        ax.set_ylabel("")
        ax.set_yticklabels([])
    ax.grid(True, color="#dddddd", linewidth=0.45, alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for tick_label in [*ax.get_xticklabels(), *ax.get_yticklabels()]:
        tick_label.set_fontname(TEXT_FONT)


def plot_method(
    method: str,
    *,
    result_dirs: list[Path],
    out_dir: Path,
    kde_bw: float,
    grid_size: int,
    stages: list[int],
) -> Path:
    artifacts = [(path, _load_artifact(path)) for path in _artifact_paths(result_dirs)]
    if len(artifacts) != 5:
        print(f"[case03] Warning: expected 5 artifacts for {METHOD_TITLES[method]}, found {len(artifacts)}.")

    bounds = CASE03.theta_bounds
    theta1_grid = np.linspace(float(bounds[0][0]), float(bounds[0][1]), int(grid_size))
    theta2_grid = np.linspace(float(bounds[1][0]), float(bounds[1][1]), int(grid_size))
    xx, yy, grid_transformed = _bounded_logit_grid(theta1_grid, theta2_grid)
    color = METHOD_COLORS[method]
    pseudo_theta = pseudo_true_theta_np().reshape(2)

    n_cols = 5
    n_rows = int(np.ceil(len(stages) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(9.05, 3.95), sharex=False, sharey=False)
    axes_flat = np.asarray(axes).reshape(-1)
    fig.subplots_adjust(left=0.070, right=0.992, bottom=0.145, top=0.965, wspace=0.22, hspace=0.34)

    for index, (ax, stage) in enumerate(zip(axes_flat, stages)):
        seed_densities: list[np.ndarray] = []
        for _, data in artifacts:
            density = _density_for_samples(
                _stage_samples(data, stage),
                grid_transformed,
                xx.shape,
                kde_bw=float(kde_bw),
            )
            if density is None:
                continue
            seed_densities.append(density)
            levels = _contour_levels(density)
            if levels:
                ax.contour(
                    xx,
                    yy,
                    density,
                    levels=levels,
                    colors=SEED_CONTOUR_COLOR,
                    linewidths=_linewidths_for_levels(levels, SEED_CONTOUR_LINEWIDTHS),
                    alpha=SEED_CONTOUR_ALPHA,
                    linestyles="solid",
                )

        if seed_densities:
            mean_density = _normalize_density(np.mean(np.stack(seed_densities, axis=0), axis=0))
            if mean_density is not None:
                levels = _contour_levels(mean_density)
                if levels:
                    mean_contour = ax.contour(
                        xx,
                        yy,
                        mean_density,
                        levels=levels,
                        colors=color,
                        linewidths=_linewidths_for_levels(levels, MEAN_CONTOUR_LINEWIDTHS),
                        alpha=1.0,
                        linestyles="dashed",
                    )
                    _add_contour_halo(mean_contour)

        ax.scatter(
            [float(pseudo_theta[0])],
            [float(pseudo_theta[1])],
            s=20,
            marker="X",
            color="#000000",
            linewidths=0.0,
            zorder=5,
        )
        _style_axes(ax, show_ylabel=index % n_cols == 0)
        ax.text(
            0.055,
            0.925,
            rf"$t={2 * int(stage)}$",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=20.0,
            fontname=TEXT_FONT,
            color="#d62728",
        )

    for ax in axes_flat[len(stages) :]:
        ax.set_visible(False)

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"case03_al_seed_stage_{method}_theta2d_kde_grid.svg"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _prepare_method_artifacts(method: str, result_dirs: list[Path]) -> list[tuple[Path, dict[str, Any]]]:
    artifacts = [(path, _load_artifact(path)) for path in _artifact_paths(result_dirs)]
    if len(artifacts) != 5:
        print(f"[case03] Warning: expected 5 artifacts for {METHOD_TITLES[method]}, found {len(artifacts)}.")
    return artifacts


def _draw_stage_panel(
    ax: plt.Axes,
    *,
    method: str,
    artifacts: list[tuple[Path, dict[str, Any]]],
    stage: int,
    xx: np.ndarray,
    yy: np.ndarray,
    grid_transformed: np.ndarray,
    kde_bw: float,
    show_ylabel: bool,
) -> None:
    color = METHOD_COLORS[method]
    pseudo_theta = pseudo_true_theta_np().reshape(2)
    seed_densities: list[np.ndarray] = []

    for _, data in artifacts:
        density = _density_for_samples(
            _stage_samples(data, stage),
            grid_transformed,
            xx.shape,
            kde_bw=float(kde_bw),
        )
        if density is None:
            continue
        seed_densities.append(density)
        levels = _contour_levels(density)
        if levels:
            ax.contour(
                xx,
                yy,
                density,
                levels=levels,
                colors=SEED_CONTOUR_COLOR,
                linewidths=_linewidths_for_levels(levels, SEED_CONTOUR_LINEWIDTHS),
                alpha=SEED_CONTOUR_ALPHA,
                linestyles="solid",
            )

    if seed_densities:
        mean_density = _normalize_density(np.mean(np.stack(seed_densities, axis=0), axis=0))
        if mean_density is not None:
            levels = _contour_levels(mean_density)
            if levels:
                mean_contour = ax.contour(
                    xx,
                    yy,
                    mean_density,
                    levels=levels,
                    colors=color,
                    linewidths=_linewidths_for_levels(levels, MEAN_CONTOUR_LINEWIDTHS),
                    alpha=1.0,
                    linestyles="dashed",
                )
                _add_contour_halo(mean_contour)

    ax.scatter(
        [float(pseudo_theta[0])],
        [float(pseudo_theta[1])],
        s=20,
        marker="X",
        color="#000000",
        linewidths=0.0,
        zorder=5,
    )
    _style_axes(ax, show_ylabel=show_ylabel)
    ax.text(
        0.055,
        0.925,
        rf"$t={2 * int(stage)}$",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=20.0,
        fontname=TEXT_FONT,
        color="#d62728",
    )


def plot_combined(
    *,
    method_dirs: dict[str, list[Path]],
    out_dir: Path,
    kde_bw: float,
    grid_size: int,
    stages: list[int],
) -> Path:
    bounds = CASE03.theta_bounds
    theta1_grid = np.linspace(float(bounds[0][0]), float(bounds[0][1]), int(grid_size))
    theta2_grid = np.linspace(float(bounds[1][0]), float(bounds[1][1]), int(grid_size))
    xx, yy, grid_transformed = _bounded_logit_grid(theta1_grid, theta2_grid)
    artifacts_by_method = {
        method: _prepare_method_artifacts(method, method_dirs[method])
        for method in METHODS
        if method in method_dirs
    }

    fig, axes = plt.subplots(2, len(stages), figsize=(9.15, 3.95), sharex=False, sharey=False)
    fig.subplots_adjust(left=0.070, right=0.992, bottom=0.145, top=0.965, wspace=0.22, hspace=0.34)

    row_methods = ["okoh", "angular_rtkoh"]
    for row, method in enumerate(row_methods):
        for col, stage in enumerate(stages):
            _draw_stage_panel(
                axes[row, col],
                method=method,
                artifacts=artifacts_by_method[method],
                stage=int(stage),
                xx=xx,
                yy=yy,
                grid_transformed=grid_transformed,
                kde_bw=float(kde_bw),
                show_ylabel=col == 0,
            )
        axes[row, 0].text(
            -0.35,
            0.50,
            METHOD_TITLES[method],
            transform=axes[row, 0].transAxes,
            ha="center",
            va="center",
            rotation=90,
            fontsize=10.0,
            fontname=TEXT_FONT,
            color=METHOD_COLORS[method],
            clip_on=False,
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "case03_al_seed_stage_okoh_angular_theta2d_kde_grid.svg"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", type=str, nargs="+", default=METHODS)
    parser.add_argument("--batch-id", type=str, default=None, help="Batch id such as 06132341; defaults to latest finished batch.")
    parser.add_argument("--okoh-dir", action="append", default=None, help="OKOH artifact directory. Can be repeated.")
    parser.add_argument("--angular-dir", action="append", default=None, help="AngularRTKOH artifact directory. Can be repeated.")
    parser.add_argument("--out-dir", type=Path, default=FIG_DIR)
    parser.add_argument("--stages", type=int, nargs="+", default=STAGES)
    parser.add_argument("--kde-bw", type=float, default=0.28)
    parser.add_argument("--grid-size", type=int, default=180)
    parser.add_argument("--combined", action="store_true", help="Also write one combined method-by-stage figure.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    batch_id = str(args.batch_id or _latest_finished_batch_id())
    method_dirs = {
        "okoh": [Path(path) for path in args.okoh_dir] if args.okoh_dir else _default_dirs("okoh", batch_id),
        "angular_rtkoh": [Path(path) for path in args.angular_dir] if args.angular_dir else _default_dirs("angular_rtkoh", batch_id),
    }
    if args.combined and all(method in args.methods for method in ["okoh", "angular_rtkoh"]):
        path = plot_combined(
            method_dirs=method_dirs,
            out_dir=Path(args.out_dir),
            kde_bw=float(args.kde_bw),
            grid_size=int(args.grid_size),
            stages=[int(stage) for stage in args.stages],
        )
        print(path)

    for method in args.methods:
        if method not in METHODS:
            raise ValueError(f"unknown method: {method}")
        path = plot_method(
            method,
            result_dirs=method_dirs[method],
            out_dir=Path(args.out_dir),
            kde_bw=float(args.kde_bw),
            grid_size=int(args.grid_size),
            stages=[int(stage) for stage in args.stages],
        )
        print(path)


if __name__ == "__main__":
    main()
