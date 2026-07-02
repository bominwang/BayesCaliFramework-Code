# -*- coding: utf-8 -*-
"""Plot final Case04 lower-triangle posterior KDEs with five DoE realizations."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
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

from case04_run_utils import DEFAULT_FIELD_DOE_SEEDS, DEFAULT_TRAINING_SIZES, THETA_COLUMNS, pseudo_true_theta_np  # noqa: E402
from problem_definition import CASE04  # noqa: E402

BASE_DIR = CASE_DIR / "outputs"
FIG_DIR = BASE_DIR / "final_determine" / "figures"
N_SIM_VALUES = list(DEFAULT_TRAINING_SIZES)
DOE_SEEDS = list(DEFAULT_FIELD_DOE_SEEDS)
METHODS = ["koh", "sgasp", "okoh", "angular_rtkoh"]
METHOD_TITLES = {
    "koh": "KOH",
    "sgasp": "S-GaSP",
    "okoh": "OKOH",
    "angular_rtkoh": "POGC",
}
METHOD_COLORS = {
    "koh": "#d62728",
    "sgasp": "#ff7f0e",
    "okoh": "#9467bd",
    "angular_rtkoh": "#0072b2",
}
PARAM_LABELS = [r"$D_u$", r"$D_v$", r"$F$", r"$k$"]
CONTOUR_LEVELS = [0.25, 0.50, 0.75]
SEED_LINESTYLE = "solid"
MEAN_LINESTYLE = "dashed"
SEED_CONTOUR_COLOR = "0.48"
SEED_CONTOUR_LINEWIDTHS = [0.44, 0.50, 0.56]
SEED_CONTOUR_ALPHA = 0.58
MEAN_CONTOUR_LINEWIDTHS = [0.92, 1.02, 1.12]
MEAN_LINE_HALO_WIDTH = 1.75
TARGET_COLOR = "#000000"
TARGET_LINESTYLE = (0, (2.2, 1.7))
TEXT_FONT = "Times New Roman"

plt.rcParams.update(
    {
        "font.family": TEXT_FONT,
        "font.serif": [TEXT_FONT, "Times", "DejaVu Serif", "serif"],
        "mathtext.fontset": "custom",
        "mathtext.rm": TEXT_FONT,
        "mathtext.it": f"{TEXT_FONT}:italic",
        "mathtext.bf": f"{TEXT_FONT}:bold",
        "svg.fonttype": "none",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.72,
        "axes.unicode_minus": False,
        "axes.labelsize": 9.4,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
    }
)


def _load_artifact(path: Path) -> dict[str, Any]:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _theta_samples(path: Path) -> np.ndarray:
    payload = _load_artifact(path)
    samples = np.asarray(payload["theta_samples"], dtype=float).reshape(-1, 4)
    return samples[np.all(np.isfinite(samples), axis=1)]


def _method_files(method: str, n_sim: int) -> list[Path]:
    folder = BASE_DIR / method
    prefix = method
    pattern = f"case04_{prefix}_nobs036_nsim{int(n_sim):03d}_doeseed*.pt"
    files = sorted(
        path
        for path in folder.glob(pattern)
        if any(f"doeseed{int(seed)}" in path.name for seed in DOE_SEEDS)
    )
    return files


def _bounded_logit(values: np.ndarray, bounds: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    bounds = np.asarray(bounds, dtype=float)
    eps = 1.0e-8
    scaled = (values - bounds[:, 0]) / (bounds[:, 1] - bounds[:, 0])
    scaled = np.clip(scaled, eps, 1.0 - eps)
    return np.log(scaled / (1.0 - scaled))


def _normalize_density(density: np.ndarray | None) -> np.ndarray | None:
    if density is None:
        return None
    density = np.asarray(density, dtype=float)
    density = np.where(np.isfinite(density), np.clip(density, min=0.0), 0.0)
    peak = float(np.nanmax(density))
    if not np.isfinite(peak) or peak <= 0.0:
        return None
    return density / peak


def _contour_levels(density: np.ndarray) -> list[float]:
    max_value = float(np.nanmax(density))
    if not np.isfinite(max_value) or max_value <= 0.0:
        return []
    return [level for level in CONTOUR_LEVELS if level < max_value]


def _linewidths_for_levels(levels: list[float], widths: list[float]) -> list[float]:
    return widths[: len(levels)]


def _add_halo(artist: Any) -> None:
    artist.set_path_effects([pe.Stroke(linewidth=MEAN_LINE_HALO_WIDTH, foreground="white"), pe.Normal()])


def _pair_density(
    samples: np.ndarray,
    *,
    x_index: int,
    y_index: int,
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    bounds: np.ndarray,
    kde_bw: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    xx, yy = np.meshgrid(x_grid, y_grid, indexing="xy")
    points = np.column_stack([xx.reshape(-1), yy.reshape(-1)])
    pair_bounds = bounds[[x_index, y_index]]
    try:
        transformed_samples = _bounded_logit(samples[:, [x_index, y_index]], pair_bounds)
        transformed_grid = _bounded_logit(points, pair_bounds).T
        kde = gaussian_kde(transformed_samples.T, bw_method=float(kde_bw))
        density = kde(transformed_grid).reshape(xx.shape)
        return xx, yy, _normalize_density(density)
    except Exception:
        return xx, yy, None


def _diag_density(
    samples: np.ndarray,
    *,
    index: int,
    grid: np.ndarray,
    bounds: np.ndarray,
    kde_bw: float,
) -> np.ndarray | None:
    one_bounds = bounds[[index]]
    try:
        transformed_samples = _bounded_logit(samples[:, [index]], one_bounds).reshape(1, -1)
        transformed_grid = _bounded_logit(grid.reshape(-1, 1), one_bounds).reshape(1, -1)
        kde = gaussian_kde(transformed_samples, bw_method=float(kde_bw))
        density = kde(transformed_grid).reshape(-1)
        return _normalize_density(density)
    except Exception:
        return None


def _style_pair_axis(ax: plt.Axes, *, x_index: int, y_index: int, bounds: np.ndarray, show_ylabel: bool) -> None:
    ax.set_xlim(float(bounds[x_index, 0]), float(bounds[x_index, 1]))
    ax.set_ylim(float(bounds[y_index, 0]), float(bounds[y_index, 1]))
    ax.set_xlabel(PARAM_LABELS[x_index])
    if show_ylabel:
        ax.set_ylabel(PARAM_LABELS[y_index])
    else:
        ax.set_ylabel("")
        ax.set_yticklabels([])
    ax.grid(True, color="#dddddd", linewidth=0.38, alpha=0.72)
    for tick_label in [*ax.get_xticklabels(), *ax.get_yticklabels()]:
        tick_label.set_fontname(TEXT_FONT)
    ax.tick_params(length=2.1, width=0.58, pad=1.2)


def _style_diag_axis(ax: plt.Axes, *, index: int, bounds: np.ndarray) -> None:
    ax.set_xlim(float(bounds[index, 0]), float(bounds[index, 1]))
    ax.set_ylim(0.0, 1.08)
    ax.set_xlabel(PARAM_LABELS[index])
    ax.set_yticks([])
    ax.grid(True, axis="x", color="#dddddd", linewidth=0.38, alpha=0.72)
    for tick_label in ax.get_xticklabels():
        tick_label.set_fontname(TEXT_FONT)
    ax.tick_params(length=2.1, width=0.58, pad=1.2)


def plot_method_nsim(method: str, n_sim: int, *, kde_bw: float = 0.28, grid_size: int = 180) -> Path:
    files = _method_files(method, n_sim)
    if len(files) != len(DOE_SEEDS):
        raise RuntimeError(f"{method}, n_sim={n_sim}: expected {len(DOE_SEEDS)} seed files, found {len(files)}")
    samples_by_seed = [_theta_samples(path) for path in files]
    bounds = np.asarray(CASE04.theta_bounds, dtype=float)
    pseudo_theta = pseudo_true_theta_np().reshape(4)
    color = METHOD_COLORS[method]

    fig, axes = plt.subplots(4, 4, figsize=(4.75, 4.45), sharex=False, sharey=False)
    fig.subplots_adjust(left=0.105, right=0.985, bottom=0.105, top=0.925, wspace=0.17, hspace=0.17)

    grids = [
        np.linspace(float(bounds[index, 0]), float(bounds[index, 1]), int(grid_size))
        for index in range(4)
    ]

    for row in range(4):
        for col in range(4):
            ax = axes[row, col]
            if row < col:
                ax.axis("off")
                continue

            if row == col:
                seed_densities: list[np.ndarray] = []
                for samples in samples_by_seed:
                    density = _diag_density(
                        samples,
                        index=col,
                        grid=grids[col],
                        bounds=bounds,
                        kde_bw=float(kde_bw),
                    )
                    if density is None:
                        continue
                    seed_densities.append(density)
                    ax.plot(
                        grids[col],
                        density,
                        color=SEED_CONTOUR_COLOR,
                        linewidth=0.50,
                        alpha=SEED_CONTOUR_ALPHA,
                        linestyle=SEED_LINESTYLE,
                    )
                if seed_densities:
                    mean_density = _normalize_density(np.mean(np.stack(seed_densities, axis=0), axis=0))
                    if mean_density is not None:
                        mean_line = ax.plot(
                            grids[col],
                            mean_density,
                            color=color,
                            linewidth=1.05,
                            alpha=1.0,
                            linestyle=MEAN_LINESTYLE,
                        )[0]
                        _add_halo(mean_line)
                ax.axvline(
                    float(pseudo_theta[col]),
                    color=TARGET_COLOR,
                    linestyle=TARGET_LINESTYLE,
                    linewidth=0.86,
                    zorder=5,
                )
                _style_diag_axis(ax, index=col, bounds=bounds)
            else:
                seed_densities: list[np.ndarray] = []
                xx_ref = yy_ref = None
                for samples in samples_by_seed:
                    xx, yy, density = _pair_density(
                        samples,
                        x_index=col,
                        y_index=row,
                        x_grid=grids[col],
                        y_grid=grids[row],
                        bounds=bounds,
                        kde_bw=float(kde_bw),
                    )
                    xx_ref, yy_ref = xx, yy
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
                            linestyles=SEED_LINESTYLE,
                        )
                if seed_densities and xx_ref is not None and yy_ref is not None:
                    mean_density = _normalize_density(np.mean(np.stack(seed_densities, axis=0), axis=0))
                    if mean_density is not None:
                        levels = _contour_levels(mean_density)
                        if levels:
                            mean_contour = ax.contour(
                                xx_ref,
                                yy_ref,
                                mean_density,
                                levels=levels,
                                colors=color,
                                linewidths=_linewidths_for_levels(levels, MEAN_CONTOUR_LINEWIDTHS),
                                alpha=1.0,
                                linestyles=MEAN_LINESTYLE,
                            )
                            _add_halo(mean_contour)
                ax.scatter(
                    [float(pseudo_theta[col])],
                    [float(pseudo_theta[row])],
                    s=18,
                    marker="X",
                    color=TARGET_COLOR,
                    linewidths=0.0,
                    zorder=5,
                )
                _style_pair_axis(ax, x_index=col, y_index=row, bounds=bounds, show_ylabel=col == 0)

            if row < 3:
                ax.set_xticklabels([])
                ax.set_xlabel("")
            if row == col and col != 0:
                ax.set_ylabel("")
            if row > col and col != 0:
                ax.set_yticklabels([])

    fig.suptitle(f"{METHOD_TITLES[method]}, $m={int(n_sim)}$", y=0.985, fontsize=10.2, fontname=TEXT_FONT)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"case04_final_determine_{method}_posterior_lower_triangle_kde_nsim{int(n_sim):03d}"
    svg_path = FIG_DIR / f"{stem}.svg"
    fig.savefig(svg_path, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=260, bbox_inches="tight")
    plt.close(fig)
    return svg_path


def _mean_diag_density_by_method(
    method: str,
    n_sim: int,
    *,
    param_index: int,
    grid: np.ndarray,
    bounds: np.ndarray,
    kde_bw: float,
) -> np.ndarray | None:
    files = _method_files(method, n_sim)
    if len(files) != len(DOE_SEEDS):
        raise RuntimeError(f"{method}, n_sim={n_sim}: expected {len(DOE_SEEDS)} seed files, found {len(files)}")

    densities: list[np.ndarray] = []
    for path in files:
        density = _diag_density(
            _theta_samples(path),
            index=param_index,
            grid=grid,
            bounds=bounds,
            kde_bw=float(kde_bw),
        )
        if density is not None:
            densities.append(density)
    if not densities:
        return None
    return _normalize_density(np.mean(np.stack(densities, axis=0), axis=0))


def plot_marginal_method_summary_nsim(
    n_sim: int = 256,
    *,
    kde_bw: float = 0.28,
    grid_size: int = 240,
) -> Path:
    bounds = np.asarray(CASE04.theta_bounds, dtype=float)
    pseudo_theta = pseudo_true_theta_np().reshape(4)
    grids = [
        np.linspace(float(bounds[index, 0]), float(bounds[index, 1]), int(grid_size))
        for index in range(4)
    ]

    fig, axes = plt.subplots(1, 4, figsize=(7.45, 1.88), sharey=True)
    fig.subplots_adjust(left=0.055, right=0.992, bottom=0.255, top=0.785, wspace=0.18)

    panel_labels = ["(a)", "(b)", "(c)", "(d)"]
    for index, ax in enumerate(axes):
        for method in METHODS:
            density = _mean_diag_density_by_method(
                method,
                int(n_sim),
                param_index=index,
                grid=grids[index],
                bounds=bounds,
                kde_bw=float(kde_bw),
            )
            if density is None:
                continue
            line = ax.plot(
                grids[index],
                density,
                color=METHOD_COLORS[method],
                linewidth=1.22,
                linestyle=MEAN_LINESTYLE,
                alpha=1.0,
                label=METHOD_TITLES[method],
            )[0]
            _add_halo(line)

        ax.axvline(
            float(pseudo_theta[index]),
            color=TARGET_COLOR,
            linestyle=TARGET_LINESTYLE,
            linewidth=0.92,
            zorder=5,
        )
        ax.set_xlim(float(bounds[index, 0]), float(bounds[index, 1]))
        ax.set_ylim(0.0, 1.08)
        ax.set_xlabel(PARAM_LABELS[index])
        ax.set_title(f"{panel_labels[index]} {PARAM_LABELS[index]}", fontsize=9.8, fontname=TEXT_FONT, pad=5.0)
        ax.grid(True, axis="x", color="#dddddd", linewidth=0.38, alpha=0.72)
        ax.grid(True, axis="y", color="#e6e6e6", linewidth=0.34, alpha=0.64)
        ax.tick_params(length=2.2, width=0.58, pad=1.3)
        for tick_label in [*ax.get_xticklabels(), *ax.get_yticklabels()]:
            tick_label.set_fontname(TEXT_FONT)
        if index == 0:
            ax.set_ylabel("Normalized KDE", fontsize=8.4, fontname=TEXT_FONT)
        else:
            ax.set_ylabel("")

    axes[-1].legend(
        loc="upper right",
        bbox_to_anchor=(1.02, 1.02),
        fontsize=6.8,
        frameon=False,
        handlelength=1.8,
        handletextpad=0.45,
        borderaxespad=0.0,
    )
    fig.suptitle(f"Posterior marginal KDEs for Example 4, $m={int(n_sim)}$", y=0.975, fontsize=10.0, fontname=TEXT_FONT)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"case04_final_determine_marginal_kde_methods_nsim{int(n_sim):03d}"
    svg_path = FIG_DIR / f"{stem}.svg"
    fig.savefig(svg_path, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return svg_path


def plot_method_marginal_nsim(
    method: str,
    n_sim: int = 256,
    *,
    kde_bw: float = 0.28,
    grid_size: int = 240,
) -> Path:
    if method not in METHODS:
        raise ValueError(f"unknown method: {method}")
    files = _method_files(method, int(n_sim))
    if len(files) != len(DOE_SEEDS):
        raise RuntimeError(f"{method}, n_sim={n_sim}: expected {len(DOE_SEEDS)} seed files, found {len(files)}")

    samples_by_seed = [_theta_samples(path) for path in files]
    bounds = np.asarray(CASE04.theta_bounds, dtype=float)
    pseudo_theta = pseudo_true_theta_np().reshape(4)
    color = METHOD_COLORS[method]
    grids = [
        np.linspace(float(bounds[index, 0]), float(bounds[index, 1]), int(grid_size))
        for index in range(4)
    ]

    fig, axes = plt.subplots(1, 4, figsize=(7.25, 2.05), sharey=True)
    fig.subplots_adjust(left=0.068, right=0.99, bottom=0.32, top=0.96, wspace=0.25)

    for index, ax in enumerate(axes):
        seed_densities: list[np.ndarray] = []
        for samples in samples_by_seed:
            density = _diag_density(
                samples,
                index=index,
                grid=grids[index],
                bounds=bounds,
                kde_bw=float(kde_bw),
            )
            if density is None:
                continue
            seed_densities.append(density)
            ax.plot(
                grids[index],
                density,
                color=SEED_CONTOUR_COLOR,
                linewidth=0.50,
                alpha=SEED_CONTOUR_ALPHA,
                linestyle=SEED_LINESTYLE,
            )

        if seed_densities:
            mean_density = _normalize_density(np.mean(np.stack(seed_densities, axis=0), axis=0))
            if mean_density is not None:
                mean_line = ax.plot(
                    grids[index],
                    mean_density,
                    color=color,
                    linewidth=1.10,
                    alpha=1.0,
                    linestyle=MEAN_LINESTYLE,
                )[0]
                _add_halo(mean_line)

        ax.axvline(
            float(pseudo_theta[index]),
            color=TARGET_COLOR,
            linestyle=TARGET_LINESTYLE,
            linewidth=0.86,
            zorder=5,
        )
        ax.set_xlim(float(bounds[index, 0]), float(bounds[index, 1]))
        ax.set_ylim(0.0, 1.08)
        ax.set_xlabel(PARAM_LABELS[index])
        ax.set_yticks([])
        if index == 0:
            ax.set_ylabel("Kernel density", fontsize=9.4, fontname=TEXT_FONT)
        else:
            ax.set_ylabel("")
        ax.grid(True, axis="x", color="#dddddd", linewidth=0.38, alpha=0.72)
        ax.tick_params(length=2.2, width=0.58, pad=1.3)
        for tick_label in [*ax.get_xticklabels(), *ax.get_yticklabels()]:
            tick_label.set_fontname(TEXT_FONT)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"case04_final_determine_{method}_posterior_marginal_kde_nsim{int(n_sim):03d}"
    svg_path = FIG_DIR / f"{stem}.svg"
    fig.savefig(svg_path, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return svg_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", type=str, nargs="+", default=METHODS)
    parser.add_argument("--n-sim", type=int, nargs="+", default=N_SIM_VALUES)
    parser.add_argument("--kde-bw", type=float, default=0.28)
    parser.add_argument("--grid-size", type=int, default=180)
    parser.add_argument("--marginal-summary-n-sim", type=int, default=None)
    parser.add_argument("--method-marginal-n-sim", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for method in args.methods:
        if method not in METHODS:
            raise ValueError(f"unknown method: {method}")
        for n_sim in args.n_sim:
            path = plot_method_nsim(method, int(n_sim), kde_bw=float(args.kde_bw), grid_size=int(args.grid_size))
            print(path)
    if args.marginal_summary_n_sim is not None:
        path = plot_marginal_method_summary_nsim(
            int(args.marginal_summary_n_sim),
            kde_bw=float(args.kde_bw),
            grid_size=max(int(args.grid_size), 240),
        )
        print(path)
    if args.method_marginal_n_sim is not None:
        for method in args.methods:
            if method not in METHODS:
                raise ValueError(f"unknown method: {method}")
            path = plot_method_marginal_nsim(
                method,
                int(args.method_marginal_n_sim),
                kde_bw=float(args.kde_bw),
                grid_size=max(int(args.grid_size), 240),
            )
            print(path)


if __name__ == "__main__":
    main()
