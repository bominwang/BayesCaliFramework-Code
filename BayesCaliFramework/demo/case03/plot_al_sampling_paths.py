# -*- coding: utf-8 -*-
"""Plot Case03 active-learning sampling paths in the theta1-theta2 plane."""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.ticker import MaxNLocator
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
FIG_DIR = CASE_DIR / "outputs" / "figures" / "al_sampling_paths"

METHODS = ["okoh", "angular_rtkoh"]
METHOD_TITLES = {
    "okoh": "OKOH",
    "angular_rtkoh": "RTKOH-Angular",
}
PANEL_SPECS = [
    {"batch_index": 0, "label": r"(a) $t=1$"},
    {"batch_index": 4, "label": r"(b) $t=10$"},
    {"batch_index": 9, "label": r"(c) $t=20$"},
]
PAIRWISE_SPECS = [
    {
        "dims": (0, 1),
        "xlabel": r"$x$",
        "ylabel": r"$\theta_1$",
        "title": r"(a) $(x,\theta_1)$ projection",
        "target": "theta1",
    },
    {
        "dims": (0, 2),
        "xlabel": r"$x$",
        "ylabel": r"$\theta_2$",
        "title": r"(b) $(x,\theta_2)$ projection",
        "target": "theta2",
    },
    {
        "dims": (1, 2),
        "xlabel": r"$\theta_1$",
        "ylabel": r"$\theta_2$",
        "title": r"(c) $(\theta_1,\theta_2)$ projection",
        "target": "theta12",
    },
]
TEXT_FONT = "Times New Roman"
PREVIOUS_BLUE = "#155f96"
RECENT_GREEN = "#2ca25f"
SELECTED_RED = "#cf232b"
TARGET_COLOR = "#e31a1c"
METHOD_CMAPS = {
    "okoh": "Purples",
    "angular_rtkoh": "Blues",
}
HEXBIN_VMAX = 4.0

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
        "axes.linewidth": 0.75,
    }
)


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


def _seed_from_path(path: Path) -> int:
    match = re.search(r"_seed(\d+)_", path.name)
    return int(match.group(1)) if match else 0


def _artifact_paths(dirs: list[Path]) -> list[Path]:
    paths: list[Path] = []
    for directory in dirs:
        if not directory.exists():
            raise FileNotFoundError(f"Missing result directory: {directory}")
        paths.extend(sorted(directory.glob("*.pt")))
    if not paths:
        raise FileNotFoundError("No final .pt artifacts found in the requested directories.")
    return sorted(paths, key=lambda p: (_seed_from_path(p), p.name))


def _load_artifact(path: Path) -> dict[str, Any]:
    try:
        data = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        data = torch.load(path, map_location="cpu")
    if not isinstance(data, dict) or "history" not in data:
        raise ValueError(f"Invalid AL artifact: {path}")
    return data


def _initial_theta(data: dict[str, Any]) -> np.ndarray:
    history = list(data.get("history", []))
    if not history:
        return np.empty((0, 2), dtype=float)
    theta = np.asarray(history[0]["training_data"]["theta_sim"], dtype=float).reshape(-1, 2)
    return theta[np.all(np.isfinite(theta), axis=1)]


def _initial_inputs(data: dict[str, Any]) -> np.ndarray:
    history = list(data.get("history", []))
    if not history:
        return np.empty((0, 3), dtype=float)
    training = history[0]["training_data"]
    if "X_sim" in training:
        values = np.asarray(training["X_sim"], dtype=float).reshape(-1, 3)
    else:
        x = np.asarray(training["x_sim"], dtype=float).reshape(-1, 1)
        theta = np.asarray(training["theta_sim"], dtype=float).reshape(-1, 2)
        values = np.hstack([x, theta])
    return values[np.all(np.isfinite(values), axis=1)]


def _selected_inputs_by_round(data: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    rows: list[np.ndarray] = []
    rounds: list[np.ndarray] = []
    for round_idx, record in enumerate(list(data.get("history", [])), start=1):
        selected = record.get("selected")
        if not isinstance(selected, dict) or selected.get("inputs") is None:
            continue
        inputs = np.asarray(selected["inputs"], dtype=float).reshape(-1, 3)
        if inputs.size == 0:
            continue
        finite = np.all(np.isfinite(inputs), axis=1)
        inputs = inputs[finite]
        if inputs.size == 0:
            continue
        rows.append(inputs)
        rounds.append(np.full(inputs.shape[0], float(round_idx), dtype=float))
    if not rows:
        return np.empty((0, 3), dtype=float), np.empty((0,), dtype=float)
    return np.vstack(rows), np.concatenate(rounds)


def _selected_representatives(data: dict[str, Any]) -> np.ndarray:
    """Return one representative selected theta point per batch round."""
    reps: list[np.ndarray] = []
    for record in list(data.get("history", [])):
        selected = record.get("selected")
        if not isinstance(selected, dict) or selected.get("inputs") is None:
            continue
        inputs = np.asarray(selected["inputs"], dtype=float).reshape(-1, 3)
        if inputs.size == 0:
            continue
        reps.append(inputs[0, 1:3].astype(float))
    if not reps:
        return np.empty((0, 2), dtype=float)
    values = np.vstack(reps)
    return values[np.all(np.isfinite(values), axis=1)]


def _prepare_artifacts(method: str, result_dirs: list[Path]) -> list[tuple[Path, dict[str, Any]]]:
    artifacts = [(path, _load_artifact(path)) for path in _artifact_paths(result_dirs)]
    if len(artifacts) != 5:
        print(f"[case03] Warning: expected 5 artifacts for {METHOD_TITLES[method]}, found {len(artifacts)}.")
    return artifacts


def _draw_points(
    ax: plt.Axes,
    *,
    artifacts: list[tuple[Path, dict[str, Any]]],
    batch_index: int,
) -> None:
    initial_rows: list[np.ndarray] = []
    early_rows: list[np.ndarray] = []
    late_rows: list[np.ndarray] = []
    current_rows: list[np.ndarray] = []

    for _, data in artifacts:
        initial = _initial_theta(data)
        selected = _selected_representatives(data)
        if initial.size:
            initial_rows.append(initial)
        if selected.size == 0:
            continue

        max_index = min(int(batch_index), selected.shape[0] - 1)
        if max_index < 0:
            continue
        current_rows.append(selected[max_index : max_index + 1])

        before_current = selected[:max_index]
        if before_current.size:
            early_mask = np.arange(before_current.shape[0]) <= 4
            late_mask = np.arange(before_current.shape[0]) >= 5
            if np.any(early_mask):
                early_rows.append(before_current[early_mask])
            if np.any(late_mask):
                late_rows.append(before_current[late_mask])

    if initial_rows:
        initial = np.vstack(initial_rows)
        ax.scatter(
            initial[:, 0],
            initial[:, 1],
            s=27,
            marker="o",
            facecolors="black",
            edgecolors="black",
            linewidths=0.65,
            alpha=0.98,
            zorder=6,
        )
    if early_rows:
        early = np.vstack(early_rows)
        ax.scatter(
            early[:, 0],
            early[:, 1],
            s=38,
            marker="s",
            facecolors="white",
            edgecolors=PREVIOUS_BLUE,
            linewidths=1.10,
            alpha=0.94,
            zorder=7,
        )
    if late_rows:
        late = np.vstack(late_rows)
        ax.scatter(
            late[:, 0],
            late[:, 1],
            s=48,
            marker="^",
            facecolors="white",
            edgecolors=RECENT_GREEN,
            linewidths=1.18,
            alpha=0.95,
            zorder=8,
        )
    if current_rows:
        current = np.vstack(current_rows)
        ax.scatter(
            current[:, 0],
            current[:, 1],
            s=68,
            marker="o",
            facecolors="white",
            edgecolors=SELECTED_RED,
            linewidths=1.55,
            alpha=0.99,
            zorder=9,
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
    ax.tick_params(axis="both", labelsize=9.2, width=0.75, length=3.2)
    for tick_label in [*ax.get_xticklabels(), *ax.get_yticklabels()]:
        tick_label.set_fontname(TEXT_FONT)


def _pairwise_limits(dim: int) -> tuple[float, float]:
    if dim == 0:
        return float(CASE03.x_bounds[0]), float(CASE03.x_bounds[1])
    bounds = CASE03.theta_bounds[int(dim) - 1]
    return float(bounds[0]), float(bounds[1])


def _draw_pairwise_reference(ax: plt.Axes, spec: dict[str, Any], pseudo_theta: np.ndarray) -> None:
    target = str(spec["target"])
    if target == "theta1":
        ax.axhline(
            float(pseudo_theta[0]),
            color=TARGET_COLOR,
            linestyle=(0, (3.0, 1.5)),
            linewidth=1.12,
            alpha=0.96,
            zorder=9,
        )
    elif target == "theta2":
        ax.axhline(
            float(pseudo_theta[1]),
            color=TARGET_COLOR,
            linestyle=(0, (3.0, 1.5)),
            linewidth=1.12,
            alpha=0.96,
            zorder=9,
        )
    elif target == "theta12":
        ax.axvline(
            float(pseudo_theta[0]),
            color=TARGET_COLOR,
            linestyle=(0, (3.0, 1.5)),
            linewidth=1.05,
            alpha=0.92,
            zorder=9,
        )
        ax.axhline(
            float(pseudo_theta[1]),
            color=TARGET_COLOR,
            linestyle=(0, (3.0, 1.5)),
            linewidth=1.05,
            alpha=0.92,
            zorder=9,
        )
        ax.scatter(
            [float(pseudo_theta[0])],
            [float(pseudo_theta[1])],
            s=76,
            marker="X",
            color=TARGET_COLOR,
            edgecolors="white",
            linewidths=0.55,
            zorder=12,
        )


def _collect_inputs(artifacts: list[tuple[Path, dict[str, Any]]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    initial_rows: list[np.ndarray] = []
    selected_rows: list[np.ndarray] = []
    round_rows: list[np.ndarray] = []
    for _, data in artifacts:
        initial = _initial_inputs(data)
        if initial.size:
            initial_rows.append(initial)
        selected, rounds = _selected_inputs_by_round(data)
        if selected.size:
            selected_rows.append(selected)
            round_rows.append(rounds)
    initial_all = np.vstack(initial_rows) if initial_rows else np.empty((0, 3), dtype=float)
    selected_all = np.vstack(selected_rows) if selected_rows else np.empty((0, 3), dtype=float)
    rounds_all = np.concatenate(round_rows) if round_rows else np.empty((0,), dtype=float)
    return initial_all, selected_all, rounds_all


def _style_pairwise_axes(ax: plt.Axes, spec: dict[str, Any], *, show_ylabel: bool) -> None:
    dim_x, dim_y = tuple(spec["dims"])
    ax.set_xlim(*_pairwise_limits(int(dim_x)))
    ax.set_ylim(*_pairwise_limits(int(dim_y)))
    ax.set_xlabel(str(spec["xlabel"]))
    if show_ylabel:
        ax.set_ylabel(str(spec["ylabel"]))
    else:
        ax.set_ylabel("")
    ax.text(
        0.5,
        -0.38,
        str(spec["title"]),
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=10.0,
        fontname=TEXT_FONT,
        clip_on=False,
    )
    ax.grid(True, color="#e1e1e1", linewidth=0.42, alpha=0.82)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", labelsize=8.5, width=0.70, length=2.8)
    for tick_label in [*ax.get_xticklabels(), *ax.get_yticklabels()]:
        tick_label.set_fontname(TEXT_FONT)


def _draw_pairwise_panel(
    ax: plt.Axes,
    *,
    artifacts: list[tuple[Path, dict[str, Any]]],
    spec: dict[str, Any],
    pseudo_theta: np.ndarray,
    method_cmap: str,
) -> Any | None:
    dim_x, dim_y = tuple(spec["dims"])
    initial, selected, rounds = _collect_inputs(artifacts)
    del rounds
    hexbin = None
    _draw_pairwise_reference(ax, spec, pseudo_theta)
    if initial.size:
        ax.scatter(
            initial[:, int(dim_x)],
            initial[:, int(dim_y)],
            s=8,
            marker="o",
            facecolors="black",
            edgecolors="black",
            linewidths=0.0,
            alpha=0.18,
            zorder=2,
        )
    if selected.size:
        xlim = _pairwise_limits(int(dim_x))
        ylim = _pairwise_limits(int(dim_y))
        hexbin = ax.hexbin(
            selected[:, int(dim_x)],
            selected[:, int(dim_y)],
            gridsize=17,
            extent=(float(xlim[0]), float(xlim[1]), float(ylim[0]), float(ylim[1])),
            mincnt=1,
            cmap=method_cmap,
            vmin=0.0,
            vmax=HEXBIN_VMAX,
            linewidths=0.26,
            edgecolors=(1.0, 1.0, 1.0, 0.78),
            alpha=0.94,
            zorder=4,
        )
    return hexbin


def _hdr_level(density: np.ndarray, mass: float) -> float | None:
    values = np.asarray(density, dtype=float).reshape(-1)
    values = values[np.isfinite(values) & (values > 0.0)]
    if values.size == 0:
        return None
    order = np.argsort(values)[::-1]
    ranked = values[order]
    cumulative = np.cumsum(ranked)
    total = float(cumulative[-1])
    if total <= 0.0:
        return None
    idx = int(np.searchsorted(cumulative / total, float(mass), side="left"))
    idx = int(np.clip(idx, 0, ranked.size - 1))
    return float(ranked[idx])


def _draw_pairwise_density_contours(
    ax: plt.Axes,
    *,
    selected: np.ndarray,
    dims: tuple[int, int],
    method_cmap: str,
) -> None:
    points = np.asarray(selected, dtype=float).reshape(-1, 3)[:, list(dims)]
    points = points[np.all(np.isfinite(points), axis=1)]
    if points.shape[0] < 8:
        return
    if np.linalg.matrix_rank(np.cov(points.T)) < 2:
        return

    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    x_grid = np.linspace(float(xlim[0]), float(xlim[1]), 120)
    y_grid = np.linspace(float(ylim[0]), float(ylim[1]), 120)
    xx, yy = np.meshgrid(x_grid, y_grid)
    eval_points = np.vstack([xx.reshape(-1), yy.reshape(-1)])
    try:
        kde = gaussian_kde(points.T, bw_method=0.28)
        zz = kde(eval_points).reshape(xx.shape)
    except Exception:
        return

    outer = _hdr_level(zz, 0.85)
    inner = _hdr_level(zz, 0.50)
    if outer is None or inner is None or not (outer < inner):
        return
    cmap = plt.get_cmap(method_cmap)
    contour_color = cmap(0.92)
    ax.contour(
        xx,
        yy,
        zz,
        levels=[outer, inner],
        colors=[contour_color, contour_color],
        linewidths=[0.85, 1.35],
        linestyles=[(0, (3.0, 1.7)), "solid"],
        alpha=0.92,
        zorder=6,
    )


def plot_pairwise_method(method: str, *, result_dirs: list[Path], out_dir: Path) -> Path:
    artifacts = _prepare_artifacts(method, result_dirs)
    pseudo_theta = pseudo_true_theta_np().reshape(2)
    method_cmap = METHOD_CMAPS.get(method, "Blues")
    fig = plt.figure(figsize=(6.10, 2.48))
    grid = fig.add_gridspec(
        2,
        3,
        height_ratios=[0.085, 1.0],
        left=0.075,
        right=0.992,
        bottom=0.200,
        top=0.915,
        hspace=0.180,
        wspace=0.310,
    )
    cax = fig.add_subplot(grid[0, :])
    axes = [fig.add_subplot(grid[1, col_idx]) for col_idx in range(3)]
    colorbar_artist = None

    for col_idx, spec in enumerate(PAIRWISE_SPECS):
        ax = axes[col_idx]
        artist = _draw_pairwise_panel(
            ax,
            artifacts=artifacts,
            spec=spec,
            pseudo_theta=pseudo_theta,
            method_cmap=method_cmap,
        )
        if colorbar_artist is None and artist is not None:
            colorbar_artist = artist
        _style_pairwise_axes(ax, spec, show_ylabel=True)

    if colorbar_artist is not None:
        cbar = fig.colorbar(colorbar_artist, cax=cax, orientation="horizontal", extend="max")
        cbar.locator = MaxNLocator(nbins=5, integer=True)
        cbar.update_ticks()
        cbar.ax.xaxis.set_ticks_position("top")
        cbar.ax.xaxis.set_label_position("top")
        cbar.ax.tick_params(labelsize=8.0, width=0.65, length=2.4, pad=1.5)
        for tick_label in cbar.ax.get_xticklabels():
            tick_label.set_fontname(TEXT_FONT)

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"case03_al_sampling_pairwise_{method}.svg"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_method(method: str, *, result_dirs: list[Path], out_dir: Path) -> Path:
    artifacts = _prepare_artifacts(method, result_dirs)
    pseudo_theta = pseudo_true_theta_np().reshape(2)
    fig, axes = plt.subplots(1, 3, figsize=(5.85, 2.10), sharex=False, sharey=False)
    fig.subplots_adjust(left=0.092, right=0.992, bottom=0.295, top=0.965, wspace=0.25)

    for index, (ax, spec) in enumerate(zip(axes, PANEL_SPECS)):
        _draw_points(ax, artifacts=artifacts, batch_index=int(spec["batch_index"]))
        ax.scatter(
            [float(pseudo_theta[0])],
            [float(pseudo_theta[1])],
            s=48,
            marker="X",
            color=TARGET_COLOR,
            linewidths=0.0,
            zorder=6,
        )
        _style_axes(ax, show_ylabel=index == 0)
        ax.text(
            0.5,
            -0.34,
            str(spec["label"]),
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=10.0,
            fontname=TEXT_FONT,
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"case03_al_sampling_{method}_theta_projection.svg"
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
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    batch_id = str(args.batch_id or _latest_finished_batch_id())
    method_dirs = {
        "okoh": [Path(path) for path in args.okoh_dir] if args.okoh_dir else _default_dirs("okoh", batch_id),
        "angular_rtkoh": [Path(path) for path in args.angular_dir] if args.angular_dir else _default_dirs("angular_rtkoh", batch_id),
    }
    for method in args.methods:
        if method not in METHODS:
            raise ValueError(f"unknown method: {method}")
        path = plot_pairwise_method(method, result_dirs=method_dirs[method], out_dir=Path(args.out_dir))
        print(path)


if __name__ == "__main__":
    main()
