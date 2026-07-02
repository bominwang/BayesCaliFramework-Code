# -*- coding: utf-8 -*-
"""Summarize Case04 final posterior identifiability by compact heatmaps."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import Normalize
from mpl_toolkits.axes_grid1 import make_axes_locatable

CASE_DIR = Path(__file__).resolve().parent
ROOT = CASE_DIR.parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(CASE_DIR) not in sys.path:
    sys.path.insert(0, str(CASE_DIR))

from case04_run_utils import DEFAULT_FIELD_DOE_SEEDS, DEFAULT_TRAINING_SIZES, pseudo_true_theta_np  # noqa: E402
from problem_definition import CASE04  # noqa: E402

BASE_DIR = CASE_DIR / "outputs"
FIG_DIR = BASE_DIR / "final_determine" / "figures"

METHODS = ["koh", "sgasp", "okoh", "angular_rtkoh"]
METHOD_LABELS = {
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
        "pdf.fonttype": 42,
        "axes.linewidth": 0.72,
        "axes.unicode_minus": False,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.5,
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
    pattern = f"case04_{method}_nobs036_nsim{int(n_sim):03d}_doeseed*.pt"
    return sorted(
        path
        for path in folder.glob(pattern)
        if any(f"doeseed{int(seed)}" in path.name for seed in DEFAULT_FIELD_DOE_SEEDS)
    )


def _compute_metric_arrays() -> dict[str, np.ndarray]:
    """Return metric arrays with shape (metric, method, parameter, n_sim)."""
    bounds = np.asarray(CASE04.theta_bounds, dtype=float)
    prior_width = bounds[:, 1] - bounds[:, 0]
    target = pseudo_true_theta_np().reshape(4)
    n_methods = len(METHODS)
    n_params = len(PARAM_LABELS)
    n_sizes = len(DEFAULT_TRAINING_SIZES)

    posterior_width = np.full((n_methods, n_params, n_sizes), np.nan, dtype=float)
    target_offset = np.full_like(posterior_width, np.nan)
    doe_sensitivity = np.full_like(posterior_width, np.nan)

    for method_index, method in enumerate(METHODS):
        for size_index, n_sim in enumerate(DEFAULT_TRAINING_SIZES):
            files = _method_files(method, int(n_sim))
            if len(files) == 0:
                continue

            widths = []
            offsets = []
            medians = []
            for path in files:
                samples = _theta_samples(path)
                if samples.size == 0:
                    continue
                q05 = np.quantile(samples, 0.05, axis=0)
                q95 = np.quantile(samples, 0.95, axis=0)
                median = np.median(samples, axis=0)
                widths.append((q95 - q05) / prior_width)
                offsets.append(np.abs(median - target) / prior_width)
                medians.append(median)

            if not widths:
                continue

            widths_arr = np.asarray(widths, dtype=float)
            offsets_arr = np.asarray(offsets, dtype=float)
            medians_arr = np.asarray(medians, dtype=float)

            posterior_width[method_index, :, size_index] = np.nanmean(widths_arr, axis=0)
            target_offset[method_index, :, size_index] = np.nanmean(offsets_arr, axis=0)
            if medians_arr.shape[0] > 1:
                doe_sensitivity[method_index, :, size_index] = np.nanstd(medians_arr, axis=0, ddof=1) / prior_width
            else:
                doe_sensitivity[method_index, :, size_index] = 0.0

    return {
        "posterior_width": posterior_width,
        "target_offset": target_offset,
        "doe_sensitivity": doe_sensitivity,
    }


def _flatten_by_method_parameter(values: np.ndarray) -> np.ndarray:
    rows = []
    for method_index in range(values.shape[0]):
        for param_index in range(values.shape[1]):
            rows.append(values[method_index, param_index, :])
    return np.asarray(rows, dtype=float)


def _annotate_cells(ax: plt.Axes, data: np.ndarray) -> None:
    finite = data[np.isfinite(data)]
    if finite.size == 0:
        return
    threshold = np.nanmin(finite) + 0.58 * (np.nanmax(finite) - np.nanmin(finite))
    for row in range(data.shape[0]):
        for col in range(data.shape[1]):
            value = data[row, col]
            if not np.isfinite(value):
                continue
            color = "white" if value >= threshold else "black"
            ax.text(
                col,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=5.2,
                color=color,
                fontname=TEXT_FONT,
            )


def _style_heatmap_axis(ax: plt.Axes, title: str, show_ylabels: bool) -> None:
    n_rows = len(METHODS) * len(PARAM_LABELS)
    ax.set_title(title, fontsize=9.5, fontname=TEXT_FONT, pad=7)
    ax.set_xticks(np.arange(len(DEFAULT_TRAINING_SIZES)))
    ax.set_xticklabels([str(int(value)) for value in DEFAULT_TRAINING_SIZES])
    ax.set_xlabel(r"Simulator training size $m$", fontsize=8.2, fontname=TEXT_FONT)
    ax.set_yticks(np.arange(n_rows))
    if show_ylabels:
        labels = []
        for method in METHODS:
            labels.extend([f"{METHOD_LABELS[method]}  {label}" for label in PARAM_LABELS])
        ax.set_yticklabels(labels)
        for tick, row in zip(ax.get_yticklabels(), range(n_rows)):
            method = METHODS[row // len(PARAM_LABELS)]
            tick.set_color(METHOD_COLORS[method])
    else:
        ax.set_yticklabels([])
    ax.tick_params(length=0.0, pad=2)

    for row in range(0, n_rows + 1, len(PARAM_LABELS)):
        ax.axhline(row - 0.5, color="white", linewidth=1.2)
        ax.axhline(row - 0.5, color="#202020", linewidth=0.25, alpha=0.55)
    for col in range(len(DEFAULT_TRAINING_SIZES) + 1):
        ax.axvline(col - 0.5, color="white", linewidth=0.65)

    for spine in ax.spines.values():
        spine.set_visible(False)


def _add_colorbar(ax: plt.Axes, image: Any, label: str) -> None:
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="3.2%", pad=0.05)
    cb = ax.figure.colorbar(image, cax=cax)
    cb.ax.tick_params(labelsize=6.6, length=2.0, width=0.45)
    cb.outline.set_linewidth(0.45)
    cb.set_label(label, fontsize=7.0, fontname=TEXT_FONT, labelpad=4)


def plot_identifiability_heatmap() -> Path:
    metrics = _compute_metric_arrays()
    panels = [
        (
            "Posterior width",
            _flatten_by_method_parameter(metrics["posterior_width"]),
            "Normalized 90% width",
            "YlGnBu",
        ),
        (
            "Target offset",
            _flatten_by_method_parameter(metrics["target_offset"]),
            "Normalized median offset",
            "YlOrRd",
        ),
        (
            "DoE sensitivity",
            _flatten_by_method_parameter(metrics["doe_sensitivity"]),
            "Std. of DoE medians",
            "PuRd",
        ),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(9.6, 4.65), constrained_layout=False)
    fig.subplots_adjust(left=0.105, right=0.965, bottom=0.11, top=0.89, wspace=0.42)

    for index, (ax, (title, data, cbar_label, cmap)) in enumerate(zip(axes, panels)):
        vmax = float(np.nanmax(data))
        vmax = max(vmax, 1.0e-6)
        image = ax.imshow(data, aspect="auto", cmap=cmap, norm=Normalize(vmin=0.0, vmax=vmax))
        _style_heatmap_axis(ax, title, show_ylabels=index == 0)
        _annotate_cells(ax, data)
        _add_colorbar(ax, image, cbar_label)
        ax.text(
            -0.13,
            1.03,
            chr(ord("a") + index),
            transform=ax.transAxes,
            fontsize=10.5,
            fontweight="bold",
            fontname=TEXT_FONT,
            ha="left",
            va="bottom",
        )

    fig.suptitle("Example 4 posterior identifiability summary", fontsize=10.4, fontname=TEXT_FONT, y=0.975)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    stem = "case04_final_determine_identifiability_heatmap"
    svg_path = FIG_DIR / f"{stem}.svg"
    fig.savefig(svg_path, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return svg_path


def main() -> None:
    path = plot_identifiability_heatmap()
    print(path)


if __name__ == "__main__":
    main()
