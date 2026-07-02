# -*- coding: utf-8 -*-
"""Plot Case02 AL samples on labeled uncertainty contours as separate 1x3 panels."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from plot_al_showcase import (
    CASE02,
    OKOH_COLOR,
    OKOH_REP,
    OUT_DIR,
    POGC_COLOR,
    POGC_REP,
    REFERENCE_BLUE,
    SELECTED_RED,
    fit_stage_emulator,
    load_artifact,
    selected_until,
    stage_training,
    std_surface,
)


plt.rcParams.update(
    {
        "font.family": "Times New Roman",
        "mathtext.fontset": "stix",
        "axes.unicode_minus": False,
        "svg.fonttype": "none",
        "font.size": 8.2,
        "axes.linewidth": 0.7,
    }
)


PREVIOUS_BLUE = "#155f96"
RECENT_GREEN = "#2ca25f"


def _draw_points(
    ax: plt.Axes,
    points: np.ndarray,
    *,
    marker: str,
    edgecolor: str,
    facecolor: str,
    size: float,
    linewidth: float,
    alpha: float,
    zorder: int,
) -> None:
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    if points.size == 0:
        return
    ax.scatter(
        points[:, 0],
        points[:, 1],
        s=size,
        marker=marker,
        facecolors=facecolor,
        edgecolors=edgecolor,
        linewidths=linewidth,
        alpha=alpha,
        zorder=zorder,
    )


def _stage_panel(
    ax: plt.Axes,
    data: dict,
    stage_idx: int,
    *,
    device: torch.device,
    method_color: str,
    panel_idx: int,
    n_grid: int = 150,
) -> None:
    config = data.get("config", {})
    kernel = str(config.get("emulator_kernel", "matern"))
    adam_steps = int(config.get("emulator_adam_steps", 80))
    stage = data["history"][stage_idx]
    emulator = fit_stage_emulator(stage, kernel=kernel, adam_steps=adam_steps, device=device)
    xx, tt, zz = std_surface(emulator, n_grid=n_grid, device=device)

    contour_levels = [0.20, 0.40, 0.60, 0.80]
    cs = ax.contour(
        xx,
        tt,
        zz,
        levels=contour_levels,
        colors="black",
        linewidths=0.58,
        alpha=0.58,
        zorder=1,
    )
    ax.clabel(
        cs,
        inline=True,
        inline_spacing=2,
        fmt="%.1f",
        fontsize=5.9,
        colors="black",
    )
    for theta_ref in (1.0, 2.0):
        ax.axhline(theta_ref, color=REFERENCE_BLUE, linestyle=(0, (2.2, 1.5)), linewidth=0.85, alpha=0.78, zorder=2)

    training = stage_training(stage)
    n_initial = int(np.asarray(data["history"][0]["training_data"]["X_sim"]).reshape(-1, 2).shape[0])
    initial = training[:n_initial]
    previous, current = selected_until(data, stage_idx)

    _draw_points(
        ax,
        initial,
        marker="o",
        edgecolor="black",
        facecolor="black",
        size=27,
        linewidth=0.65,
        alpha=0.98,
        zorder=6,
    )
    if panel_idx == 1:
        _draw_points(
            ax,
            previous,
            marker="s",
            edgecolor=PREVIOUS_BLUE,
            facecolor="white",
            size=38,
            linewidth=1.10,
            alpha=0.94,
            zorder=7,
        )
    elif panel_idx == 2:
        older = previous[:5]
        recent = previous[5:]
        _draw_points(
            ax,
            older,
            marker="s",
            edgecolor=PREVIOUS_BLUE,
            facecolor="white",
            size=38,
            linewidth=1.10,
            alpha=0.94,
            zorder=7,
        )
        _draw_points(
            ax,
            recent,
            marker="^",
            edgecolor=RECENT_GREEN,
            facecolor="white",
            size=48,
            linewidth=1.18,
            alpha=0.95,
            zorder=8,
        )
    if current is not None:
        _draw_points(
            ax,
            current,
            marker="o",
            edgecolor=SELECTED_RED,
            facecolor="white",
            size=68,
            linewidth=1.55,
            alpha=0.99,
            zorder=9,
        )

    ax.set_xlim(*CASE02.x_bounds)
    ax.set_ylim(*CASE02.theta_bounds)
    ax.set_xticks([0.0, 0.5, 1.0])
    ax.set_yticks([0.0, 1.0, 2.0, 3.0])
    ax.tick_params(width=0.6, length=2.5, labelsize=7.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_method(data: dict, *, label: str, color: str, out_dir: Path, device: torch.device) -> Path:
    stages = [0, 4, 9]
    fig, axes = plt.subplots(1, 3, figsize=(6.25, 2.35), sharex=True, sharey=True)
    for panel_idx, (ax, stage_idx) in enumerate(zip(axes, stages)):
        _stage_panel(ax, data, stage_idx, device=device, method_color=color, panel_idx=panel_idx)
    axes[0].set_ylabel(r"$\theta$")
    for ax in axes:
        ax.set_xlabel(r"$x$")
    panel_labels = ["(a) t = 1", "(b) t = 5", "(c) t = 10"]
    for idx, ax in enumerate(axes):
        ax.text(
            0.5,
            -0.32,
            panel_labels[idx],
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=9.0,
            color="black",
            clip_on=False,
        )
    fig.subplots_adjust(left=0.070, right=0.995, bottom=0.285, top=0.965, wspace=0.085)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"case02_al_sampling_contour_points_{label.lower()}.svg"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    device = torch.device("cpu")
    outputs = [
        plot_method(load_artifact(OKOH_REP), label="OKOH", color=OKOH_COLOR, out_dir=OUT_DIR, device=device),
        plot_method(load_artifact(POGC_REP), label="POGC", color=POGC_COLOR, out_dir=OUT_DIR, device=device),
    ]
    for path in outputs:
        print(f"[case02] wrote {path}")


if __name__ == "__main__":
    main()
