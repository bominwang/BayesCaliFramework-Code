# -*- coding: utf-8 -*-
"""Plot Case01 AL samples on labeled uncertainty contours as separate 1x3 panels."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import matplotlib

CASE_DIR = Path(__file__).resolve().parent
ROOT = CASE_DIR.parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(CASE_DIR) not in sys.path:
    sys.path.insert(0, str(CASE_DIR))

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from BayesCaliFramework.Simulator.gp_model import GPModelConfig
from BayesCaliFramework.Simulator.gp_training import ScalarEmulator, ScalarEmulatorConfig
from case01_run_utils import CASE01


OKOH_REP = (
    CASE_DIR
    / "outputs"
    / "al_mice_okoh"
    / "nobs5_ninit4_b1_iter10_tmcmc400_mh5_mice_single"
    / "case01_al_mice_okoh_nobs005_ninit004_nstop014_seed20265560_nobs5_ninit4_b1_iter10_tmcmc400_mh5_mice_single.pt"
)
POGC_REP = (
    CASE_DIR
    / "outputs"
    / "al_mice_pogc"
    / "nobs5_ninit4_b1_iter10_tmcmc400_mh5_mice_single"
    / "case01_al_mice_pogc_nobs005_ninit004_nstop014_seed20265560_nobs5_ninit4_b1_iter10_tmcmc400_mh5_mice_single.pt"
)
OUT_DIR = CASE_DIR / "outputs" / "figures" / "case01_al_sampling_contour_points"

REFERENCE_THETA_VALUES = (0.0, 1.0)
PREVIOUS_BLUE = "#155f96"
RECENT_GREEN = "#2ca25f"
SELECTED_RED = "#cf232b"


plt.rcParams.update(
    {
        "font.family": "Times New Roman",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif", "serif"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Times New Roman",
        "mathtext.it": "Times New Roman:italic",
        "mathtext.bf": "Times New Roman:bold",
        "axes.unicode_minus": False,
        "svg.fonttype": "none",
        "font.size": 9.2,
        "axes.labelsize": 10.0,
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.2,
        "axes.linewidth": 0.7,
    }
)


def load_artifact(path: Path) -> dict[str, Any]:
    data = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(data, dict) or "history" not in data:
        raise ValueError(f"Invalid artifact: {path}")
    return data


def fit_stage_emulator(stage: dict[str, Any], *, kernel: str, adam_steps: int, device: torch.device) -> ScalarEmulator:
    training = stage["training_data"]
    gp_config = GPModelConfig(
        kernel=kernel,  # type: ignore[arg-type]
        matern_nu=2.5,
        use_ard=True,
        learn_noise=False,
        deterministic_noise=float(CASE01.emulator_nugget),
        normalize_inputs=True,
        standardize_outputs=True,
        adam_steps=int(adam_steps),
    )
    emulator = ScalarEmulator(
        ScalarEmulatorConfig(
            gp_config=gp_config,
            dtype=torch.float64,
            device=device,
            verbose=False,
        )
    )
    emulator.fit(
        torch.as_tensor(training["x_sim"], dtype=torch.float64, device=device),
        torch.as_tensor(training["theta_sim"], dtype=torch.float64, device=device),
        torch.as_tensor(training["y_sim"], dtype=torch.float64, device=device),
    )
    return emulator


def std_surface(emulator: ScalarEmulator, *, n_grid: int, device: torch.device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_grid = np.linspace(CASE01.x_bounds[0], CASE01.x_bounds[1], int(n_grid))
    theta_grid = np.linspace(CASE01.theta_bounds[0], CASE01.theta_bounds[1], int(n_grid))
    xx, tt = np.meshgrid(x_grid, theta_grid)
    x_flat = torch.as_tensor(xx.reshape(-1, 1), dtype=torch.float64, device=device)
    theta_flat = torch.as_tensor(tt.reshape(-1, 1), dtype=torch.float64, device=device)
    with torch.no_grad():
        _, std = emulator.predict(x_flat, theta_flat, return_std=True)
    zz = std.detach().cpu().numpy().reshape(xx.shape)
    peak = float(np.nanmax(zz)) if np.isfinite(zz).any() else 0.0
    if peak > 0.0:
        zz = zz / peak
    return xx, tt, zz


def stage_training(stage: dict[str, Any]) -> np.ndarray:
    return np.asarray(stage["training_data"]["X_sim"], dtype=float).reshape(-1, 2)


def stage_selected(stage: dict[str, Any]) -> np.ndarray | None:
    selected = stage.get("selected")
    if not isinstance(selected, dict) or selected.get("inputs") is None:
        return None
    out = np.asarray(selected["inputs"], dtype=float).reshape(-1, 2)
    return out if out.size else None


def selected_until(data: dict[str, Any], stage_idx: int) -> tuple[np.ndarray, np.ndarray | None]:
    previous: list[np.ndarray] = []
    for idx in range(max(0, int(stage_idx))):
        selected = stage_selected(data["history"][idx])
        if selected is not None:
            previous.append(selected)
    current = stage_selected(data["history"][stage_idx])
    if previous:
        prev = np.vstack(previous).reshape(-1, 2)
    else:
        prev = np.empty((0, 2), dtype=float)
    return prev, current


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
    data: dict[str, Any],
    stage_idx: int,
    *,
    device: torch.device,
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
    ax.clabel(cs, inline=True, inline_spacing=2, fmt="%.1f", fontsize=7.2, colors="black")

    for theta_ref in REFERENCE_THETA_VALUES:
        ax.axhline(
            float(theta_ref),
            color="0.05",
            linestyle=(0, (2.4, 1.6)),
            linewidth=0.88,
            alpha=0.84,
            zorder=2,
        )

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

    ax.set_xlim(*CASE01.x_bounds)
    ax.set_ylim(*CASE01.theta_bounds)
    ax.set_xticks([0.0, 0.5, 1.0])
    ax.set_yticks([-0.5, 0.0, 0.5, 1.0, 1.5])
    ax.tick_params(width=0.75, length=3.2, labelsize=9.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_method(data: dict[str, Any], *, label: str, out_dir: Path, device: torch.device) -> Path:
    stages = [0, 4, 9]
    fig, axes = plt.subplots(1, 3, figsize=(6.25, 2.35), sharex=True, sharey=True)
    for panel_idx, (ax, stage_idx) in enumerate(zip(axes, stages)):
        _stage_panel(ax, data, stage_idx, device=device, panel_idx=panel_idx)
    axes[0].set_ylabel(r"$\theta$")
    for ax in axes:
        ax.set_xlabel(r"$x$")
    panel_labels = [r"(a) $t=1$", r"(b) $t=5$", r"(c) $t=10$"]
    for idx, ax in enumerate(axes):
        ax.text(
            0.5,
            -0.32,
            panel_labels[idx],
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=10.0,
            color="black",
            clip_on=False,
        )
    fig.subplots_adjust(left=0.070, right=0.995, bottom=0.285, top=0.965, wspace=0.085)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"case01_al_sampling_contour_points_{label.lower()}.svg"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    device = torch.device("cpu")
    outputs = [
        plot_method(load_artifact(OKOH_REP), label="OKOH", out_dir=OUT_DIR, device=device),
        plot_method(load_artifact(POGC_REP), label="POGC", out_dir=OUT_DIR, device=device),
    ]
    for path in outputs:
        print(f"[case01] wrote {path}")


if __name__ == "__main__":
    main()
