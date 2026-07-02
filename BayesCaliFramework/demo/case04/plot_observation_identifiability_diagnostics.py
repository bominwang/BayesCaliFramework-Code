# -*- coding: utf-8 -*-
"""Observation-level identifiability diagnostics for Case04.

This diagnostic uses only the physical response, deterministic simulator, and
finite-difference simulator tangents at the experimental locations. It does not
use posterior samples.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import TwoSlopeNorm
from mpl_toolkits.axes_grid1 import make_axes_locatable

CASE_DIR = Path(__file__).resolve().parent
ROOT = CASE_DIR.parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(CASE_DIR) not in sys.path:
    sys.path.insert(0, str(CASE_DIR))

from case04_run_utils import pseudo_true_theta_np  # noqa: E402
from problem_definition import (  # noqa: E402
    CASE04,
    OBS_NOISE_STD,
    THETA_BOUNDS,
    deta_dtheta_simulator,
    eta_simulator,
    eta_truth,
    make_observation_points,
    pack_x_theta,
)

FIG_DIR = CASE_DIR / "outputs" / "figures"
PARAM_LABELS = [r"$D_u$", r"$D_v$", r"$F$", r"$k$"]
TEXT_FONT = "Times New Roman"
BAR_COLOR = "#4C78A8"
ACCENT_COLOR = "#C44E52"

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
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.72,
        "axes.unicode_minus": False,
        "axes.labelsize": 8.6,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
    }
)


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def compute_observation_identifiability(relative_step: float = 2.5e-3) -> dict[str, np.ndarray | float]:
    x_obs = make_observation_points(int(CASE04.n_observations), dtype=torch.float64, device="cpu")
    theta_star = torch.as_tensor(pseudo_true_theta_np(), dtype=torch.float64).reshape(1, 4)
    bounds = np.asarray(THETA_BOUNDS, dtype=float)
    prior_width = bounds[:, 1] - bounds[:, 0]

    packed = pack_x_theta(x_obs, theta_star)
    jac = deta_dtheta_simulator(packed, relative_step=float(relative_step)).detach().cpu().numpy().reshape(-1, 4)
    whitened_jac = jac * prior_width.reshape(1, 4) / float(OBS_NOISE_STD)

    col_norm = np.linalg.norm(whitened_jac, axis=0)
    rel_col_norm = col_norm / np.nanmax(col_norm)
    cosine = (whitened_jac.T @ whitened_jac) / np.outer(col_norm, col_norm)
    singular_values = np.linalg.svd(whitened_jac, compute_uv=False)
    rel_singular_values = singular_values / singular_values[0]

    truth = eta_truth(x_obs).detach().cpu().numpy().reshape(-1)
    sim = eta_simulator(packed).detach().cpu().numpy().reshape(-1)
    residual = (truth - sim) / float(OBS_NOISE_STD)
    residual_alignment = np.array(
        [
            float((residual @ whitened_jac[:, j]) / (np.linalg.norm(residual) * np.linalg.norm(whitened_jac[:, j])))
            for j in range(4)
        ],
        dtype=float,
    )

    return {
        "theta_projection": theta_star.detach().cpu().numpy().reshape(4),
        "n_observations": float(x_obs.shape[0]),
        "obs_noise_std": float(OBS_NOISE_STD),
        "relative_step": float(relative_step),
        "column_norm": col_norm,
        "relative_column_norm": rel_col_norm,
        "cosine": cosine,
        "abs_cosine": np.abs(cosine),
        "singular_values": singular_values,
        "relative_singular_values": rel_singular_values,
        "condition_number": float(singular_values[0] / singular_values[-1]),
        "projection_residual_rmse_over_noise": float(np.sqrt(np.mean(residual**2))),
        "projection_residual_norm_over_noise": float(np.linalg.norm(residual)),
        "residual_alignment": residual_alignment,
    }


def _add_panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.17,
        1.06,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=10.5,
        fontweight="bold",
        fontname=TEXT_FONT,
    )


def _plot_sensitivity(ax: plt.Axes, metrics: dict[str, np.ndarray | float]) -> None:
    values = np.asarray(metrics["relative_column_norm"], dtype=float)
    colors = [BAR_COLOR, BAR_COLOR, BAR_COLOR, ACCENT_COLOR]
    ax.bar(np.arange(4), values, color=colors, width=0.62, edgecolor="black", linewidth=0.35)
    ax.set_xticks(np.arange(4))
    ax.set_xticklabels(PARAM_LABELS)
    ax.set_ylabel(r"$\Vert \tilde{J}_{j}\Vert_2/\max_j\Vert \tilde{J}_{j}\Vert_2$")
    ax.set_ylim(0.0, 1.08)
    ax.grid(True, axis="y", color="#dddddd", linewidth=0.45, alpha=0.75)
    for index, value in enumerate(values):
        ax.text(index, value + 0.035, f"{value:.2f}", ha="center", va="bottom", fontsize=7.0, fontname=TEXT_FONT)
    _add_panel_label(ax, "a")


def _plot_cosine(ax: plt.Axes, metrics: dict[str, np.ndarray | float]) -> None:
    cosine = np.asarray(metrics["cosine"], dtype=float)
    image = ax.imshow(cosine, cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=1.0))
    ax.set_xticks(np.arange(4))
    ax.set_yticks(np.arange(4))
    ax.set_xticklabels(PARAM_LABELS)
    ax.set_yticklabels(PARAM_LABELS)
    ax.tick_params(length=0)
    for row in range(4):
        for col in range(4):
            value = cosine[row, col]
            color = "white" if abs(value) > 0.72 else "black"
            ax.text(col, row, f"{value:.2f}", ha="center", va="center", fontsize=6.8, color=color, fontname=TEXT_FONT)
    for spine in ax.spines.values():
        spine.set_visible(False)
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="4.5%", pad=0.055)
    cb = ax.figure.colorbar(image, cax=cax)
    cb.ax.tick_params(labelsize=6.8, length=2.0, width=0.45)
    cb.outline.set_linewidth(0.45)
    cb.set_label(r"cosine", fontsize=7.0, fontname=TEXT_FONT, labelpad=3)
    _add_panel_label(ax, "b")


def _plot_singular(ax: plt.Axes, metrics: dict[str, np.ndarray | float]) -> None:
    values = np.asarray(metrics["relative_singular_values"], dtype=float)
    ax.plot(np.arange(1, 5), values, color="#222222", linewidth=1.15, marker="o", markersize=3.6)
    ax.set_yscale("log")
    ax.set_xticks(np.arange(1, 5))
    ax.set_xlabel("Singular-value index")
    ax.set_ylabel(r"$s_i/s_1$")
    ax.grid(True, which="both", color="#dddddd", linewidth=0.45, alpha=0.75)
    ax.text(
        0.56,
        0.86,
        rf"$s_4/s_1={values[-1]:.3f}$" + "\n" + rf"$\kappa={float(metrics['condition_number']):.1f}$",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.2,
        fontname=TEXT_FONT,
    )
    _add_panel_label(ax, "c")


def _plot_residual(ax: plt.Axes, metrics: dict[str, np.ndarray | float]) -> None:
    values = np.asarray(metrics["residual_alignment"], dtype=float)
    ax.axhline(0.0, color="#222222", linewidth=0.55)
    ax.bar(np.arange(4), values, color="#8C8C8C", width=0.62, edgecolor="black", linewidth=0.35)
    ax.set_xticks(np.arange(4))
    ax.set_xticklabels(PARAM_LABELS)
    ax.set_ylabel(r"cosine with residual")
    ax.set_ylim(-0.35, 0.35)
    ax.grid(True, axis="y", color="#dddddd", linewidth=0.45, alpha=0.75)
    rmse = float(metrics["projection_residual_rmse_over_noise"])
    ax.text(
        0.04,
        0.91,
        rf"RMSE$/\sigma_e={rmse:.2f}$",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.2,
        fontname=TEXT_FONT,
    )
    _add_panel_label(ax, "d")


def plot_observation_identifiability() -> Path:
    metrics = compute_observation_identifiability()
    fig, axes = plt.subplots(1, 4, figsize=(9.2, 2.35))
    fig.subplots_adjust(left=0.07, right=0.985, bottom=0.22, top=0.84, wspace=0.62)

    _plot_sensitivity(axes[0], metrics)
    _plot_cosine(axes[1], metrics)
    _plot_singular(axes[2], metrics)
    _plot_residual(axes[3], metrics)

    fig.suptitle("Observation-level parameter identifiability in Example 4", fontsize=10.2, fontname=TEXT_FONT)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    stem = "case04_observation_identifiability_diagnostics"
    svg_path = FIG_DIR / f"{stem}.svg"
    fig.savefig(svg_path, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=320, bbox_inches="tight")
    plt.close(fig)

    with (FIG_DIR / f"{stem}.json").open("w", encoding="utf-8") as handle:
        json.dump(_jsonable(metrics), handle, indent=2)
    return svg_path


def main() -> None:
    path = plot_observation_identifiability()
    print(path)


if __name__ == "__main__":
    main()
