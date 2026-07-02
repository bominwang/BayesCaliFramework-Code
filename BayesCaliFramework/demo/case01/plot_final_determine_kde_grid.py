# -*- coding: utf-8 -*-
"""Plot final Case01 posterior KDE grids for each method."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch

CASE_DIR = Path(__file__).resolve().parent
ROOT = CASE_DIR.parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(CASE_DIR) not in sys.path:
    sys.path.insert(0, str(CASE_DIR))

from case01_run_utils import CASE01, bounded_logit_kde_density  # noqa: E402

BASE_DIR = CASE_DIR / "outputs" / "final_determine"
FIG_DIR = BASE_DIR / "figures"
N_SIM_VALUES = [8, 16, 32, 64]
PANEL_LABELS = ["(a)", "(b)", "(c)", "(d)"]
REFERENCE_THETA_VALUES = (-0.02, 0.95)
METHODS = ["koh", "skoh", "okoh", "angular_rtkoh"]
METHOD_TITLES = {
    "koh": "KOH",
    "okoh": "OKOH",
    "skoh": "S-GaSP",
    "angular_rtkoh": "RTKOH-Angular",
}
METHOD_COLORS = {
    "koh": "#d62728",
    "okoh": "#9467bd",
    "skoh": "#ff7f0e",
    "angular_rtkoh": "#0072b2",
}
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
        "axes.unicode_minus": False,
        "axes.labelsize": 10.0,
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.2,
    }
)


def _load_artifact(path: Path) -> dict[str, Any]:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _theta_samples(path: Path) -> np.ndarray:
    payload = _load_artifact(path)
    samples = np.asarray(payload["theta_samples"], dtype=float).reshape(-1)
    return samples[np.isfinite(samples)]


def _normalize_density(density: np.ndarray | None) -> np.ndarray | None:
    if density is None:
        return None
    density = np.asarray(density, dtype=float).reshape(-1)
    density = np.where(np.isfinite(density), np.clip(density, min=0.0), 0.0)
    peak = float(np.nanmax(density))
    if not np.isfinite(peak) or peak <= 0.0:
        return None
    return density / peak


def _method_files(method: str, n_sim: int) -> list[Path]:
    folder = BASE_DIR / method
    if method == "angular_rtkoh":
        pattern = f"case01_angular_rtkoh_nobs005_nsim{int(n_sim):03d}_closureangular_second_moment_*.pt"
    else:
        pattern = f"case01_{method}_nobs005_nsim{int(n_sim):03d}_seed*.pt"
    return sorted(folder.glob(pattern))


def _style_axes(ax: plt.Axes, *, show_ylabel: bool) -> None:
    ax.set_xlim(float(CASE01.theta_bounds[0]), float(CASE01.theta_bounds[1]))
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel(r"$\theta$")
    ax.set_yticks([0.0, 0.5, 1.0])
    ax.set_yticklabels(["0.0", "0.5", "1.0"])
    if show_ylabel:
        ax.set_ylabel("Kernel density")
    else:
        ax.set_ylabel("")
        ax.set_yticklabels([])
    ax.grid(True, color="#dddddd", linewidth=0.45, alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for tick_label in [*ax.get_xticklabels(), *ax.get_yticklabels()]:
        tick_label.set_fontname(TEXT_FONT)


def plot_method(method: str, *, kde_bw: float = 0.35) -> Path:
    lower, upper = CASE01.theta_bounds
    theta_grid = np.linspace(float(lower), float(upper), 900)
    color = METHOD_COLORS[method]
    fig, axes = plt.subplots(1, 4, figsize=(7.25, 2.05), sharey=False)
    fig.subplots_adjust(left=0.068, right=0.99, bottom=0.32, top=0.96, wspace=0.25)

    for index, (ax, n_sim) in enumerate(zip(axes, N_SIM_VALUES)):
        seed_samples: list[np.ndarray] = []
        seed_densities: list[np.ndarray] = []
        for artifact in _method_files(method, n_sim):
            samples = _theta_samples(artifact)
            density = bounded_logit_kde_density(
                samples,
                theta_grid,
                lower=float(lower),
                upper=float(upper),
                bw_method=float(kde_bw),
            )
            density = _normalize_density(density)
            if density is None:
                continue
            seed_samples.append(samples)
            seed_densities.append(density)
            ax.plot(theta_grid, density, color="0.68", linewidth=0.75, alpha=0.85)

        if seed_densities:
            mean_density = _normalize_density(np.mean(np.stack(seed_densities, axis=0), axis=0))
            if mean_density is not None:
                ax.plot(theta_grid, mean_density, color=color, linewidth=1.85)

        for theta_ref in REFERENCE_THETA_VALUES:
            ax.axvline(
                float(theta_ref),
                color="#000000",
                linestyle=(0, (2.4, 1.6)),
                linewidth=1.15,
                alpha=1.0,
                zorder=3,
            )
        _style_axes(ax, show_ylabel=index == 0)
        ax.text(
            0.5,
            -0.34,
            f"{PANEL_LABELS[index]} $m={int(n_sim)}$",
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=10.0,
            fontname=TEXT_FONT,
        )

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    svg_path = FIG_DIR / f"case01_final_determine_{method}_theta_kde_grid.svg"
    fig.savefig(svg_path, bbox_inches="tight")
    plt.close(fig)
    return svg_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", type=str, nargs="+", default=METHODS)
    parser.add_argument("--kde-bw", type=float, default=0.35)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for method in args.methods:
        if method not in METHODS:
            raise ValueError(f"unknown method: {method}")
        path = plot_method(method, kde_bw=float(args.kde_bw))
        print(path)


if __name__ == "__main__":
    main()
