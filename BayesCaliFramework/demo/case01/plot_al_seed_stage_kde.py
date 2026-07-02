# -*- coding: utf-8 -*-
"""Plot stage-wise posterior KDE overlays for Case01 AL seed sweeps."""
from __future__ import annotations

import argparse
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

from case01_run_utils import CASE01, bounded_logit_kde_density


DEFAULT_OKOH_DIR = (
    CASE_DIR
    / "outputs"
    / "al_mice_okoh"
    / "nobs5_ninit4_b1_iter10_tmcmc400_mh5_mice_single"
)
DEFAULT_POGC_DIR = (
    CASE_DIR
    / "outputs"
    / "al_mice_pogc"
    / "nobs5_ninit4_b1_iter10_tmcmc400_mh5_mice_single"
)
DEFAULT_OUT_DIR = CASE_DIR / "outputs" / "figures" / "case01_al_seed_kde_by_stage"

METHOD_COLORS = {
    "OKOH": "#9467bd",
    "RTKOH-POGC": "#1f77b4",
}
REFERENCE_THETA_VALUES = (0.0, 1.0)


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
        "axes.linewidth": 0.75,
    }
)


def _artifact_paths(directory: Path) -> list[Path]:
    if not directory.exists():
        raise FileNotFoundError(f"Missing result directory: {directory}")
    paths = sorted(directory.glob("*.pt"), key=lambda p: p.name)
    if not paths:
        raise FileNotFoundError(f"No .pt artifacts found in: {directory}")
    return paths


def _load_artifact(path: Path) -> dict[str, Any]:
    data = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(data, dict) or "history" not in data:
        raise ValueError(f"Artifact has no history: {path}")
    return data


def _seed_label(data: dict[str, Any], path: Path) -> str:
    seed = data.get("seed")
    if seed is None:
        seeds = data.get("seeds")
        if isinstance(seeds, dict):
            seed = seeds.get("run_seed") or seeds.get("base_seed")
    return str(seed if seed is not None else path.stem)


def _stage_samples(data: dict[str, Any], stage: int) -> np.ndarray:
    history = data.get("history", [])
    if stage >= len(history):
        raise IndexError(f"Requested stage {stage}, but artifact only has {len(history)} history entries.")
    posterior = history[stage].get("posterior", {})
    samples = posterior.get("theta_samples")
    if samples is None:
        raise KeyError(f"Stage {stage} has no posterior theta_samples.")
    samples_np = np.asarray(samples, dtype=float).reshape(-1)
    return samples_np[np.isfinite(samples_np)]


def _stage_n_sim(data: dict[str, Any], stage: int) -> int:
    value = data["history"][stage].get("n_simulator_samples", np.nan)
    return int(value) if np.isfinite(value) else -1


def _normalize_density(density: np.ndarray | None) -> np.ndarray | None:
    if density is None:
        return None
    density_np = np.asarray(density, dtype=float)
    if not np.isfinite(density_np).any():
        return None
    peak = float(np.nanmax(density_np))
    if peak <= 0.0:
        return None
    return density_np / peak


def _draw_reference_lines(ax: plt.Axes, *, label: bool) -> None:
    for theta_ref in REFERENCE_THETA_VALUES:
        value = float(theta_ref)
        ax.axvline(value, color="0.05", linewidth=0.9, linestyle=(0, (2.4, 1.6)), zorder=0)
        if label:
            ax.text(
                value,
                0.97,
                f"{value:g}",
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="top",
                fontsize=9.0,
                color="0.05",
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 0.2},
            )


def _method_slug(method_label: str) -> str:
    return method_label.lower().replace("-", "_")


def _plot_stage(
    *,
    method_label: str,
    artifacts: list[tuple[Path, dict[str, Any]]],
    stage: int,
    theta_grid: np.ndarray,
    density_by_seed: dict[tuple[str, int], np.ndarray | None],
    out_dir: Path,
) -> Path:
    color = METHOD_COLORS[method_label]
    linestyles = ["-", "--", ":", "-.", (0, (3, 1, 1, 1))]
    fig, ax = plt.subplots(figsize=(3.55, 2.35))

    n_sims: list[int] = []
    for idx, (path, data) in enumerate(artifacts):
        label = _seed_label(data, path)
        samples = _stage_samples(data, stage)
        n_sims.append(_stage_n_sim(data, stage))
        density_norm = _normalize_density(density_by_seed[(label, stage)])
        if density_norm is None:
            hist, edges = np.histogram(samples, bins=26, range=CASE01.theta_bounds, density=True)
            peak = float(np.nanmax(hist)) if np.isfinite(hist).any() else 0.0
            if peak <= 0.0:
                continue
            centers = 0.5 * (edges[:-1] + edges[1:])
            ax.step(
                centers,
                hist / peak,
                where="mid",
                color=color,
                linewidth=0.9,
                linestyle=linestyles[idx % len(linestyles)],
                alpha=0.72,
            )
            continue
        ax.plot(
            theta_grid,
            density_norm,
            color=color,
            linewidth=1.15,
            linestyle=linestyles[idx % len(linestyles)],
            alpha=0.78,
        )

    _draw_reference_lines(ax, label=True)

    n_sim_text = str(n_sims[0]) if len(set(n_sims)) == 1 else f"{min(n_sims)}-{max(n_sims)}"
    ax.text(
        0.03,
        0.94,
        rf"{method_label}, $t={stage}$" + "\n" + rf"$n_{{sim}}={n_sim_text}$",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=18.4,
        color="#d62728",
    )
    ax.set_xlim(*CASE01.theta_bounds)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel(r"$\theta$")
    ax.set_ylabel("Kernel density")
    ax.grid(True, color="#d9d9d9", linewidth=0.5, alpha=0.75)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", labelsize=9.2, width=0.75, length=3.2)

    method_slug = _method_slug(method_label)
    path = out_dir / method_slug / f"case01_{method_slug}_seed_kde_stage{stage:02d}.svg"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _plot_overview(
    *,
    method_label: str,
    artifacts: list[tuple[Path, dict[str, Any]]],
    stages: list[int],
    theta_grid: np.ndarray,
    density_by_seed: dict[tuple[str, int], np.ndarray | None],
    out_dir: Path,
) -> Path:
    color = METHOD_COLORS[method_label]
    fig, axes = plt.subplots(2, 5, figsize=(9.2, 3.65), sharex=False, sharey=False)
    axes_flat = axes.reshape(-1)

    for ax, stage in zip(axes_flat, stages):
        stage_curves: list[np.ndarray] = []
        for path, data in artifacts:
            label = _seed_label(data, path)
            density_norm = _normalize_density(density_by_seed[(label, stage)])
            if density_norm is None:
                continue
            stage_curves.append(density_norm)
            ax.plot(theta_grid, density_norm, color="0.72", linewidth=0.58, linestyle="-", alpha=0.82)
        if stage_curves:
            mean_curve = np.mean(np.stack(stage_curves, axis=0), axis=0)
            peak = float(np.nanmax(mean_curve))
            if peak > 0.0:
                mean_curve = mean_curve / peak
            ax.plot(theta_grid, mean_curve, color=color, linewidth=1.35, alpha=0.96)
        _draw_reference_lines(ax, label=False)
        ax.text(
            0.055,
            0.90,
            rf"$t={stage}$",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=18.4,
            color="#d62728",
        )
        ax.set_xlim(*CASE01.theta_bounds)
        ax.set_ylim(0.0, 1.0)
        ax.set_xticks([-0.5, 0.0, 0.5, 1.0, 1.5])
        ax.set_yticks([0.0, 0.5, 1.0])
        ax.grid(True, color="#e7e7e7", linewidth=0.34, alpha=0.78)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="both", labelsize=9.2, width=0.75, length=3.2)
    for ax in axes[-1, :]:
        ax.set_xlabel(r"$\theta$")
    for ax in axes[:, 0]:
        ax.set_ylabel("Kernel density")
    fig.tight_layout(pad=0.68, w_pad=0.36, h_pad=0.36)

    method_slug = _method_slug(method_label)
    path = out_dir / method_slug / f"case01_{method_slug}_seed_kde_stage01_10_overview.svg"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def make_method_figures(
    *,
    method_label: str,
    result_dir: Path,
    out_dir: Path,
    stages: list[int],
    kde_bw: float,
) -> dict[str, Any]:
    artifacts = [(path, _load_artifact(path)) for path in _artifact_paths(result_dir)]
    if len(artifacts) != 5:
        print(f"[case01] Warning: expected 5 artifacts for {method_label}, found {len(artifacts)}.")

    lower, upper = CASE01.theta_bounds
    theta_grid = np.linspace(float(lower), float(upper), 900)
    density_by_seed: dict[tuple[str, int], np.ndarray | None] = {}
    for path, data in artifacts:
        seed = _seed_label(data, path)
        for stage in stages:
            samples = _stage_samples(data, stage)
            density_by_seed[(seed, stage)] = bounded_logit_kde_density(
                samples,
                theta_grid,
                lower=float(lower),
                upper=float(upper),
                bw_method=float(kde_bw),
            )

    stage_paths = [
        _plot_stage(
            method_label=method_label,
            artifacts=artifacts,
            stage=stage,
            theta_grid=theta_grid,
            density_by_seed=density_by_seed,
            out_dir=out_dir,
        )
        for stage in stages
    ]
    overview_path = _plot_overview(
        method_label=method_label,
        artifacts=artifacts,
        stages=stages,
        theta_grid=theta_grid,
        density_by_seed=density_by_seed,
        out_dir=out_dir,
    )
    return {
        "method": method_label,
        "n_artifacts": len(artifacts),
        "stage_paths": [str(path) for path in stage_paths],
        "overview_path": str(overview_path),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--okoh-dir", type=Path, default=DEFAULT_OKOH_DIR)
    parser.add_argument("--pogc-dir", type=Path, default=DEFAULT_POGC_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--first-stage", type=int, default=1)
    parser.add_argument("--last-stage", type=int, default=10)
    parser.add_argument("--kde-bw", type=float, default=0.25)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stages = list(range(int(args.first_stage), int(args.last_stage) + 1))
    summaries = [
        make_method_figures(
            method_label="OKOH",
            result_dir=Path(args.okoh_dir),
            out_dir=Path(args.out_dir),
            stages=stages,
            kde_bw=float(args.kde_bw),
        ),
        make_method_figures(
            method_label="RTKOH-POGC",
            result_dir=Path(args.pogc_dir),
            out_dir=Path(args.out_dir),
            stages=stages,
            kde_bw=float(args.kde_bw),
        ),
    ]
    for summary in summaries:
        print(
            f"[case01] {summary['method']}: {summary['n_artifacts']} artifacts, "
            f"{len(summary['stage_paths'])} stage figures"
        )
        print(f"[case01] overview: {summary['overview_path']}")


if __name__ == "__main__":
    main()
