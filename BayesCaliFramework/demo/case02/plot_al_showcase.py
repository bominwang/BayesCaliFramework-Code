# -*- coding: utf-8 -*-
"""Showcase Case02 MICE active-learning behavior with hero 3D and theta paths."""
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
from matplotlib.colors import LightSource, LinearSegmentedColormap
from matplotlib.colors import ListedColormap
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from BayesCaliFramework.Simulator.gp_model import GPModelConfig  # noqa: E402
from BayesCaliFramework.Simulator.gp_training import ScalarEmulator, ScalarEmulatorConfig  # noqa: E402
from case02_run_utils import CASE02, METHOD_COLORS  # noqa: E402


OKOH_REP = (
    CASE_DIR
    / "outputs"
    / "al_mice_okoh"
    / "ninit8_b1_iter10_tmcmc400_mh5_mice_single"
    / "case02_al_mice_okoh_nobs008_ninit008_nstop018_seed20268600_ninit8_b1_iter10_tmcmc400_mh5_mice_single.pt"
)
POGC_REP = (
    CASE_DIR
    / "outputs"
    / "al_mice_pogc"
    / "ninit8_b1_iter10_tmcmc400_mh5_mice_single_rank8"
    / "case02_al_mice_pogc_nobs008_ninit008_nstop018_seed20268600_ninit8_b1_iter10_tmcmc400_mh5_mice_single_rank8.pt"
)
OKOH_SEED_DIR = CASE_DIR / "outputs" / "al_mice_okoh" / "seed_sweep_single_okoh_4seeds"
POGC_SEED_DIR = CASE_DIR / "outputs" / "al_mice_pogc" / "seed_sweep_single_pogc_rank8_4seeds"
OUT_DIR = CASE_DIR / "outputs" / "figures" / "al_sampling_uncertainty_maps"


OKOH_COLOR = METHOD_COLORS.get("OKOH", "#9467bd")
POGC_COLOR = METHOD_COLORS.get("RTKOH-POGC", "#1f77b4")
REFERENCE_BLUE = "#1f77b4"
SELECTED_RED = "#cf232b"
HISTORY_BLUE = "#1f77b4"
OLD_GREY = "#9aa0a6"
SURFACE_CMAP = LinearSegmentedColormap.from_list(
    "case02_showcase_surface",
    ["#fbfbf7", "#e7ebe5", "#bdd4d1", "#5f7e89"],
)
SURFACE_LIGHT = LightSource(azdeg=305, altdeg=52)
HEATMAP_CMAP = LinearSegmentedColormap.from_list(
    "case02_showcase_heatmap",
    ["#fbfbf8", "#eef3f2", "#d7e6e8", "#9fc6d2", "#477f93"],
)


plt.rcParams.update(
    {
        "font.family": "Times New Roman",
        "mathtext.fontset": "stix",
        "axes.unicode_minus": False,
        "svg.fonttype": "none",
        "font.size": 8.0,
        "axes.linewidth": 0.65,
    }
)


def load_artifact(path: Path) -> dict[str, Any]:
    data = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(data, dict) or "history" not in data:
        raise ValueError(f"Invalid artifact: {path}")
    return data


def method_name(data: dict[str, Any]) -> str:
    method = str(data.get("method", ""))
    if "POGC" in method:
        return "POGC"
    return "OKOH"


def fit_stage_emulator(stage: dict[str, Any], *, kernel: str, adam_steps: int, device: torch.device) -> ScalarEmulator:
    training = stage["training_data"]
    gp_config = GPModelConfig(
        kernel=kernel,  # type: ignore[arg-type]
        matern_nu=2.5,
        use_ard=True,
        learn_noise=False,
        deterministic_noise=float(CASE02.emulator_nugget),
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
    x_grid = np.linspace(CASE02.x_bounds[0], CASE02.x_bounds[1], int(n_grid))
    theta_grid = np.linspace(CASE02.theta_bounds[0], CASE02.theta_bounds[1], int(n_grid))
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


def surface_z_at(xx: np.ndarray, tt: np.ndarray, zz: np.ndarray, points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    x_axis = xx[0, :]
    theta_axis = tt[:, 0]
    values: list[float] = []
    for x_val, theta_val in points:
        ix = int(np.searchsorted(x_axis, x_val) - 1)
        it = int(np.searchsorted(theta_axis, theta_val) - 1)
        ix = int(np.clip(ix, 0, len(x_axis) - 2))
        it = int(np.clip(it, 0, len(theta_axis) - 2))
        x0, x1 = float(x_axis[ix]), float(x_axis[ix + 1])
        t0, t1 = float(theta_axis[it]), float(theta_axis[it + 1])
        wx = 0.0 if x1 == x0 else (float(x_val) - x0) / (x1 - x0)
        wt = 0.0 if t1 == t0 else (float(theta_val) - t0) / (t1 - t0)
        z00 = float(zz[it, ix])
        z01 = float(zz[it, ix + 1])
        z10 = float(zz[it + 1, ix])
        z11 = float(zz[it + 1, ix + 1])
        values.append((1 - wx) * (1 - wt) * z00 + wx * (1 - wt) * z01 + (1 - wx) * wt * z10 + wx * wt * z11)
    return np.asarray(values, dtype=float)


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


def sphere_rgba(color: str, sx: np.ndarray, sy: np.ndarray, sz: np.ndarray, *, alpha: float) -> np.ndarray:
    import matplotlib.colors as mcolors

    base = np.asarray(mcolors.to_rgb(color), dtype=float)
    light = np.array([-0.45, -0.55, 0.95], dtype=float)
    light = light / np.linalg.norm(light)
    normal = np.stack([sx, sy, sz], axis=-1)
    diffuse = np.clip(np.sum(normal * light, axis=-1), 0.0, 1.0)
    highlight = np.exp(-((sx + 0.36) ** 2 + (sy + 0.28) ** 2 + (sz - 0.78) ** 2) / 0.18)
    shade = 0.38 + 0.56 * diffuse
    rgb = np.clip(base[None, None, :] * shade[..., None] + highlight[..., None] * 0.45, 0.0, 1.0)
    rgba = np.empty((*sx.shape, 4), dtype=float)
    rgba[..., :3] = rgb
    rgba[..., 3] = float(alpha)
    return rgba


def draw_spheres(
    ax: plt.Axes,
    points: np.ndarray,
    z_values: np.ndarray,
    *,
    radius: float,
    color: str,
    alpha: float = 1.0,
) -> None:
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    u = np.linspace(0.0, 2.0 * np.pi, 30)
    v = np.linspace(0.0, np.pi, 17)
    sx = np.outer(np.cos(u), np.sin(v))
    sy = np.outer(np.sin(u), np.sin(v))
    sz = np.outer(np.ones_like(u), np.cos(v))
    rgba = sphere_rgba(color, sx, sy, sz, alpha=alpha)
    for (x_val, theta_val), z_val in zip(points, z_values):
        ax.plot_surface(
            float(x_val) + radius * sx,
            float(theta_val) + radius * 3.0 * sy,
            float(z_val) + radius * sz,
            facecolors=rgba,
            edgecolor="none",
            linewidth=0.0,
            shade=False,
            antialiased=True,
        )


def add_axis_arrows(ax: plt.Axes) -> None:
    arrow_kw = {
        "arrowstyle": "-|>",
        "color": "0.06",
        "linewidth": 1.25,
        "mutation_scale": 10.5,
        "shrinkA": 0.0,
        "shrinkB": 0.0,
    }
    origin = (0.08, 0.16)
    ax.annotate("", xy=(0.80, 0.05), xytext=origin, xycoords="axes fraction", arrowprops=arrow_kw)
    ax.annotate("", xy=(0.16, 0.82), xytext=origin, xycoords="axes fraction", arrowprops=arrow_kw)
    ax.text2D(0.84, 0.025, r"$x$", transform=ax.transAxes, color="0.04", fontsize=12.0, ha="center", va="center")
    ax.text2D(0.17, 0.88, r"$\theta$", transform=ax.transAxes, color="0.04", fontsize=12.0, ha="center", va="center")


def draw_reference_planes(ax: plt.Axes) -> None:
    x_line = np.linspace(CASE02.x_bounds[0], CASE02.x_bounds[1], 100)
    for theta_ref in (1.0, 2.0):
        ax.plot(
            x_line,
            np.full_like(x_line, theta_ref),
            np.full_like(x_line, 1.24),
            color=REFERENCE_BLUE,
            linestyle=(0, (2.4, 1.6)),
            linewidth=1.10,
            alpha=0.66,
        )


def draw_stage(
    ax: plt.Axes,
    data: dict[str, Any],
    stage_idx: int,
    *,
    device: torch.device,
    n_grid: int,
    row_color: str,
) -> None:
    config = data.get("config", {})
    kernel = str(config.get("emulator_kernel", "matern"))
    adam_steps = int(config.get("emulator_adam_steps", 80))
    stage = data["history"][stage_idx]
    emulator = fit_stage_emulator(stage, kernel=kernel, adam_steps=adam_steps, device=device)
    xx, tt, zz = std_surface(emulator, n_grid=n_grid, device=device)
    rgba = SURFACE_LIGHT.shade(np.clip(zz, 0.0, 1.0), cmap=SURFACE_CMAP, blend_mode="soft", vert_exag=0.48)
    rgba[..., 3] = 0.78
    ax.plot_surface(
        xx,
        tt,
        zz,
        facecolors=rgba,
        edgecolor="none",
        linewidth=0.0,
        shade=False,
        antialiased=False,
        rstride=1,
        cstride=1,
        rasterized=True,
    )
    draw_reference_planes(ax)
    all_training = stage_training(stage)
    n_initial = int(np.asarray(data["history"][0]["training_data"]["X_sim"]).reshape(-1, 2).shape[0])
    initial = all_training[:n_initial]
    previous_selected, current_selected = selected_until(data, stage_idx)
    if initial.size:
        z_initial = np.clip(surface_z_at(xx, tt, zz, initial) + 0.12, 0.0, 1.14)
        draw_spheres(ax, initial, z_initial, radius=0.038, color="#070707", alpha=0.98)
    if previous_selected.size:
        z_prev = np.full(previous_selected.shape[0], 1.18)
        draw_spheres(ax, previous_selected, z_prev, radius=0.052, color=HISTORY_BLUE, alpha=0.96)
    if current_selected is not None:
        z_base = surface_z_at(xx, tt, zz, current_selected)
        z_sel = np.full(current_selected.shape[0], 1.30)
        for (x_val, theta_val), z0, z1 in zip(current_selected, z_base, z_sel):
            ax.plot([x_val, x_val], [theta_val, theta_val], [z0, z1], color=SELECTED_RED, linewidth=1.75, alpha=0.96)
        draw_spheres(ax, current_selected, z_sel, radius=0.080, color=SELECTED_RED)

    ax.text2D(0.02, 0.95, rf"$t={stage_idx + 1}$", transform=ax.transAxes, color=row_color, fontsize=11.0)
    ax.set_xlim(*CASE02.x_bounds)
    ax.set_ylim(*CASE02.theta_bounds)
    ax.set_zlim(-0.08, 1.40)
    ax.view_init(elev=32, azim=-58)
    ax.set_proj_type("ortho")
    ax.set_box_aspect((1.0, 1.24, 0.56))
    ax.set_axis_off()


def plot_hero3d(okoh: dict[str, Any], pogc: dict[str, Any], *, out_dir: Path, device: torch.device) -> Path:
    fig = plt.figure(figsize=(11.7, 5.15))
    stages = [0, 4, 9]
    rows = [(okoh, "OKOH", OKOH_COLOR), (pogc, "POGC", POGC_COLOR)]
    for row_idx, (data, label, color) in enumerate(rows):
        fig.text(0.020, 0.875 - row_idx * 0.462, label, va="center", ha="left", color=color, fontsize=12.2)
        for col_idx, stage_idx in enumerate(stages):
            left = 0.065 + col_idx * 0.305
            bottom = 0.535 - row_idx * 0.455
            ax = fig.add_axes([left, bottom, 0.300, 0.435], projection="3d", computed_zorder=False)
            draw_stage(ax, data, stage_idx, device=device, n_grid=76, row_color=color)
            if col_idx == 0:
                add_axis_arrows(ax)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "case02_al_sampling_hero3d.svg"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def draw_open_points(
    ax: plt.Axes,
    points: np.ndarray,
    *,
    edgecolor: str,
    size: float,
    linewidth: float,
    zorder: int,
    alpha: float = 1.0,
) -> None:
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    if points.size == 0:
        return
    ax.scatter(
        points[:, 0],
        points[:, 1],
        s=size,
        facecolors="white",
        edgecolors=edgecolor,
        linewidths=linewidth,
        alpha=alpha,
        zorder=zorder,
    )


def draw_stage_2d(
    ax: plt.Axes,
    data: dict[str, Any],
    stage_idx: int,
    *,
    device: torch.device,
    n_grid: int,
    row_color: str,
) -> None:
    config = data.get("config", {})
    kernel = str(config.get("emulator_kernel", "matern"))
    adam_steps = int(config.get("emulator_adam_steps", 80))
    stage = data["history"][stage_idx]
    emulator = fit_stage_emulator(stage, kernel=kernel, adam_steps=adam_steps, device=device)
    xx, tt, zz = std_surface(emulator, n_grid=n_grid, device=device)
    ax.imshow(
        zz,
        origin="lower",
        extent=(CASE02.x_bounds[0], CASE02.x_bounds[1], CASE02.theta_bounds[0], CASE02.theta_bounds[1]),
        cmap=HEATMAP_CMAP,
        vmin=0.0,
        vmax=1.0,
        interpolation="bicubic",
        aspect="auto",
        rasterized=True,
        zorder=0,
    )
    ax.contour(xx, tt, zz, levels=[0.35, 0.65, 0.85], colors="white", linewidths=0.42, alpha=0.36, zorder=1)
    for theta_ref in (1.0, 2.0):
        ax.axhline(theta_ref, color=REFERENCE_BLUE, linestyle=(0, (2.2, 1.5)), linewidth=0.85, alpha=0.72, zorder=2)

    all_training = stage_training(stage)
    n_initial = int(np.asarray(data["history"][0]["training_data"]["X_sim"]).reshape(-1, 2).shape[0])
    initial = all_training[:n_initial]
    prev, current = selected_until(data, stage_idx)

    if prev.shape[0] >= 2:
        old = prev[:-5] if prev.shape[0] > 5 else np.empty((0, 2), dtype=float)
        recent = prev[-5:] if prev.shape[0] > 5 else prev
        if old.shape[0] >= 2:
            ax.plot(old[:, 0], old[:, 1], color=OLD_GREY, linewidth=0.95, alpha=0.62, zorder=3)
        if recent.shape[0] >= 2:
            ax.plot(recent[:, 0], recent[:, 1], color=HISTORY_BLUE, linewidth=1.25, alpha=0.92, zorder=5)
    else:
        old = np.empty((0, 2), dtype=float)
        recent = prev

    if current is not None:
        if prev.shape[0] > 0:
            tail = np.vstack([prev[-4:], current])
            ax.plot(tail[:, 0], tail[:, 1], color=HISTORY_BLUE, linewidth=1.35, alpha=0.96, zorder=6)

    draw_open_points(ax, initial, edgecolor="black", size=27, linewidth=0.95, zorder=7, alpha=0.96)
    draw_open_points(ax, old, edgecolor=OLD_GREY, size=26, linewidth=0.85, zorder=8, alpha=0.80)
    draw_open_points(ax, recent, edgecolor=HISTORY_BLUE, size=30, linewidth=1.05, zorder=9, alpha=0.96)
    if current is not None:
        draw_open_points(ax, current, edgecolor=SELECTED_RED, size=48, linewidth=1.35, zorder=11)

    ax.text(0.035, 0.94, rf"$t={stage_idx + 1}$", transform=ax.transAxes, ha="left", va="top", color=row_color, fontsize=9.5)
    ax.set_xlim(*CASE02.x_bounds)
    ax.set_ylim(*CASE02.theta_bounds)
    ax.set_xticks([0.0, 0.5, 1.0])
    ax.set_yticks([0.0, 1.0, 2.0, 3.0])
    ax.tick_params(labelsize=7.0, width=0.55, length=2.2)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_linewidth(0.65)


def plot_heatmap_tracks(okoh: dict[str, Any], pogc: dict[str, Any], *, out_dir: Path, device: torch.device) -> Path:
    fig, axes = plt.subplots(2, 3, figsize=(7.35, 4.65), sharex=True, sharey=True)
    stages = [0, 4, 9]
    rows = [(okoh, "OKOH", OKOH_COLOR), (pogc, "POGC", POGC_COLOR)]
    for row_idx, (data, label, color) in enumerate(rows):
        axes[row_idx, 0].text(
            -0.27,
            0.5,
            label,
            transform=axes[row_idx, 0].transAxes,
            rotation=90,
            ha="center",
            va="center",
            color=color,
            fontsize=10.5,
        )
        for col_idx, stage_idx in enumerate(stages):
            draw_stage_2d(axes[row_idx, col_idx], data, stage_idx, device=device, n_grid=120, row_color=color)

    for ax in axes[-1, :]:
        ax.set_xlabel(r"$x$")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$\theta$")
    fig.subplots_adjust(left=0.105, right=0.992, bottom=0.105, top=0.985, wspace=0.12, hspace=0.16)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "case02_al_sampling_heatmap_tracks.svg"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def selected_theta_series(data: dict[str, Any]) -> np.ndarray:
    vals: list[float] = []
    for stage in data["history"][:10]:
        selected = stage_selected(stage)
        if selected is None:
            vals.append(np.nan)
        else:
            vals.append(float(np.mean(selected[:, 1])))
    return np.asarray(vals, dtype=float)


def load_seed_set(rep: Path, seed_dir: Path, pattern: str) -> list[dict[str, Any]]:
    paths = [rep]
    paths.extend(sorted(seed_dir.glob(pattern)))
    return [load_artifact(path) for path in paths]


def plot_theta_paths(*, out_dir: Path) -> Path:
    okoh_set = load_seed_set(OKOH_REP, OKOH_SEED_DIR, "case02_al_mice_okoh_*nstop018*seed*.pt")
    pogc_set = load_seed_set(POGC_REP, POGC_SEED_DIR, "case02_al_mice_pogc_*nstop018*seed*.pt")
    rounds = np.arange(1, 11)

    fig, ax = plt.subplots(figsize=(5.25, 2.45))
    for theta_ref in (1.0, 2.0):
        ax.axhline(theta_ref, color=REFERENCE_BLUE, linestyle=(0, (2.0, 1.4)), linewidth=0.85, alpha=0.75, zorder=0)

    for dataset, color in [(okoh_set, OKOH_COLOR), (pogc_set, POGC_COLOR)]:
        series = np.vstack([selected_theta_series(data) for data in dataset])
        for vals in series:
            ax.plot(rounds, vals, color=color, alpha=0.22, linewidth=0.9)
        mean = np.nanmean(series, axis=0)
        ax.plot(rounds, mean, color=color, linewidth=2.2, solid_capstyle="round")
        ax.scatter(rounds, mean, s=13, color=color, edgecolor="white", linewidth=0.35, zorder=5)

    ax.set_xlim(0.75, 10.25)
    ax.set_ylim(0.0, 3.0)
    ax.set_xticks([1, 3, 5, 7, 10])
    ax.set_yticks([0.0, 1.0, 2.0, 3.0])
    ax.set_xlabel("Active learning round")
    ax.set_ylabel(r"Selected $\theta_c$")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(width=0.6, length=2.5)
    fig.tight_layout(pad=0.7)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "case02_al_theta_path.svg"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    device = torch.device("cpu")
    okoh = load_artifact(OKOH_REP)
    pogc = load_artifact(POGC_REP)
    outputs = [
        plot_hero3d(okoh, pogc, out_dir=OUT_DIR, device=device),
        plot_heatmap_tracks(okoh, pogc, out_dir=OUT_DIR, device=device),
        plot_theta_paths(out_dir=OUT_DIR),
    ]
    for path in outputs:
        print(f"[case02] wrote {path}")


if __name__ == "__main__":
    main()
