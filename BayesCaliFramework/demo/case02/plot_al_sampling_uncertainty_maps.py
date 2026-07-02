# -*- coding: utf-8 -*-
"""Plot Case02 AL sampling paths over emulator predictive uncertainty maps."""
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
from matplotlib.colors import LightSource, LinearSegmentedColormap
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from BayesCaliFramework.Simulator.gp_model import GPModelConfig  # noqa: E402
from BayesCaliFramework.Simulator.gp_training import ScalarEmulator, ScalarEmulatorConfig  # noqa: E402
from case02_run_utils import CASE02, METHOD_COLORS  # noqa: E402


REFERENCE_BLUE = "#1f77b4"
SELECTED_RED = "#d62728"
SURFACE_CMAP = LinearSegmentedColormap.from_list(
    "case02_surface",
    ["#f9f7f2", "#e4e2d8", "#b7beb9", "#66777f"],
)
SURFACE_LIGHT = LightSource(azdeg=315, altdeg=42)


DEFAULT_OKOH_ARTIFACT = (
    CASE_DIR
    / "outputs"
    / "al_mice_okoh"
    / "ninit8_b1_iter10_tmcmc400_mh5_mice_single"
    / "case02_al_mice_okoh_nobs008_ninit008_nstop018_seed20268600_ninit8_b1_iter10_tmcmc400_mh5_mice_single.pt"
)
DEFAULT_POGC_ARTIFACT = (
    CASE_DIR
    / "outputs"
    / "al_mice_pogc"
    / "ninit8_b1_iter10_tmcmc400_mh5_mice_single_rank8"
    / "case02_al_mice_pogc_nobs008_ninit008_nstop018_seed20268600_ninit8_b1_iter10_tmcmc400_mh5_mice_single_rank8.pt"
)
DEFAULT_OUT_DIR = CASE_DIR / "outputs" / "figures" / "al_sampling_uncertainty_maps"


plt.rcParams.update(
    {
        "font.family": "Times New Roman",
        "mathtext.fontset": "stix",
        "axes.unicode_minus": False,
        "svg.fonttype": "none",
        "font.size": 7.2,
        "axes.linewidth": 0.65,
    }
)


def _load_artifact(path: Path) -> dict[str, Any]:
    data = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(data, dict) or "history" not in data:
        raise ValueError(f"Invalid AL artifact: {path}")
    return data


def _method_label(data: dict[str, Any]) -> str:
    method = str(data.get("method", ""))
    if "POGC" in method:
        return "RTKOH-POGC"
    if "OKOH" in method:
        return "OKOH"
    return method or "Method"


def _fit_stage_emulator(stage: dict[str, Any], *, kernel: str, adam_steps: int, device: torch.device) -> ScalarEmulator:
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


def _std_surface(
    emulator: ScalarEmulator,
    *,
    n_grid: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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


def _surface_z_at(xx: np.ndarray, tt: np.ndarray, zz: np.ndarray, points: np.ndarray) -> np.ndarray:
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


def _stage_selected(stage: dict[str, Any]) -> np.ndarray | None:
    selected = stage.get("selected")
    if not isinstance(selected, dict) or selected.get("inputs") is None:
        return None
    inputs = np.asarray(selected["inputs"], dtype=float).reshape(-1, 2)
    return inputs if inputs.size else None


def _stage_training(stage: dict[str, Any]) -> np.ndarray:
    training = stage["training_data"]
    return np.asarray(training["X_sim"], dtype=float).reshape(-1, 2)


def _draw_reference_lines_2d(ax: plt.Axes) -> None:
    for theta_ref in (1.0, 2.0):
        ax.axhline(
            theta_ref,
            color=REFERENCE_BLUE,
            linestyle=(0, (2.0, 1.4)),
            linewidth=0.88,
            alpha=0.98,
            zorder=12,
        )
        ax.text(
            1.01,
            theta_ref,
            f"{theta_ref:g}",
            transform=ax.get_yaxis_transform(),
            ha="left",
            va="center",
            fontsize=6.1,
            color=REFERENCE_BLUE,
            zorder=13,
            clip_on=False,
        )


def _draw_points_2d(ax: plt.Axes, training: np.ndarray, selected: np.ndarray | None) -> None:
    ax.scatter(
        training[:, 0],
        training[:, 1],
        s=18,
        facecolors="black",
        edgecolors="black",
        linewidths=0.0,
        alpha=1.0,
        zorder=18,
    )
    if selected is not None:
        ax.scatter(
            selected[:, 0],
            selected[:, 1],
            s=34,
            facecolors=SELECTED_RED,
            edgecolors=SELECTED_RED,
            linewidths=0.0,
            alpha=1.0,
            zorder=22,
        )


def _draw_points_3d(
    ax: plt.Axes,
    training: np.ndarray,
    selected: np.ndarray | None,
    xx: np.ndarray,
    tt: np.ndarray,
    zz: np.ndarray,
) -> None:
    z_train = np.clip(_surface_z_at(xx, tt, zz, training) + 0.17, 0.0, 1.17)
    _draw_spheres(ax, training[:, 0], training[:, 1], z_train, radius=0.046, color="#070707", zorder=90)
    if selected is not None:
        z_base = _surface_z_at(xx, tt, zz, selected)
        z_selected = np.full(selected.shape[0], 1.30)
        for x_val, theta_val, z0, z1 in zip(selected[:, 0], selected[:, 1], z_base, z_selected):
            ax.plot(
                [x_val, x_val],
                [theta_val, theta_val],
                [z0, z1],
                color=SELECTED_RED,
                linewidth=1.35,
                alpha=0.98,
                zorder=70,
            )
        _draw_spheres(ax, selected[:, 0], selected[:, 1], z_selected, radius=0.072, color=SELECTED_RED, zorder=100)


def _draw_spheres(
    ax: plt.Axes,
    x_values: np.ndarray,
    theta_values: np.ndarray,
    z_values: np.ndarray,
    *,
    radius: float,
    color: str,
    zorder: int,
) -> None:
    # Scale the vertical radius because theta spans a wider axis than x/z.
    u = np.linspace(0.0, 2.0 * np.pi, 18)
    v = np.linspace(0.0, np.pi, 11)
    sphere_x = np.outer(np.cos(u), np.sin(v))
    sphere_y = np.outer(np.sin(u), np.sin(v))
    sphere_z = np.outer(np.ones_like(u), np.cos(v))
    for x_val, theta_val, z_val in zip(x_values, theta_values, z_values):
        xs = float(x_val) + radius * sphere_x
        ys = float(theta_val) + (radius * 3.0) * sphere_y
        zs = float(z_val) + radius * sphere_z
        ax.plot_surface(
            xs,
            ys,
            zs,
            color=color,
            edgecolor=color,
            linewidth=0.0,
            antialiased=True,
            shade=True,
            alpha=1.0,
            zorder=zorder,
        )


def _draw_reference_lines_3d(ax: plt.Axes, xx: np.ndarray, tt: np.ndarray, zz: np.ndarray) -> None:
    x_line = np.linspace(CASE02.x_bounds[0], CASE02.x_bounds[1], 90)
    for theta_ref in (1.0, 2.0):
        ax.plot(
            x_line,
            np.full_like(x_line, theta_ref),
            np.full_like(x_line, 1.30),
            color=REFERENCE_BLUE,
            linestyle=(0, (2.0, 1.4)),
            linewidth=1.15,
            alpha=0.88,
            zorder=65,
        )


def _add_3d_axes(fig: plt.Figure, pos: int) -> plt.Axes:
    try:
        return fig.add_axes(pos, projection="3d", computed_zorder=False)
    except TypeError:
        return fig.add_axes(pos, projection="3d")


def _panel_box(pos: int) -> list[float]:
    col = (pos - 1) % 5
    row = (pos - 1) // 5
    left = 0.035 + col * 0.192
    bottom = 0.565 - row * 0.455
    return [left, bottom, 0.168, 0.385]


def _style_3d_stage(ax: plt.Axes, stage_idx: int, color: str) -> None:
    ax.text2D(0.02, 0.96, rf"$t={stage_idx + 1}$", transform=ax.transAxes, fontsize=7.8, color=color)
    ax.set_xlim(*CASE02.x_bounds)
    ax.set_ylim(*CASE02.theta_bounds)
    ax.set_zlim(0.0, 1.42)
    ax.view_init(elev=29, azim=-55)
    ax.set_proj_type("ortho")
    ax.set_box_aspect((1.0, 1.32, 0.58))
    ax.set_axis_off()
    ax.set_facecolor("white")


def plot_planar(
    data: dict[str, Any],
    *,
    artifact_path: Path,
    out_dir: Path,
    n_grid: int,
    device: torch.device,
) -> Path:
    method_label = _method_label(data)
    method_slug = method_label.lower().replace("-", "_")
    color = METHOD_COLORS.get(method_label, "#1f77b4")
    config = data.get("config", {})
    kernel = str(config.get("emulator_kernel", "matern"))
    adam_steps = int(config.get("emulator_adam_steps", 80))
    stages = list(range(10))

    fig, axes = plt.subplots(2, 5, figsize=(9.25, 3.85), sharex=False, sharey=False)
    cmap = "Greys"
    for ax, stage_idx in zip(axes.reshape(-1), stages):
        stage = data["history"][stage_idx]
        emulator = _fit_stage_emulator(stage, kernel=kernel, adam_steps=adam_steps, device=device)
        xx, tt, zz = _std_surface(emulator, n_grid=n_grid, device=device)
        ax.contourf(xx, tt, zz, levels=np.linspace(0.0, 1.0, 16), cmap=cmap, vmin=0.0, vmax=1.0)
        ax.contour(xx, tt, zz, levels=[0.25, 0.5, 0.75], colors="0.35", linewidths=0.25, alpha=0.45)
        _draw_reference_lines_2d(ax)
        _draw_points_2d(ax, _stage_training(stage), _stage_selected(stage))
        ax.text(
            0.045,
            0.92,
            rf"$t={stage_idx + 1}$",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=7.0,
            color=color,
        )
        ax.set_xlim(*CASE02.x_bounds)
        ax.set_ylim(*CASE02.theta_bounds)
        ax.set_xticks([0.0, 0.5, 1.0])
        ax.set_yticks([0.0, 1.0, 2.0, 3.0])
        ax.tick_params(axis="both", labelsize=6.5, width=0.5, length=2.0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    for ax in axes[-1, :]:
        ax.set_xlabel(r"$x$")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$\theta$")
    fig.tight_layout(pad=0.68, w_pad=0.34, h_pad=0.42)
    path = out_dir / f"case02_{method_slug}_al_uncertainty_planar_seed{int(data.get('seed', 0))}.svg"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_surface_3d(
    data: dict[str, Any],
    *,
    artifact_path: Path,
    out_dir: Path,
    n_grid: int,
    device: torch.device,
) -> Path:
    method_label = _method_label(data)
    method_slug = method_label.lower().replace("-", "_")
    color = METHOD_COLORS.get(method_label, "#1f77b4")
    config = data.get("config", {})
    kernel = str(config.get("emulator_kernel", "matern"))
    adam_steps = int(config.get("emulator_adam_steps", 80))
    stages = list(range(10))

    fig = plt.figure(figsize=(12.2, 5.6))
    for pos, stage_idx in enumerate(stages, start=1):
        ax = _add_3d_axes(fig, _panel_box(pos))
        stage = data["history"][stage_idx]
        emulator = _fit_stage_emulator(stage, kernel=kernel, adam_steps=adam_steps, device=device)
        xx, tt, zz = _std_surface(emulator, n_grid=n_grid, device=device)
        surface_rgb = SURFACE_LIGHT.shade(
            np.clip(zz, 0.0, 1.0),
            cmap=SURFACE_CMAP,
            blend_mode="soft",
            vert_exag=0.65,
        )
        surface_rgb[..., 3] = 0.82
        ax.plot_surface(
            xx,
            tt,
            zz,
            facecolors=surface_rgb,
            edgecolor="none",
            linewidth=0.0,
            antialiased=True,
            shade=False,
            rstride=1,
            cstride=1,
            zorder=1,
        )
        _draw_reference_lines_3d(ax, xx, tt, zz)
        _draw_points_3d(ax, _stage_training(stage), _stage_selected(stage), xx, tt, zz)
        _style_3d_stage(ax, stage_idx, color)

    path = out_dir / f"case02_{method_slug}_al_uncertainty_3d_seed{int(data.get('seed', 0))}.svg"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--okoh-artifact", type=Path, default=DEFAULT_OKOH_ARTIFACT)
    parser.add_argument("--pogc-artifact", type=Path, default=DEFAULT_POGC_ARTIFACT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--n-grid", type=int, default=45)
    parser.add_argument("--device", type=str, default="cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    outputs: list[Path] = []
    for artifact in [Path(args.okoh_artifact), Path(args.pogc_artifact)]:
        data = _load_artifact(artifact)
        outputs.append(
            plot_planar(
                data,
                artifact_path=artifact,
                out_dir=Path(args.out_dir),
                n_grid=int(args.n_grid),
                device=device,
            )
        )
        outputs.append(
            plot_surface_3d(
                data,
                artifact_path=artifact,
                out_dir=Path(args.out_dir),
                n_grid=int(args.n_grid),
                device=device,
            )
        )
    for path in outputs:
        print(f"[case02] wrote {path}")


if __name__ == "__main__":
    main()
