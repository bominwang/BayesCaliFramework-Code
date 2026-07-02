# -*- coding: utf-8 -*-
"""Compact Nature-style summary figure for Case03."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

CASE_DIR = Path(__file__).resolve().parent
ROOT = CASE_DIR.parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(CASE_DIR) not in sys.path:
    sys.path.insert(0, str(CASE_DIR))

from BayesCaliFramework.Simulator.gp_model import GPModelConfig  # noqa: E402
from BayesCaliFramework.Simulator.gp_training import ScalarEmulator, ScalarEmulatorConfig  # noqa: E402
from problem_definition import (  # noqa: E402
    CASE03,
    TRUE_THETA,
    deta_dtheta_simulator,
    deterministic_l2_mismatch,
    eta_simulator,
    eta_truth,
    least_squares_pseudo_true,
    make_field_sobol_design,
    make_observation_points,
    make_uniform_grid,
    pack_x_theta,
)

plt.rcParams.update(
    {
        "font.family": "Arial",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "mathtext.fontset": "stix",
        "svg.fonttype": "none",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "axes.unicode_minus": False,
        "font.size": 7.0,
        "axes.labelsize": 7.5,
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.8,
        "legend.fontsize": 6.5,
    }
)


def _np(value: torch.Tensor) -> np.ndarray:
    return value.detach().cpu().numpy()


def _train_emulator(
    *,
    n_sim: int,
    seed: int,
    device: torch.device,
    kernel: str,
    adam_steps: int,
    deterministic_noise: float,
) -> tuple[ScalarEmulator, torch.Tensor]:
    x_sim = make_field_sobol_design(
        int(n_sim),
        theta_bounds=CASE03.theta_bounds,
        seed=int(seed),
        dtype=torch.float64,
        device=device,
    )
    y_sim = eta_simulator(x_sim).reshape(-1, 1)
    gp_config = GPModelConfig(
        kernel=kernel,  # type: ignore[arg-type]
        matern_nu=2.5,
        use_ard=True,
        learn_noise=False,
        deterministic_noise=float(deterministic_noise),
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
    ).fit(
        x_sim[:, 0:1],
        x_sim[:, 1:3],
        y_sim,
    )
    return emulator, x_sim


def _batched_mean(emulator: ScalarEmulator, packed: np.ndarray, *, batch_size: int) -> np.ndarray:
    chunks: list[np.ndarray] = []
    for start in range(0, packed.shape[0], int(batch_size)):
        stop = min(start + int(batch_size), packed.shape[0])
        batch = packed[start:stop]
        pred = emulator.mean(
            torch.as_tensor(batch[:, :1].copy(), dtype=torch.float64, device=emulator.device),
            torch.as_tensor(batch[:, 1:].copy(), dtype=torch.float64, device=emulator.device),
        )
        chunks.append(pred.detach().cpu().numpy().reshape(-1))
    return np.concatenate(chunks, axis=0)


def _integrated_error_surface(
    emulator: ScalarEmulator,
    *,
    v0_grid: np.ndarray,
    g_grid: np.ndarray,
    t_grid: np.ndarray,
    batch_size: int,
) -> np.ndarray:
    truth = eta_truth(torch.as_tensor(t_grid, dtype=torch.float64, device=emulator.device)).detach().cpu().numpy().reshape(-1)
    truth_scale = max(float(np.max(np.abs(truth))), 1e-12)
    out = np.empty((g_grid.size, v0_grid.size), dtype=float)
    for i, g in enumerate(g_grid):
        theta = np.column_stack([np.repeat(v0_grid, t_grid.size), np.full(v0_grid.size * t_grid.size, float(g))])
        tt = np.tile(t_grid, v0_grid.size).reshape(-1, 1)
        packed = np.column_stack([tt.reshape(-1), theta])
        pred = _batched_mean(emulator, packed, batch_size=batch_size)
        pred = pred.reshape(v0_grid.size, t_grid.size)
        abs_err = np.abs(pred - truth.reshape(1, -1))
        out[i, :] = 100.0 * np.mean(abs_err, axis=1) / truth_scale
    return out


def _integrated_jacobian_surface(
    emulator: ScalarEmulator,
    *,
    v0_grid: np.ndarray,
    g_grid: np.ndarray,
    t_grid: np.ndarray,
    batch_size: int,
) -> np.ndarray:
    out = np.empty((g_grid.size, v0_grid.size), dtype=float)
    dim_theta = 2
    for i, g in enumerate(g_grid):
        rows: list[float] = []
        for start in range(0, v0_grid.size, max(1, batch_size // max(1, t_grid.size))):
            stop = min(start + max(1, batch_size // max(1, t_grid.size)), v0_grid.size)
            vv = v0_grid[start:stop]
            packed_rows = []
            for v0 in vv:
                theta_block = np.column_stack([
                    np.full(t_grid.size, float(v0)),
                    np.full(t_grid.size, float(g)),
                ])
                packed_rows.append(np.column_stack([t_grid, theta_block]))
            packed = np.vstack(packed_rows)
            x = torch.as_tensor(packed[:, :1].copy(), dtype=torch.float64, device=emulator.device)
            theta = torch.as_tensor(packed[:, 1:].copy(), dtype=torch.float64, device=emulator.device)
            true_tangent = deta_dtheta_simulator(torch.as_tensor(packed, dtype=torch.float64, device=emulator.device))
            true_scale = max(float(torch.linalg.norm(true_tangent, dim=-1).max().detach().cpu().item()), 1e-12)
            posterior = emulator.geometry_posterior(
                x,
                theta,
                jacobian_x=x,
                jacobian_theta=theta,
                include_value_noise=False,
            )
            diag = torch.diagonal(posterior.jacobian_covariance, dim1=-2, dim2=-1)
            variance_by_dim = diag.reshape(packed.shape[0], dim_theta).clamp_min(0.0)
            norm_std = torch.sqrt(torch.sum(variance_by_dim, dim=1)).detach().cpu().numpy().reshape(vv.size, t_grid.size)
            rows.append(100.0 * np.mean(norm_std, axis=1) / true_scale)
        out[i, :] = np.concatenate(rows, axis=0)
    return out


def _sliced_error_surface(
    emulator: ScalarEmulator,
    *,
    v0_grid: np.ndarray,
    g_grid: np.ndarray,
    x_slices: np.ndarray,
    batch_size: int,
) -> np.ndarray:
    vv, gg = np.meshgrid(v0_grid, g_grid, indexing="xy")
    theta_points = np.column_stack([vv.reshape(-1), gg.reshape(-1)])
    out = np.zeros((g_grid.size, v0_grid.size), dtype=float)
    for x_val in x_slices:
        packed = np.column_stack([np.full(theta_points.shape[0], float(x_val)), theta_points])
        pred = _batched_mean(emulator, packed, batch_size=batch_size)
        sim_vals = eta_simulator(torch.as_tensor(packed, dtype=torch.float64, device=emulator.device)).detach().cpu().numpy().reshape(-1)
        response_scale = max(float(np.max(np.abs(sim_vals))), 1e-12)
        abs_err = np.abs(pred - sim_vals).reshape(g_grid.size, v0_grid.size)
        out += 100.0 * abs_err / response_scale
    return out / float(x_slices.size)


def _sliced_jacobian_surface(
    emulator: ScalarEmulator,
    *,
    v0_grid: np.ndarray,
    g_grid: np.ndarray,
    x_slices: np.ndarray,
    batch_size: int,
) -> np.ndarray:
    vv, gg = np.meshgrid(v0_grid, g_grid, indexing="xy")
    theta_points = np.column_stack([vv.reshape(-1), gg.reshape(-1)])
    out = np.zeros((g_grid.size, v0_grid.size), dtype=float)
    all_packed = np.vstack(
        [np.column_stack([np.full(theta_points.shape[0], float(x_val)), theta_points]) for x_val in x_slices]
    )
    true_tangent = deta_dtheta_simulator(torch.as_tensor(all_packed, dtype=torch.float64, device=emulator.device))
    true_scale = max(float(torch.linalg.norm(true_tangent, dim=-1).max().detach().cpu().item()), 1e-12)
    for x_val in x_slices:
        packed = np.column_stack([np.full(theta_points.shape[0], float(x_val)), theta_points])
        x = torch.as_tensor(packed[:, :1].copy(), dtype=torch.float64, device=emulator.device)
        theta = torch.as_tensor(packed[:, 1:].copy(), dtype=torch.float64, device=emulator.device)
        posterior = emulator.geometry_posterior(
            x,
            theta,
            jacobian_x=x,
            jacobian_theta=theta,
            include_value_noise=False,
        )
        diag = torch.diagonal(posterior.jacobian_covariance, dim1=-2, dim2=-1)
        variance_by_dim = diag.reshape(packed.shape[0], 2).clamp_min(0.0)
        norm_std = torch.sqrt(torch.sum(variance_by_dim, dim=1)).detach().cpu().numpy().reshape(g_grid.size, v0_grid.size)
        out += 100.0 * norm_std / true_scale
    return out / float(x_slices.size)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-sim", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20260520)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--kernel", type=str, default="rbf", choices=["rbf", "matern"])
    parser.add_argument("--grid-size", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--adam-steps", type=int, default=120)
    parser.add_argument("--emulator-nugget", type=float, default=CASE03.emulator_nugget)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if str(args.device).startswith("cuda") and not torch.cuda.is_available():
        print("[case03] CUDA requested but unavailable, falling back to CPU.")
        args.device = "cpu"
    device = torch.device(args.device)

    pseudo_theta = least_squares_pseudo_true()
    nominal_theta = torch.tensor(TRUE_THETA, dtype=torch.float64, device=device)
    alt_theta = torch.tensor([float(pseudo_theta[0]) - 0.45, float(pseudo_theta[1]) + 0.35], dtype=torch.float64, device=device)
    alt_theta[0] = alt_theta[0].clamp(*CASE03.theta_bounds[0])
    alt_theta[1] = alt_theta[1].clamp(*CASE03.theta_bounds[1])
    obs_t = make_observation_points(CASE03.n_observations, dtype=torch.float64, device=device)
    obs_y = eta_truth(obs_t)
    t = make_uniform_grid(700, dtype=torch.float64, device=device)

    emulator, x_sim = _train_emulator(
        n_sim=int(args.n_sim),
        seed=int(args.seed),
        device=device,
        kernel=args.kernel,
        adam_steps=int(args.adam_steps),
        deterministic_noise=float(args.emulator_nugget),
    )

    theta_family = [nominal_theta, pseudo_theta.to(device), alt_theta]

    v0_grid = np.linspace(CASE03.theta_bounds[0][0], CASE03.theta_bounds[0][1], int(args.grid_size))
    g_grid = np.linspace(CASE03.theta_bounds[1][0], CASE03.theta_bounds[1][1], int(args.grid_size))
    x_slices = make_uniform_grid(10, include_boundary=False, dtype=torch.float64, device=device).detach().cpu().numpy().reshape(-1)

    mismatch = deterministic_l2_mismatch(
        torch.as_tensor(np.column_stack([np.repeat(v0_grid, g_grid.size), np.tile(g_grid, v0_grid.size)]), dtype=torch.float64, device=device),
        n_grid=1201,
    ).detach().cpu().numpy().reshape(g_grid.size, v0_grid.size)
    error_surface = _sliced_error_surface(
        emulator,
        v0_grid=v0_grid,
        g_grid=g_grid,
        x_slices=x_slices,
        batch_size=int(args.batch_size),
    )
    jac_surface = _sliced_jacobian_surface(
        emulator,
        v0_grid=v0_grid,
        g_grid=g_grid,
        x_slices=x_slices,
        batch_size=int(args.batch_size),
    )

    fig = plt.figure(figsize=(7.4, 5.2))
    gs = fig.add_gridspec(
        2,
        2,
        left=0.075,
        right=0.965,
        bottom=0.10,
        top=0.93,
        wspace=0.28,
        hspace=0.34,
    )
    ax_resp = fig.add_subplot(gs[0, 0])
    ax_mismatch = fig.add_subplot(gs[0, 1])
    ax_error = fig.add_subplot(gs[1, 0])
    ax_jac = fig.add_subplot(gs[1, 1])

    ax_resp.plot(_np(t).reshape(-1), _np(eta_truth(t)).reshape(-1), color="black", linewidth=1.75, label="truth")
    for theta, color, label in [
        (nominal_theta, "#8172b3", r"nominal simulator"),
        (pseudo_theta.to(device), "#c44e52", r"$L^2$ pseudo-true"),
        (alt_theta, "#55a868", "tangent-shifted fit"),
    ]:
        y = eta_simulator(pack_x_theta(t, theta)).detach().cpu().numpy().reshape(-1)
        ax_resp.plot(_np(t).reshape(-1), y, color=color, linewidth=1.25, label=label)
    ax_resp.scatter(_np(obs_t).reshape(-1), _np(obs_y).reshape(-1), s=14, facecolors="white", edgecolors="black", linewidths=0.55, zorder=5)
    ax_resp.set_xlabel(r"physical input $x$")
    ax_resp.set_ylabel("response")
    ax_resp.grid(True, color="#dedede", linewidth=0.5, alpha=0.8)
    ax_resp.set_xlim(*CASE03.x_bounds)
    ax_resp.legend(frameon=False, loc="lower left")
    ax_resp.set_title("a  Truth and simulator responses", loc="left", fontweight="bold", fontsize=8.0)

    levels_m = np.linspace(float(np.min(mismatch)), float(np.quantile(mismatch, 0.96)), 42)
    c1 = ax_mismatch.contourf(v0_grid, g_grid, np.clip(mismatch, levels_m[0], levels_m[-1]), levels=levels_m, cmap="viridis")
    ax_mismatch.contour(v0_grid, g_grid, mismatch, levels=8, colors="white", linewidths=0.35, alpha=0.55)
    ax_mismatch.scatter([float(nominal_theta[0])], [float(nominal_theta[1])], s=22, color="#8172b3", edgecolors="white", linewidths=0.45, label="nominal")
    ax_mismatch.scatter([float(pseudo_theta[0])], [float(pseudo_theta[1])], s=28, color="#c44e52", edgecolors="white", linewidths=0.45)
    ax_mismatch.set_xlabel(r"$\theta_1$")
    ax_mismatch.set_ylabel(r"$\theta_2$")
    ax_mismatch.set_xlim(*CASE03.theta_bounds[0])
    ax_mismatch.set_ylim(*CASE03.theta_bounds[1])
    ax_mismatch.set_title("b  Parameter-space mismatch surface", loc="left", fontweight="bold", fontsize=8.0)
    cbar1 = fig.colorbar(c1, ax=ax_mismatch, fraction=0.046, pad=0.025)
    cbar1.set_label(r"$L^2$ mismatch")
    cbar1.ax.tick_params(labelsize=6.3)

    levels_e = np.linspace(0.0, float(np.quantile(error_surface, 0.98)), 42)
    c2 = ax_error.contourf(v0_grid, g_grid, np.clip(error_surface, levels_e[0], levels_e[-1]), levels=levels_e, cmap="coolwarm", extend="max")
    ax_error.scatter([float(nominal_theta[0])], [float(nominal_theta[1])], s=22, color="#8172b3", edgecolors="white", linewidths=0.45)
    ax_error.scatter([float(pseudo_theta[0])], [float(pseudo_theta[1])], s=28, color="#c44e52", edgecolors="white", linewidths=0.45)
    ax_error.set_xlabel(r"$\theta_1$")
    ax_error.set_ylabel(r"$\theta_2$")
    ax_error.set_xlim(*CASE03.theta_bounds[0])
    ax_error.set_ylim(*CASE03.theta_bounds[1])
    ax_error.set_title(r"c  Mean emulator error over 10 x-slices, $n_{sim}=%d$" % int(args.n_sim), loc="left", fontweight="bold", fontsize=8.0)
    cbar2 = fig.colorbar(c2, ax=ax_error, fraction=0.046, pad=0.025)
    cbar2.set_label("mean abs emulator error (% of max simulator response)")
    cbar2.ax.tick_params(labelsize=6.3)

    levels_j = np.linspace(0.0, float(np.quantile(jac_surface, 0.98)), 42)
    c3 = ax_jac.contourf(v0_grid, g_grid, np.clip(jac_surface, levels_j[0], levels_j[-1]), levels=levels_j, cmap="magma", extend="max")
    ax_jac.scatter([float(nominal_theta[0])], [float(nominal_theta[1])], s=22, color="#8172b3", edgecolors="white", linewidths=0.45)
    ax_jac.scatter([float(pseudo_theta[0])], [float(pseudo_theta[1])], s=28, color="#c44e52", edgecolors="white", linewidths=0.45)
    ax_jac.set_xlabel(r"$\theta_1$")
    ax_jac.set_ylabel(r"$\theta_2$")
    ax_jac.set_xlim(*CASE03.theta_bounds[0])
    ax_jac.set_ylim(*CASE03.theta_bounds[1])
    ax_jac.set_title(r"d  Mean Jacobian uncertainty over 10 x-slices, $n_{sim}=%d$" % int(args.n_sim), loc="left", fontweight="bold", fontsize=8.0)
    cbar3 = fig.colorbar(c3, ax=ax_jac, fraction=0.046, pad=0.025)
    cbar3.set_label("mean tangent s.d. (% of max true tangent)")
    cbar3.ax.tick_params(labelsize=6.3)

    path = CASE_DIR / "outputs" / "figures" / f"case03_compact_summary_nsim{int(args.n_sim):03d}.svg"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {path}")


if __name__ == "__main__":
    main()
