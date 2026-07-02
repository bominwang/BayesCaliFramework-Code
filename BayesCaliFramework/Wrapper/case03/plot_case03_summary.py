# -*- coding: utf-8 -*-
"""Plot Case03 emulator error and Jacobian uncertainty as separate figures."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.ticker import MaxNLocator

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
    EMULATOR_NUGGET,
    deta_dtheta_simulator,
    eta_simulator,
    make_field_sobol_design,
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
        "axes.labelsize": 7.4,
        "xtick.labelsize": 6.7,
        "ytick.labelsize": 6.7,
    }
)

OUT_DIR = CASE_DIR / "outputs" / "figures"
ROW_COLORS = (
    {"line": "#2456a6", "fill": "#9ab7df"},
    {"line": "#8a4a00", "fill": "#e2b07e"},
)


def _generate_training_data(*, n_max: int, seed: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    x_sim = make_field_sobol_design(
        int(n_max),
        theta_bounds=CASE03.theta_bounds,
        seed=int(seed),
        dtype=torch.float64,
        device=device,
    )
    y_sim = eta_simulator(x_sim).reshape(-1, 1)
    return x_sim, y_sim


def _train_emulator(
    x_sim: torch.Tensor,
    y_sim: torch.Tensor,
    *,
    n_sim: int,
    device: torch.device,
    kernel: str,
    adam_steps: int,
    deterministic_noise: float,
) -> ScalarEmulator:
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
    return ScalarEmulator(
        ScalarEmulatorConfig(
            gp_config=gp_config,
            dtype=torch.float64,
            device=device,
            verbose=False,
        )
    ).fit(
        x_sim[: int(n_sim), 0:1],
        x_sim[: int(n_sim), 1:4],
        y_sim[: int(n_sim)],
    )


def _pack_points(x_values: torch.Tensor, theta_slice: torch.Tensor) -> torch.Tensor:
    theta = theta_slice.reshape(1, -1).expand(x_values.shape[0], -1)
    return torch.cat([x_values.reshape(-1, 1), theta], dim=1)


def _curve_for_theta_ref(
    emulator: ScalarEmulator,
    x_grid: torch.Tensor,
    theta_ref: torch.Tensor,
    *,
    batch_size: int,
    truth_scale: float,
    tangent_scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    n_x = int(x_grid.shape[0])
    error_curve = np.empty(n_x, dtype=float)
    jac_curve = np.empty(n_x, dtype=float)
    for start in range(0, n_x, int(batch_size)):
        stop = min(start + int(batch_size), n_x)
        x_batch = x_grid[start:stop].reshape(-1, 1)
        packed = _pack_points(x_batch, theta_ref)
        theta_batch = packed[:, 1:]
        y_true = eta_simulator(packed).reshape(-1)
        y_pred = emulator.mean(x_batch, theta_batch).reshape(-1)
        error_curve[start:stop] = 100.0 * torch.abs(y_pred - y_true).detach().cpu().numpy() / truth_scale

        posterior = emulator.geometry_posterior(
            x_batch,
            theta_batch,
            jacobian_x=x_batch,
            jacobian_theta=theta_batch,
            include_value_noise=False,
        )
        diag = torch.diagonal(posterior.jacobian_covariance, dim1=-2, dim2=-1)
        variance_by_dim = diag.reshape(packed.shape[0], 3).clamp_min(0.0)
        jac_curve[start:stop] = (
            100.0
            * torch.sqrt(torch.sum(variance_by_dim, dim=1)).detach().cpu().numpy()
            / tangent_scale
        )
    return error_curve, jac_curve


def _plot_metric_row(
    *,
    x_grid: torch.Tensor,
    n_values: list[int],
    row_data: list[np.ndarray],
    ylabel: str,
    line_color: str,
    output_path: Path,
) -> None:
    fig_width = max(7.0, 1.9 * len(n_values) + 0.55)
    fig = plt.figure(figsize=(fig_width, 2.15))
    grid = fig.add_gridspec(1, len(n_values), wspace=0.14)
    x_np = x_grid.detach().cpu().numpy()
    row_max = max(float(np.max(item)) for item in row_data)
    letters = "abcdefghijklmnopqrstuvwxyz"

    for col, n_sim in enumerate(n_values):
        ax = fig.add_subplot(grid[0, col])
        ax.plot(x_np, row_data[col], color=line_color, linewidth=1.25)
        ax.set_xlim(*CASE03.x_bounds)
        ax.set_ylim(0.0, row_max * 1.06)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.text(
            0.03,
            0.95,
            f"({letters[col]})  n={int(n_sim)}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=6.8,
        )
        ax.set_xlabel(r"$\Delta T_{\rm sup}$")
        if col == 0:
            ax.set_ylabel(ylabel)
        else:
            ax.tick_params(labelleft=False)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    fig.savefig(output_path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-sim-values", type=int, nargs="+", default=[16, 32, 64, 128])
    parser.add_argument("--seed", type=int, default=20260520)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--kernel", type=str, default="rbf", choices=["rbf", "matern"])
    parser.add_argument("--x-grid-size", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--adam-steps", type=int, default=180)
    parser.add_argument("--emulator-nugget", type=float, default=EMULATOR_NUGGET)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if str(args.device).startswith("cuda") and not torch.cuda.is_available():
        print("[case03] CUDA requested but unavailable, falling back to CPU.")
        args.device = "cpu"
    device = torch.device(args.device)

    n_values = [int(value) for value in args.n_sim_values]
    if len(n_values) < 2:
        raise ValueError("provide at least two n_sim values")

    x_grid = torch.linspace(CASE03.x_bounds[0], CASE03.x_bounds[1], int(args.x_grid_size), dtype=torch.float64, device=device)
    theta_ref = torch.tensor(CASE03.theta_nominal, dtype=torch.float64, device=device)
    packed_ref = _pack_points(x_grid, theta_ref)
    truth_scale = max(float(torch.max(torch.abs(eta_simulator(packed_ref).reshape(-1))).item()), 1e-12)
    tangent_scale = max(float(torch.max(torch.linalg.norm(deta_dtheta_simulator(packed_ref), dim=-1)).item()), 1e-12)

    x_sim, y_sim = _generate_training_data(n_max=max(n_values), seed=int(args.seed), device=device)

    row_curves: list[list[np.ndarray]] = [[], []]
    for n_sim in n_values:
        print(f"[case03 summary] train n_sim={n_sim} on {device}")
        emulator = _train_emulator(
            x_sim,
            y_sim,
            n_sim=n_sim,
            device=device,
            kernel=args.kernel,
            adam_steps=int(args.adam_steps),
            deterministic_noise=float(args.emulator_nugget),
        )
        error_curve, jac_curve = _curve_for_theta_ref(
            emulator,
            x_grid,
            theta_ref,
            batch_size=int(args.batch_size),
            truth_scale=truth_scale,
            tangent_scale=tangent_scale,
        )
        row_curves[0].append(error_curve)
        row_curves[1].append(jac_curve)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "_".join(str(value) for value in n_values)
    _plot_metric_row(
        x_grid=x_grid,
        n_values=n_values,
        row_data=row_curves[0],
        ylabel="mean abs. error (%)",
        line_color=ROW_COLORS[0]["line"],
        output_path=OUT_DIR / f"case03_emulator_error_curve_nsim_{suffix}.svg",
    )
    _plot_metric_row(
        x_grid=x_grid,
        n_values=n_values,
        row_data=row_curves[1],
        ylabel="mean Jacobian s.d. (%)",
        line_color=ROW_COLORS[1]["line"],
        output_path=OUT_DIR / f"case03_jacobian_uncertainty_curve_nsim_{suffix}.svg",
    )


if __name__ == "__main__":
    main()
