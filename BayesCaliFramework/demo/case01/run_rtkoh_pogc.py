# -*- coding: utf-8 -*-
"""Run POGC-RTKOH on demo Case01."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch

CASE_DIR = Path(__file__).resolve().parent
ROOT = CASE_DIR.parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(CASE_DIR) not in sys.path:
    sys.path.insert(0, str(CASE_DIR))

from BayesCaliFramework.Wrapper import RTKOHPOGC  # noqa: E402
from case01_run_utils import (  # noqa: E402
    CASE01,
    generate_field_data,
    make_run_seeds,
    make_uniform_grid,
    mode_metrics,
    prediction_metrics,
    pseudo_residual,
    resolve_device,
    save_artifact,
    set_seed,
    train_scalar_emulator,
)

OUT_DIR = CASE_DIR / "outputs" / "rtkoh_pogc"
METHOD_LABEL = "RTKOH-POGC"
PLOT_COLOR = "#1f77b4"
FIGSIZE = (3.35, 2.6)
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
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
    }
)


def _flat_numpy(value: Any) -> np.ndarray:
    return np.asarray(value, dtype=float).reshape(-1)


def _style_axes(ax: plt.Axes, *, xlabel: str, ylabel: str) -> None:
    ax.set_xlabel(xlabel, fontname=TEXT_FONT, fontsize=10)
    ax.set_ylabel(ylabel, fontname=TEXT_FONT, fontsize=10)
    ax.xaxis.label.set_fontfamily(TEXT_FONT)
    ax.yaxis.label.set_fontfamily(TEXT_FONT)
    ax.tick_params(axis="both", labelsize=8.5)
    for tick_label in [*ax.get_xticklabels(), *ax.get_yticklabels()]:
        tick_label.set_fontname(TEXT_FONT)
        tick_label.set_fontsize(8.5)
    ax.grid(True, color="#dedede", linewidth=0.5, alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _save_prediction_figure(
    *,
    field: dict[str, np.ndarray],
    x_eval: torch.Tensor,
    y_truth: np.ndarray,
    prediction: dict[str, Any],
    out_dir: Path,
    n_obs: int,
    n_sim: int,
    seed: int,
) -> str:
    x_np = x_eval.detach().cpu().numpy().reshape(-1)
    mean = _flat_numpy(prediction["mean"])
    std = _flat_numpy(prediction.get("std_total", prediction["std"]))
    truth = _flat_numpy(y_truth)
    lower = mean - 1.96 * std
    upper = mean + 1.96 * std

    fig, ax = plt.subplots(figsize=FIGSIZE)
    fig.subplots_adjust(left=0.16, right=0.97, bottom=0.17, top=0.96)
    ax.plot(x_np, truth, color="black", linewidth=2.15, linestyle="--")
    ax.plot(x_np, mean, color=PLOT_COLOR, linewidth=1.65)
    ax.fill_between(x_np, lower, upper, color=PLOT_COLOR, alpha=0.18, linewidth=0.0)
    ax.scatter(
        field["x_obs"].reshape(-1),
        field["y_obs"].reshape(-1),
        s=18,
        facecolors="white",
        edgecolors="black",
        linewidths=0.65,
        zorder=5,
    )
    ax.set_xlim(0.0, 1.0)
    _style_axes(ax, xlabel=r"$x$", ylabel=r"$y(x)$")

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    path = fig_dir / f"case01_rtkoh_pogc_prediction_nobs{int(n_obs):03d}_nsim{int(n_sim):03d}_seed{int(seed)}.svg"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def _save_discrepancy_figure(
    *,
    x_eval: torch.Tensor,
    discrepancy: dict[str, Any],
    out_dir: Path,
    n_obs: int,
    n_sim: int,
    seed: int,
) -> str:
    x_np = x_eval.detach().cpu().numpy().reshape(-1)
    mean = _flat_numpy(discrepancy["mean"])
    std = _flat_numpy(discrepancy.get("std_total", discrepancy["std"]))
    lower = mean - 1.96 * std
    upper = mean + 1.96 * std
    truth = pseudo_residual(x_eval).detach().cpu().numpy().reshape(-1)

    fig, ax = plt.subplots(figsize=FIGSIZE)
    fig.subplots_adjust(left=0.16, right=0.97, bottom=0.17, top=0.96)
    ax.axhline(0.0, color="0.35", linewidth=1.0, linestyle=":")
    ax.plot(x_np, truth, color="black", linewidth=1.6, linestyle="--")
    ax.plot(x_np, mean, color=PLOT_COLOR, linewidth=1.65)
    ax.fill_between(x_np, lower, upper, color=PLOT_COLOR, alpha=0.18, linewidth=0.0)
    ax.set_xlim(0.0, 1.0)
    _style_axes(ax, xlabel=r"$x$", ylabel=r"$\delta(x)$")

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    path = fig_dir / f"case01_rtkoh_pogc_discrepancy_nobs{int(n_obs):03d}_nsim{int(n_sim):03d}_seed{int(seed)}.svg"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def _save_theta_kde_figure(
    *,
    theta_samples: np.ndarray,
    out_dir: Path,
    n_obs: int,
    n_sim: int,
    seed: int,
) -> str:
    samples = _flat_numpy(theta_samples)
    samples = samples[np.isfinite(samples)]
    lower, upper = CASE01.theta_bounds

    fig, ax = plt.subplots(figsize=FIGSIZE)
    fig.subplots_adjust(left=0.16, right=0.97, bottom=0.17, top=0.96)
    if samples.size >= 3:
        sns.kdeplot(
            x=samples,
            ax=ax,
            color=PLOT_COLOR,
            linewidth=1.7,
            fill=True,
            alpha=0.18,
            bw_adjust=0.9,
            cut=2,
        )
    elif samples.size:
        ax.hist(samples, bins=12, range=(lower, upper), density=True, color=PLOT_COLOR, alpha=0.24)
    ymax = float(ax.get_ylim()[1])
    if samples.size:
        ax.axvline(float(np.median(samples)), color="black", linewidth=1.05)
    ax.set_xlim(float(lower), float(upper))
    ax.set_ylim(bottom=0.0, top=1.10 * ymax)
    _style_axes(ax, xlabel=r"$\theta$", ylabel=r"$\mathrm{Posterior\ density}$")

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    path = fig_dir / f"case01_rtkoh_pogc_theta_kde_nobs{int(n_obs):03d}_nsim{int(n_sim):03d}_seed{int(seed)}.svg"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def _save_std_decomposition_figure(
    *,
    x_eval: torch.Tensor,
    prediction: dict[str, Any],
    out_dir: Path,
    n_obs: int,
    n_sim: int,
    seed: int,
) -> str:
    x_np = x_eval.detach().cpu().numpy().reshape(-1)
    series = [
        (r"$\mathrm{total}$", "std_total", "#08306b", "-"),
        (r"$\mathrm{state}$", "std_state", "#2171b5", "--"),
        (r"$\mathrm{conditional}$", "std_conditional", "#6baed6", ":"),
    ]

    fig, ax = plt.subplots(figsize=FIGSIZE)
    fig.subplots_adjust(left=0.16, right=0.97, bottom=0.17, top=0.96)
    for label, key, color, linestyle in series:
        if key not in prediction:
            continue
        ax.plot(
            x_np,
            _flat_numpy(prediction[key]),
            color=color,
            linestyle=linestyle,
            linewidth=1.55,
            label=label,
        )
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(bottom=0.0)
    _style_axes(ax, xlabel=r"$x$", ylabel=r"$\mathrm{STD}$")
    ax.legend(frameon=False, fontsize=6.8, loc="upper right", prop={"family": TEXT_FONT, "size": 6.8})

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    path = fig_dir / f"case01_rtkoh_pogc_std_decomposition_nobs{int(n_obs):03d}_nsim{int(n_sim):03d}_seed{int(seed)}.svg"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def _save_geometry_diagnostics_figure(
    *,
    x_eval: torch.Tensor,
    prediction: dict[str, Any],
    out_dir: Path,
    n_obs: int,
    n_sim: int,
    seed: int,
) -> str | None:
    keys = [
        (r"$|\Delta K_{\mathrm{geom}}|$", "geometry_correction_abs_mean", "#08306b", "-"),
        (r"$\Delta K_{\mathrm{geom}}^{+}$", "geometry_correction_positive_mean", "#2171b5", "--"),
        (r"$\Delta K_{\mathrm{geom}}^{-}$", "geometry_correction_negative_mean", "#6baed6", ":"),
    ]
    available = [(label, key, color, style) for label, key, color, style in keys if key in prediction]
    if not available:
        return None

    x_np = x_eval.detach().cpu().numpy().reshape(-1)
    fig, ax = plt.subplots(figsize=FIGSIZE)
    fig.subplots_adjust(left=0.16, right=0.97, bottom=0.17, top=0.96)
    for label, key, color, linestyle in available:
        ax.plot(
            x_np,
            _flat_numpy(prediction[key]),
            color=color,
            linestyle=linestyle,
            linewidth=1.45,
            label=label,
        )
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(bottom=0.0)
    _style_axes(ax, xlabel=r"$x$", ylabel=r"$\Delta K_{\mathrm{geom}}$")
    ax.legend(frameon=False, fontsize=6.4, loc="upper right", prop={"family": TEXT_FONT, "size": 6.4})

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    path = fig_dir / f"case01_rtkoh_pogc_geometry_diagnostics_nobs{int(n_obs):03d}_nsim{int(n_sim):03d}_seed{int(seed)}.svg"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def _prediction_geometry_diagnostics(prediction: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in prediction.items() if key.startswith("geometry_")}


def _run_one(n_obs: int, args: argparse.Namespace, device: torch.device) -> dict[str, Any]:
    seeds = make_run_seeds(args.seed, n_obs, args.n_sim)
    run_seed = int(seeds["run_seed"])
    set_seed(run_seed)

    emulator, sim_data = train_scalar_emulator(
        n_sim=int(args.n_sim),
        seed=run_seed,
        device=device,
        kernel=args.emulator_kernel,
        adam_steps=int(args.emulator_adam_steps),
        emulator_nugget=CASE01.emulator_nugget,
        verbose=args.verbose,
    )
    field = generate_field_data(int(n_obs), run_seed, device, obs_noise_std=float(args.obs_noise_std))

    X_obs = torch.as_tensor(field["x_obs"], dtype=emulator.dtype, device=device)
    y_field = torch.as_tensor(field["y_obs"], dtype=emulator.dtype, device=device)
    model = RTKOHPOGC(
        emulator=emulator,
        theta_prior=[CASE01.theta_bounds],
        y_field=y_field,
        X_obs=X_obs,
        obs_noise_var=float(args.obs_noise_std) ** 2,
        discrepancy_kernel=args.discrepancy_kernel,
        discrepancy_matern_nu=2.5,
        discrepancy_ard=True,
        standardize_discrepancy_inputs=True,
        default_discrepancy_lengthscale=float(args.discrepancy_lengthscale),
        tangent_integration_rule=args.tangent_integration_rule,
        geometry_closure=args.geometry_closure,
        geometry_active_rank=args.geometry_active_rank,
        adaptive_mixture=False,
        adaptive_loglik_tol=float(args.adaptive_loglik_tol),
        theta_eval_workers=args.theta_eval_workers,
        theta_eval_min_batch=int(args.theta_eval_min_batch),
    )

    start = time.perf_counter()
    model.fit(
        discrepancy_lengthscale=float(args.discrepancy_lengthscale),
        include_emulator_value_uncertainty=not args.no_emulator_value_uncertainty,
        include_emulator_gradient_uncertainty=not args.no_emulator_gradient_uncertainty,
        adaptive_mixture=False,
        adaptive_loglik_tol=float(args.adaptive_loglik_tol),
        theta_eval_workers=args.theta_eval_workers,
        theta_eval_min_batch=int(args.theta_eval_min_batch),
        n_particles=int(args.n_particles),
        n_mh_steps=int(args.n_mh_steps),
        initial_beta=float(args.initial_beta),
        target_cov=float(args.target_cov),
        adapt_beta=not args.no_adapt_beta,
        mcmc_verbose=args.verbose,
        seed=run_seed,
        geometry_update_samples=int(args.geometry_update_samples),
        resampling_method=args.resampling_method,
        proposal_type=args.proposal_type,
        likelihood_batch_chunk_size=int(args.likelihood_batch_chunk_size),
        verbose=args.verbose,
    )
    elapsed_sec = time.perf_counter() - start

    summary = model.posterior_summary()
    theta_samples = model.theta_samples()
    state_samples = model.posterior_state_samples()
    sigma_delta2_samples = model.sigma_delta2_samples()
    x_eval = make_uniform_grid(401, dtype=model.dtype, device=device)
    y_truth = CASE01.truth_at(x_eval).detach().cpu().numpy().reshape(-1, 1)
    n_pred = min(int(args.prediction_samples), int(theta_samples.shape[0]))
    pred = model.predict_with_uncertainty(
        x_eval,
        n_samples=n_pred,
        include_geometry_diagnostics=True,
    )
    discrepancy_pred = model.predict_discrepancy_with_uncertainty(x_eval, n_samples=n_pred)
    prediction_geometry = _prediction_geometry_diagnostics(pred)
    discrepancy_hyperparameters = model.discrepancy_hyperparameters()

    result = {"schema_version": 1, "method": METHOD_LABEL, "case": "case01_bimodal_inadequate_simulator",
              "n_observations": int(n_obs), "n_simulator_samples": int(args.n_sim),
              "n_projection_points": int(discrepancy_hyperparameters.get("projection_points", 0)),
              "likelihood_batch_chunk_size": int(args.likelihood_batch_chunk_size),
              "likelihood_batch_fast_path": bool(args.emulator_kernel == "rbf"),
              "tangent_integration_rule": args.tangent_integration_rule, "geometry_closure": args.geometry_closure,
              "geometry_active_rank": args.geometry_active_rank, "seed": int(run_seed), "base_seed": int(args.seed),
              "seeds": seeds, "config": vars(args).copy(), "device": str(device),
              "theta_bounds": list(CASE01.theta_bounds), "obs_noise_std": float(args.obs_noise_std),
              "mode_metrics": mode_metrics(theta_samples),
              "prediction_metrics": prediction_metrics(model, x_eval, y_truth, n_pred, prediction=pred),
              "posterior_summary": summary, "discrepancy_hyperparameters": discrepancy_hyperparameters,
              "method_report": model.method_report(), "geometry_diagnostics": prediction_geometry,
              "elapsed_sec": float(elapsed_sec), "X_obs": field["x_obs"], "y_obs": field["y_obs"],
              "y_true_obs": field["y_true"], "X_sim": sim_data["X_sim"], "x_sim": sim_data["x_sim"],
              "theta_sim": sim_data["theta_sim"], "y_sim": sim_data["y_sim"], "x_eval": x_eval.detach().cpu().numpy(),
              "y_truth_eval": y_truth, "theta_samples": theta_samples, "state_samples": state_samples,
              "sigma_delta2_samples": sigma_delta2_samples, "prediction": pred,
              "discrepancy_prediction": discrepancy_pred, "prediction_figure_path": _save_prediction_figure(
            field=field,
            x_eval=x_eval,
            y_truth=y_truth,
            prediction=pred,
            out_dir=OUT_DIR,
            n_obs=int(n_obs),
            n_sim=int(args.n_sim),
            seed=int(run_seed),
        ), "discrepancy_figure_path": _save_discrepancy_figure(
            x_eval=x_eval,
            discrepancy=discrepancy_pred,
            out_dir=OUT_DIR,
            n_obs=int(n_obs),
            n_sim=int(args.n_sim),
            seed=int(run_seed),
        ), "theta_kde_figure_path": _save_theta_kde_figure(
            theta_samples=theta_samples,
            out_dir=OUT_DIR,
            n_obs=int(n_obs),
            n_sim=int(args.n_sim),
            seed=int(run_seed),
        ), "std_decomposition_figure_path": _save_std_decomposition_figure(
            x_eval=x_eval,
            prediction=pred,
            out_dir=OUT_DIR,
            n_obs=int(n_obs),
            n_sim=int(args.n_sim),
            seed=int(run_seed),
        )}
    geometry_path = _save_geometry_diagnostics_figure(
        x_eval=x_eval,
        prediction=pred,
        out_dir=OUT_DIR,
        n_obs=int(n_obs),
        n_sim=int(args.n_sim),
        seed=int(run_seed),
    )
    if geometry_path is not None:
        result["geometry_diagnostics_figure_path"] = geometry_path

    artifact_path = OUT_DIR / f"case01_rtkoh_pogc_nobs{int(n_obs):03d}_nsim{int(args.n_sim):03d}_seed{int(run_seed)}.pt"
    result["artifact_path"] = save_artifact(artifact_path, result)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-observations", type=int, nargs="+", default=[CASE01.n_observations])
    parser.add_argument("--seed", type=int, default=20260520)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--n-sim", type=int, default=CASE01.n_simulator_samples)
    parser.add_argument("--obs-noise-std", type=float, default=CASE01.obs_noise_std)
    parser.add_argument("--emulator-kernel", type=str, default="rbf", choices=["rbf", "matern"])
    parser.add_argument("--emulator-adam-steps", type=int, default=80)
    parser.add_argument("--discrepancy-kernel", type=str, default="rbf", choices=["rbf", "matern"])
    parser.add_argument("--discrepancy-lengthscale", type=float, default=0.5)
    parser.add_argument("--tangent-integration-rule", type=str, default="paired_cubature", choices=["sobol", "moment_sobol", "paired_cubature"])
    parser.add_argument("--geometry-closure", type=str, default="active_tail_hybrid", choices=["auto", "full", "active_tail", "active_tail_hybrid"])
    parser.add_argument("--geometry-active-rank", type=int, default=8)
    parser.add_argument("--adaptive-loglik-tol", type=float, default=0.1)
    parser.add_argument("--theta-eval-workers", type=str, default="auto")
    parser.add_argument("--theta-eval-min-batch", type=int, default=4)
    parser.add_argument("--n-particles", type=int, default=800)
    parser.add_argument("--n-mh-steps", type=int, default=5)
    parser.add_argument("--initial-beta", type=float, default=0.25)
    parser.add_argument("--target-cov", type=float, default=1.1)
    parser.add_argument("--proposal-type", type=str, default="global_gaussian", choices=["global_gaussian", "hybrid_mixture"])
    parser.add_argument("--likelihood-batch-chunk-size", type=int, default=32)
    parser.add_argument("--prediction-samples", type=int, default=120)
    parser.add_argument("--geometry-update-samples", type=int, default=24)
    parser.add_argument("--resampling-method", type=str, default="systematic")
    parser.add_argument("--no-emulator-value-uncertainty", action="store_true")
    parser.add_argument("--no-emulator-gradient-uncertainty", action="store_true")
    parser.add_argument("--no-adapt-beta", action="store_true")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.quick:
        args.n_sim = min(int(args.n_sim), 24)
        args.emulator_adam_steps = min(int(args.emulator_adam_steps), 35)
        args.n_particles = min(int(args.n_particles), 80)
        args.n_mh_steps = min(int(args.n_mh_steps), 2)
        args.prediction_samples = min(int(args.prediction_samples), 24)
        args.geometry_update_samples = min(int(args.geometry_update_samples), 8)

    device = resolve_device(args.device)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for n_obs in args.n_observations:
        print(
            f"[{METHOD_LABEL}] n_obs={int(n_obs)}, n_sim={int(args.n_sim)}, "
            f"closure={args.geometry_closure}, device={device}"
        )
        result = _run_one(int(n_obs), args, device)
        print(
            f"  mode_weights=({result['mode_metrics']['left_mode_weight']:.3f}, "
            f"{result['mode_metrics']['right_mode_weight']:.3f}), "
            f"rmse={result['prediction_metrics']['prediction_rmse']:.4e}, "
            f"elapsed={result['elapsed_sec']:.2f}s, "
            f"artifact={result['artifact_path']}"
        )


if __name__ == "__main__":
    main()
