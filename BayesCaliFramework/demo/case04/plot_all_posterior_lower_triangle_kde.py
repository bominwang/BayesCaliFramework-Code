# -*- coding: utf-8 -*-
"""Plot Case04 posterior lower-triangle KDEs and summarize all fixed-DoE runs."""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from matplotlib.colors import LinearSegmentedColormap

CASE_DIR = Path(__file__).resolve().parent
ROOT = CASE_DIR.parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(CASE_DIR) not in sys.path:
    sys.path.insert(0, str(CASE_DIR))

from case04_run_utils import DEFAULT_FIELD_DOE_SEEDS, DEFAULT_TRAINING_SIZES, THETA_COLUMNS  # noqa: E402

plt.rcParams.update(
    {
        "font.family": "Times New Roman",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif", "serif"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Times New Roman",
        "mathtext.it": "Times New Roman:italic",
        "mathtext.bf": "Times New Roman:bold",
        "svg.fonttype": "none",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.75,
        "axes.unicode_minus": False,
        "font.size": 8.5,
        "axes.labelsize": 9.0,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
    }
)

METHODS = ("koh", "sgasp", "okoh", "angular_rtkoh")
METHOD_LABELS = {
    "koh": "KOH",
    "sgasp": "S-GaSP",
    "okoh": "OKOH",
    "angular_rtkoh": "POGC",
}
METHOD_COLORS = {
    "koh": "#6f6f6f",
    "sgasp": "#1b9e77",
    "okoh": "#7b3294",
    "angular_rtkoh": "#1f77b4",
}
METHOD_CMAPS = {
    name: LinearSegmentedColormap.from_list(f"{name}_posterior", ["#ffffff", color])
    for name, color in METHOD_COLORS.items()
}
PARAM_LABELS = [r"$D_u$", r"$D_v$", r"$F$", r"$k$"]
RUN_RE = re.compile(r"case04_(?P<method>.+?)_nobs036_nsim(?P<nsim>\d+)_doeseed(?P<seed>\d+)\.pt$")


def _load_artifact(path: Path) -> dict[str, Any]:
    return torch.load(path, map_location="cpu", weights_only=False)


def _safe_samples(value: Any) -> np.ndarray:
    samples = np.asarray(value, dtype=float).reshape(-1, 4)
    samples = samples[np.all(np.isfinite(samples), axis=1)]
    if samples.shape[0] < 8:
        raise ValueError("posterior contains fewer than 8 finite samples")
    return samples


def _discover_runs(base_dir: Path, methods: tuple[str, ...], n_sims: tuple[int, ...], seeds: tuple[int, ...]) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    for method in methods:
        method_dir = base_dir / "outputs" / method
        if not method_dir.exists():
            raise FileNotFoundError(f"missing method output directory: {method_dir}")
        for path in sorted(method_dir.glob("case04_*_nobs036_nsim*_doeseed*.pt")):
            match = RUN_RE.match(path.name)
            if not match:
                continue
            if match.group("method") != method:
                continue
            n_sim = int(match.group("nsim"))
            seed = int(match.group("seed"))
            if n_sim not in n_sims or seed not in seeds:
                continue
            runs.append({"method": method, "n_sim": n_sim, "doe_seed": seed, "path": path})
    expected = len(methods) * len(n_sims) * len(seeds)
    if len(runs) != expected:
        found = {(item["method"], item["n_sim"], item["doe_seed"]) for item in runs}
        missing = [
            (method, n_sim, seed)
            for method in methods
            for n_sim in n_sims
            for seed in seeds
            if (method, n_sim, seed) not in found
        ]
        raise RuntimeError(f"expected {expected} artifacts, found {len(runs)}; missing={missing[:12]}")
    return runs


def _compute_metrics(
    *,
    method: str,
    n_sim: int,
    doe_seed: int,
    artifact: dict[str, Any],
    samples: np.ndarray,
) -> dict[str, Any]:
    theta_bounds = np.asarray(artifact["theta_bounds"], dtype=float)
    widths = theta_bounds[:, 1] - theta_bounds[:, 0]
    true_theta = np.asarray(artifact["true_theta"], dtype=float).reshape(4)
    projection_theta = np.asarray(artifact["projection_theta"], dtype=float).reshape(4)
    mean = np.mean(samples, axis=0)
    std = np.std(samples, axis=0, ddof=1)
    norm_samples = (samples - projection_theta.reshape(1, 4)) / widths.reshape(1, 4)
    norm_std = std / widths
    corr = np.corrcoef(norm_samples, rowvar=False)
    off_diag = corr[np.tril_indices(4, k=-1)]
    cov = np.cov(norm_samples, rowvar=False)
    sign, logdet = np.linalg.slogdet(cov + 1e-12 * np.eye(4))
    volume = float(math.exp(0.5 * logdet)) if sign > 0 else float("nan")
    dist_proj = float(np.linalg.norm((mean - projection_theta) / widths))
    dist_true = float(np.linalg.norm((mean - true_theta) / widths))
    radial_proj = np.linalg.norm(norm_samples, axis=1)
    metrics = dict(artifact.get("calibration_metrics") or {})
    pred = dict(artifact.get("prediction_metrics") or {})

    row: dict[str, Any] = {
        "method": method,
        "method_label": METHOD_LABELS[method],
        "n_sim": int(n_sim),
        "doe_seed": int(doe_seed),
        "n_samples": int(samples.shape[0]),
        "posterior_mean_normalized_distance_to_projection": dist_proj,
        "posterior_mean_normalized_distance_to_true": dist_true,
        "mean_normalized_posterior_std": float(np.mean(norm_std)),
        "max_normalized_posterior_std": float(np.max(norm_std)),
        "normalized_posterior_volume_sqrt_det": volume,
        "mean_abs_pair_correlation": float(np.nanmean(np.abs(off_diag))),
        "mass_within_0p25_normalized_projection": float(np.mean(radial_proj <= 0.25)),
        "mass_within_0p50_normalized_projection": float(np.mean(radial_proj <= 0.50)),
        "prediction_rmse": float(pred.get("prediction_rmse", np.nan)),
        "prediction_mae": float(pred.get("prediction_mae", np.nan)),
        "prediction_mean_std": float(pred.get("prediction_mean_std", np.nan)),
        "elapsed_sec": float(artifact.get("elapsed_sec", np.nan)),
        "artifact_path": str(artifact.get("artifact_path", "")),
    }
    for idx, name in enumerate(THETA_COLUMNS):
        row[f"{name}_mean"] = float(mean[idx])
        row[f"{name}_std"] = float(std[idx])
        row[f"{name}_norm_bias_to_projection"] = float((mean[idx] - projection_theta[idx]) / widths[idx])
        row[f"{name}_norm_bias_to_true"] = float((mean[idx] - true_theta[idx]) / widths[idx])
    # Keep original metrics as a cross-check when present.
    for key in (
        "posterior_mean_normalized_distance_to_projection",
        "posterior_mean_normalized_distance_to_true",
        "mass_within_0p25_normalized_projection",
        "mass_within_0p50_normalized_projection",
    ):
        if key in metrics:
            row[f"artifact_{key}"] = float(metrics[key])
    return row


def _plot_lower_triangle(
    *,
    samples: np.ndarray,
    theta_bounds: np.ndarray,
    projection_theta: np.ndarray,
    true_theta: np.ndarray,
    method: str,
    title: str,
    out_base: Path,
    save_svg: bool,
) -> None:
    color = METHOD_COLORS[method]
    cmap = METHOD_CMAPS[method]
    fig, axes = plt.subplots(4, 4, figsize=(6.4, 6.0), constrained_layout=False)
    for row in range(4):
        for col in range(4):
            ax = axes[row, col]
            if row < col:
                ax.axis("off")
                continue
            x_min, x_max = theta_bounds[col]
            x_pad = 0.035 * (x_max - x_min)
            ax.set_xlim(x_min - x_pad, x_max + x_pad)
            if row == col:
                try:
                    sns.kdeplot(x=samples[:, col], ax=ax, color=color, fill=True, alpha=0.26, linewidth=1.2, bw_adjust=0.9)
                except Exception:
                    ax.hist(samples[:, col], bins=22, color=color, alpha=0.28, density=True, edgecolor="none")
                ax.axvline(projection_theta[col], color="#d62728", linestyle=(0, (3.0, 2.0)), linewidth=1.0, zorder=5)
                ax.axvline(true_theta[col], color="#111111", linestyle=(0, (1.2, 1.8)), linewidth=0.85, alpha=0.85, zorder=5)
                ax.set_yticks([])
            else:
                y_min, y_max = theta_bounds[row]
                y_pad = 0.035 * (y_max - y_min)
                ax.set_ylim(y_min - y_pad, y_max + y_pad)
                try:
                    sns.kdeplot(
                        x=samples[:, col],
                        y=samples[:, row],
                        ax=ax,
                        fill=True,
                        levels=7,
                        thresh=0.035,
                        cmap=cmap,
                        bw_adjust=0.95,
                    )
                    sns.kdeplot(
                        x=samples[:, col],
                        y=samples[:, row],
                        ax=ax,
                        fill=False,
                        levels=5,
                        thresh=0.045,
                        color=color,
                        linewidths=0.55,
                        bw_adjust=0.95,
                    )
                except Exception:
                    ax.scatter(samples[:, col], samples[:, row], s=4, color=color, alpha=0.18, linewidths=0)
                ax.axvline(projection_theta[col], color="#d62728", linestyle=(0, (3.0, 2.0)), linewidth=0.9, zorder=5)
                ax.axhline(projection_theta[row], color="#d62728", linestyle=(0, (3.0, 2.0)), linewidth=0.9, zorder=5)
                ax.scatter(
                    [projection_theta[col]],
                    [projection_theta[row]],
                    s=18,
                    marker="x",
                    color="#d62728",
                    linewidths=1.0,
                    zorder=6,
                )
                ax.scatter([true_theta[col]], [true_theta[row]], s=12, color="#111111", alpha=0.85, zorder=6)
            if row == 3:
                ax.set_xlabel(PARAM_LABELS[col])
            else:
                ax.set_xticklabels([])
            if col == 0 and row > 0:
                ax.set_ylabel(PARAM_LABELS[row])
            elif row != col:
                ax.set_yticklabels([])
            if row == col and col == 0:
                ax.set_ylabel("Density")
            elif row == col:
                ax.set_ylabel("")
            ax.tick_params(length=2.4, width=0.6, pad=1.5)
    fig.suptitle(title, y=0.992, fontsize=9.8)
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.075, top=0.945, wspace=0.12, hspace=0.12)
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_base.with_suffix(".png"), dpi=220)
    fig.savefig(out_base.with_suffix(".pdf"))
    if save_svg:
        fig.savefig(out_base.with_suffix(".svg"))
    plt.close(fig)


def _write_group_summary(rows: pd.DataFrame, out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    metrics = [
        "posterior_mean_normalized_distance_to_projection",
        "posterior_mean_normalized_distance_to_true",
        "mean_normalized_posterior_std",
        "max_normalized_posterior_std",
        "normalized_posterior_volume_sqrt_det",
        "mean_abs_pair_correlation",
        "mass_within_0p25_normalized_projection",
        "mass_within_0p50_normalized_projection",
        "prediction_rmse",
        "prediction_mae",
        "prediction_mean_std",
        "elapsed_sec",
    ]
    by_method_nsim = (
        rows.groupby(["method", "method_label", "n_sim"], as_index=False)[metrics]
        .agg(["mean", "std", "min", "max"])
        .reset_index()
    )
    by_method_nsim.columns = [
        "_".join([str(item) for item in col if str(item)])
        if isinstance(col, tuple)
        else str(col)
        for col in by_method_nsim.columns
    ]
    by_method = (
        rows.groupby(["method", "method_label"], as_index=False)[metrics]
        .agg(["mean", "std", "min", "max"])
        .reset_index()
    )
    by_method.columns = [
        "_".join([str(item) for item in col if str(item)])
        if isinstance(col, tuple)
        else str(col)
        for col in by_method.columns
    ]
    by_method_nsim.to_csv(out_dir / "case04_all80_group_summary_by_method_nsim.csv", index=False)
    by_method.to_csv(out_dir / "case04_all80_group_summary_by_method.csv", index=False)
    return by_method_nsim, by_method


def _write_markdown_summary(rows: pd.DataFrame, by_method: pd.DataFrame, by_method_nsim: pd.DataFrame, out_path: Path) -> None:
    def _markdown_table(frame: pd.DataFrame, floatfmt: str = ".4g") -> str:
        labels = [str(col) for col in frame.columns]
        body: list[list[str]] = []
        for _, row in frame.iterrows():
            values: list[str] = []
            for col in frame.columns:
                value = row[col]
                if isinstance(value, (float, np.floating)):
                    values.append(format(float(value), floatfmt))
                else:
                    values.append(str(value))
            body.append(values)
        widths = [
            max(len(labels[idx]), *(len(row[idx]) for row in body))
            for idx in range(len(labels))
        ]
        header = "| " + " | ".join(label.ljust(widths[idx]) for idx, label in enumerate(labels)) + " |"
        divider = "| " + " | ".join("-" * widths[idx] for idx in range(len(labels))) + " |"
        rows_text = [
            "| " + " | ".join(value.ljust(widths[idx]) for idx, value in enumerate(row)) + " |"
            for row in body
        ]
        return "\n".join([header, divider, *rows_text])

    lines: list[str] = []
    lines.append("# Case04 posterior summary")
    lines.append("")
    lines.append(f"- Total runs: {len(rows)}")
    lines.append("- Each run uses 400 posterior samples from TMCMC.")
    lines.append("- Red dashed lines/markers denote the projection-induced calibration target; black dotted lines/markers denote the physical truth used to generate the synthetic observations.")
    lines.append("")
    lines.append("## Overall method averages")
    method_cols = [
        "method_label",
        "posterior_mean_normalized_distance_to_projection_mean",
        "prediction_rmse_mean",
        "mean_normalized_posterior_std_mean",
        "mass_within_0p50_normalized_projection_mean",
        "mean_abs_pair_correlation_mean",
    ]
    lines.append(_markdown_table(by_method[method_cols]))
    lines.append("")
    lines.append("## Averages by method and simulator training size")
    nsim_cols = [
        "method_label",
        "n_sim",
        "posterior_mean_normalized_distance_to_projection_mean",
        "prediction_rmse_mean",
        "mean_normalized_posterior_std_mean",
        "mass_within_0p50_normalized_projection_mean",
    ]
    lines.append(_markdown_table(by_method_nsim[nsim_cols]))
    lines.append("")
    lines.append("## Notes for interpretation")
    lines.append("- These summaries describe the saved fixed-DoE posterior samples only; they do not replace visual inspection of the lower-triangle KDEs.")
    lines.append("- Smaller normalized distance to the projection target indicates posterior mean localization closer to the projection-induced calibration target.")
    lines.append("- Larger normalized posterior std or lower mass within 0.50 indicates a more diffuse posterior.")
    lines.append("- Mean absolute pair correlation indicates stronger posterior coupling among the four calibration parameters.")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path, default=CASE_DIR)
    parser.add_argument("--out-dir", type=Path, default=CASE_DIR / "outputs" / "posterior_lower_triangle_all")
    parser.add_argument("--methods", type=str, nargs="+", default=list(METHODS), choices=list(METHODS))
    parser.add_argument("--n-sim", type=int, nargs="+", default=list(DEFAULT_TRAINING_SIZES))
    parser.add_argument("--doe-seeds", type=int, nargs="+", default=list(DEFAULT_FIELD_DOE_SEEDS))
    parser.add_argument("--skip-individual", action="store_true")
    parser.add_argument("--skip-aggregate", action="store_true")
    parser.add_argument("--save-svg", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_dir = Path(args.base_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    individual_dir = out_dir / "individual"
    aggregate_dir = out_dir / "aggregate_by_method_nsim"
    rows: list[dict[str, Any]] = []
    all_samples: dict[tuple[str, int], list[np.ndarray]] = {}
    reference: dict[str, Any] | None = None

    runs = _discover_runs(
        base_dir=base_dir,
        methods=tuple(args.methods),
        n_sims=tuple(int(item) for item in args.n_sim),
        seeds=tuple(int(item) for item in args.doe_seeds),
    )
    for idx, run in enumerate(runs, start=1):
        artifact = _load_artifact(run["path"])
        samples = _safe_samples(artifact["theta_samples"])
        if reference is None:
            reference = {
                "theta_bounds": np.asarray(artifact["theta_bounds"], dtype=float),
                "projection_theta": np.asarray(artifact["projection_theta"], dtype=float).reshape(4),
                "true_theta": np.asarray(artifact["true_theta"], dtype=float).reshape(4),
            }
        rows.append(
            _compute_metrics(
                method=run["method"],
                n_sim=run["n_sim"],
                doe_seed=run["doe_seed"],
                artifact=artifact,
                samples=samples,
            )
        )
        all_samples.setdefault((run["method"], run["n_sim"]), []).append(samples)
        if not args.skip_individual:
            title = f"{METHOD_LABELS[run['method']]}, $m={run['n_sim']}$, seed={run['doe_seed']}"
            out_base = (
                individual_dir
                / run["method"]
                / f"case04_{run['method']}_posterior_lower_triangle_kde_nsim{run['n_sim']:03d}_doeseed{run['doe_seed']}"
            )
            _plot_lower_triangle(
                samples=samples,
                theta_bounds=np.asarray(artifact["theta_bounds"], dtype=float),
                projection_theta=np.asarray(artifact["projection_theta"], dtype=float).reshape(4),
                true_theta=np.asarray(artifact["true_theta"], dtype=float).reshape(4),
                method=run["method"],
                title=title,
                out_base=out_base,
                save_svg=bool(args.save_svg),
            )
        print(f"[{idx:02d}/{len(runs)}] processed {run['method']} n_sim={run['n_sim']} seed={run['doe_seed']}")

    if reference is None:
        raise RuntimeError("no artifacts loaded")
    rows_df = pd.DataFrame(rows).sort_values(["method", "n_sim", "doe_seed"])
    rows_df.to_csv(out_dir / "case04_all80_run_metrics.csv", index=False)
    rows_df.to_json(out_dir / "case04_all80_run_metrics.json", orient="records", indent=2)
    by_method_nsim, by_method = _write_group_summary(rows_df, out_dir)
    _write_markdown_summary(rows_df, by_method, by_method_nsim, out_dir / "case04_all80_summary.md")

    if not args.skip_aggregate:
        for (method, n_sim), sample_list in sorted(all_samples.items(), key=lambda item: (item[0][0], item[0][1])):
            samples = np.concatenate(sample_list, axis=0)
            title = f"{METHOD_LABELS[method]}, $m={n_sim}$, all 5 DoEs"
            out_base = aggregate_dir / method / f"case04_{method}_posterior_lower_triangle_kde_nsim{n_sim:03d}_allseeds"
            _plot_lower_triangle(
                samples=samples,
                theta_bounds=reference["theta_bounds"],
                projection_theta=reference["projection_theta"],
                true_theta=reference["true_theta"],
                method=method,
                title=title,
                out_base=out_base,
                save_svg=bool(args.save_svg),
            )

    manifest = {
        "n_runs": int(len(rows_df)),
        "methods": list(args.methods),
        "n_sim": [int(item) for item in args.n_sim],
        "doe_seeds": [int(item) for item in args.doe_seeds],
        "individual_figures": 0 if args.skip_individual else int(len(rows_df)),
        "aggregate_figures": 0 if args.skip_aggregate else int(len(all_samples)),
        "outputs": {
            "run_metrics_csv": str(out_dir / "case04_all80_run_metrics.csv"),
            "run_metrics_json": str(out_dir / "case04_all80_run_metrics.json"),
            "summary_by_method_nsim_csv": str(out_dir / "case04_all80_group_summary_by_method_nsim.csv"),
            "summary_by_method_csv": str(out_dir / "case04_all80_group_summary_by_method.csv"),
            "summary_markdown": str(out_dir / "case04_all80_summary.md"),
            "individual_dir": str(individual_dir),
            "aggregate_dir": str(aggregate_dir),
        },
    }
    (out_dir / "case04_all80_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
