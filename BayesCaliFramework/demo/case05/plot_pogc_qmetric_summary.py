# -*- coding: utf-8 -*-
"""Summarize POGC random-tangent diagnostics across training sizes."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.ticker import FormatStrFormatter, NullFormatter, NullLocator
from mpl_toolkits.axes_grid1 import make_axes_locatable

CASE_DIR = Path(__file__).resolve().parent
OUT_DIR = CASE_DIR / "outputs" / "pogc_qmetric_index_sweep"
SUMMARY_DIR = OUT_DIR / "summary"

plt.rcParams.update(
    {
        "font.family": "Times New Roman",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif", "serif"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Times New Roman",
        "mathtext.it": "Times New Roman:italic",
        "mathtext.bf": "Times New Roman:bold",
        "svg.fonttype": "none",
        "axes.unicode_minus": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

CASES = ["case01", "case02", "case03", "case04"]
CASE_LABELS = {
    "case01": "Example 1",
    "case02": "Example 2",
    "case03": "Example 3",
    "case04": "Example 4",
}
CASE_ACCENTS = {
    "case01": "#2f6f9f",
    "case02": "#3f8f7a",
    "case03": "#8a6f9e",
    "case04": "#b8793d",
}
METRICS = [
    ("E_2M", r"$E_{2\mathrm{M}}$"),
    ("D_2M", r"$D_{2\mathrm{M}}$"),
]
S_STYLES = {
    5: {"label": r"$S=5$", "color": "#4D4D4D", "marker": "v", "linestyle": (0, (1.2, 1.2))},
    10: {"label": r"$S=10$", "color": "#0072B2", "marker": "o", "linestyle": "-"},
    50: {"label": r"$S=50$", "color": "#D55E00", "marker": "s", "linestyle": "--"},
    100: {"label": r"$S=100$", "color": "#009E73", "marker": "^", "linestyle": "-."},
    200: {"label": r"$S=200$", "color": "#CC79A7", "marker": "D", "linestyle": ":"},
}

HEATMAP_CMAPS = {
    "E_2M": LinearSegmentedColormap.from_list(
        "pogc_e2m_blue",
        ["#f7fbff", "#d8ecf7", "#8cc4df", "#3b85bd", "#0b3c78"],
    ),
    "D_2M": LinearSegmentedColormap.from_list(
        "pogc_d2m_teal",
        ["#f7fcf5", "#d9f0df", "#8fd3c1", "#41a6b8", "#1d5f90"],
    ),
    "ratio": LinearSegmentedColormap.from_list(
        "pogc_ratio_amber",
        ["#fffaf0", "#fee7a7", "#fdb366", "#e65d3e", "#8c1d1d"],
    ),
}


def _load_case(case_id: str) -> tuple[np.lib.npyio.NpzFile, np.ndarray, np.ndarray]:
    path = OUT_DIR / case_id / f"{case_id}_pogc_qmetric_index_sweep_data.npz"
    if not path.exists():
        raise FileNotFoundError(path)
    data = np.load(path)
    return data, data["n_sim_values"].astype(int), data["s_values"].astype(int)


def _flat(data: np.lib.npyio.NpzFile, metric: str, n_sim: int, s_value: int) -> np.ndarray:
    values = np.asarray(data[f"{metric}_m{int(n_sim)}_S{int(s_value)}"], dtype=float)
    values = values[np.isfinite(values)]
    return values.reshape(-1)


def _summary(values: np.ndarray) -> tuple[float, float, float]:
    return (
        float(np.nanmedian(values)),
        float(np.nanpercentile(values, 25.0)),
        float(np.nanpercentile(values, 75.0)),
    )


def _save(fig: plt.Figure, stem: str) -> dict[str, str]:
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    paths = {
        "svg": SUMMARY_DIR / f"{stem}.svg",
        "png": SUMMARY_DIR / f"{stem}.png",
        "pdf": SUMMARY_DIR / f"{stem}.pdf",
    }
    fig.savefig(paths["svg"], bbox_inches="tight")
    fig.savefig(paths["png"], dpi=260, bbox_inches="tight")
    fig.savefig(paths["pdf"], bbox_inches="tight")
    plt.close(fig)
    return {key: str(value) for key, value in paths.items()}


def plot_metric_summary() -> dict[str, str]:
    n_cases = len(CASES)
    fig, axes = plt.subplots(2, n_cases, figsize=(2.35 * n_cases, 4.15), sharex=False, sharey="row")
    axes = np.atleast_2d(axes)
    for col, case_id in enumerate(CASES):
        data, n_sim_values, s_values = _load_case(case_id)
        for row, (metric, label) in enumerate(METRICS):
            ax = axes[row, col]
            for s_value in s_values:
                style = S_STYLES.get(int(s_value), {"label": fr"$S={int(s_value)}$", "color": "#4D4D4D", "marker": "o", "linestyle": "-"})
                medians, lows, highs = [], [], []
                for n_sim in n_sim_values:
                    median, low, high = _summary(_flat(data, metric, int(n_sim), int(s_value)))
                    medians.append(median)
                    lows.append(low)
                    highs.append(high)
                medians_np = np.asarray(medians)
                low_err = np.clip(medians_np - np.asarray(lows), 0.0, None)
                high_err = np.clip(np.asarray(highs) - medians_np, 0.0, None)
                ax.errorbar(
                    n_sim_values,
                    medians_np,
                    yerr=np.vstack([low_err, high_err]),
                    color=style["color"],
                    marker=style["marker"],
                    linestyle=style["linestyle"],
                    linewidth=1.15,
                    markersize=3.6,
                    capsize=2.0,
                    capthick=0.7,
                    label=style["label"],
                    alpha=0.94,
                )
            ax.set_yscale("log")
            ax.grid(True, which="major", color="#dedede", linewidth=0.5, alpha=0.8)
            ax.tick_params(axis="both", labelsize=8.6)
            ax.set_xticks(n_sim_values)
            ax.set_xlabel(r"$m$", fontsize=10.0)
            if col == 0:
                ax.set_ylabel(label, fontsize=10.5)
            if row == 0:
                ax.set_title(CASE_LABELS[case_id], fontsize=10.4, pad=5.0)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.54, 1.02),
        ncol=len(labels),
        frameon=False,
        fontsize=8.8,
        handlelength=2.4,
        columnspacing=1.25,
    )
    fig.subplots_adjust(left=0.065, right=0.99, bottom=0.12, top=0.88, wspace=0.24, hspace=0.36)
    return _save(fig, "pogc_qmetric_summary_by_m")


def plot_ratio_summary() -> dict[str, str]:
    n_cases = len(CASES)
    fig, axes = plt.subplots(1, n_cases, figsize=(2.35 * n_cases, 2.25), sharey=True)
    axes = np.atleast_1d(axes)
    y_upper = 1.15
    for col, case_id in enumerate(CASES):
        data, n_sim_values, s_values = _load_case(case_id)
        ax = axes[col]
        for s_value in s_values:
            style = S_STYLES.get(int(s_value), {"label": fr"$S={int(s_value)}$", "color": "#4D4D4D", "marker": "o", "linestyle": "-"})
            medians, lows, highs = [], [], []
            for n_sim in n_sim_values:
                e_values = _flat(data, "E_2M", int(n_sim), int(s_value))
                d_values = _flat(data, "D_2M", int(n_sim), int(s_value))
                ratio = e_values / np.clip(d_values, np.finfo(float).eps, None)
                median, low, high = _summary(ratio)
                medians.append(median)
                lows.append(low)
                highs.append(high)
                if np.isfinite(high):
                    y_upper = max(y_upper, float(high) * 1.08)
            medians_np = np.asarray(medians)
            low_err = np.clip(medians_np - np.asarray(lows), 0.0, None)
            high_err = np.clip(np.asarray(highs) - medians_np, 0.0, None)
            ax.errorbar(
                n_sim_values,
                medians_np,
                yerr=np.vstack([low_err, high_err]),
                color=style["color"],
                marker=style["marker"],
                linestyle=style["linestyle"],
                linewidth=1.15,
                markersize=3.6,
                capsize=2.0,
                capthick=0.7,
                label=style["label"],
                alpha=0.94,
            )
        ax.axhline(1.0, color="#6f6f6f", linewidth=0.75, linestyle="--", zorder=0)
        ax.grid(True, which="major", color="#dedede", linewidth=0.5, alpha=0.8)
        ax.tick_params(axis="both", labelsize=8.6)
        ax.set_xticks(n_sim_values)
        ax.set_xlabel(r"$m$", fontsize=10.0)
        ax.set_title(CASE_LABELS[case_id], fontsize=10.4, pad=5.0)
        if col == 0:
            ax.set_ylabel(r"$E_{2\mathrm{M}}/D_{2\mathrm{M}}$", fontsize=10.5)
    axes[0].set_ylim(0.0, y_upper)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.54, 1.03),
        ncol=len(labels),
        frameon=False,
        fontsize=8.8,
        handlelength=2.4,
        columnspacing=1.25,
    )
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.25, top=0.76, wspace=0.22)
    return _save(fig, "pogc_qmetric_ratio_by_m")


def plot_case_summary(case_id: str) -> dict[str, str]:
    data, n_sim_values, s_values = _load_case(case_id)
    fig, axes = plt.subplots(1, 3, figsize=(7.25, 2.35))

    panel_specs = [
        ("E_2M", r"$E_{2\mathrm{M}}$", "log"),
        ("D_2M", r"$D_{2\mathrm{M}}$", "log"),
        ("ratio", r"$E_{2\mathrm{M}}/D_{2\mathrm{M}}$", "linear"),
    ]
    for ax, (metric, label, scale) in zip(axes, panel_specs):
        axis_upper = 1.15
        for s_value in s_values:
            style = S_STYLES.get(
                int(s_value),
                {"label": fr"$S={int(s_value)}$", "color": "#4D4D4D", "marker": "o", "linestyle": "-"},
            )
            medians, lows, highs = [], [], []
            for n_sim in n_sim_values:
                if metric == "ratio":
                    e_values = _flat(data, "E_2M", int(n_sim), int(s_value))
                    d_values = _flat(data, "D_2M", int(n_sim), int(s_value))
                    values = e_values / np.clip(d_values, np.finfo(float).eps, None)
                else:
                    values = _flat(data, metric, int(n_sim), int(s_value))
                median, low, high = _summary(values)
                if metric == "ratio" and np.isfinite(high):
                    axis_upper = max(axis_upper, float(high) * 1.08)
                medians.append(median)
                lows.append(low)
                highs.append(high)
            medians_np = np.asarray(medians)
            low_err = np.clip(medians_np - np.asarray(lows), 0.0, None)
            high_err = np.clip(np.asarray(highs) - medians_np, 0.0, None)
            ax.errorbar(
                n_sim_values,
                medians_np,
                yerr=np.vstack([low_err, high_err]),
                color=style["color"],
                marker=style["marker"],
                linestyle=style["linestyle"],
                linewidth=1.12,
                markersize=3.5,
                capsize=2.0,
                capthick=0.7,
                label=style["label"],
                alpha=0.95,
            )
        if scale == "log":
            ax.set_yscale("log")
        else:
            ax.axhline(1.0, color="#6f6f6f", linewidth=0.72, linestyle="--", zorder=0)
            ax.set_ylim(0.0, axis_upper)
        ax.set_xticks(n_sim_values)
        ax.set_xlabel(r"$m$", fontsize=10.0)
        ax.set_ylabel(label, fontsize=10.2)
        ax.grid(True, which="major", color="#dedede", linewidth=0.5, alpha=0.8)
        ax.tick_params(axis="both", labelsize=8.5)
    axes[1].set_title(CASE_LABELS[case_id], fontsize=10.6, pad=5.0)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.54, 1.04),
        ncol=len(labels),
        frameon=False,
        fontsize=8.6,
        handlelength=2.35,
        columnspacing=1.15,
    )
    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.25, top=0.76, wspace=0.36)
    return _save(fig, f"{case_id}_pogc_qmetric_case_summary")


def _metric_matrix(data: np.lib.npyio.NpzFile, metric: str, n_sim: int, s_value: int) -> np.ndarray:
    if metric == "ratio":
        e_values = np.asarray(data[f"E_2M_m{int(n_sim)}_S{int(s_value)}"], dtype=float)
        d_values = np.asarray(data[f"D_2M_m{int(n_sim)}_S{int(s_value)}"], dtype=float)
        return e_values / np.clip(d_values, np.finfo(float).eps, None)
    return np.asarray(data[f"{metric}_m{int(n_sim)}_S{int(s_value)}"], dtype=float)


def _median_metric_matrix(
    data: np.lib.npyio.NpzFile,
    metric: str,
    n_sim_values: np.ndarray,
    s_values: np.ndarray,
) -> np.ndarray:
    matrix = np.full((len(s_values), len(n_sim_values)), np.nan, dtype=float)
    for row, s_value in enumerate(s_values):
        for col, n_sim in enumerate(n_sim_values):
            values = _metric_matrix(data, metric, int(n_sim), int(s_value)).reshape(-1)
            matrix[row, col] = float(np.nanmedian(values))
    return matrix


def _readable_text_color(image: matplotlib.image.AxesImage, value: float) -> str:
    rgba = image.cmap(image.norm(value))
    luminance = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
    return "black" if luminance > 0.58 else "white"


def _format_three_decimal(value: float) -> str:
    return f"{float(value):.3f}"


def plot_case_publication_summary(case_id: str) -> dict[str, str]:
    data, n_sim_values, s_values = _load_case(case_id)
    fig, axes = plt.subplots(1, 3, figsize=(7.55, 2.65))
    panel_specs = [
        ("E_2M", "log", r"(a) $E_{2\mathrm{M}}$"),
        ("D_2M", "log", r"(b) $D_{2\mathrm{M}}$"),
        ("ratio", "linear", r"(c) $E_{2\mathrm{M}}/D_{2\mathrm{M}}$"),
    ]

    for index, (ax, (metric, scale, panel_label)) in enumerate(zip(axes, panel_specs)):
        matrix = _median_metric_matrix(data, metric, n_sim_values, s_values)
        cmap = HEATMAP_CMAPS[metric]
        if scale == "log":
            positive = matrix[np.isfinite(matrix) & (matrix > 0.0)]
            if positive.size:
                vmin = float(np.nanmin(positive))
                vmax = float(np.nanmax(positive))
                norm = LogNorm(vmin=vmin, vmax=vmax)
                cbar_ticks = np.geomspace(vmin, vmax, num=3)
            else:
                norm = None
                cbar_ticks = None
            image = ax.imshow(matrix, aspect="equal", cmap=cmap, norm=norm)
        else:
            vmax = max(1.0, float(np.nanmax(matrix)) * 1.05)
            image = ax.imshow(matrix, aspect="equal", cmap=cmap, vmin=0.0, vmax=vmax)
            cbar_ticks = np.linspace(0.0, vmax, num=4)

        ax.set_box_aspect(matrix.shape[0] / matrix.shape[1])
        ax.set_xticks(np.arange(len(n_sim_values)))
        ax.set_xticklabels([str(int(value)) for value in n_sim_values])
        ax.set_yticks(np.arange(len(s_values)))
        ax.set_yticklabels([str(int(value)) for value in s_values])
        ax.set_xticks(np.arange(-0.5, len(n_sim_values), 1.0), minor=True)
        ax.set_yticks(np.arange(-0.5, len(s_values), 1.0), minor=True)
        ax.set_xlabel(r"$m$", fontsize=9.6, labelpad=2.0)
        ax.set_ylabel(r"$S$" if index == 0 else "", fontsize=9.8)
        ax.text(
            0.5,
            -0.20,
            panel_label,
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=9.6,
        )
        ax.grid(False)
        ax.grid(which="minor", color="white", linewidth=0.7, alpha=0.72)
        ax.tick_params(axis="both", labelsize=8.4, width=0.75, length=3.2)
        ax.tick_params(which="minor", bottom=False, left=False)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_linewidth(0.78)
        for row in range(matrix.shape[0]):
            for col in range(matrix.shape[1]):
                value = float(matrix[row, col])
                if not np.isfinite(value):
                    continue
                text = _format_three_decimal(value)
                ax.text(
                    col,
                    row,
                    text,
                    ha="center",
                    va="center",
                    fontsize=6.8,
                    color=_readable_text_color(image, value),
                )
        cax = make_axes_locatable(ax).append_axes("right", size="4.2%", pad=0.06)
        cbar = fig.colorbar(image, cax=cax, ticks=cbar_ticks, format=FormatStrFormatter("%.3f"))
        cbar.ax.tick_params(labelsize=7.2, width=0.55, length=2.3)
        if cbar_ticks is not None:
            cbar.set_ticklabels([_format_three_decimal(float(tick)) for tick in cbar_ticks])
        cbar.ax.yaxis.set_minor_locator(NullLocator())
        cbar.ax.yaxis.set_minor_formatter(NullFormatter())

    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.21, top=0.96, wspace=0.56)
    return _save(fig, f"{case_id}_pogc_qmetric_publication_summary")


def main() -> None:
    metric_paths = plot_metric_summary()
    ratio_paths = plot_ratio_summary()
    case_paths = {case_id: plot_case_summary(case_id) for case_id in CASES}
    publication_paths = {case_id: plot_case_publication_summary(case_id) for case_id in CASES}
    print("[done] metric summary:", metric_paths["png"])
    print("[done] ratio summary:", ratio_paths["png"])
    for case_id, paths in case_paths.items():
        print(f"[done] {case_id} separate summary:", paths["png"])
    for case_id, paths in publication_paths.items():
        print(f"[done] {case_id} publication summary:", paths["png"])


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"[error] {error}", file=sys.stderr)
        raise
