#!/usr/bin/env python3
"""Original crossover figure with FFHQ insets and a shared font family only."""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset

from hard_clock_flow_matching.figures.font_style import apply_font


apply_font()
plt.rcParams.update(
    {
        "font.size": 8.5,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "axes.linewidth": 0.8,
    }
)

C_FM = "#7f7d78"
C_OURS = "#2166ac"
C_DET = "#2d8a4e"
C_BAND = "#d97757"
DEFAULT_DATA = Path(__file__).with_name("data") / "crossover_metrics.csv"
NUMERIC_COLUMNS = {
    "N",
    "fid_base",
    "fid_ours",
    "recall_base",
    "recall_ours",
    "fid_control",
    "recall_control",
    "fid_band_low",
    "fid_band_high",
    "recall_band_low",
    "recall_band_high",
}
BAND_LABELS = {
    ("FFHQ", "fid"): r"$N^*_{\mathrm{FID}}$",
    ("FFHQ", "recall"): r"$N^*_{\mathrm{rec}}$",
    ("CelebA-HQ", "fid"): r"$N_{\mathrm{low}}$",
    ("LSUN-Church", "fid"): r"$N^*_{\mathrm{FID}}$",
    ("LSUN-Church", "recall"): r"$N^*_{\mathrm{rec}}$",
}


def number(value: str | None) -> float:
    if value is None or not value.strip():
        return float("nan")
    return float(value)


def read_rows(path: Path) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"dataset", "N", "fid_base", "fid_ours", "recall_base", "recall_ours"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"missing CSV columns: {', '.join(sorted(missing))}")
        for raw in reader:
            row = dict(raw)
            for key in NUMERIC_COLUMNS:
                row[key] = number(raw.get(key))
            grouped[raw["dataset"]].append(row)
    for rows in grouped.values():
        rows.sort(key=lambda item: item["N"])
    return dict(grouped)


def k_format(value: float) -> str:
    scaled = value / 1000.0
    if scaled >= 100 or abs(scaled - round(scaled)) < 0.05:
        return f"{scaled:.0f}k"
    return f"{scaled:g}k"


def clean_axis(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#d7d7d7", linewidth=0.55, alpha=0.8)
    ax.set_axisbelow(True)


def plot_base(ax, x, y, *, clip_on=False) -> None:
    ax.plot(
        x,
        y,
        color=C_FM,
        linestyle=(0, (4, 2.2)),
        linewidth=1.55,
        marker="s",
        markersize=4.2,
        markerfacecolor="white",
        markeredgecolor=C_FM,
        markeredgewidth=0.7,
        clip_on=clip_on,
        zorder=3,
    )


def plot_ours(ax, x, y, *, clip_on=False) -> None:
    ax.plot(
        x,
        y,
        color=C_OURS,
        linewidth=1.7,
        marker="o",
        markersize=4.2,
        markerfacecolor=C_OURS,
        markeredgecolor=C_OURS,
        markeredgewidth=0.7,
        clip_on=clip_on,
        zorder=4,
    )


def plot_control(ax, x, y, *, clip_on=False) -> None:
    ax.plot(
        x,
        y,
        linestyle="none",
        color=C_DET,
        marker="^",
        markersize=5.0,
        markerfacecolor="white",
        markeredgecolor=C_DET,
        markeredgewidth=0.8,
        clip_on=clip_on,
        zorder=5,
    )


def plot_ours_with_pending(ax, x: np.ndarray, y: np.ndarray) -> None:
    plot_ours(ax, x, y)
    for gap in np.flatnonzero(~np.isfinite(y)):
        left = max((index for index in range(gap - 1, -1, -1) if np.isfinite(y[index])), default=None)
        right = min((index for index in range(gap + 1, len(y)) if np.isfinite(y[index])), default=None)
        if left is None or right is None:
            continue
        ax.plot([x[left], x[right]], [y[left], y[right]], color=C_OURS, linewidth=1.15, linestyle=":", zorder=3)
        interpolated = np.interp(np.log(x[gap]), [np.log(x[left]), np.log(x[right])], [y[left], y[right]])
        ax.plot(
            [x[gap]],
            [interpolated],
            marker="o",
            markersize=4.8,
            markerfacecolor="white",
            markeredgecolor=C_OURS,
            markeredgewidth=0.9,
            linestyle="none",
            zorder=5,
        )
        ax.text(
            x[gap],
            0.025,
            "pending",
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="bottom",
            color=C_OURS,
            fontsize=9,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 0.8},
        )


def sweep_panel(
    ax,
    rows: list[dict],
    dataset: str,
    metric: str,
    *,
    ylim,
) -> None:
    x = np.asarray([row["N"] for row in rows], dtype=float)
    base = np.asarray([row[f"{metric}_base"] for row in rows], dtype=float)
    ours = np.asarray([row[f"{metric}_ours"] for row in rows], dtype=float)
    low = next((row[f"{metric}_band_low"] for row in rows if np.isfinite(row[f"{metric}_band_low"])), np.nan)
    high = next((row[f"{metric}_band_high"] for row in rows if np.isfinite(row[f"{metric}_band_high"])), np.nan)

    if np.isfinite(low) and np.isfinite(high):
        ax.axvspan(low, high, color=C_BAND, alpha=0.10, linewidth=0, zorder=0)
        for boundary in (low, high):
            ax.axvline(boundary, color=C_BAND, alpha=0.80, linewidth=0.8, linestyle=(0, (3, 2.4)))
        label = BAND_LABELS.get((dataset, metric), "")
        if label:
            ax.text(
                math.sqrt(low * high),
                0.965,
                label,
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="top",
                color=C_BAND,
            )

    plot_base(ax, x, base)
    plot_ours_with_pending(ax, x, ours)
    control = [(row["N"], row[f"{metric}_control"]) for row in rows]
    control = [(xx, yy) for xx, yy in control if np.isfinite(yy)]
    if control:
        xx, yy = zip(*control)
        plot_control(ax, xx, yy)

    ax.set_xscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([k_format(value) for value in x])
    ax.minorticks_off()
    ax.set_xlim(x.min() * 0.85, x.max() * 1.18)
    ax.set_ylim(*ylim)
    ax.set_ylabel(r"FID $\downarrow$" if metric == "fid" else r"Recall $\uparrow$")
    ax.set_title(dataset, loc="center", pad=5)
    clean_axis(ax)


def add_ffhq_inset(
    parent,
    rows: list[dict],
    metric: str,
    ylim,
    yticks,
    loc,
    mark_locs,
    *,
    y_offset: float = 0.0,
) -> None:
    x = np.asarray([row["N"] for row in rows], dtype=float)
    base = np.asarray([row[f"{metric}_base"] for row in rows], dtype=float)
    ours = np.asarray([row[f"{metric}_ours"] for row in rows], dtype=float)
    control_x = np.asarray([row["N"] for row in rows if np.isfinite(row[f"{metric}_control"])])
    control_y = np.asarray([row[f"{metric}_control"] for row in rows if np.isfinite(row[f"{metric}_control"])])

    inset_kwargs = {}
    if y_offset:
        inset_kwargs = {
            "bbox_to_anchor": (0.0, y_offset, 1.0, 1.0),
            "bbox_transform": parent.transAxes,
        }
    inset = inset_axes(
        parent,
        width="41%",
        height="35%",
        loc=loc,
        borderpad=0.65,
        **inset_kwargs,
    )
    plot_base(inset, x, base, clip_on=True)
    plot_ours(inset, x, ours, clip_on=True)
    if len(control_x):
        plot_control(inset, control_x, control_y, clip_on=True)
    inset.set_xscale("log")
    inset.set_xlim(16500, 24500)
    inset.set_ylim(*ylim)
    inset.set_xticks([20000])
    inset.set_xticklabels(["20k"])
    inset.set_yticks(yticks)
    inset.minorticks_off()
    inset.grid(True, color="#d7d7d7", linewidth=0.45, alpha=0.8)
    inset.tick_params(pad=1.0, length=2.0)
    for spine in inset.spines.values():
        spine.set_linewidth(0.65)
        spine.set_color("#777777")
    mark_inset(parent, inset, loc1=mark_locs[0], loc2=mark_locs[1], fc="none", ec="#888888", lw=0.65, ls=":")


def save(fig, output: Path) -> None:
    output = output.with_suffix("")
    output.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".pdf", ".png"):
        path = output.with_suffix(suffix)
        fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.02)
        print(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out", type=Path, default=Path("Figures/fig_crossover"))
    parser.add_argument("--datasets", nargs=3, default=["FFHQ", "CelebA-HQ", "LSUN-Church"])
    args = parser.parse_args()

    grouped = read_rows(args.data)
    absent = [dataset for dataset in args.datasets if dataset not in grouped]
    if absent:
        raise ValueError(f"datasets not found in CSV: {', '.join(absent)}")

    fig, axes = plt.subplots(2, 3, figsize=(12.2, 5.6))
    for col, dataset in enumerate(args.datasets):
        sweep_panel(
            axes[0, col],
            grouped[dataset],
            dataset,
            "fid",
            ylim=(4.0, 21.5),
        )
        sweep_panel(
            axes[1, col],
            grouped[dataset],
            dataset,
            "recall",
            ylim=(0.08, 0.55),
        )

    add_ffhq_inset(axes[0, 0], grouped["FFHQ"], "fid", (6.25, 7.25), [6.5, 7.0], "upper right", (2, 4))
    add_ffhq_inset(
        axes[1, 0],
        grouped["FFHQ"],
        "recall",
        (0.418, 0.462),
        [0.43, 0.45],
        "lower right",
        (1, 3),
        y_offset=0.12,
    )

    handles = [
        Line2D(
            [],
            [],
            color=C_FM,
            linestyle=(0, (4, 2.2)),
            linewidth=1.55,
            marker="s",
            markersize=4.2,
            markerfacecolor="white",
            markeredgecolor=C_FM,
            label="Base FM",
        ),
        Line2D([], [], color=C_OURS, linewidth=1.7, marker="o", markersize=4.2, label="Ours"),
        Line2D(
            [],
            [],
            color=C_DET,
            linestyle="none",
            marker="^",
            markersize=5.0,
            markerfacecolor="white",
            markeredgecolor=C_DET,
            label="Deterministic schedule",
        ),
        Patch(facecolor=C_BAND, alpha=0.15, edgecolor="none", label="sign-flip interval"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, 1.0),
        handlelength=2.0,
        columnspacing=1.05,
    )
    fig.supxlabel(r"training-set size $N$ (log scale)", y=0.025)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    save(fig, args.out)
    plt.close(fig)


if __name__ == "__main__":
    main()
