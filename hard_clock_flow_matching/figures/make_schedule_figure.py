#!/usr/bin/env python3
"""Original mean-schedule figure with a shared font family only."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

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

C_STRAIGHT = "#6b6b6b"
C_LO = "#d17049"
C_DEFAULT = "#2166ac"
C_HI = "#2d8a4e"


def schedule(s_max: float, kappa: float, t: np.ndarray, n_quad: int = 4001):
    m = np.linspace(0.0, 1.0, n_quad)
    unlock = s_max * m**kappa
    clock = t[:, None]
    active = clock >= unlock[None, :]
    progress = np.where(active, (clock - unlock[None, :]) / (1.0 - unlock[None, :]), 0.0)
    rate = np.where(active, 1.0 / (1.0 - unlock[None, :]), 0.0)
    return progress.mean(axis=1), rate.mean(axis=1)


def density(s_max: float, kappa: float):
    x = np.linspace(1e-4, s_max * 0.9999, 600)
    y = (x / s_max) ** (1.0 / kappa - 1.0) / (kappa * s_max)
    return x, y


def finish_axis(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, color="#d8d8d8", linewidth=0.5, alpha=0.8)
    ax.set_axisbelow(True)


def save(fig, output: Path) -> None:
    output = output.with_suffix("")
    output.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".pdf", ".png"):
        path = output.with_suffix(suffix)
        fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.02)
        print(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("Figures/fig_mean_schedule"))
    parser.add_argument("--s-max", type=float, default=0.8)
    parser.add_argument("--kappa", type=float, default=2.0)
    args = parser.parse_args()

    t = np.linspace(0.0, 1.0, 801)
    fig, axes = plt.subplots(2, 3, figsize=(8.4, 4.0))
    colors = [C_LO, C_DEFAULT, C_HI]
    linestyles = ["-.", "-", ":"]

    rows = [
        (
            [(1.0, r"$\kappa=1$"), (args.kappa, rf"$\kappa={args.kappa:g}$ (default)"), (4.0, r"$\kappa=4$")],
            "kappa",
        ),
        (
            [
                (0.6, r"$s_{\max}=0.6$"),
                (args.s_max, rf"$s_{{\max}}={args.s_max:g}$ (default)"),
                (0.9, r"$s_{\max}=0.9$"),
            ],
            "smax",
        ),
    ]

    for row, (settings, mode) in enumerate(rows):
        for index, ((value, label), color, linestyle) in enumerate(zip(settings, colors, linestyles)):
            s_max = args.s_max if mode == "kappa" else value
            kappa = value if mode == "kappa" else args.kappa
            linewidth = 1.8 if index == 1 else 1.35
            x, p = density(s_max, kappa)
            axes[row, 0].plot(x, p, color=color, linestyle=linestyle, linewidth=linewidth, label=label)
            progress, rate = schedule(s_max, kappa, t)
            axes[row, 1].plot(t, progress, color=color, linestyle=linestyle, linewidth=linewidth)
            axes[row, 2].plot(t, rate, color=color, linestyle=linestyle, linewidth=linewidth)

        axes[row, 1].plot(t, t, color=C_STRAIGHT, linestyle="--", linewidth=1.1)
        axes[row, 2].axhline(1.0, color=C_STRAIGHT, linestyle="--", linewidth=1.1)
        axes[row, 0].legend(frameon=False, loc="upper right", handlelength=2.1)

    titles = [r"unlock density $p(s)$", r"mean progress $\bar\alpha(t)$", r"mean rate $\bar\rho(t)$"]
    for col, title in enumerate(titles):
        axes[0, col].set_title(title, loc="center", pad=4, fontweight="bold")
    for row in range(2):
        axes[row, 0].set(xlabel=r"unlock time $s$", ylabel=r"density $p(s)$", xlim=(0, 0.95), ylim=(0, 6.0))
        axes[row, 1].set(xlabel=r"time $t$", ylabel=r"$\bar\alpha(t)$", xlim=(0, 1.0), ylim=(0, 1.0))
        axes[row, 2].set(xlabel=r"time $t$", ylabel=r"$\bar\rho(t)$", xlim=(0, 1.0), ylim=(0, 3.4))
        for col in range(3):
            finish_axis(axes[row, col])
            letter = chr(ord("a") + row * 3 + col)
            axes[row, col].text(
                -0.18,
                1.05,
                f"({letter})",
                transform=axes[row, col].transAxes,
                ha="left",
                va="bottom",
                fontweight="bold",
                clip_on=False,
            )

    axes[0, 1].text(0.5, 0.80, "straight path", color=C_STRAIGHT, ha="center", va="center")
    axes[0, 2].text(0.50, 1.32, "straight path", color=C_STRAIGHT, ha="center", va="center")
    fig.text(0.014, 0.72, r"vary $\kappa$", rotation=90, ha="center", va="center", fontweight="bold")
    fig.text(0.014, 0.28, r"vary $s_{\max}$", rotation=90, ha="center", va="center", fontweight="bold")
    fig.tight_layout(rect=(0.025, 0.0, 1.0, 1.0), w_pad=1.25, h_pad=1.15)
    save(fig, args.out)
    plt.close(fig)

    default_progress, default_rate = schedule(args.s_max, args.kappa, np.array([1.0]))
    print(f"sanity: alpha_bar(1)={default_progress[0]:.6f}, rho_bar(1)={default_rate[0]:.6f}")


if __name__ == "__main__":
    main()
