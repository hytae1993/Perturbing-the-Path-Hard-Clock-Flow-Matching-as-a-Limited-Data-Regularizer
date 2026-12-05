#!/usr/bin/env python3
"""Original horizontal memorization figure with a shared font family only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from hard_clock_flow_matching.figures.font_style import apply_font


apply_font()
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.labelsize": 9.5,
        "axes.titlesize": 10,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "axes.linewidth": 0.8,
    }
)

C_FM = "#7f7d78"
C_OURS = "#2166ac"
C_ZONE = "#d97757"


def subset_title(dataset: str, subset: int) -> str:
    if subset == 0:
        return f"{dataset} full (control)"
    scaled = subset / 1000.0
    label = f"{scaled:.0f}k" if scaled.is_integer() else f"{scaled:g}k"
    return f"{dataset} {label}"


def save(fig, output: Path) -> None:
    output = output.with_suffix("")
    output.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".pdf", ".png"):
        path = output.with_suffix(suffix)
        fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.02)
        print(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("Figures/fig_memorization"))
    parser.add_argument("--dataset", default="CelebA-HQ")
    parser.add_argument("--base-key", default="fm")
    parser.add_argument("--ours-key", default="async")
    parser.add_argument("--threshold", type=float, default=0.2)
    parser.add_argument("--max-distance", type=float, default=0.8)
    parser.add_argument("--bins", type=int, default=60)
    parser.add_argument("--ns", nargs="*", type=int, default=[2500, 5000, 0])
    args = parser.parse_args()

    with args.json.open(encoding="utf-8") as handle:
        results = json.load(handle)

    fig, axes = plt.subplots(
        1,
        len(args.ns),
        figsize=(3.0 * len(args.ns), 2.7),
        sharey=True,
        squeeze=False,
    )
    axes = axes[0]

    for col, (ax, subset) in enumerate(zip(axes, args.ns)):
        base_tag = f"N{subset}_{args.base_key}"
        ours_tag = f"N{subset}_{args.ours_key}"
        if base_tag not in results or ours_tag not in results:
            raise KeyError(f"missing {base_tag!r} or {ours_tag!r} in {args.json}")
        base = np.asarray(results[base_tag]["dist"], dtype=float)
        ours = np.asarray(results[ours_tag]["dist"], dtype=float)

        ax.axvspan(0.0, args.threshold, color=C_ZONE, alpha=0.10, linewidth=0, zorder=0)
        ax.axvline(args.threshold, color=C_ZONE, linestyle="--", linewidth=0.9, zorder=1)
        ax.hist(
            base,
            bins=args.bins,
            range=(0.0, args.max_distance),
            density=True,
            histtype="stepfilled",
            color=C_FM,
            edgecolor=C_FM,
            linewidth=1.2,
            linestyle="--",
            alpha=0.34,
            label="Base FM",
            zorder=2,
        )
        ax.hist(
            ours,
            bins=args.bins,
            range=(0.0, args.max_distance),
            density=True,
            histtype="stepfilled",
            color=C_OURS,
            edgecolor=C_OURS,
            linewidth=1.25,
            alpha=0.34,
            label="Ours",
            zorder=3,
        )

        base_count = int(np.count_nonzero(base < args.threshold))
        ours_count = int(np.count_nonzero(ours < args.threshold))
        base_mass = 100.0 * base_count / base.size
        ours_mass = 100.0 * ours_count / ours.size
        print(
            f"{base_tag}: {base_count}/{base.size} below {args.threshold:g} "
            f"= {base_mass:.4f}% (figure: {base_mass:.1f}%)"
        )
        print(
            f"{ours_tag}: {ours_count}/{ours.size} below {args.threshold:g} "
            f"= {ours_mass:.4f}% (figure: {ours_mass:.1f}%)"
        )
        ax.text(
            0.04,
            0.94,
            rf"mass $<{args.threshold:g}$" + "\n" + f"Base FM {base_mass:.1f}%" + "\n" + f"Ours {ours_mass:.1f}%",
            transform=ax.transAxes,
            ha="left",
            va="top",
        )
        ax.set_title(subset_title(args.dataset, subset), fontweight="bold", pad=4)
        ax.set_xlim(0.0, args.max_distance)
        if col == 0:
            ax.set_ylabel("density")
            ax.legend(frameon=False, loc="center right", handlelength=2.2)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", color="#d8d8d8", linewidth=0.55, alpha=0.8)
        ax.set_axisbelow(True)

    fig.supxlabel("LPIPS to nearest training image", y=0.04)
    fig.tight_layout(w_pad=1.15)
    save(fig, args.out)
    plt.close(fig)


if __name__ == "__main__":
    main()
