#!/usr/bin/env python3
"""Render a 3-by-N contrastive nearest-neighbor grid without re-selection."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})
C_FM, C_OURS, C_TEXT = "#5a5a5a", "#1a4a7a", "#000000"
LABELS = ["Training image", "Nearest gen.\n(Base FM)", "Nearest gen.\n(Ours)"]


def split_anchor(path, rows=3):
    image = np.array(Image.open(path).convert("RGB"))
    cell = image.shape[0] // rows
    count = image.shape[1] // cell
    if cell <= 0 or count <= 0:
        raise ValueError(f"Invalid 3-by-N anchor image: shape={image.shape}")
    return [
        [
            image[row * cell:(row + 1) * cell,
                  col * cell:(col + 1) * cell]
            for col in range(count)
        ]
        for row in range(rows)
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trainanchor", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--ncols", type=int, default=8)
    parser.add_argument("--width", type=float, default=7.0)
    args = parser.parse_args()

    strips = split_anchor(args.trainanchor)
    detected = min(len(row) for row in strips)
    if detected < args.ncols:
        raise ValueError(
            f"Requested {args.ncols} columns, but detected only {detected}."
        )
    strips = [row[:args.ncols] for row in strips]

    cell = args.width / args.ncols
    figure = plt.figure(figsize=(args.width, cell * 3 + 0.18))
    grid = figure.add_gridspec(3, args.ncols, hspace=0.05, wspace=0.05)
    axes = [
        [figure.add_subplot(grid[row, col]) for col in range(args.ncols)]
        for row in range(3)
    ]
    for row in range(3):
        for axis, image in zip(axes[row], strips[row]):
            axis.imshow(image)
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_visible(False)

    weights = ["normal", "bold", "bold"]
    for row, (label, color, weight) in enumerate(zip(
            LABELS, [C_TEXT, C_FM, C_OURS], weights)):
        axes[row][0].set_ylabel(
            label,
            fontsize=9,
            color=color,
            rotation=0,
            ha="right",
            va="center",
            labelpad=4,
            fontweight=weight,
        )

    # Same layout as panel (b) of the main nearest-neighbor figure.
    figure.subplots_adjust(left=0.155, right=0.995, top=0.995, bottom=0.005)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output.with_suffix(".pdf"), dpi=300,
                   bbox_inches="tight", pad_inches=0.02)
    figure.savefig(output.with_suffix(".png"), dpi=300,
                   bbox_inches="tight", pad_inches=0.02)
    plt.close(figure)
    print(f"[done] {output.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
