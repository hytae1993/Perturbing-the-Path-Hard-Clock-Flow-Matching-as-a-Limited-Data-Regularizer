#!/usr/bin/env python3
"""Generate fig_nn_pairs_a/b without changing the original layout.

Panel (a) uses four pairs per method by default. Panel (b) requires eight
train-anchored examples by default and fails loudly instead of silently
emitting fewer columns. The only layout adjustment relative to the supplied
script is moving the horizontal row labels 4 pt closer to the images so their
leftmost glyphs are not clipped.
"""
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
C_FM, C_AS, C_TXT = "#5a5a5a", "#1a4a7a", "#000000"

LBL_A = ["Generated", "Nearest training"]
LBL_B = ["Training image", "Nearest gen.\n(Base FM)", "Nearest gen.\n(Ours)"]


def split_pairs(path, ncols):
    """pairs_*.png: vertical stack of [generated | training] rows."""
    image = np.array(Image.open(path).convert("RGB"))
    cell = image.shape[1] // 2
    count = image.shape[0] // cell
    generated, training = [], []
    for index in range(min(count, ncols)):
        row = image[index * cell:(index + 1) * cell]
        generated.append(row[:, :cell])
        training.append(row[:, cell:])
    return generated, training


def split_anchor(path, nrows=3):
    """trainanchor_*.png: three stacked strips (train, Base FM, Ours)."""
    image = np.array(Image.open(path).convert("RGB"))
    cell = image.shape[0] // nrows
    if cell <= 0:
        raise ValueError(f"Invalid train-anchor image shape: {image.shape}")
    count = image.shape[1] // cell
    return [
        [
            image[row * cell:(row + 1) * cell,
                  col * cell:(col + 1) * cell]
            for col in range(count)
        ]
        for row in range(nrows)
    ]


def draw_cell(ax, image):
    ax.imshow(image)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def row_label(ax, text, color, weight="normal"):
    # Original value was 8. Moving the label 4 pt toward the image prevents
    # left-edge clipping without changing the canvas, axes, or image sizes.
    ax.set_ylabel(
        text,
        fontsize=9,
        color=color,
        rotation=0,
        ha="right",
        va="center",
        labelpad=4,
        fontweight=weight,
    )


def save_figure(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Kept identical to the supplied script.
    fig.savefig(path.with_suffix(".pdf"), dpi=300,
                bbox_inches="tight", pad_inches=0.02)
    fig.savefig(path.with_suffix(".png"), dpi=300,
                bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"[done] {path.with_suffix('.pdf')}")


def build_a(fm_generated, fm_training, ours_generated, ours_training,
            count, width, output):
    total = count * 2
    cell = width / total
    fig = plt.figure(figsize=(width, cell * 2 + 0.55))
    grid = fig.add_gridspec(2, total, hspace=0.05, wspace=0.05)
    axes = [
        [fig.add_subplot(grid[row, col]) for col in range(total)]
        for row in (0, 1)
    ]
    for ax, image in zip(axes[0], fm_generated + ours_generated):
        draw_cell(ax, image)
    for ax, image in zip(axes[1], fm_training + ours_training):
        draw_cell(ax, image)
    row_label(axes[0][0], LBL_A[0], C_TXT)
    row_label(axes[1][0], LBL_A[1], C_TXT)

    # Original canvas and image positions, unchanged.
    fig.subplots_adjust(left=0.155, right=0.995, top=0.86, bottom=0.005)
    fig.canvas.draw()
    styles = [
        dict(fontstyle="normal", linestyle="-"),
        dict(fontstyle="italic", linestyle="--"),
    ]
    for block, ((name, color), style) in enumerate(zip(
            [("Base FM", C_FM), ("Ours", C_AS)], styles)):
        left = axes[0][block * count].get_position().x0
        right = axes[0][block * count + count - 1].get_position().x1
        top = axes[0][0].get_position().y1
        fig.text(
            (left + right) / 2,
            top + 0.075,
            name,
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            fontstyle=style["fontstyle"],
            color=color,
        )
        fig.add_artist(plt.Line2D(
            [left, right], [top + 0.045] * 2,
            color=C_TXT, lw=0.9, ls=style["linestyle"],
        ))
    save_figure(fig, output)


def build_b(strips, width, output):
    count = len(strips[0])
    cell = width / count
    fig = plt.figure(figsize=(width, cell * 3 + 0.18))
    grid = fig.add_gridspec(3, count, hspace=0.05, wspace=0.05)
    axes = [
        [fig.add_subplot(grid[row, col]) for col in range(count)]
        for row in range(3)
    ]
    for row in range(3):
        for ax, image in zip(axes[row], strips[row]):
            draw_cell(ax, image)
    weights = ["normal", "bold", "bold"]
    for row, (label, color, weight) in enumerate(zip(
            LBL_B, [C_TXT, C_FM, C_AS], weights)):
        row_label(axes[row][0], label, color, weight=weight)

    # Original canvas and image positions, unchanged.
    fig.subplots_adjust(left=0.155, right=0.995, top=0.995, bottom=0.005)
    save_figure(fig, output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs_fm", required=True)
    parser.add_argument("--pairs_ours", required=True)
    parser.add_argument("--trainanchor", default=None)
    parser.add_argument("--out_dir", default="Figures")
    parser.add_argument("--name", default="fig_nn_pairs")
    parser.add_argument("--ncols", type=int, default=4,
                        help="columns per method in panel (a)")
    parser.add_argument("--ncols_b", type=int, default=8,
                        help="train anchors in panel (b); default: 8")
    parser.add_argument("--width", type=float, default=7.0)
    args = parser.parse_args()

    fm_generated, fm_training = split_pairs(args.pairs_fm, args.ncols)
    ours_generated, ours_training = split_pairs(args.pairs_ours, args.ncols)
    count = min(args.ncols, len(fm_generated), len(ours_generated))
    if count != args.ncols:
        raise ValueError(
            f"Panel (a) requested {args.ncols} pairs per method, but only "
            f"{count} complete pairs were detected."
        )
    build_a(
        fm_generated[:count], fm_training[:count],
        ours_generated[:count], ours_training[:count],
        count, args.width, Path(args.out_dir) / f"{args.name}_a",
    )

    if not args.trainanchor or not Path(args.trainanchor).exists():
        raise FileNotFoundError(
            "Panel (b) requires an existing --trainanchor file."
        )

    strips = split_anchor(args.trainanchor)
    detected = min(len(row) for row in strips)
    print(f"[panel b] detected {detected} anchors in {args.trainanchor}")
    if detected < args.ncols_b:
        raise ValueError(
            f"Panel (b) requested {args.ncols_b} anchors, but the supplied "
            f"train-anchor image contains only {detected}. Nothing was "
            "silently reduced."
        )
    strips = [row[:args.ncols_b] for row in strips]
    print(f"[panel b] using exactly {args.ncols_b} anchors")
    build_b(strips, args.width, Path(args.out_dir) / f"{args.name}_b")


if __name__ == "__main__":
    main()
