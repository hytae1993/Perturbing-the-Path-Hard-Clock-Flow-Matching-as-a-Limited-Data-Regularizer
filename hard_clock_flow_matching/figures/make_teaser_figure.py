#!/usr/bin/env python3
"""Original hard-clock teaser with a shared font family only."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import ConnectionPatch, Rectangle
from PIL import Image

from hard_clock_flow_matching.figures.font_style import apply_font


apply_font()
BASE_GRAY = "#6b6b6b"
BLACK = "#000000"
OURS_BLUE = "#2166ac"


def save_figure(fig, output: Path):
    output = output.with_suffix("")
    output.parent.mkdir(parents=True, exist_ok=True)
    written = []
    for suffix in (".pdf", ".png"):
        path = output.with_suffix(suffix)
        fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.02)
        written.append(path)
    return written


def load_image(path: Path, size: int) -> np.ndarray:
    image = Image.open(path).convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
    return np.asarray(image, dtype=np.float32) / 255.0


def unlock_field(size: int, cell: int, s_max: float, kappa: float, rng) -> np.ndarray:
    if size % cell:
        raise ValueError("--size must be divisible by --cell")
    n = size // cell
    values = s_max * rng.random((n, n), dtype=np.float32) ** kappa
    return np.repeat(np.repeat(values, cell, axis=0), cell, axis=1)


def alpha_hard_clock(t: float, unlock: np.ndarray) -> np.ndarray:
    alpha = np.zeros_like(unlock)
    active = t >= unlock
    alpha[active] = (t - unlock[active]) / (1.0 - unlock[active])
    return np.clip(alpha, 0.0, 1.0)


def mix(clean: np.ndarray, noise: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    return np.clip((1.0 - alpha[..., None]) * clean + alpha[..., None] * noise, 0.0, 1.0)


def choose_crop(alpha: np.ndarray, cell: int, width_cells: int):
    n = alpha.shape[0] // cell
    if width_cells > n:
        raise ValueError("--zoom-cells exceeds the cell grid")
    reduced = alpha.reshape(n, cell, n, cell).mean(axis=(1, 3))
    best = None
    for row in range(n - width_cells + 1):
        for col in range(n - width_cells + 1):
            window = reduced[row : row + width_cells, col : col + width_cells]
            locked = float(np.mean(window <= 1e-8))
            mixture = min(locked, 1.0 - locked)
            center = ((row + width_cells / 2 - n / 2) ** 2 + (col + width_cells / 2 - n / 2) ** 2) / n**2
            score = 3.0 * mixture + float(np.std(window)) - 0.12 * center
            if best is None or score > best[0]:
                best = (score, row, col)
    return int(best[1]), int(best[2])


def show(ax, image, border=BLACK, linewidth=0.55):
    ax.imshow(image, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color(border)
        spine.set_linewidth(linewidth)


def add_crop(ax, row: int, col: int, cell: int, width_cells: int):
    size = width_cells * cell
    ax.add_patch(
        Rectangle(
            (col * cell - 0.5, row * cell - 0.5),
            size,
            size,
            fill=False,
            edgecolor="#F0F0F0",
            linewidth=0.9,
            linestyle=(0, (2, 1.6)),
            zorder=5,
        )
    )


def draw_zoom(ax, image, row: int, col: int, cell: int, width_cells: int):
    size = width_cells * cell
    crop = image[row * cell : row * cell + size, col * cell : col * cell + size]
    show(ax, crop, border=BASE_GRAY, linewidth=0.65)
    for position in range(cell, size, cell):
        ax.axhline(position - 0.5, color="white", alpha=0.18, linewidth=0.2)
        ax.axvline(position - 0.5, color="white", alpha=0.18, linewidth=0.2)


def connect(fig, source, target, row: int, col: int, cell: int, width_cells: int):
    size = width_cells * cell
    x = col * cell + size
    for source_y, target_y in ((row * cell, 1.0), (row * cell + size, 0.0)):
        fig.add_artist(
            ConnectionPatch(
                xyA=(x, source_y),
                coordsA=source.transData,
                xyB=(0.0, target_y),
                coordsB=target.transAxes,
                color=BASE_GRAY,
                linewidth=0.65,
                linestyle=(0, (2, 1.6)),
            )
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("Figures/fig_teaser"))
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--cell", type=int, default=8)
    parser.add_argument("--zoom-cells", type=int, default=8)
    parser.add_argument("--s-max", type=float, default=0.8)
    parser.add_argument("--kappa", type=float, default=2.0)
    parser.add_argument("--times", type=float, nargs=3, default=[0.3, 0.5, 0.7])
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--noise-strength", type=float, default=0.34)
    parser.add_argument("--width", type=float, default=7.0)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    clean = load_image(args.image, args.size)
    noise = np.clip(0.5 + args.noise_strength * rng.standard_normal(clean.shape), 0.0, 1.0)
    unlock = unlock_field(args.size, args.cell, args.s_max, args.kappa, rng)
    base_states, ours_states, ours_alpha = [], [], []
    for time in args.times:
        base_states.append(mix(clean, noise, np.full((args.size, args.size), time)))
        alpha = alpha_hard_clock(time, unlock)
        ours_alpha.append(alpha)
        ours_states.append(mix(clean, noise, alpha))
    middle = int(np.argmin(np.abs(np.asarray(args.times) - 0.5)))
    crop_row, crop_col = choose_crop(ours_alpha[middle], args.cell, args.zoom_cells)

    fig = plt.figure(figsize=(args.width, 2.32))
    grid = fig.add_gridspec(
        2,
        7,
        width_ratios=[0.82, 0.14, 1.0, 1.0, 0.56, 1.0, 0.82],
        left=0.012,
        right=0.995,
        top=0.91,
        bottom=0.045,
        wspace=0.12,
        hspace=0.12,
    )
    ax_clean = fig.add_subplot(grid[:, 0])
    ax_noise = fig.add_subplot(grid[:, 6])
    show(ax_clean, clean, border=BASE_GRAY, linewidth=0.65)
    show(ax_noise, noise, border=BASE_GRAY, linewidth=0.65)
    ax_clean.set_title(r"data $x_0$", pad=2)
    ax_noise.set_title(r"noise $x_1$", pad=2)

    for row, (text, color) in enumerate((("Base FM", BASE_GRAY), ("Ours", OURS_BLUE))):
        label_ax = fig.add_subplot(grid[row, 1])
        label_ax.axis("off")
        label_ax.text(0.5, 0.5, text, rotation=90, ha="center", va="center", fontweight="semibold", color=color)

    columns = [2, 3, 5]
    method_axes = [[], []]
    for index, (time, column) in enumerate(zip(args.times, columns)):
        for row, states in enumerate((base_states, ours_states)):
            ax = fig.add_subplot(grid[row, column])
            show(ax, states[index])
            if row == 0:
                ax.set_title(rf"$t={time:g}$", pad=2)
            method_axes[row].append(ax)

    zoom_base = fig.add_subplot(grid[0, 4])
    zoom_ours = fig.add_subplot(grid[1, 4])
    for row, (source, zoom, image) in enumerate(
        ((method_axes[0][middle], zoom_base, base_states[middle]), (method_axes[1][middle], zoom_ours, ours_states[middle]))
    ):
        draw_zoom(zoom, image, crop_row, crop_col, args.cell, args.zoom_cells)
        add_crop(source, crop_row, crop_col, args.cell, args.zoom_cells)
        connect(fig, source, zoom, crop_row, crop_col, args.cell, args.zoom_cells)

    written = save_figure(fig, args.out)
    plt.close(fig)
    for path in written:
        print(path)
    print(f"crop cells: row={crop_row}, col={crop_col}, width={args.zoom_cells}")


if __name__ == "__main__":
    main()
