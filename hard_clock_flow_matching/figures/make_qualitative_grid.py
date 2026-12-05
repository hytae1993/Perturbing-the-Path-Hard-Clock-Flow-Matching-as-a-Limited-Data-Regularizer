#!/usr/bin/env python3
"""Original qualitative reconstruction grid with a shared font family only."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from hard_clock_flow_matching.figures.font_style import apply_font


apply_font()


def save_figure(fig, output: Path):
    output = output.with_suffix("")
    output.parent.mkdir(parents=True, exist_ok=True)
    written = []
    for suffix in (".pdf", ".png"):
        path = output.with_suffix(suffix)
        fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.02)
        written.append(path)
    return written


def load_rgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def psnr(reference: np.ndarray, estimate: np.ndarray) -> float:
    mse = float(np.mean((reference - estimate) ** 2))
    return 10.0 * np.log10(1.0 / max(mse, 1e-12))


def parse_configs(specs):
    result = []
    for spec in specs:
        if "=" not in spec:
            raise ValueError(f"expected LABEL=RUN_DIR, got {spec!r}")
        label, directory = spec.split("=", 1)
        result.append((label.strip(), Path(directory)))
    return result


def reconstruction_path(directory: Path, index: int, sample: int) -> Path:
    candidates = [
        directory / "recon" / f"{index:06d}.png",
        directory / "recon" / f"{index:06d}_k{sample}.png",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"no reconstruction for index {index} in {directory}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gt-from", type=Path, required=True)
    parser.add_argument("--configs", nargs="+", required=True, help="LABEL=RUN_DIR")
    parser.add_argument("--indices", nargs="+", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sample", type=int, default=0)
    parser.add_argument("--cell", type=float, default=1.25)
    args = parser.parse_args()

    configs = parse_configs(args.configs)
    labels = ["Clean", "Degraded"] + [label for label, _ in configs]
    rows, cols = len(args.indices), len(labels)
    fig, axes = plt.subplots(rows, cols, figsize=(args.cell * cols, args.cell * rows), squeeze=False)

    for row, index in enumerate(args.indices):
        reference = load_rgb(args.gt_from / "gt" / f"{index:06d}.png")
        degraded = load_rgb(args.gt_from / "meas" / f"{index:06d}.png")
        cells = [(reference, None), (degraded, None)]
        for _, directory in configs:
            estimate = load_rgb(reconstruction_path(directory, index, args.sample))
            cells.append((estimate, psnr(reference, estimate)))
        for col, (image, score) in enumerate(cells):
            ax = axes[row, col]
            ax.imshow(np.clip(image, 0.0, 1.0), interpolation="none")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if row == 0:
                ax.set_title(labels[col], pad=3)
            if score is not None:
                ax.set_xlabel(f"{score:.2f} dB", labelpad=1.5)
    fig.tight_layout(pad=0.05, w_pad=0.02, h_pad=0.15)
    written = save_figure(fig, args.out)
    plt.close(fig)
    for path in written:
        print(path)


if __name__ == "__main__":
    main()
