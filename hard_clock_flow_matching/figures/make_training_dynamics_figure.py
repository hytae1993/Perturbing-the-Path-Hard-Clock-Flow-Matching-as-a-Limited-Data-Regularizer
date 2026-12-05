#!/usr/bin/env python3
"""Create a single-column training-dynamics figure from tidy CSV results.

CSV columns: ``step,method,value`` and optional ``seed``.  Repeated rows at
the same step/method are aggregated; a 95% confidence band is drawn when at
least two runs are present.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from hard_clock_flow_matching.figures.paper_style import BASE, COLUMN_WIDTH, OURS, clean_axis, save_figure


def parse_map(specs) -> dict[str, str]:
    mapping = {}
    for spec in specs:
        if "=" not in spec:
            raise ValueError(f"expected RAW=DISPLAY, got {spec!r}")
        raw, display = spec.split("=", 1)
        mapping[raw.strip()] = display.strip()
    return mapping


def load(path: Path):
    grouped = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"step", "method", "value"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"missing CSV columns: {', '.join(sorted(missing))}")
        for row in reader:
            if not row["step"].strip():
                continue
            grouped[(row["method"].strip(), float(row["step"]))].append(float(row["value"]))
    if not grouped:
        raise ValueError("CSV has no result rows")
    return grouped


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("Figures/fig_fid_vs_step"))
    parser.add_argument("--method-map", nargs="+", default=["fm=Base FM", "async=Ours"])
    parser.add_argument("--ylabel", default=r"FID $\downarrow$")
    parser.add_argument("--dataset", default="CelebA-HQ 5k")
    parser.add_argument("--x-scale", type=float, default=1000.0, help="divide raw steps by this value")
    args = parser.parse_args()

    grouped = load(args.csv)
    labels = parse_map(args.method_map)
    styles = {raw: (BASE if index == 0 else OURS) for index, raw in enumerate(labels)}

    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 2.45))
    for raw, display in labels.items():
        points = sorted((step, values) for (method, step), values in grouped.items() if method == raw)
        if not points:
            raise KeyError(f"method {raw!r} has no rows")
        x = np.asarray([step / args.x_scale for step, _ in points])
        mean = np.asarray([np.mean(values) for _, values in points])
        ci = np.asarray(
            [1.96 * np.std(values, ddof=1) / np.sqrt(len(values)) if len(values) > 1 else np.nan for _, values in points]
        )
        style = styles[raw]
        kwargs = style.line_kwargs()
        kwargs["label"] = display
        ax.plot(x, mean, zorder=3, **kwargs)
        valid = np.isfinite(ci)
        if valid.any():
            ax.fill_between(x[valid], mean[valid] - ci[valid], mean[valid] + ci[valid], color=style.color, alpha=0.13, linewidth=0)
        best = int(np.argmin(mean))
        ax.scatter(
            [x[best]],
            [mean[best]],
            s=42,
            facecolor="white",
            edgecolor=style.color,
            linewidth=1.25,
            zorder=5,
        )

    ax.set_title(args.dataset, loc="left", pad=3)
    ax.set_xlabel("training step (k)")
    ax.set_ylabel(args.ylabel)
    clean_axis(ax, "y")
    ax.legend(frameon=False, loc="best", handlelength=2.0)
    fig.subplots_adjust(left=0.18, right=0.985, bottom=0.20, top=0.91)
    written = save_figure(fig, args.out)
    plt.close(fig)
    for path in written:
        print(path)


if __name__ == "__main__":
    main()
