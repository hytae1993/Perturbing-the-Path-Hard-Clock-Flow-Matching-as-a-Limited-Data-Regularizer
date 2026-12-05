#!/usr/bin/env python3
"""Create a single-column point-and-error-bar ablation figure.

CSV columns: ``setting,method,value`` and optional ``error``.  Use one row per
displayed point.  ``error`` can contain a standard deviation or confidence
half-width; state which one in the paper caption.
"""

from __future__ import annotations

import argparse
import csv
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("Figures/fig_ablation"))
    parser.add_argument("--method-map", nargs="+", default=["fm=Base FM", "async=Ours"])
    parser.add_argument("--ylabel", default=r"FID $\downarrow$")
    parser.add_argument("--title", default="Ablation study")
    parser.add_argument("--setting-order", nargs="*", default=None)
    args = parser.parse_args()

    with args.csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    required = {"setting", "method", "value"}
    fields = set(rows[0].keys()) if rows else set()
    if not rows:
        raise ValueError("CSV has no result rows")
    if missing := required - fields:
        raise ValueError(f"missing CSV columns: {', '.join(sorted(missing))}")

    methods = parse_map(args.method_map)
    settings = args.setting_order or list(dict.fromkeys(row["setting"] for row in rows))
    x = np.arange(len(settings), dtype=float)
    offsets = np.linspace(-0.12, 0.12, len(methods)) if len(methods) > 1 else np.asarray([0.0])
    styles = [BASE, OURS]

    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 2.5))
    for method_index, ((raw, display), offset) in enumerate(zip(methods.items(), offsets)):
        by_setting = {row["setting"]: row for row in rows if row["method"] == raw}
        values, errors = [], []
        for setting in settings:
            if setting not in by_setting:
                raise KeyError(f"missing row: setting={setting!r}, method={raw!r}")
            row = by_setting[setting]
            values.append(float(row["value"]))
            errors.append(float(row["error"]) if row.get("error", "").strip() else 0.0)
        style = styles[min(method_index, len(styles) - 1)]
        ax.errorbar(
            x + offset,
            values,
            yerr=errors,
            label=display,
            color=style.color,
            linestyle="none",
            marker=style.marker,
            markerfacecolor="white" if style is BASE else style.color,
            markeredgecolor=style.color,
            markersize=5.0,
            capsize=2.5,
            elinewidth=1.0,
            zorder=3,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(settings)
    ax.set_ylabel(args.ylabel)
    ax.set_title(args.title, loc="left", pad=3)
    clean_axis(ax, "y")
    ax.legend(frameon=False, loc="best", ncol=min(2, len(methods)))
    fig.subplots_adjust(left=0.18, right=0.985, bottom=0.20, top=0.91)
    written = save_figure(fig, args.out)
    plt.close(fig)
    for path in written:
        print(path)


if __name__ == "__main__":
    main()
