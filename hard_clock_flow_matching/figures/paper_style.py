#!/usr/bin/env python3
r"""Shared AAAI figure style.

All figure scripts in this directory import this module.  Dimensions are the
physical sizes used by the paper, so LaTeX should include the resulting PDFs
at their natural width (``\linewidth`` for column figures and ``\textwidth``
for two-column figures).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib as mpl
from matplotlib.lines import Line2D


# Conservative widths for the AAAI two-column template.
COLUMN_WIDTH = 3.25
TEXT_WIDTH = 6.85

# Okabe-Ito-inspired palette plus a neutral baseline.  Method identity is also
# encoded by line style and marker, so plots remain readable in grayscale.
BLACK = "#111111"
BASE_GRAY = "#666666"
OURS_BLUE = "#1764A0"
CONTROL_GREEN = "#2A7F62"
ACCENT_ORANGE = "#D26A43"
LOW_ORANGE = "#CC704B"
HIGH_GREEN = "#38845B"
GRID_GRAY = "#D7D7D7"
LIGHT_GRAY = "#F2F2F2"


@dataclass(frozen=True)
class SeriesStyle:
    label: str
    color: str
    linestyle: object
    marker: str
    linewidth: float = 1.55
    markersize: float = 4.2

    def line_kwargs(self) -> dict:
        return {
            "label": self.label,
            "color": self.color,
            "linestyle": self.linestyle,
            "marker": self.marker,
            "linewidth": self.linewidth,
            "markersize": self.markersize,
            "markeredgewidth": 0.7,
            "markeredgecolor": self.color,
            "markerfacecolor": "white" if self.marker in {"s", "^"} else self.color,
        }


BASE = SeriesStyle("Base FM", BASE_GRAY, (0, (4.0, 2.2)), "s")
OURS = SeriesStyle("Ours", OURS_BLUE, "-", "o", linewidth=1.7)
CONTROL = SeriesStyle(
    "Deterministic schedule", CONTROL_GREEN, "none", "^", markersize=5.0
)


def apply_style() -> None:
    """Apply one deterministic, LaTeX-free publication style."""
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": [
                "Times New Roman",
                "Nimbus Roman",
                "Liberation Serif",
                "DejaVu Serif",
            ],
            "mathtext.fontset": "stix",
            "font.size": 9.0,
            "axes.labelsize": 9.0,
            "axes.titlesize": 9.5,
            "axes.titleweight": "semibold",
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "legend.fontsize": 9.0,
            "figure.titlesize": 9.5,
            "axes.linewidth": 0.75,
            "lines.solid_capstyle": "round",
            "lines.dash_capstyle": "round",
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "text.usetex": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 300,
        }
    )


def clean_axis(ax, grid: str | None = "y") -> None:
    """Use quiet axes with a light major grid."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", pad=2.0)
    if grid:
        ax.grid(True, axis=grid, color=GRID_GRAY, linewidth=0.55, alpha=0.8)
        ax.set_axisbelow(True)


def panel_label(ax, label: str, *, x: float = -0.16, y: float = 1.07) -> None:
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=9.5,
        fontweight="bold",
        color=BLACK,
        clip_on=False,
    )


def k_format(value: float | int, *, full_for_zero: bool = False) -> str:
    value = float(value)
    if full_for_zero and value == 0:
        return "full"
    if abs(value) < 1000:
        return f"{value:g}"
    scaled = value / 1000.0
    if scaled >= 100 or abs(scaled - round(scaled)) < 0.05:
        return f"{scaled:.0f}k"
    return f"{scaled:g}k"


def method_handles(include_control: bool = False) -> list[Line2D]:
    styles = [BASE, OURS] + ([CONTROL] if include_control else [])
    return [Line2D([], [], **style.line_kwargs()) for style in styles]


def save_figure(
    fig,
    output: str | Path,
    *,
    formats: Iterable[str] = ("pdf", "png"),
    dpi: int = 300,
) -> list[Path]:
    """Save vector PDF and high-resolution PNG without changing dimensions."""
    output = Path(output)
    if output.suffix.lower() in {".pdf", ".png", ".svg"}:
        output = output.with_suffix("")
    output.parent.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for suffix in formats:
        path = output.with_suffix(f".{suffix.lstrip('.')}")
        kwargs = {
            "dpi": dpi,
            "facecolor": "white",
            "edgecolor": "none",
        }
        if path.suffix == ".pdf":
            kwargs["metadata"] = {
                "Creator": "AAAI figure pipeline",
                "Producer": "Matplotlib",
            }
        fig.savefig(path, **kwargs)
        written.append(path)
    return written


apply_style()
