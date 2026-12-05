#!/usr/bin/env python3
"""Font-only settings shared by the original figure scripts."""

import matplotlib as mpl


FONT_RC = {
    "font.family": "serif",
    "font.serif": [
        "Times New Roman",
        "Liberation Serif",
        "Nimbus Roman",
        "DejaVu Serif",
    ],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}


def apply_font() -> None:
    mpl.rcParams.update(FONT_RC)
