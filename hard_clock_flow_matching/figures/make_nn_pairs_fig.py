#!/usr/bin/env python3
"""Emit fig_nn_pairs_a.pdf and fig_nn_pairs_b.pdf as SEPARATE files, to be
assembled with LaTeX subfigure (which supplies the (a)/(b) letters and the
sub-captions -- this script deliberately draws neither).

(a) generation-anchored, from memorization_nn.py's pairs_*.png
    Each method's generations lying closest to any training image, above the
    image each matched. Asks: does the model emit replicas? Each method picks
    its own anchors, so (a) is not like-for-like -- hence (b).

(b) train-anchored, from nn_train_anchored.py's trainanchor_*.png
    A fixed training image, then the closest generation each method produced
    for it. Same anchors for both methods: a controlled comparison.

Run nn_train_anchored.py with --skip_top equal to (a)'s per-method column
count, otherwise both panels show the same faces: each ranks training images
by how closely base FM reproduces them.

Usage
-----
  python make_nn_pairs_fig.py \
      --pairs_fm    results/memorization/celeba_hq/pairs_N2500_fm.png \
      --pairs_ours  results/memorization/celeba_hq/pairs_N2500_async.png \
      --trainanchor results/memorization/celeba_hq/trainanchor_N2500.png \
      --out_dir Figures --ncols 4

  -> Figures/fig_nn_pairs_a.pdf   (2 x 2*ncols)
     Figures/fig_nn_pairs_b.pdf   (3 x n_anchor)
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
    "font.size": 9,                 # AAAI: illustration labels must be >= 9pt
    "pdf.fonttype": 42,              # embed as scalable outlines, never Type 3
    "ps.fonttype": 42,
})
C_FM, C_AS, C_TXT = "#5a5a5a", "#1a4a7a", "#000000"  # >=4.5:1 contrast on white

LBL_A = ["Generated", "Nearest training"]
LBL_B = ["Training image", "Nearest gen.\n(Base FM)", "Nearest gen.\n(Ours)"]


# ---------------------------------------------------------------- loading
def split_pairs(path, ncols):
    """pairs_*.png: vertical stack of [gen | train] rows, closest first."""
    im = np.array(Image.open(path).convert("RGB"))
    cell = im.shape[1] // 2
    n = im.shape[0] // cell
    gen, tr = [], []
    for i in range(min(n, ncols)):
        row = im[i * cell:(i + 1) * cell]
        gen.append(row[:, :cell])
        tr.append(row[:, cell:])
    return gen, tr


def split_anchor(path, nrows=3):
    """trainanchor_*.png: nrows stacked strips (train, algo1, algo2)."""
    im = np.array(Image.open(path).convert("RGB"))
    cell = im.shape[0] // nrows
    ncols = im.shape[1] // cell
    return [[im[r * cell:(r + 1) * cell, c * cell:(c + 1) * cell]
             for c in range(ncols)] for r in range(nrows)]


# ---------------------------------------------------------------- drawing
def _cell(ax, im):
    ax.imshow(im)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def _rowlabel(ax, text, color, weight="normal"):
    ax.set_ylabel(text, fontsize=9, color=color, rotation=0,
                  ha="right", va="center", labelpad=8, fontweight=weight)


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # dpi matters for the PDF too: imshow() content is embedded as a raster
    # even inside a vector PDF, and its pixel resolution is set by the dpi
    # passed to savefig. Omitting it falls back to figure.dpi (~100), which
    # downsamples 256x256 face crops to a fraction of their native size.
    fig.savefig(path.with_suffix(".pdf"), dpi=300, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"[done] {path.with_suffix('.pdf')}")


def build_a(fm_g, fm_t, as_g, as_t, nc, width, out):
    """2 rows x 2*nc cols, with a headed rule over each method's block."""
    total = nc * 2
    cell = width / total
    fig = plt.figure(figsize=(width, cell * 2 + 0.55))
    gs = fig.add_gridspec(2, total, hspace=0.05, wspace=0.05)
    ax = [[fig.add_subplot(gs[r, c]) for c in range(total)] for r in (0, 1)]
    for a, im in zip(ax[0], fm_g + as_g):
        _cell(a, im)
    for a, im in zip(ax[1], fm_t + as_t):
        _cell(a, im)
    _rowlabel(ax[0][0], LBL_A[0], C_TXT)
    _rowlabel(ax[1][0], LBL_A[1], C_TXT)

    fig.subplots_adjust(left=0.155, right=0.995, top=0.86, bottom=0.005)
    fig.canvas.draw()
    styles = [dict(fontstyle="normal", ls="-"), dict(fontstyle="italic", ls="--")]
    for b, ((name, col), sty) in enumerate(zip(
            [("Base FM", C_FM), ("Ours", C_AS)], styles)):
        x0 = ax[0][b * nc].get_position().x0
        x1 = ax[0][b * nc + nc - 1].get_position().x1
        yb = ax[0][0].get_position().y1
        fig.text((x0 + x1) / 2, yb + 0.075, name, ha="center", va="bottom",
                 fontsize=9.5, fontweight="bold", fontstyle=sty["fontstyle"], color=col)
        fig.add_artist(plt.Line2D([x0, x1], [yb + 0.045] * 2, color=C_TXT, lw=0.9,
                                  ls=sty["ls"]))
    _save(fig, out)


def build_b(strips, width, out):
    """3 rows x n cols: shared anchor on top, each method's nearest below."""
    n = len(strips[0])
    cell = width / n
    fig = plt.figure(figsize=(width, cell * 3 + 0.18))
    gs = fig.add_gridspec(3, n, hspace=0.05, wspace=0.05)
    ax = [[fig.add_subplot(gs[r, c]) for c in range(n)] for r in range(3)]
    for r in range(3):
        for a, im in zip(ax[r], strips[r]):
            _cell(a, im)
    weights = ["normal", "bold", "bold"]     # bold marks the method rows so
                                              # grayscale printing still distinguishes them
    for r, (lab, col, w) in enumerate(zip(LBL_B, [C_TXT, C_FM, C_AS], weights)):
        _rowlabel(ax[r][0], lab, col, weight=w)
    fig.subplots_adjust(left=0.155, right=0.995, top=0.995, bottom=0.005)
    _save(fig, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs_fm", required=True)
    ap.add_argument("--pairs_ours", required=True)
    ap.add_argument("--trainanchor", default=None,
                    help="omit to build panel (a) only")
    ap.add_argument("--out_dir", default="Figures")
    ap.add_argument("--name", default="fig_nn_pairs")
    ap.add_argument("--ncols", type=int, default=4,
                    help="columns per method in (a)")
    ap.add_argument("--ncols_b", type=int, default=None,
                    help="anchors to show in (b); default = all in the file")
    ap.add_argument("--width", type=float, default=7.0,
                    help="inches; 7.0 spans an AAAI two-column figure*")
    args = ap.parse_args()

    fm_g, fm_t = split_pairs(args.pairs_fm, args.ncols)
    as_g, as_t = split_pairs(args.pairs_ours, args.ncols)
    nc = min(args.ncols, len(fm_g), len(as_g))
    build_a(fm_g[:nc], fm_t[:nc], as_g[:nc], as_t[:nc], nc, args.width,
            Path(args.out_dir) / f"{args.name}_a")

    if args.trainanchor and Path(args.trainanchor).exists():
        strips = split_anchor(args.trainanchor)
        if args.ncols_b:
            strips = [row[:args.ncols_b] for row in strips]
        build_b(strips, args.width, Path(args.out_dir) / f"{args.name}_b")
    else:
        print("[skip] panel (b): pass --trainanchor (run nn_train_anchored.py first)")


if __name__ == "__main__":
    main()
