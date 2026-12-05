#!/usr/bin/env python3
"""
Assemble nn_train_anchored_topk.py's PNG into the labelled train-anchored
supplement figure. One row per training anchor:

    [ training | fm_1 fm_2 fm_3 | ours_1 ours_2 ours_3 ]

Wide white gaps separate the three column groups (training / Base FM / Ours);
narrow gaps sit within a group. Headers only; LaTeX supplies caption.

Usage
-----
  python make_nn_topk_fig.py \
      --grid results/memorization/celeba_hq/trainanchor_topk_N2500.png \
      --json results/memorization/celeba_hq/trainanchor_topk_N2500.json \
      --out_dir Figures --name fig_nn_topk_supp --width 7.0
"""
import argparse
import json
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
    "font.size": 9, "pdf.fonttype": 42, "ps.fonttype": 42,
})
C_ANCH, C_FM, C_AS = "#000000", "#5a5a5a", "#1a4a7a"
NAME = {"fm": "Base FM", "async": "Ours"}
COL = {"fm": C_FM, "async": C_AS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", required=True)
    ap.add_argument("--json", required=True)
    ap.add_argument("--out_dir", default="Figures")
    ap.add_argument("--name", default="fig_nn_topk_supp")
    ap.add_argument("--width", type=float, default=7.0)
    ap.add_argument("--group_gap", type=float, default=1.2,
                    help="between-group spacing (cell units; >1 to separate)")
    ap.add_argument("--inner_gap", type=float, default=0.05)
    args = ap.parse_args()

    meta = json.load(open(args.json))
    algos = meta["algos"]
    topn = meta["topn"]
    ncol = 1 + len(algos) * topn

    im = np.array(Image.open(args.grid).convert("RGB"))
    cell = im.shape[1] // ncol
    nrow = im.shape[0] // cell

    def group_of(c):
        return 0 if c == 0 else 1 + (c - 1) // topn

    left_lab = 0.05
    xs, x, prev = [], left_lab, None
    for c in range(ncol):
        g = group_of(c)
        if prev is not None:
            x += args.group_gap if g != prev else (1 + args.inner_gap)
        xs.append(x); prev = g
    total_w = xs[-1] + 1

    ys = [i * (1 + args.inner_gap) for i in range(nrow)]
    total_h = ys[-1] + 1

    scale = args.width / total_w
    header = 0.30
    fig_h = total_h * scale + header
    fig = plt.figure(figsize=(args.width, fig_h))

    def rect(xc, yc):
        return [xc * scale / args.width,
                1 - header / fig_h - (yc + 1) * scale / fig_h,
                scale / args.width, scale / fig_h]

    for r in range(nrow):
        for c in range(ncol):
            crop = im[r * cell:(r + 1) * cell, c * cell:(c + 1) * cell]
            ax = fig.add_axes(rect(xs[c], ys[r]))
            ax.imshow(crop); ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)

    top_y = 1 - (header / fig_h) * 0.35

    def htext(c0, c1, text, color, style):
        xl = xs[c0] * scale / args.width
        xr = (xs[c1] + 1) * scale / args.width
        fig.text((xl + xr) / 2, top_y, text, ha="center", va="center",
                 fontsize=9.5, fontweight="bold", color=color, fontstyle=style)

    htext(0, 0, "Training", C_ANCH, "normal")
    for a, algo in enumerate(algos):
        c0 = 1 + a * topn
        htext(c0, c0 + topn - 1, f"{NAME.get(algo, algo)} (top-{topn})",
              COL.get(algo, "#000"), "italic" if a else "normal")

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{args.name}.{ext}", dpi=300,
                    bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"[done] {out / (args.name + '.pdf')}  ({nrow} rows x {ncol} cols)")


if __name__ == "__main__":
    main()
