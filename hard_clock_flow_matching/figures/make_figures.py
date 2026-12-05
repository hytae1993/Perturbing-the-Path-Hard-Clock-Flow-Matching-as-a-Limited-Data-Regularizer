"""
make_figures.py

Assemble a qualitative comparison grid for the paper:
    rows    = selected images
    columns = [Clean, Degraded, <config 1>, <config 2>, ...]
Each reconstruction cell is annotated with its PSNR vs the clean image.

gt/ and meas/ are taken from --gt_from (they are identical across configs,
since the measurement is seeded by absolute image index). recon/ is read from
each config directory. Image indices are the ABSOLUTE indices used by
inverse_solve.py (filenames like 000123.png).

Usage:
    python make_figures.py \\
        --gt_from results/inverse/celeba_hq/fm/box_inpaint/flowdps_reflow \\
        --configs \\
          "FlowDPS fm=results/inverse/celeba_hq/fm/box_inpaint/flowdps_reflow" \\
          "FlowDPS async=results/inverse/celeba_hq/async/box_inpaint/flowdps_reflow" \\
          "FlowDPS nch=results/inverse/celeba_hq/nch_random/box_inpaint/flowdps_reflow" \\
        --indices 32 33 34 35 \\
        --out results/inverse/celeba_hq/_figs/box_flowdps.png
"""

import argparse
import os

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def load01(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def psnr(a, b, eps=1e-10):
    mse = float(np.mean((a - b) ** 2))
    return 10.0 * np.log10(1.0 / (mse + eps))


def parse_configs(items):
    out = []
    for it in items:
        if "=" not in it:
            raise ValueError(f"--configs entry must be 'label=dir': {it!r}")
        label, d = it.split("=", 1)
        out.append((label.strip(), d.strip()))
    return out


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--gt_from", required=True,
                   help="Dir with gt/ and meas/ (any config; identical).")
    p.add_argument("--configs", nargs="+", required=True,
                   help="'label=run_dir' entries; recon read from <dir>/recon.")
    p.add_argument("--indices", nargs="+", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--cell", type=float, default=2.2,
                   help="Per-cell size in inches.")
    p.add_argument("--recon_k", type=int, default=0,
                   help="If runs have multiple recons, use recon <idx>_k<K>.")
    return p.parse_args()


def recon_path(run_dir, idx, k):
    base = os.path.join(run_dir, "recon")
    cand = [os.path.join(base, f"{idx:06d}.png"),
            os.path.join(base, f"{idx:06d}_k{k}.png")]
    for c in cand:
        if os.path.exists(c):
            return c
    return None


def main():
    args = parse_args()
    configs = parse_configs(args.configs)
    col_labels = ["Clean", "Degraded"] + [lbl for lbl, _ in configs]
    nrow, ncol = len(args.indices), len(col_labels)

    fig, axes = plt.subplots(nrow, ncol,
                             figsize=(args.cell * ncol, args.cell * nrow))
    if nrow == 1:
        axes = axes[None, :]
    if ncol == 1:
        axes = axes[:, None]

    for r, idx in enumerate(args.indices):
        gt_p = os.path.join(args.gt_from, "gt", f"{idx:06d}.png")
        meas_p = os.path.join(args.gt_from, "meas", f"{idx:06d}.png")
        gt = load01(gt_p)
        cells = [("Clean", gt, None),
                 ("Degraded", load01(meas_p), None)]
        for lbl, d in configs:
            rp = recon_path(d, idx, args.recon_k)
            if rp is None:
                cells.append((lbl, np.ones_like(gt) * 0.5, None))
            else:
                im = load01(rp)
                cells.append((lbl, im, psnr(im, gt)))

        for c, (lbl, im, ps) in enumerate(cells):
            ax = axes[r, c]
            ax.imshow(np.clip(im, 0, 1))
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(lbl, fontsize=10)
            if ps is not None:
                ax.set_xlabel(f"{ps:.2f} dB", fontsize=8)

    plt.tight_layout()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"[fig] {args.out}  ({nrow}x{ncol})")


if __name__ == "__main__":
    main()
