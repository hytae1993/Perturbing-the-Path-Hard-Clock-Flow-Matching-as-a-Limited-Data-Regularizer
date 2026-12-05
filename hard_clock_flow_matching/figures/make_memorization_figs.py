#!/usr/bin/env python3
"""Turn memorization_nn.py's JSON into the two paper figures.

  fig_memorization.pdf : LPIPS-to-nearest-training-image distributions,
                         one panel per N, base FM vs ours. The full-N panel
                         is the control: if the two curves coincide there,
                         replication is specific to the limited-data regime.
  fig_nn_pairs.pdf     : the closest (generated | nearest training) pairs at
                         the smallest N, where replication should be visible.

Usage:
  python make_memorization_figs.py --json results/memorization/celeba_hq/nn_distances.json \
                                   --out_dir Figures --dataset "CelebA-HQ"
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
    "font.serif": ["Liberation Serif", "Times New Roman", "Nimbus Roman", "DejaVu Serif"],
    "font.size": 9, "axes.labelsize": 9.5,
    "axes.titlesize": 10, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5, "axes.linewidth": 0.8,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})
C_FM, C_AS, C_ZONE = "#7f7d78", "#2166ac", "#d97757"


def kfmt(n):
    return "full" if n == 0 else (f"{n/1000:g}k" if n >= 1000 else str(n))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--out_dir", default="Figures")
    ap.add_argument("--dataset", default="CelebA-HQ")
    ap.add_argument("--replica_thr", type=float, default=0.2,
                    help="upper edge of the shaded near-replica zone; ours has "
                         "essentially no mass below this at the smallest N")
    ap.add_argument("--pairs_setting", default=None,
                    help="tag for the qualitative panel, e.g. N2500 (default: smallest N)")
    args = ap.parse_args()
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    R = json.load(open(args.json))
    Ns = sorted({v["N"] for v in R.values()}, key=lambda n: (n == 0, n))

    # ---------------- distributions ----------------
    fig, axes = plt.subplots(1, len(Ns), figsize=(3.0 * len(Ns), 2.7), sharey=True)
    if len(Ns) == 1:
        axes = [axes]
    THR = args.replica_thr
    for ax, N in zip(axes, Ns):
        # Shade the near-replica zone first, so the histograms sit on top of it.
        # This is the whole point of the figure: base FM puts mass here at the
        # smallest N and our method does not. Without the shading the signal is
        # a small bump that readers skip past -- and the medians actively
        # mislead, since a bimodal distribution's median barely moves.
        ax.axvspan(0, THR, color=C_ZONE, alpha=0.10, lw=0, zorder=0)
        ax.axvline(THR, color=C_ZONE, lw=0.8, ls=(0, (3, 3)), zorder=1)

        fracs = {}
        for algo, c, lab in [("fm", C_FM, "Base FM"), ("async", C_AS, "Ours")]:
            k = f"N{N}_{algo}"
            if k not in R:
                continue
            d = np.array(R[k]["dist"])
            ax.hist(d, bins=60, range=(0, 0.8), density=True, color=c,
                    alpha=0.45, label=lab, zorder=2)
            fracs[lab] = float((d < THR).mean())

        # quantify the shaded zone instead of drawing medians
        if fracs:
            txt = "  ".join(f"{lab} {100*v:.1f}%" for lab, v in fracs.items())
            ax.text(0.03, 0.985, f"mass below {THR:g}:\n{txt}",
                    transform=ax.transAxes, fontsize=8, va="top", ha="left",
                    color="#000000", linespacing=1.35)

        ttl = f"{args.dataset} {kfmt(N)}"
        if N == 0:
            ttl += " (control)"
        ax.set_title(ttl, pad=5)
        ax.set_xlabel("LPIPS to nearest training image")
        ax.set_xlim(0, 0.7)
        ax.grid(True, axis="y", alpha=0.25, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("density")
    axes[0].legend(frameon=False, loc="center right")
    fig.tight_layout()
    fig.savefig(Path(args.out_dir) / "fig_memorization.pdf", dpi=300,
                bbox_inches="tight", pad_inches=0.02)
    fig.savefig(Path(args.out_dir) / "fig_memorization.png", dpi=300,
                bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

    # ---------------- qualitative pairs ----------------
    tag = args.pairs_setting or f"N{Ns[0]}"
    src = Path(args.json).parent
    rows = []
    for algo in ("fm", "async"):
        p = src / f"pairs_{tag}_{algo}.png"
        if p.exists():
            rows.append((algo, np.array(Image.open(p))))
    if rows:
        fig, axes = plt.subplots(len(rows), 1, figsize=(7.0, 2.0 * len(rows)))
        if len(rows) == 1:
            axes = [axes]
        for ax, (algo, im) in zip(axes, rows):
            ax.imshow(im)
            ax.set_ylabel("Base FM" if algo == "fm" else "Ours", fontsize=9)
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
        fig.suptitle("generated | nearest training image "
                     f"({args.dataset} {kfmt(int(tag[1:]))}, 8 closest pairs)",
                     fontsize=9, y=1.01)
        fig.tight_layout()
        fig.savefig(Path(args.out_dir) / "fig_nn_pairs.pdf", bbox_inches="tight")
        fig.savefig(Path(args.out_dir) / "fig_nn_pairs.png", dpi=250, bbox_inches="tight")
        plt.close(fig)

    # ---------------- numbers for the caption ----------------
    print(f"{'setting':<16}{'median':>9}{'frac<0.1':>10}{'frac<0.2':>10}")
    for N in Ns:
        for algo in ("fm", "async"):
            k = f"N{N}_{algo}"
            if k in R:
                v = R[k]
                print(f"{args.dataset+' '+kfmt(N)+' '+algo:<16}"
                      f"{v['median']:>9.4f}{v['frac_below_0p1']:>10.3f}"
                      f"{v['frac_below_0p2']:>10.3f}")


if __name__ == "__main__":
    main()