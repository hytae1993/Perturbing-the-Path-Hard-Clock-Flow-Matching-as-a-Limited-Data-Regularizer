#!/usr/bin/env python3
r"""
H.3 -- LPIPS threshold sensitivity.

memorization_nn.py now stores the full per-sample distance array under "dist"
in nn_distances.json. This script is pure post-processing over that array: it
reports, for every (N, method), the fraction of generated samples whose nearest
training image is within each of several LPIPS thresholds. No model, no GPU.

The point of the table is that the memorization claim does not hinge on the
particular 0.2 cut used in the figure: base FM's near-replica mass at the
smallest N stays large, and ours stays near zero, across the whole range.

Usage
-----
  python lpips_threshold_table.py \
      --json results/memorization/celeba_hq/nn_distances.json \
      --thresholds 0.10 0.15 0.20 0.25 0.30 \
      --dataset CelebA-HQ \
      --out_dir results/memorization/celeba_hq

Emits both a plain-text table (stdout) and a LaTeX booktabs table
(threshold_sensitivity.tex) ready to \input.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def kfmt(n):
    return "full" if n == 0 else (f"{n/1000:g}k" if n >= 1000 else str(n))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--thresholds", type=float, nargs="+",
                    default=[0.10, 0.15, 0.20, 0.25, 0.30])
    ap.add_argument("--dataset", default="CelebA-HQ")
    ap.add_argument("--out_dir", default=None,
                    help="where to write the .tex (default: alongside --json)")
    args = ap.parse_args()

    R = json.load(open(args.json))
    out_dir = Path(args.out_dir) if args.out_dir else Path(args.json).parent
    out_dir.mkdir(parents=True, exist_ok=True)

    Ns = sorted({v["N"] for v in R.values()}, key=lambda n: (n == 0, n))
    thr = args.thresholds
    algo_label = {"fm": "Base FM", "async": "Ours"}

    # ---- gather mass(%) below each threshold ----
    rows = []  # (N, algo, [mass per threshold])
    for N in Ns:
        for algo in ("fm", "async"):
            k = f"N{N}_{algo}"
            if k not in R:
                continue
            d = np.asarray(R[k]["dist"], dtype=np.float64)
            mass = [100.0 * float((d < t).mean()) for t in thr]
            rows.append((N, algo, mass, d.size))

    # ---- plain text ----
    head = f"{'setting':<20}" + "".join(f"{'<'+format(t,'g'):>9}" for t in thr) + f"{'n_gen':>9}"
    print(head)
    print("-" * len(head))
    for N, algo, mass, n in rows:
        name = f"{args.dataset} {kfmt(N)} {algo_label[algo]}"
        print(f"{name:<20}" + "".join(f"{m:>9.2f}" for m in mass) + f"{n:>9}")

    # ---- LaTeX ----
    col = "l" + "r" * len(thr)
    lines = [
        r"\begin{tabular}{" + col + "}",
        r"\toprule",
        "Setting & " + " & ".join(rf"$<{t:g}$" for t in thr) + r" \\",
        r"\midrule",
    ]
    prev_N = None
    for N, algo, mass, _ in rows:
        if prev_N is not None and N != prev_N:
            lines.append(r"\addlinespace")
        cells = " & ".join(f"{m:.2f}" for m in mass)
        lines.append(f"{args.dataset} {kfmt(N)}, {algo_label[algo]} & {cells} " + r"\\")
        prev_N = N
    lines += [r"\bottomrule", r"\end{tabular}"]
    tex = "\n".join(lines) + "\n"
    (out_dir / "threshold_sensitivity.tex").write_text(tex)
    print(f"\n[done] {out_dir / 'threshold_sensitivity.tex'}")


if __name__ == "__main__":
    main()
