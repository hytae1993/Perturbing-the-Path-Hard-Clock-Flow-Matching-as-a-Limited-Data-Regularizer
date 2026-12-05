"""plot_screen.py

Plot FID (and optionally Recall) over training iterations from one or
more screen_fid.csv files produced by screen_ckpts.sh.

Usage:
    python plot_screen.py <csv_path> [more_csv...] \\
        --labels fm async nch_random --output screen_fm_vs_async.png
        
# 단일
python plot_screen.py results/celeba_hq/async_2rf/checkpoints/screen_fid.csv

# 3 algo 비교
python plot_screen.py \
    results/celeba_hq/fm_2rf/checkpoints/screen_fid.csv \
    results/celeba_hq/async_2rf/checkpoints/screen_fid.csv \
    results/celeba_hq/nch_random_2rf/checkpoints/screen_fid.csv \
    --labels fm async nch_random \
    --output screen_3algo.png
"""

import argparse
import csv
import os

import matplotlib.pyplot as plt


def load_csv(path):
    rows = []
    with open(path) as f:
        reader = csv.DictReader(f)
        for r in reader:
            try:
                r["iter"] = int(r["iter"])
                r["fid"] = float(r["fid"]) if r["fid"] else None
                r["recall"] = float(r["recall"]) if r["recall"] else None
            except (ValueError, KeyError):
                continue
            rows.append(r)
    rows.sort(key=lambda r: r["iter"])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csvs", nargs="+",
                    help="One or more screen_fid.csv files.")
    ap.add_argument("--labels", nargs="*", default=None)
    ap.add_argument("--output", default="screen_fid.png")
    ap.add_argument("--with_recall", action="store_true",
                    help="Also plot recall as a second subplot.")
    args = ap.parse_args()

    if args.labels is None:
        args.labels = [os.path.basename(os.path.dirname(os.path.abspath(p)))
                       for p in args.csvs]
    if len(args.labels) != len(args.csvs):
        raise SystemExit(
            f"--labels count ({len(args.labels)}) != csvs ({len(args.csvs)})")

    if args.with_recall:
        fig, (ax_fid, ax_rec) = plt.subplots(1, 2, figsize=(13, 4.5))
    else:
        fig, ax_fid = plt.subplots(figsize=(9, 5))
        ax_rec = None

    for path, label in zip(args.csvs, args.labels):
        if not os.path.exists(path):
            print(f"[skip] {path} (not found)")
            continue
        rows = load_csv(path)
        if not rows:
            print(f"[skip] {path} (empty)")
            continue
        its = [r["iter"] for r in rows if r["fid"] is not None]
        fids = [r["fid"] for r in rows if r["fid"] is not None]
        ax_fid.plot(its, fids, marker="o", label=label, linewidth=1.4)

        # Mark best with a star
        if fids:
            best_idx = fids.index(min(fids))
            ax_fid.plot(its[best_idx], fids[best_idx],
                        marker="*", markersize=18, color=ax_fid.lines[-1].get_color(),
                        markeredgecolor="black", zorder=5)
            print(f"[{label}] best: iter={its[best_idx]}  FID={fids[best_idx]:.4f}")

        if ax_rec is not None:
            its_r = [r["iter"] for r in rows if r["recall"] is not None]
            recalls = [r["recall"] for r in rows if r["recall"] is not None]
            if recalls:
                ax_rec.plot(its_r, recalls, marker="o", label=label,
                            linewidth=1.4)
                best_r_idx = recalls.index(max(recalls))
                ax_rec.plot(its_r[best_r_idx], recalls[best_r_idx],
                            marker="*", markersize=18,
                            color=ax_rec.lines[-1].get_color(),
                            markeredgecolor="black", zorder=5)

    ax_fid.set_xlabel("iteration")
    ax_fid.set_ylabel("FID (lower better)")
    ax_fid.set_title("Checkpoint FID  ★ = best")
    ax_fid.grid(True, alpha=0.3)
    ax_fid.legend()

    if ax_rec is not None:
        ax_rec.set_xlabel("iteration")
        ax_rec.set_ylabel("Recall (higher better)")
        ax_rec.set_title("Checkpoint Recall  ★ = best")
        ax_rec.grid(True, alpha=0.3)
        ax_rec.legend()

    fig.tight_layout()
    fig.savefig(args.output, dpi=150)
    print(f"[done] -> {args.output}")


if __name__ == "__main__":
    main()
