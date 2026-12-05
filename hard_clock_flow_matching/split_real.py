"""split_real.py

Split a real image set into two disjoint, equal-size halves for the
real-vs-real recall sanity check.

Why: improved-recall (Kynkaanniemi / prdc) of one real half against the other
should be HIGH (~0.6-0.8 with k=3). If it comes out as low as the real-vs-fake
number, the feature space / measurement pipeline is the problem, not the model.

By default creates SYMLINKS (instant, no disk duplication). Use --copy to copy.

Examples
--------
# single source dir (recurses into subfolders like female/ male/)
python split_real.py \
    --src /ssd1/dataset/celeba_hq/train \
    --out_a /tmp/realA --out_b /tmp/realB

# multiple source dirs, cap total at 20000 (-> 10000 per side)
python split_real.py \
    --src /ssd1/dataset/celeba_hq/val/female /ssd1/dataset/celeba_hq/val/male \
    --out_a /tmp/realA --out_b /tmp/realB --num 20000
"""

import argparse
import glob
import os
import random
import shutil

EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp",
        ".pgm", ".ppm", ".tif", ".tiff")


def collect(src_dirs):
    paths = []
    for d in src_dirs:
        d = os.path.abspath(d)
        if not os.path.isdir(d):
            raise SystemExit(f"Not a directory: {d}")
        found = [p for p in glob.glob(os.path.join(d, "**", "*"),
                                      recursive=True)
                 if os.path.isfile(p) and p.lower().endswith(EXTS)]
        print(f"[src] {d}: {len(found)} images")
        paths.extend(found)
    # de-dup while preserving order
    seen = set()
    uniq = []
    for p in paths:
        ap = os.path.abspath(p)
        if ap not in seen:
            seen.add(ap)
            uniq.append(ap)
    return uniq


def place(paths, out_dir, copy):
    if os.path.exists(out_dir):
        raise SystemExit(f"Output already exists, refusing to overwrite: "
                         f"{out_dir}  (delete it first)")
    os.makedirs(out_dir)
    for i, p in enumerate(paths):
        # flat names; keep extension; index-prefixed to avoid collisions
        ext = os.path.splitext(p)[1].lower()
        dst = os.path.join(out_dir, f"{i:07d}{ext}")
        if copy:
            shutil.copy2(p, dst)
        else:
            os.symlink(p, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", nargs="+", required=True,
                    help="One or more source directories (recursed).")
    ap.add_argument("--out_a", required=True)
    ap.add_argument("--out_b", required=True)
    ap.add_argument("--num", type=int, default=0,
                    help="Total images to use (0 = all). Split equally so each "
                         "side gets num//2.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--copy", action="store_true",
                    help="Copy files instead of symlinking.")
    args = ap.parse_args()

    paths = collect(args.src)
    if len(paths) < 2:
        raise SystemExit(f"Need >=2 images, found {len(paths)}.")

    random.seed(args.seed)
    random.shuffle(paths)

    total = len(paths) if args.num <= 0 else min(args.num, len(paths))
    half = total // 2          # equal halves, drop the odd one
    a = paths[:half]
    b = paths[half:2 * half]

    print(f"[split] total available={len(paths)}  using={2*half}  "
          f"per side={half}  ({'copy' if args.copy else 'symlink'})")
    place(a, args.out_a, args.copy)
    place(b, args.out_b, args.copy)
    print(f"[done] A={args.out_a} ({len(a)})  B={args.out_b} ({len(b)})")


if __name__ == "__main__":
    main()