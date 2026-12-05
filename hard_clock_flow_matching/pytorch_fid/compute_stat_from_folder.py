"""pytorch_fid/compute_stat_from_folder.py

Compute LFM-style FID statistics (mu, sigma) for any image-folder dataset
that isn't in LFM's official datasets_prep registry (e.g., AFHQ-Cat).

Mirrors LFM's pytorch_fid/compute_dataset_stat.py exactly:
  1. Load images, apply LFM's standard preprocessing
     (Resize -> CenterCrop -> ToTensor -> Normalize(0.5, 0.5)  =>  [-1, 1]).
  2. Convert to [0, 1] and save as .jpg via torchvision.utils.save_image.
  3. Load the saved JPGs through InceptionV3 (use_fid_inception=True).
  4. Save {"mu": mu, "sigma": sigma} as .npy.

The JPG round-trip is critical: it introduces the lossy compression
artifacts that LFM's official stats reflect, so generated samples
(also saved as .jpg) match the same distribution at the feature level.

Usage:
    python pytorch_fid/compute_stat_from_folder.py \\
        --datadir /ssd1/dataset/afhq/cat \\
        --save_path pytorch_fid/afhq_cat_stat.npy \\
        --image_size 256 --batch_size 100
"""

import argparse
import glob
import os
import shutil

import numpy as np
import torch
import torchvision
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

# LFM's local Inception + FID helpers (same dir)
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vanila_lfm.pytorch_fid.inception import InceptionV3  # noqa: E402
from vanila_lfm.pytorch_fid.fid_score import compute_statistics_of_path  # noqa: E402


# ─────────────────────────────────────────────────────────────────────────────
# Generic image folder (recursive). Returns (img, dummy_label).
# Preprocessing matches LFM's standard get_dataset for square 256-ish images.
# ─────────────────────────────────────────────────────────────────────────────
class _RawImageFolder(Dataset):
    EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")

    def __init__(self, root, image_size):
        paths = sorted(
            p for p in glob.glob(os.path.join(root, "*"))
            if p.lower().endswith(self.EXTS)
        )
        if not paths:
            paths = sorted(
                p for p in glob.glob(os.path.join(root, "**", "*"),
                                     recursive=True)
                if os.path.isfile(p) and p.lower().endswith(self.EXTS)
            )
        if not paths:
            raise RuntimeError(f"No images under {root}")
        self.paths = paths
        self.tf = transforms.Compose([
            transforms.Resize(image_size,
                              interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),                                    # [0, 1]
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),   # [-1, 1]
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.tf(img), 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datadir", required=True,
                   help="Folder with images (recursive search supported).")
    p.add_argument("--save_path", required=True,
                   help="Output .npy path, e.g. pytorch_fid/afhq_cat_stat.npy")
    p.add_argument("--image_size", type=int, default=256)
    p.add_argument("--batch_size", type=int, default=100)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--nz", type=int, default=2048,
                   help="Inception feature dim (2048 = pool3).")
    p.add_argument("--save_jpg_dir", type=str, default=None,
                   help="Where to put intermediate .jpg files. "
                        "Default: ./real_samples/<basename(datadir)>/")
    p.add_argument("--keep_jpgs", action="store_true",
                   help="Don't delete the intermediate .jpg folder.")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.save_jpg_dir is None:
        args.save_jpg_dir = "./real_samples/{}/".format(
            os.path.basename(os.path.normpath(args.datadir)))
    os.makedirs(args.save_jpg_dir, exist_ok=True)

    # ── 1. Load + preprocess + save as JPG (LFM convention) ────────────
    ds = _RawImageFolder(args.datadir, args.image_size)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        drop_last=False, num_workers=args.num_workers)
    print(f"[stage 1] preprocessing {len(ds)} images "
          f"-> {args.save_jpg_dir}", flush=True)
    saved = 0
    for i, (x, _) in enumerate(tqdm(loader, dynamic_ncols=True)):
        x = x.to(device, non_blocking=True)
        x = (x + 1.0) / 2.0                                # [-1, 1] -> [0, 1]
        x = x.clamp(0.0, 1.0)                              # safety
        for j in range(x.shape[0]):
            idx = i * args.batch_size + j
            torchvision.utils.save_image(
                x[j], "{}/{}.jpg".format(args.save_jpg_dir, idx))
            saved += 1
    print(f"[stage 1] saved {saved} JPGs", flush=True)

    # ── 2. Inception features from the JPG folder ──────────────────────
    print("[stage 2] loading InceptionV3 (use_fid_inception=True)", flush=True)
    block_idx = InceptionV3.BLOCK_INDEX_BY_DIM[args.nz]
    model = InceptionV3([block_idx]).to(device).eval()

    print("[stage 2] computing features", flush=True)
    mu, sigma = compute_statistics_of_path(
        args.save_jpg_dir, model,
        batch_size=args.batch_size,
        dims=args.nz, device=device, resize=0,
    )
    print(f"[stage 2] mu.shape={mu.shape}, sigma.shape={sigma.shape}",
          flush=True)

    # ── 3. Save in LFM's expected format ───────────────────────────────
    os.makedirs(os.path.dirname(args.save_path) or ".", exist_ok=True)
    with open(args.save_path, "wb") as f:
        np.save(f, {"mu": mu, "sigma": sigma}, allow_pickle=True)
    print(f"[done] -> {args.save_path}", flush=True)

    # Sanity-load back
    raw = np.load(args.save_path, allow_pickle=True)
    try:
        m, s = raw["mu"][:], raw["sigma"][:]
    except IndexError:
        m, s = raw.item()["mu"][:], raw.item()["sigma"][:]
    print(f"[verify] mu={m.shape}, sigma={s.shape}", flush=True)

    # Cleanup
    if not args.keep_jpgs:
        print(f"[cleanup] removing {args.save_jpg_dir}", flush=True)
        shutil.rmtree(args.save_jpg_dir)


if __name__ == "__main__":
    main()