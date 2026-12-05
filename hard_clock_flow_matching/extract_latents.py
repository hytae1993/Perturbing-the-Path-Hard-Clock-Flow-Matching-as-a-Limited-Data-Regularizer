"""
extract_latents.py

Pre-compute and save VAE latents for LFM-style flow matching training.

Why:
    LFM's train_flow_latent.py runs the SD VAE encoder every training step.
    For a frozen VAE, this is wasted compute. Pre-encoding once gives a 3x+
    speedup.

Storage layout:
    <save_dir>/<dataset>_latents.pt   # single file containing:
        'mean'         : Tensor [N, 4, H/8, W/8] fp16   (posterior mean)
        'mean_flipped' : Tensor [N, 4, H/8, W/8] fp16   (optional)
        'std'          : Tensor [N, 4, H/8, W/8] fp16   (optional)
        'std_flipped'  : Tensor [N, 4, H/8, W/8] fp16   (optional)
        'paths'        : list[str]  -- relative paths so latents[i] <-> paths[i]
        'meta'         : dict {dataset, image_size, scale_factor, vae_id, ...}

Design notes:
    * No LMDB. We walk --datadir recursively for image files (jpg/png/webp)
      and sort by path. The sorted path list is saved with the latents so
      the mapping is fully reproducible. To match LFM exactly, all images
      are resized + center-cropped to args.image_size and normalized to
      [-1, 1] before VAE.encode.
    * scale_factor is stored in meta only; the saved latents are RAW
      posterior parameters. Apply * scale_factor inside your training loop.
    * 'mean_flipped' stores latents for horizontally-flipped pixels so the
      training loop can recover h-flip augmentation (LFM does h-flip on
      raw images, which we can't replicate post-encode).
    * Distributed across N GPUs: each rank handles a contiguous index
      slice and writes a partial; rank 0 merges in order.

Usage:
    accelerate launch --num_processes 4 --multi_gpu extract_latents.py \
    --dataset lsun_church --datadir /ssd1/dataset/lsun_church \
    --image_size 256 --save_dir /ssd1/dataset/lsun_church \
    --save_flipped --store_std --save_saliency \
    --saliency_method u2net 
"""

import argparse
import os
import time
from pathlib import Path
from typing import List

import torch
import torch.nn.functional as F
import torchvision.transforms as T
from accelerate import Accelerator
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset

from diffusers.models import AutoencoderKL

from hard_clock_flow_matching.saliency import get_saliency_extractor


# ---------------------------------------------------------------------------
# Generic recursive image-folder dataset.
# Works for CelebA-HQ, FFHQ, LSUN-Church, AFHQ, or any folder of images.
# ---------------------------------------------------------------------------
IMG_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")


def find_images(root: Path) -> List[Path]:
    """Recursively find image files under root, sorted by path."""
    if not root.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {root}")
    paths = [p for p in root.rglob("*") if p.suffix.lower() in IMG_EXTS]
    if len(paths) == 0:
        raise RuntimeError(
            f"No image files (extensions {IMG_EXTS}) found under {root}. "
            f"Check the path or extend IMG_EXTS."
        )
    paths.sort()
    return paths


class ImageFolderDataset(Dataset):
    """Yield (transformed image tensor in [-1,1], relative path string)."""

    def __init__(self, root: str, image_size: int):
        self.root = Path(root)
        self.paths = find_images(self.root)
        self.transform = T.Compose([
            T.Resize(image_size, interpolation=T.InterpolationMode.BILINEAR),
            T.CenterCrop(image_size),
            T.ToTensor(),
            T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),  # [0,1] -> [-1,1]
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        img = self.transform(img)
        rel = str(self.paths[idx].relative_to(self.root))
        return img, rel


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=str, required=True,
                   help="Short name used as the output filename, e.g. "
                        "'celeba_hq', 'ffhq', 'lsun_church'.")
    p.add_argument("--datadir", type=str, required=True,
                   help="Path to a directory containing image files "
                        "(searched recursively).")
    p.add_argument("--save_dir", type=str, required=True)
    p.add_argument("--image_size", type=int, default=256)
    p.add_argument("--batch_size", type=int, default=64,
                   help="Per-GPU encode batch size.")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--scale_factor", type=float, default=0.18215,
                   help="Stored in meta only; NOT applied to saved latents.")
    p.add_argument("--vae_id", type=str, default="stabilityai/sd-vae-ft-mse",
                   help="HuggingFace ID. LFM's default scale_factor 0.18215 "
                        "corresponds to this VAE.")
    p.add_argument("--save_flipped", action="store_true",
                   help="Also encode horizontally-flipped images.")
    p.add_argument("--store_std", action="store_true",
                   help="Also store posterior std (default: mean only).")
    p.add_argument("--save_saliency", action="store_true",
                   help="Also compute and store foreground saliency "
                        "(per-image, downsampled to latent resolution). "
                        "Required for the fg_hard_clock algorithm.")
    p.add_argument("--saliency_method", type=str, default="u2net",
                   choices=["u2net", "rmbg", "spectral_residual"],
                   help="Foreground saliency backend. u2net (default, clean "
                        "SOD via rembg) / rmbg (BRIA RMBG-1.4) / "
                        "spectral_residual (FFT, edge-oriented, no model).")
    p.add_argument("--u2net_model", type=str, default="u2net",
                   help="rembg model when --saliency_method u2net: "
                        "u2net / u2netp / isnet-general-use.")
    p.add_argument("--vae_dtype", type=str, default="fp16",
                   choices=["fp16", "fp32"])
    return p.parse_args()


@torch.no_grad()
def encode_slice(vae, loader, device, vae_dtype, save_flipped, store_std,
                 save_saliency, latent_size, sal_extractor,
                 is_main, log_prefix):
    """Encode this rank's slice. Returns dict of CPU fp16 tensors + path list."""
    means, means_flip, stds, stds_flip, rel_paths = [], [], [], [], []
    sals, sals_flip = [], []

    t0 = time.time()
    total = len(loader)
    for bi, (images, paths) in enumerate(loader):
        images = images.to(device, dtype=vae_dtype, non_blocking=True)
        rel_paths.extend(paths)

        post = vae.encode(images).latent_dist
        means.append(post.mean.float().cpu())
        if store_std:
            stds.append(post.std.float().cpu())

        if save_saliency:
            # Foreground saliency on the pixel image, then downsampled to the
            # latent resolution. High value = foreground (no inversion).
            sal = sal_extractor(images.float(), latent_size)
            sals.append(sal.float().cpu())

        if save_flipped:
            images_f = torch.flip(images, dims=[-1])
            post_f = vae.encode(images_f).latent_dist
            means_flip.append(post_f.mean.float().cpu())
            if store_std:
                stds_flip.append(post_f.std.float().cpu())
            if save_saliency:
                sal_f = sal_extractor(images_f.float(), latent_size)
                sals_flip.append(sal_f.float().cpu())

        if is_main and (bi + 1) % 20 == 0:
            dt = time.time() - t0
            rate = (bi + 1) / dt
            eta = (total - bi - 1) / max(rate, 1e-9)
            print(f"{log_prefix} {bi+1}/{total}  "
                  f"({rate:.1f} batch/s, ETA {eta/60:.1f} min)", flush=True)

    out = {"mean": torch.cat(means, dim=0).half() if means else torch.empty(0),
           "paths": rel_paths}
    if save_flipped:
        out["mean_flipped"] = (torch.cat(means_flip, dim=0).half()
                               if means_flip else torch.empty(0))
    if store_std:
        out["std"] = torch.cat(stds, dim=0).half() if stds else torch.empty(0)
        if save_flipped:
            out["std_flipped"] = (torch.cat(stds_flip, dim=0).half()
                                  if stds_flip else torch.empty(0))
    if save_saliency:
        out["saliency"] = (torch.cat(sals, dim=0).half()
                           if sals else torch.empty(0))
        if save_flipped:
            out["saliency_flipped"] = (torch.cat(sals_flip, dim=0).half()
                                       if sals_flip else torch.empty(0))
    return out


def main():
    args = parse_args()
    accelerator = Accelerator()
    rank = accelerator.process_index
    world_size = accelerator.num_processes
    device = accelerator.device
    is_main = accelerator.is_main_process

    if is_main:
        os.makedirs(args.save_dir, exist_ok=True)
        print("=" * 70)
        print(f"  Dataset       : {args.dataset}")
        print(f"  Data dir      : {args.datadir}")
        print(f"  Save dir      : {args.save_dir}")
        print(f"  Image size    : {args.image_size}")
        print(f"  Batch size    : {args.batch_size} per GPU x {world_size} GPUs")
        print(f"  VAE           : {args.vae_id}  ({args.vae_dtype})")
        print(f"  scale_factor  : {args.scale_factor}  (meta only)")
        print(f"  save_flipped  : {args.save_flipped}")
        print(f"  store_std     : {args.store_std}")
        print("=" * 70, flush=True)

    # ---- build dataset & shard ----
    dataset = ImageFolderDataset(args.datadir, args.image_size)
    N = len(dataset)
    if is_main:
        print(f"[main] found {N} images under {args.datadir}", flush=True)

    per_rank = (N + world_size - 1) // world_size
    start = rank * per_rank
    end = min(start + per_rank, N)
    subset = Subset(dataset, list(range(start, end)))
    print(f"[rank {rank}] handling indices [{start}, {end})", flush=True)

    def collate(batch):
        imgs = torch.stack([b[0] for b in batch], dim=0)
        paths = [b[1] for b in batch]
        return imgs, paths

    loader = DataLoader(
        subset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True, drop_last=False,
        collate_fn=collate,
    )

    # ---- load VAE ----
    vae_dtype = torch.float16 if args.vae_dtype == "fp16" else torch.float32
    vae = AutoencoderKL.from_pretrained(args.vae_id, torch_dtype=vae_dtype)
    vae.eval().requires_grad_(False).to(device)

    # ---- encode ----
    # Latent spatial size (matches vae downsample factor; assume f=8 SD-VAE).
    latent_size = (args.image_size // 8, args.image_size // 8)
    sal_extractor = None
    if args.save_saliency:
        sal_extractor = get_saliency_extractor(
            args.saliency_method,
            model_name=args.u2net_model,   # used by u2net backend
            device=device,                 # used by rmbg backend
        )
        if is_main:
            print(f"[saliency] method={args.saliency_method}", flush=True)
    partial = encode_slice(
        vae, loader, device, vae_dtype,
        save_flipped=args.save_flipped, store_std=args.store_std,
        save_saliency=args.save_saliency, latent_size=latent_size,
        sal_extractor=sal_extractor,
        is_main=is_main, log_prefix=f"[rank {rank}]",
    )
    partial["start"], partial["end"] = start, end
    partial_path = os.path.join(args.save_dir, f"_partial_rank{rank}.pt")
    torch.save(partial, partial_path)
    if isinstance(partial["mean"], torch.Tensor) and partial["mean"].numel() > 0:
        print(f"[rank {rank}] wrote {partial_path}  shape={tuple(partial['mean'].shape)}",
              flush=True)
    accelerator.wait_for_everyone()

    # ---- merge on rank 0 ----
    if is_main:
        print("[main] merging partials ...", flush=True)
        ref = partial["mean"]
        latent_shape = tuple(ref.shape[1:])

        merged = {"mean": torch.empty((N,) + latent_shape, dtype=torch.float16)}
        if args.save_flipped:
            merged["mean_flipped"] = torch.empty_like(merged["mean"])
        if args.store_std:
            merged["std"] = torch.empty_like(merged["mean"])
            if args.save_flipped:
                merged["std_flipped"] = torch.empty_like(merged["mean"])
        if args.save_saliency:
            sal_shape = (N, 1) + latent_shape[1:]   # [N, 1, H/8, W/8]
            merged["saliency"] = torch.empty(sal_shape, dtype=torch.float16)
            if args.save_flipped:
                merged["saliency_flipped"] = torch.empty(
                    sal_shape, dtype=torch.float16
                )

        all_paths = [None] * N
        for r in range(world_size):
            p_path = os.path.join(args.save_dir, f"_partial_rank{r}.pt")
            p = torch.load(p_path, map_location="cpu")
            s, e = p["start"], p["end"]
            if e > s:
                merged["mean"][s:e] = p["mean"]
                if args.save_flipped:
                    merged["mean_flipped"][s:e] = p["mean_flipped"]
                if args.store_std:
                    merged["std"][s:e] = p["std"]
                    if args.save_flipped:
                        merged["std_flipped"][s:e] = p["std_flipped"]
                if args.save_saliency:
                    merged["saliency"][s:e] = p["saliency"]
                    if args.save_flipped:
                        merged["saliency_flipped"][s:e] = p["saliency_flipped"]
                all_paths[s:e] = p["paths"]
            os.remove(p_path)

        merged["paths"] = all_paths
        merged["meta"] = {
            "dataset": args.dataset,
            "image_size": args.image_size,
            "scale_factor": args.scale_factor,
            "vae_id": args.vae_id,
            "n_samples": N,
            "latent_shape": latent_shape,
            "has_flipped": args.save_flipped,
            "has_std": args.store_std,
            "has_saliency": args.save_saliency,
            "saliency_method": (args.saliency_method
                                if args.save_saliency else None),
        }

        save_path = os.path.join(args.save_dir, f"{args.dataset}_latents.pt")
        torch.save(merged, save_path)
        sz_mb = os.path.getsize(save_path) / 1e6
        print("=" * 70)
        print(f"[done] {save_path}")
        print(f"       shape = ({N},) + {latent_shape}   size = {sz_mb:.1f} MB")
        print(f"       keys  = {[k for k in merged.keys() if k != 'paths']}")
        print(f"       first/last paths: {all_paths[0]}  ...  {all_paths[-1]}")
        print("=" * 70, flush=True)


if __name__ == "__main__":
    main()