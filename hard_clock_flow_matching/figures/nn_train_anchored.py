#!/usr/bin/env python3
"""
Train-anchored nearest-neighbour search (panel (b) of fig:nn_pairs).

memorization_nn.py answers "does a generated sample replicate a training
image?" by anchoring on generations. That leaves each method free to pick a
different training image, so the two methods' panels are not directly
comparable. This script fixes the anchor instead: for a given TRAINING image,
how close does each method's best generation get? Same anchor, both methods,
so the comparison is controlled.

Search is two-stage, as in memorization_nn.py: VGG-16 fc2 shortlist, then
LPIPS on the candidates only. Images are held as uint8 to keep large training
sets in RAM.

Usage
-----
  python nn_train_anchored.py \
      --latents /ssd1/dataset/celeba_hq/celeba_hq_latents.pt \
      --subset_size 2500 \
      --gen fm:results/celeba_hq_n2500/fm/eval_samples_dopri5_nfe064 \
            async:results/celeba_hq_n2500/async/eval_samples_dopri5_nfe064 \
      --out_dir results/memorization/celeba_hq
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from hard_clock_flow_matching.figures.memorization_nn import (VGGEmbed, build_vae, decode, load_train_latents,
                             load_generated)


def to_u8(x_pm1):
    """[-1,1] float NCHW -> uint8 NCHW (4x less RAM)."""
    return ((x_pm1.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)


def from_u8(x_u8):
    return x_u8.float() / 127.5 - 1.0


@torch.no_grad()
def embed_u8(model, imgs_u8, device, batch=64):
    out = []
    for i in range(0, imgs_u8.shape[0], batch):
        out.append(model(from_u8(imgs_u8[i:i + batch]).to(device)).cpu())
    return torch.cat(out)


@torch.no_grad()
def nn_min(anchor_u8, pool_u8, cand_idx, device, lpips_net, batch=16):
    """For each anchor row, min LPIPS over its candidate pool entries."""
    n, k = cand_idx.shape
    best_d = torch.full((n,), float("inf"))
    best_j = torch.zeros(n, dtype=torch.long)
    for i in range(0, n, batch):
        a = from_u8(anchor_u8[i:i + batch]).to(device)
        c = cand_idx[i:i + batch]
        bd = torch.full((a.shape[0],), float("inf"), device=device)
        bj = torch.zeros(a.shape[0], dtype=torch.long, device=device)
        for kk in range(k):
            p = from_u8(pool_u8[c[:, kk]]).to(device)
            d = lpips_net(a, p).flatten()
            upd = d < bd
            bd = torch.where(upd, d, bd)
            bj = torch.where(upd, c[:, kk].to(device), bj)
        best_d[i:i + batch] = bd.cpu()
        best_j[i:i + batch] = bj.cpu()
    return best_d, best_j


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--latents", required=True)
    ap.add_argument("--subset_size", type=int, required=True)
    ap.add_argument("--gen", nargs="+", required=True, help="algo:sample_dir")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--subset_seed", type=int, default=42)
    ap.add_argument("--n_gen", type=int, default=5000)
    ap.add_argument("--topk", type=int, default=16)
    ap.add_argument("--n_show", type=int, default=8)
    ap.add_argument("--skip_top", type=int, default=0,
                    help="skip this many closest anchors; use it to avoid showing "
                         "the same training images that panel (a) already uses")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    dev = args.device
    import lpips
    lpips_net = lpips.LPIPS(net="alex").to(dev).eval()
    vgg = VGGEmbed(dev)

    # ---- training subset: identical indices to training ----
    z, idx, _sf = load_train_latents(args.latents, args.subset_size, args.subset_seed)
    vae = build_vae(dev)
    timgs = to_u8(decode(vae, z, dev))
    temb = embed_u8(vgg, timgs, dev)
    print(f"[train] {timgs.shape[0]} images (subset_size={args.subset_size}, "
          f"seed={args.subset_seed})")

    algos, pools, dists, matches = [], {}, {}, {}
    for spec in args.gen:
        algo, sdir = spec.split(":", 1)
        gen, _files = load_generated(sdir, args.n_gen)
        pools[algo] = to_u8(gen)
        gemb = embed_u8(vgg, pools[algo], dev)
        algos.append(algo)
        print(f"[gen:{algo}] {pools[algo].shape[0]} images")

        # stage 1: shortlist generated candidates for every training image
        ge = gemb.to(dev)
        cands = []
        for i in range(0, temb.shape[0], 256):
            d = torch.cdist(temb[i:i + 256].to(dev), ge)
            cands.append(d.topk(min(args.topk, ge.shape[0]),
                                largest=False).indices.cpu())
        cand_idx = torch.cat(cands)

        # stage 2: LPIPS
        dd, jj = nn_min(timgs, pools[algo], cand_idx, dev, lpips_net)
        dists[algo], matches[algo] = dd, jj
        print(f"[{algo}] median LPIPS(train -> nearest gen) = {dd.median():.4f}  "
              f"frac<0.1 = {(dd < 0.1).float().mean():.3f}")

    # ---- anchors: training images the FIRST algo reproduces most closely ----
    # Panel (a) is anchored on generations and, for base FM, surfaces exactly
    # these same training images. --skip_top steps past the ones (a) shows so
    # the two panels display different examples.
    key = algos[0]
    order = dists[key].argsort()[args.skip_top:args.skip_top + args.n_show]
    strip = [timgs[order]] + [pools[a][matches[a][order]] for a in algos]
    stack = torch.cat([torch.cat(list(row.permute(0, 2, 3, 1)), dim=1)
                       for row in strip], dim=0)          # rows stacked
    Image.fromarray(stack.numpy()).save(out / f"trainanchor_N{args.subset_size}.png")

    meta = dict(subset_size=args.subset_size, algos=algos, n_show=args.n_show,
                anchor_order=order.tolist(),
                stats={a: dict(median=float(dists[a].median()),
                               frac_below_0p1=float((dists[a] < 0.1).float().mean()),
                               frac_below_0p2=float((dists[a] < 0.2).float().mean()),
                               dist=dists[a].tolist())
                       for a in algos})
    with open(out / f"trainanchor_N{args.subset_size}.json", "w") as f:
        json.dump(meta, f)
    print(f"[done] {out / f'trainanchor_N{args.subset_size}.png'}  "
          f"(row order: train, {', '.join(algos)})")


if __name__ == "__main__":
    main()
