#!/usr/bin/env python3
"""
Supplement H.4 -- extended train-anchored nearest-neighbour grid.

The main text shows, for a handful of training images, only the single closest
generation from each method. A reviewer can dismiss one lookalike as chance.
This grid answers that by (i) using training anchors the main text did NOT show,
and (ii) showing each method's top-3 nearest generations rather than just the
top-1. If base FM's top-3 are all near-replicas of an anchor while ours' top-3
are not, the replication is systematic, not a single coincidence.

Layout (one row per anchor):

    [ training image | FM #1 #2 #3 | Ours #1 #2 #3 ]

Anchors are ranked, as in the main figure, by how closely the FIRST method
(base FM) reproduces them. --skip_top steps past every anchor the main text
already used, so there is no overlap.

Search is the same two-stage pipeline as nn_train_anchored.py (VGG-16 fc2
shortlist, LPIPS rerank), and every heavy helper is imported from the existing
modules -- nothing is recomputed differently from the main run.

Usage
-----
  python nn_train_anchored_topk.py \
      --latents /ssd1/dataset/celeba_hq/celeba_hq_latents.pt \
      --subset_size 2500 \
      --gen fm:results/celeba_hq_n2500/fm/eval_samples_step0110000 \
            async:results/celeba_hq_n2500/async/eval_samples_step0060000 \
      --out_dir results/memorization/celeba_hq \
      --skip_top 12 --n_show 16 --topn 3
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from hard_clock_flow_matching.figures.memorization_nn import (VGGEmbed, build_vae, decode, load_generated,
                             load_train_latents)
from hard_clock_flow_matching.figures.nn_train_anchored import to_u8, from_u8, embed_u8


@torch.no_grad()
def nn_topn(anchor_u8, pool_u8, cand_idx, device, lpips_net, topn, batch=16):
    """For each anchor row, the `topn` pool entries with smallest LPIPS.

    Returns (dist[n, topn], idx[n, topn]) sorted nearest-first. Only the
    shortlisted candidates in cand_idx are scored, exactly as in the top-1
    search; we just keep the best `topn` instead of the best one.
    """
    n, k = cand_idx.shape
    topn = min(topn, k)
    out_d = torch.full((n, topn), float("inf"))
    out_j = torch.zeros((n, topn), dtype=torch.long)
    for i in range(0, n, batch):
        a = from_u8(anchor_u8[i:i + batch]).to(device)
        c = cand_idx[i:i + batch]                     # [b, k]
        b = a.shape[0]
        dmat = torch.full((b, k), float("inf"), device=device)
        for kk in range(k):
            p = from_u8(pool_u8[c[:, kk]]).to(device)
            dmat[:, kk] = lpips_net(a, p).flatten()
        best = dmat.topk(topn, largest=False, dim=1)  # nearest-first
        out_d[i:i + b] = best.values.cpu()
        # map column positions back to pool indices
        out_j[i:i + b] = torch.gather(c, 1, best.indices.cpu())
    return out_d, out_j


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--latents", required=True)
    ap.add_argument("--subset_size", type=int, required=True)
    ap.add_argument("--gen", nargs="+", required=True, help="algo:sample_dir")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--subset_seed", type=int, default=42)
    ap.add_argument("--n_gen", type=int, default=5000)
    ap.add_argument("--topk", type=int, default=32,
                    help="stage-1 shortlist; must be >= topn")
    ap.add_argument("--topn", type=int, default=3, help="neighbours shown per method")
    ap.add_argument("--n_show", type=int, default=16, help="anchors (rows) to show")
    ap.add_argument("--skip_top", type=int, default=12,
                    help="skip this many closest anchors; set past everything the "
                         "main-text panels (a) and (b) already used")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)

    import lpips
    lpips_net = lpips.LPIPS(net="alex").to(dev).eval()
    vgg = VGGEmbed(dev)

    # ---- training subset, identical indices to training ----
    z, _idx, _sf = load_train_latents(args.latents, args.subset_size, args.subset_seed)
    vae = build_vae(dev)
    timgs = to_u8(decode(vae, z, dev))
    temb = embed_u8(vgg, timgs, dev)
    print(f"[train] {timgs.shape[0]} images", flush=True)

    algos, pools, topd, topj = [], {}, {}, {}
    for spec in args.gen:
        algo, sdir = spec.split(":", 1)
        gen, _files = load_generated(sdir, args.n_gen)
        pools[algo] = to_u8(gen)
        gemb = embed_u8(vgg, pools[algo], dev)
        algos.append(algo)

        # stage 1: shortlist generated candidates for every training image
        ge = gemb.to(dev)
        cands = []
        for i in range(0, temb.shape[0], 256):
            d = torch.cdist(temb[i:i + 256].to(dev), ge)
            cands.append(d.topk(min(args.topk, ge.shape[0]),
                                largest=False).indices.cpu())
        cand_idx = torch.cat(cands)

        # stage 2: LPIPS, keep top-n nearest generations per anchor
        dd, jj = nn_topn(timgs, pools[algo], cand_idx, dev, lpips_net, args.topn)
        topd[algo], topj[algo] = dd, jj
        print(f"[{algo}] median top-1 LPIPS(train -> nearest gen) = "
              f"{dd[:, 0].median():.4f}", flush=True)

    # ---- anchors: training images base FM reproduces most closely, past the
    #      ones the main text already used (--skip_top). Single block. ----
    key = algos[0]
    order = topd[key][:, 0].argsort()[args.skip_top:args.skip_top + args.n_show]

    def row_imgs(a_idx):
        cells = [timgs[a_idx]]
        for algo in algos:
            for r in range(args.topn):
                cells.append(pools[algo][topj[algo][a_idx, r]])
        return torch.cat([c.permute(1, 2, 0) for c in cells], dim=1)  # H, W*ncol, C

    ncol = 1 + len(algos) * args.topn
    grid = torch.cat([row_imgs(int(a)) for a in order], dim=0)
    out_png = out / f"trainanchor_topk_N{args.subset_size}.png"
    Image.fromarray(grid.numpy()).save(out_png)

    meta = dict(subset_size=args.subset_size, algos=algos, topn=args.topn,
                skip_top=args.skip_top, n_show=args.n_show,
                anchor_order=order.tolist(),
                dist={a: topd[a][order].tolist() for a in algos})
    (out / f"trainanchor_topk_N{args.subset_size}.json").write_text(json.dumps(meta))
    print(f"[done] {out_png}  ({len(order)} rows x {ncol} cols: "
          f"train, {', '.join(f'{a} x{args.topn}' for a in algos)})")
    print(f"       anchors ranked by {key}, skipped top {args.skip_top}")


if __name__ == "__main__":
    main()
