#!/usr/bin/env python3
"""
Supplement, generation-anchored grid.

For each method, take the generations that lie CLOSEST to the training set --
the most replica-like ones -- and show, per generation, the training images it
sits nearest to. If base FM's most-replica-like generations each reproduce
recognisable training faces while ours' do not, replication is systematic.

Layout: one block per method, stacked, split by a white gap. Within a block,
one row per generation:

    Base FM
      gen_1 | train_1 ... train_6
      ...                            (n_gen_show rows)
    ---- white gap ----
    Ours
      gen_1 | train_1 ... train_6
      ...

Generations are ranked by their nearest-training LPIPS distance (smallest =
most replica-like); --skip steps past the very closest ones if the main text
already shows them. Two-stage search (VGG-16 fc2 shortlist, LPIPS rerank), all
heavy helpers imported from memorization_nn.py. Writes PNG and labelled figure
in one pass.

Usage
-----
  python nn_gen_anchored.py \
      --latents /ssd1/dataset/celeba_hq/celeba_hq_latents.pt \
      --subset_size 2500 \
      --gen fm:results/celeba_hq_n2500/fm/eval_samples_step0110000 \
            async:results/celeba_hq_n2500/async/eval_samples_step0060000 \
      --out_dir Figures --name fig_nn_gen_supp \
      --n_train 6 --n_gen_show 8 --skip 0 --width 7.0
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from hard_clock_flow_matching.figures.memorization_nn import (VGGEmbed, build_vae, decode, embed_all,
                             find_vgg_candidates, load_generated,
                             load_train_latents)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Liberation Serif", "Times New Roman", "Nimbus Roman", "DejaVu Serif"],
    "font.size": 9, "pdf.fonttype": 42, "ps.fonttype": 42,
})
C_FM, C_AS = "#5a5a5a", "#1a4a7a"
NAME = {"fm": "Base FM", "async": "Ours"}
COL = {"fm": C_FM, "async": C_AS}


@torch.no_grad()
def nearest_train(gen_u8, train_u8, cand_idx, device, lpips_net, n_keep, batch=16):
    """For each generated row, the n_keep nearest training images by LPIPS."""
    n, k = cand_idx.shape
    n_keep = min(n_keep, k)
    out_d = torch.full((n, n_keep), float("inf"))
    out_j = torch.zeros((n, n_keep), dtype=torch.long)
    for i in range(0, n, batch):
        a = (gen_u8[i:i + batch].float() / 127.5 - 1).to(device)
        c = cand_idx[i:i + batch]
        b = a.shape[0]
        dmat = torch.full((b, k), float("inf"), device=device)
        for kk in range(k):
            p = (train_u8[c[:, kk]].float() / 127.5 - 1).to(device)
            dmat[:, kk] = lpips_net(a, p).flatten()
        best = dmat.topk(n_keep, largest=False, dim=1)
        out_d[i:i + b] = best.values.cpu()
        out_j[i:i + b] = torch.gather(c, 1, best.indices.cpu())
    return out_d, out_j


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--latents", required=True)
    ap.add_argument("--subset_size", type=int, required=True)
    ap.add_argument("--gen", nargs="+", required=True, help="algo:sample_dir")
    ap.add_argument("--out_dir", default="Figures")
    ap.add_argument("--name", default="fig_nn_gen_supp")
    ap.add_argument("--subset_seed", type=int, default=42)
    ap.add_argument("--n_gen", type=int, default=5000)
    ap.add_argument("--n_train", type=int, default=6, help="training images per row")
    ap.add_argument("--n_gen_show", type=int, default=8, help="generations per method")
    ap.add_argument("--skip", type=int, default=0,
                    help="skip this many most-replica-like generations per method "
                         "(use to avoid ones the main text already shows)")
    ap.add_argument("--topk", type=int, default=32, help="stage-1 shortlist (>= n_train)")
    ap.add_argument("--width", type=float, default=7.0)
    ap.add_argument("--group_gap", type=float, default=0.5,
                    help="gap between the generation column and the training block")
    ap.add_argument("--inner_gap", type=float, default=0.05)
    ap.add_argument("--block_gap", type=float, default=0.6,
                    help="vertical white gap between the two method blocks")
    ap.add_argument("--label_gap", type=float, default=0.15,
                    help="horizontal distance from the method-label center to "
                         "the left edge of the generated-image column, in cell units")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    dev = torch.device(args.device)
    import lpips
    lpips_net = lpips.LPIPS(net="alex").to(dev).eval()
    vgg = VGGEmbed(dev)

    # training pool (uint8 to save RAM)
    z, _idx, _sf = load_train_latents(args.latents, args.subset_size, args.subset_seed)
    vae = build_vae(dev)
    train_f = decode(vae, z, dev)
    train_u8 = ((train_f.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
    train_emb = embed_all(vgg, train_f, dev)
    print(f"[train] {train_u8.shape[0]} images", flush=True)

    # per method: pick the n_gen_show most-replica-like generations
    blocks = []          # (algo, [(gen_u8, [train_u8 x n_train]) x n_gen_show])
    for spec in args.gen:
        algo, sdir = spec.split(":", 1)
        gen_f, _files = load_generated(sdir, args.n_gen)
        gen_u8 = ((gen_f.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
        gen_emb = embed_all(vgg, gen_f, dev)

        cand = find_vgg_candidates(gen_emb, train_emb, dev, topk=args.topk)
        dist, jj = nearest_train(gen_u8, train_u8, cand, dev, lpips_net, args.n_train)

        order = dist[:, 0].argsort()[args.skip:args.skip + args.n_gen_show]
        rows = [(gen_u8[int(gi)], [train_u8[int(j)] for j in jj[int(gi)]])
                for gi in order]
        blocks.append((algo, rows))
        print(f"[{algo}] {len(rows)} generations shown; nearest-train LPIPS "
              f"{dist[order[0], 0]:.4f} .. {dist[order[-1], 0]:.4f}", flush=True)

    # ---- layout ----
    ncol = 1 + args.n_train
    xs, x = [], 0.0
    xs.append(x); x += 1 + args.group_gap          # gen | gap | training block
    for _ in range(args.n_train):
        xs.append(x); x += 1 + args.inner_gap
    total_w = xs[-1] + 1

    # rows across both blocks, with a block gap between them
    row_specs = []     # (algo, gen_u8, [train], y)
    ys, yy = [], 0.0
    for b, (algo, rows) in enumerate(blocks):
        if b > 0:
            yy += args.block_gap
        for (gen_u8, trs) in rows:
            row_specs.append((algo, gen_u8, trs, yy)); yy += 1 + args.inner_gap
    total_h = yy - args.inner_gap

    left_lab = 1.3
    total_w += left_lab
    xs = [left_lab + v for v in xs]

    scale = args.width / total_w
    header = 0.30
    fig_h = total_h * scale + header
    fig = plt.figure(figsize=(args.width, fig_h))

    def rect(xc, yc):
        return [xc * scale / args.width,
                1 - header / fig_h - (yc + 1) * scale / fig_h,
                scale / args.width, scale / fig_h]

    def show(xc, yc, img_u8):
        ax = fig.add_axes(rect(xc, yc))
        ax.imshow(img_u8.permute(1, 2, 0).numpy())
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)

    for (algo, gen_u8, trs, y) in row_specs:
        show(xs[0], y, gen_u8)
        for t, tim in enumerate(trs):
            show(xs[1 + t], y, tim)

    # per-block left label, centred on the block's rows
    for b, (algo, rows) in enumerate(blocks):
        yvals = [y for (a, _, _, y) in row_specs if a == algo]
        yc = (min(yvals) + max(yvals) + 1) / 2
        label_x = (xs[0] - args.label_gap) * scale / args.width
        fig.text(label_x, 1 - header / fig_h - yc * scale / fig_h,
                 NAME.get(algo, algo), ha="center", va="center", fontsize=10,
                 fontweight="bold", color=COL.get(algo, "#000"),
                 fontstyle="normal" if algo == "fm" else "italic", rotation=90)

    # headers
    top_y = 1 - (header / fig_h) * 0.35
    fig.text((xs[0] + 0.5) * scale / args.width, top_y, "Generated",
             ha="center", va="center", fontsize=9.5, fontweight="bold")
    xt0 = xs[1] * scale / args.width
    xt1 = (xs[-1] + 1) * scale / args.width
    fig.text((xt0 + xt1) / 2, top_y,
             f"Nearest training images (top-{args.n_train})",
             ha="center", va="center", fontsize=9.5, fontweight="bold")

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{args.name}.{ext}", dpi=300,
                    bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    total_rows = len(row_specs)
    print(f"[done] {out / (args.name + '.pdf')}  "
          f"({len(blocks)} blocks, {total_rows} rows x {ncol} cols)")


if __name__ == "__main__":
    main()
