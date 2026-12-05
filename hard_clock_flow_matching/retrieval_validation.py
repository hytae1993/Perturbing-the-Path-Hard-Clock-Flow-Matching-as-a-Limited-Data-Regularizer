#!/usr/bin/env python3
"""
H.1 -- retrieval protocol validation.

The memorization search is two-stage: a VGG-16 fc2 shortlist of size `topk`,
then LPIPS reranking over just those candidates. A shortlist can only miss the
true LPIPS nearest neighbour if that neighbour fell outside the top-`topk` VGG
candidates. This script checks that enlarging the shortlist (16 -> 32 -> 64 ...)
does not move the reported distances: if the near-replica mass is stable across
shortlist sizes, topk=16 was not throwing the answer away.

It reuses memorization_nn.py wholesale (same decode, same VGG embed, same LPIPS,
same subset indices), so the numbers are directly comparable to the main run.

Usage
-----
  python retrieval_validation.py \
      --latents /ssd1/dataset/celeba_hq/celeba_hq_latents.pt \
      --setting 2500:fm:results/celeba_hq_n2500/fm/eval_samples_dopri5_nfe064 \
      --topks 16 32 64 128 \
      --out_dir results/memorization/celeba_hq

One setting per call (the smallest N, base FM, is the one that matters -- that
is where replicas live). Emits retrieval_validation_N{N}_{algo}.json and a
LaTeX table.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from hard_clock_flow_matching.figures.memorization_nn import (VGGEmbed, build_vae, decode, embed_all,
                             find_vgg_candidates, load_generated,
                             load_train_latents, nn_lpips, parse_setting)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--latents", required=True)
    ap.add_argument("--setting", required=True, help="N:algo:sample_dir")
    ap.add_argument("--topks", type=int, nargs="+", default=[16, 32, 64, 128])
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--subset_seed", type=int, default=42)
    ap.add_argument("--n_gen", type=int, default=5000)
    ap.add_argument("--replica_thr", type=float, default=0.2)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--embed_batch", type=int, default=64)
    ap.add_argument("--cdist_batch", type=int, default=256)
    ap.add_argument("--lpips_batch", type=int, default=32)
    args = ap.parse_args()

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    subset_size, algo, sample_dir = parse_setting(args.setting)

    import lpips
    lpips_net = lpips.LPIPS(net="alex").to(dev).eval()
    vgg = VGGEmbed(dev)

    # ---- decode training subset + generated set once; only topk varies ----
    z, _idx, _sf = load_train_latents(args.latents, subset_size, args.subset_seed)
    vae = build_vae(dev)
    train_imgs = decode(vae, z, dev)
    train_emb = embed_all(vgg, train_imgs, dev, batch=args.embed_batch)
    gen_imgs, _files = load_generated(sample_dir, args.n_gen)
    gen_emb = embed_all(vgg, gen_imgs, dev, batch=args.embed_batch)
    print(f"[setup] train={tuple(train_imgs.shape)} gen={tuple(gen_imgs.shape)}",
          flush=True)

    max_k = min(max(args.topks), train_imgs.shape[0])
    results = {}
    prev = None
    for k in args.topks:
        if k > train_imgs.shape[0]:
            print(f"[skip] topk={k} exceeds train set size {train_imgs.shape[0]}")
            continue
        cand = find_vgg_candidates(gen_emb, train_emb, dev, topk=k,
                                   batch=args.cdist_batch)
        dist, _match = nn_lpips(gen_imgs, train_imgs, cand, dev, lpips_net,
                                batch=args.lpips_batch)
        d = dist.numpy().astype(np.float64)
        mass = 100.0 * float((d < args.replica_thr).mean())
        # how many samples changed their reported NN distance vs the previous,
        # larger-was-not-yet-seen shortlist -- the direct stability signal
        changed = None if prev is None else int((np.abs(d - prev) > 1e-6).sum())
        results[k] = dict(median=float(np.median(d)),
                          mean=float(d.mean()),
                          frac_below_thr=mass,
                          changed_vs_prev=changed,
                          n_gen=int(d.size))
        msg = (f"[topk={k:4d}] median={np.median(d):.4f} "
               f"mass<{args.replica_thr:g}={mass:5.2f}%")
        if changed is not None:
            msg += f"  changed_vs_prev={changed}/{d.size}"
        print(msg, flush=True)
        prev = d

    tag = f"N{subset_size}_{algo}"
    (out / f"retrieval_validation_{tag}.json").write_text(
        json.dumps(dict(setting=args.setting, replica_thr=args.replica_thr,
                        by_topk=results), indent=2))

    # ---- LaTeX ----
    ks = [k for k in args.topks if k in results]
    lines = [r"\begin{tabular}{r" + "r" * 3 + "}", r"\toprule",
             r"shortlist $k$ & median LPIPS & mass $<"
             + f"{args.replica_thr:g}$ (\\%) & changed" + r" \\",
             r"\midrule"]
    for k in ks:
        r = results[k]
        ch = "--" if r["changed_vs_prev"] is None else str(r["changed_vs_prev"])
        lines.append(f"{k} & {r['median']:.4f} & {r['frac_below_thr']:.2f} & {ch} " + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / f"retrieval_validation_{tag}.tex").write_text("\n".join(lines) + "\n")
    print(f"\n[done] {out / f'retrieval_validation_{tag}.json'}")
    print(f"[done] {out / f'retrieval_validation_{tag}.tex'}")


if __name__ == "__main__":
    main()
