#!/usr/bin/env python3
"""
I.1 -- random-sample grids, sampled fresh from checkpoints.

Loads one or more checkpoints, draws the FIRST rows*cols latents under a fixed
seed (no cherry-picking), integrates them with the same dopri5 solver sample.py
uses, decodes through the SD-VAE, and tiles them into a grid. One grid PNG per
checkpoint; several checkpoints can be laid out as labelled columns of grids in
a single figure (e.g. six limited datasets on one sheet).

Because the seed and the solver match sample.py, these are exactly the kind of
images the FID/recall numbers were computed on -- just the first few, in grid
form, rather than a curated selection.

Usage (six limited datasets on one sheet, Ours only)
----------------------------------------------------
  python fig_random_samples.py \
      --panel "FFHQ 5k:results/ffhq_n5000/async/checkpoints/ckpt_step0090000.pt" \
      --panel "CelebA-HQ 5k:results/celeba_hq_n5000/async/checkpoints/ckpt_step0100000.pt" \
      --panel "LSUN 5k:results/lsun_church_n5000/async/checkpoints/ckpt_step0080000.pt" \
      --panel "AFHQ-Cat:results/afhq_cat/async/checkpoints/ckpt_step0100000.pt" \
      --panel "AFHQ-Dog:results/afhq_dog/fg_hard_clock/checkpoints/ckpt_step0100000.pt" \
      --panel "AFHQ-Wild:results/afhq_wild/fg_hard_clock/checkpoints/ckpt_step0080000.pt" \
      --rows 8 --cols 4 --seed 0 \
      --out_dir Figures --name fig_samples_limited

Each --panel is "Label:checkpoint_path". Grids are placed side by side with the
label above each. For a single dataset just pass one --panel.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from diffusers.models import AutoencoderKL

# reuse sample.py wholesale: same loader, same solver, same decode convention
from hard_clock_flow_matching.sample import (NeuralODEWrapper, dopri5_sample, euler_sample, heun_sample,
                    load_state_and_args)
from vanila_lfm.models import create_network

matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Liberation Serif", "Times New Roman", "Nimbus Roman", "DejaVu Serif"],
    "font.size": 9,
})


@torch.no_grad()
def sample_grid(ckpt, n, cli, device, vae_cache):
    """Return n decoded images [n,H,W,3] in [0,1], the first n under the seed."""
    state_dict, ns = load_state_and_args(ckpt, cli, is_main=True)
    # normalise happens inside load_state_and_args already
    model = create_network(ns).to(device).eval()
    model.load_state_dict(state_dict, strict=cli.strict_load)
    wrapper = NeuralODEWrapper(model, y=None).to(device)

    vae_id = getattr(ns, "vae_id", None) or cli.vae_id
    scale = getattr(ns, "scale_factor", None) or cli.scale_factor
    if vae_id not in vae_cache:
        vae_cache[vae_id] = AutoencoderKL.from_pretrained(vae_id).eval() \
            .requires_grad_(False).to(device)
    vae = vae_cache[vae_id]

    latent_shape = (ns.num_in_channels, ns.image_size // ns.f, ns.image_size // ns.f)
    torch.manual_seed(cli.seed)                      # rank 0, first n latents
    imgs = []
    for i in range(0, n, cli.batch_size):
        bs = min(cli.batch_size, n - i)
        z0 = torch.randn(bs, *latent_shape, device=device, dtype=torch.float32)
        if cli.method == "dopri5":
            z = dopri5_sample(wrapper, z0, atol=cli.atol, rtol=cli.rtol)
        elif cli.method == "euler":
            z = euler_sample(wrapper, z0, num_steps=cli.nfe)
        else:
            z = heun_sample(wrapper, z0, num_steps=cli.nfe)
        dec = vae.decode((z / scale).float()).sample
        dec = ((dec + 1) / 2).clamp(0, 1).cpu().permute(0, 2, 3, 1).numpy()
        imgs.append(dec)
    del model, wrapper, state_dict
    torch.cuda.empty_cache()
    return np.concatenate(imgs, 0)[:n]


def tile(imgs, rows, cols):
    """imgs [n,H,W,3] -> single [rows*H, cols*W, 3] mosaic."""
    n, H, W, _ = imgs.shape
    canvas = np.ones((rows * H, cols * W, 3), np.float32)
    for k in range(min(n, rows * cols)):
        r, c = divmod(k, cols)
        canvas[r*H:(r+1)*H, c*W:(c+1)*W] = imgs[k]
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", action="append", required=True,
                    help='"Label:checkpoint_path", repeatable')
    ap.add_argument("--rows", type=int, default=8)
    ap.add_argument("--cols", type=int, default=4)
    ap.add_argument("--out_dir", default="Figures")
    ap.add_argument("--name", default="fig_samples")
    ap.add_argument("--width", type=float, default=7.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--method", default="dopri5", choices=["dopri5", "euler", "heun"])
    ap.add_argument("--nfe", type=int, default=64)
    ap.add_argument("--atol", type=float, default=1e-5)
    ap.add_argument("--rtol", type=float, default=1e-5)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    # architecture fallbacks (ignored when the ckpt carries "args")
    ap.add_argument("--model_type", default="DiT-L/2")
    ap.add_argument("--image_size", type=int, default=256)
    ap.add_argument("--f", type=int, default=8)
    ap.add_argument("--num_in_channels", type=int, default=4)
    ap.add_argument("--num_out_channels", type=int, default=4)
    ap.add_argument("--vae_id", default="stabilityai/sd-vae-ft-mse")
    ap.add_argument("--scale_factor", type=float, default=0.18215)
    ap.add_argument("--strict_load", action="store_true", default=True)
    ap.add_argument("--no_strict_load", dest="strict_load", action="store_false")
    args = ap.parse_args()

    device = torch.device(args.device)
    n = args.rows * args.cols
    panels = []
    for spec in args.panel:
        label, ckpt = spec.split(":", 1)
        print(f"[panel] {label}  <-  {ckpt}", flush=True)
        imgs = sample_grid(ckpt, n, args, device, vae_cache={})
        panels.append((label, tile(imgs, args.rows, args.cols)))

    # lay panels left-to-right, label above each
    npan = len(panels)
    gap = 0.04
    fig_w = args.width
    panel_w = (1.0 - gap * (npan - 1)) / npan
    # aspect: each mosaic is rows:cols in cells -> height fraction from panel_w
    mosaic_ar = args.rows / args.cols
    fig_h = fig_w * panel_w * mosaic_ar + 0.28
    fig = plt.figure(figsize=(fig_w, fig_h))
    for i, (label, mosaic) in enumerate(panels):
        left = i * (panel_w + gap)
        ax = fig.add_axes([left, 0.0, panel_w, (fig_h - 0.28) / fig_h])
        ax.imshow(mosaic); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_linewidth(0.5)
        ax.set_title(label, fontsize=9.5, fontweight="bold", pad=3)

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{args.name}.{ext}", dpi=300,
                    bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"[done] {out / (args.name + '.pdf')}  "
          f"({npan} panels x {args.rows}x{args.cols})")


if __name__ == "__main__":
    main()
