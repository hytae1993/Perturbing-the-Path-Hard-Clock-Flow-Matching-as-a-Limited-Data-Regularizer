#!/usr/bin/env python3
"""
I.2 -- matched-noise comparison.

Each row starts from the SAME latent x_1 (drawn under a fixed seed) and shows,
side by side, the final image Base FM and Ours produce from it. Because
sample.py integrates both models with the same solver and the same seeded
randn, feeding the same x_1 into both checkpoints makes the two columns a
controlled, per-noise comparison rather than two unrelated sample sets.

    row = [ noise x_1 | Base FM(x_1) | Ours(x_1) ]

The noise column is the latent x_1 itself, shown as a raw RGB visualisation of
its first three channels -- NOT decoded through the VAE. It is only there to
label the shared starting point of each row; decoding Gaussian latents would
add a meaningless smooth blob.

Both models are sampled to their FINAL image (full dopri5 integration), not an
intermediate step.

Usage
-----
  python fig_matched_noise.py \
      --fm    results/celeba_hq_n5000/fm/checkpoints/ckpt_step0070000.pt \
      --ours  results/celeba_hq_n5000/async/checkpoints/ckpt_step0100000.pt \
      --n_rows 10 --seed 0 \
      --out_dir Figures --name fig_matched_celeba5k
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from diffusers.models import AutoencoderKL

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


def load_model(ckpt, cli, device):
    state_dict, ns = load_state_and_args(ckpt, cli, is_main=True)
    model = create_network(ns).to(device).eval()
    model.load_state_dict(state_dict, strict=cli.strict_load)
    wrapper = NeuralODEWrapper(model, y=None).to(device)
    vae_id = getattr(ns, "vae_id", None) or cli.vae_id
    scale = getattr(ns, "scale_factor", None) or cli.scale_factor
    del state_dict
    return wrapper, ns, vae_id, scale


@torch.no_grad()
def integrate(wrapper, z0, cli):
    if cli.method == "dopri5":
        return dopri5_sample(wrapper, z0, atol=cli.atol, rtol=cli.rtol)
    if cli.method == "euler":
        return euler_sample(wrapper, z0, num_steps=cli.nfe)
    return heun_sample(wrapper, z0, num_steps=cli.nfe)


@torch.no_grad()
def decode(vae, z, scale):
    dec = vae.decode((z / scale).float()).sample
    return ((dec + 1) / 2).clamp(0, 1).cpu().permute(0, 2, 3, 1).numpy()


def noise_rgb(z0):
    """First 3 latent channels -> per-image normalised RGB, just as a marker."""
    x = z0[:, :3].cpu().numpy()                      # [n,3,h,w]
    x = np.transpose(x, (0, 2, 3, 1))
    lo = x.reshape(x.shape[0], -1, 3).min(1)[:, None, None, :]
    hi = x.reshape(x.shape[0], -1, 3).max(1)[:, None, None, :]
    return np.clip((x - lo) / (hi - lo + 1e-8), 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fm", required=True, help="Base FM checkpoint")
    ap.add_argument("--ours", required=True, help="Ours (async) checkpoint")
    ap.add_argument("--n_rows", type=int, default=10)
    ap.add_argument("--out_dir", default="Figures")
    ap.add_argument("--name", default="fig_matched_noise")
    ap.add_argument("--width", type=float, default=3.3, help="1-col by default")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--show_noise", action="store_true", default=True,
                    help="include the raw x_1 column")
    ap.add_argument("--no_noise", dest="show_noise", action="store_false")
    ap.add_argument("--method", default="dopri5", choices=["dopri5", "euler", "heun"])
    ap.add_argument("--nfe", type=int, default=64)
    ap.add_argument("--atol", type=float, default=1e-5)
    ap.add_argument("--rtol", type=float, default=1e-5)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--device", default="cuda")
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
    n = args.n_rows

    # shared VAE
    vae = None

    # --- draw the SAME x_1 for both models ---
    fm_w, fm_ns, fm_vae_id, fm_scale = load_model(args.fm, args, device)
    latent_shape = (fm_ns.num_in_channels,
                    fm_ns.image_size // fm_ns.f, fm_ns.image_size // fm_ns.f)
    torch.manual_seed(args.seed)
    z0 = torch.randn(n, *latent_shape, device=device, dtype=torch.float32)

    vae = AutoencoderKL.from_pretrained(fm_vae_id).eval().requires_grad_(False).to(device)

    # Base FM column
    fm_imgs = []
    for i in range(0, n, args.batch_size):
        z = integrate(fm_w, z0[i:i + args.batch_size], args)
        fm_imgs.append(decode(vae, z, fm_scale))
    fm_imgs = np.concatenate(fm_imgs, 0)
    del fm_w; torch.cuda.empty_cache()

    # Ours column, SAME z0
    ours_w, _ns, _vid, ours_scale = load_model(args.ours, args, device)
    ours_imgs = []
    for i in range(0, n, args.batch_size):
        z = integrate(ours_w, z0[i:i + args.batch_size], args)
        ours_imgs.append(decode(vae, z, ours_scale))
    ours_imgs = np.concatenate(ours_imgs, 0)
    del ours_w; torch.cuda.empty_cache()

    noise_imgs = noise_rgb(z0) if args.show_noise else None

    # --- layout: n rows, [noise?|Base|Ours] ---
    cols = [("Noise", noise_imgs)] if args.show_noise else []
    cols += [("Base FM", fm_imgs), ("Ours", ours_imgs)]
    ncol = len(cols)

    cell = args.width / ncol
    header = 0.24
    fig_h = cell * n + header
    fig = plt.figure(figsize=(args.width, fig_h))
    gs = fig.add_gridspec(n, ncol, wspace=0.04, hspace=0.04,
                          left=0.005, right=0.995,
                          top=1 - header / fig_h, bottom=0.005)
    for c, (label, imgs) in enumerate(cols):
        for r in range(n):
            ax = fig.add_subplot(gs[r, c])
            ax.imshow(imgs[r]); ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_linewidth(0.4)
            if r == 0:
                style = "italic" if label == "Ours" else "normal"
                ax.set_title(label, fontsize=9, fontweight="bold", pad=3,
                             fontstyle=style)

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{args.name}.{ext}", dpi=300,
                    bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"[done] {out / (args.name + '.pdf')}  ({n} rows x {ncol} cols)")


if __name__ == "__main__":
    main()
