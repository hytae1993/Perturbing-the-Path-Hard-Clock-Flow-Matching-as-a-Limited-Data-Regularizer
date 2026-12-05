"""
inverse_solve.py

Solve imaging inverse problems with our latent flow-matching prior, using
either FlowDPS or Latent PnP-Flow. Multi-GPU via accelerate (each rank
handles a shard of the held-out test images).

Both solvers share the denoiser core in inverse_common.py:
    x0_hat(z,t) = z - t*v_theta(t,z)   (clean latent = E[data|z_t])
    x1_hat(z,t) = z + (1-t)*v_theta(t,z)
The flow model is called with no_grad; data consistency backprops only
through the VAE decoder.

Time runs t: 1 -> 0 for BOTH solvers (our convention). PnP-Flow's paper-time
s = 1 - t; we express its schedule/weights in our time tau (= t) directly, so
no reverse-time logic appears anywhere.

Output layout (under --output_dir):
    gt/<idx06>.png            ground-truth (resized/cropped, [0,1])
    meas/<idx06>.png          degraded measurement (naive-adjoint view)
    recon/<idx06>.png         reconstruction          (num_recon == 1)
    recon/<idx06>_k<j>.png    reconstructions         (num_recon  > 1; j=0..K-1)
    metrics_rank<r>.json      per-rank per-image metrics
    metrics.json              merged means (rank 0)
    config.json               run config (rank 0)

Measurement is seeded per image index (identical across methods/priors so any
difference is purely the solver/prior). Reconstruction noise is seeded by
(--seed, idx, k) so the K recons of one image differ -> diversity analysis.

Usage (single GPU):
    python inverse_solve.py --method flowdps --task box_inpaint \\
        --checkpoint results/celeba_hq/async/checkpoints/ckpt_step0469000.pt \\
        --val_dir /ssd1/dataset/celeba_hq/val \\
        --output_dir results/inverse/celeba_hq/async/box_inpaint/flowdps \\
        --num_images 100

Multi-GPU:
    accelerate launch --num_processes 4 --multi_gpu inverse_solve.py ...
"""

import argparse
import datetime
import glob
import json
import os
import sys
import time

import torch
from accelerate import Accelerator
from accelerate.utils import InitProcessGroupKwargs

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hard_clock_flow_matching import inverse_common as C  # noqa: E402


# ─────────────────────────────────────────────────────────────────────────────
# Solvers (operate on batch=1 latent; image is processed one at a time)
# ─────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def solve_flowdps(model, vae, deg, y, latent_shape, scale_factor, schedule,
                  *, dc_steps, dc_lr, eta, grad_normalize, device, generator):
    """Latent FlowDPS (unconditional; CFG removed).

    Per step (t -> t_next, t decreasing 1->0):
        v   = v_theta(t, z)
        z0  = z - t*v ;  z1 = z + (1-t)*v
        z0y = argmin_z mean((A(decode(z)) - y)^2)   (dc_steps RMS-normalized GD)
        z0~ = t*z0y + (1-t)*z0                  (gamma = sigma_t = t)
        z1~ = sqrt(1-eta*(1-t_next))*z1 + sqrt(eta*(1-t_next))*eps
        z   = (1-t_next)*z0~ + t_next*z1~
    Sanity: dc_steps=0 and eta=0 reduce this EXACTLY to Euler ODE sampling
    z <- z + (t_next - t)*v  (pure unconditional generation from noise).
    """
    z = torch.randn(1, *latent_shape, device=device, generator=generator)
    for i in range(len(schedule) - 1):
        t, t_next = schedule[i], schedule[i + 1]
        v = C.velocity(model, t, z)
        z0 = z - t * v
        z1 = z + (1.0 - t) * v

        if dc_steps > 0:
            z0y = C.data_consistency_solve(vae, z0, deg, y, scale_factor,
                                           n_steps=dc_steps, lr=dc_lr,
                                           grad_normalize=grad_normalize)
        else:
            z0y = z0
        z0t = t * z0y + (1.0 - t) * z0  # gamma = sigma_t = t

        noise_level = eta * (1.0 - t_next)
        if noise_level > 0.0:
            eps = torch.randn(z1.shape, device=device, generator=generator)
            z1t = (1.0 - noise_level) ** 0.5 * z1 + noise_level ** 0.5 * eps
        else:
            z1t = z1
        z = (1.0 - t_next) * z0t + t_next * z1t
    return C.decode(vae, z, scale_factor)


@torch.no_grad()
def solve_pnpflow(model, vae, deg, y, latent_shape, scale_factor, schedule,
                  *, alpha, pnp_lr, n_avg, grad_normalize, device, generator):
    """Latent PnP-Flow (our latent adaptation), in our time tau (1 -> 0).

    Per step (tau decreasing 1->0, gamma = tau^alpha):
        g     = grad_z F(z),  F = 0.5*mean((A(decode(z))-y)^2)
                (if grad_normalize: g <- g / RMS(g), so pnp_lr is the latent-space
                 RMS step size, decoupled from the decoder-Jacobian scale)
        z'    = z - pnp_lr*gamma * g
        z~    = (1-tau)*z' + tau*eps,  eps~N(0,I)  (reproject onto path)
        z     = z~ - tau*v_theta(tau, z~)          (denoiser = E[data|z~])
    (z~ and the denoise are averaged over n_avg noise draws; PnP-Flow Remark 3.)
    """
    z = torch.randn(1, *latent_shape, device=device, generator=generator)
    n_steps = len(schedule) - 1
    for i in range(n_steps):
        tau = schedule[i]
        gamma = tau ** alpha

        g, _ = C.fidelity_grad(vae, z, deg, y, scale_factor)
        if grad_normalize:
            g = g / (g.pow(2).mean().sqrt() + 1e-8)  # unit-RMS direction
        z_grad = z - pnp_lr * gamma * g

        acc = None
        for _ in range(n_avg):
            eps = torch.randn(z.shape, device=device, generator=generator)
            z_tilde = (1.0 - tau) * z_grad + tau * eps
            den = z_tilde - tau * C.velocity(model, tau, z_tilde)
            acc = den if acc is None else acc + den
        z = acc / float(n_avg)
    return C.decode(vae, z, scale_factor)


# ─────────────────────────────────────────────────────────────────────────────
# Test-image discovery (held-out val: /ssd1/dataset/celeba_hq/val/{female,male})
# ─────────────────────────────────────────────────────────────────────────────
IMG_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")


def list_val_images(val_dir):
    """Full sorted list of held-out images. Absolute index = stable identity,
    so disjoint [start_index, start_index+num) windows (val-tune vs test) never
    overlap and filenames/seeds map to the same physical image across configs.
    """
    paths = sorted(
        p for p in glob.glob(os.path.join(val_dir, "**", "*"), recursive=True)
        if os.path.isfile(p) and p.lower().endswith(IMG_EXTS)
    )
    if not paths:
        raise RuntimeError(f"No images under {val_dir}")
    return paths


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--method", required=True, choices=["flowdps", "pnpflow"])
    p.add_argument("--task", required=True,
                   choices=["box_inpaint", "random_inpaint", "sr_avgpool",
                            "sr_bicubic", "deblur_gauss", "deblur_motion",
                            "colorization"])
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--val_dir", default="/ssd1/dataset/celeba_hq/val")
    p.add_argument("--num_images", type=int, default=100)
    p.add_argument("--start_index", type=int, default=0,
                   help="Skip the first start_index images (for disjoint "
                        "val-tune vs test subsets).")
    p.add_argument("--num_recon", type=int, default=1,
                   help="Reconstructions per image (>1 for diversity).")
    # metadata only (recorded in config.json so collect_results can group)
    p.add_argument("--prior_algo", type=str, default="unknown",
                   help="fm | async | nch_random (recorded for aggregation).")
    p.add_argument("--prior_stage", type=str, default="unknown",
                   help="stage1 | reflow (recorded for aggregation).")

    p.add_argument("--image_size", type=int, default=256)
    p.add_argument("--nfe", type=int, default=0,
                   help="ODE steps. 0 -> method default (flowdps=28, pnpflow=100).")
    p.add_argument("--shift", type=float, default=1.0,
                   help="SD3-style timestep shift. 1.0 = none (our default).")
    p.add_argument("--sigma", type=float, default=0.05,
                   help="Measurement noise std (in [-1,1] image domain).")

    # task params
    p.add_argument("--box_size", type=int, default=80)
    p.add_argument("--mask_ratio", type=float, default=0.7)
    p.add_argument("--mask_seed", type=int, default=0)
    p.add_argument("--scale", type=int, default=8)
    p.add_argument("--blur_ksize", type=int, default=61)
    p.add_argument("--blur_sigma", type=float, default=3.0)
    p.add_argument("--motion_angle", type=float, default=45.0)

    # FlowDPS solver hypers
    p.add_argument("--dc_steps", type=int, default=3,
                   help="FlowDPS data-consistency GD steps (0 => unconditional).")
    p.add_argument("--dc_lr", type=float, default=0.1,
                   help="FlowDPS data-consistency step. With grad-normalize ON "
                        "this is the latent RMS move per GD step (try 0.05-0.5).")
    p.add_argument("--dc_grad_normalize", action="store_true", default=True,
                   help="RMS-normalize the FlowDPS DC gradient (default ON).")
    p.add_argument("--no_dc_grad_normalize", dest="dc_grad_normalize",
                   action="store_false")
    p.add_argument("--eta", type=float, default=0.0,
                   help="FlowDPS stochasticity (0=deterministic ODE; 1=paper). "
                        "Start at 0 for sanity, then try 1.")
    # PnP-Flow solver hypers
    p.add_argument("--alpha", type=float, default=0.5,
                   help="PnP-Flow lr exponent: step = pnp_lr * tau^alpha. "
                        "Smaller alpha keeps data consistency strong late.")
    p.add_argument("--pnp_lr", type=float, default=0.3,
                   help="PnP-Flow step. With grad-normalize ON this is the "
                        "latent RMS move per step (try 0.1-1.0).")
    p.add_argument("--pnp_grad_normalize", action="store_true", default=True,
                   help="RMS-normalize the PnP fidelity gradient (default ON).")
    p.add_argument("--no_pnp_grad_normalize", dest="pnp_grad_normalize",
                   action="store_false")
    p.add_argument("--n_avg", type=int, default=1,
                   help="PnP-Flow denoiser averaging (paper uses 5; keep 1 "
                        "while debugging since averaging blurs).")

    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--strict_load", action="store_true", default=True)
    p.add_argument("--no_strict_load", dest="strict_load", action="store_false")
    return p.parse_args()


def main():
    args = parse_args()
    if args.nfe <= 0:
        args.nfe = 28 if args.method == "flowdps" else 100

    pg = InitProcessGroupKwargs(timeout=datetime.timedelta(hours=4))
    acc = Accelerator(kwargs_handlers=[pg])
    rank, world = acc.process_index, acc.num_processes
    device, is_main = acc.device, acc.is_main_process

    def rprint(m):
        print(f"[rank {rank}] {m}", flush=True)

    # dirs
    for sub in ("gt", "meas", "recon"):
        if is_main:
            os.makedirs(os.path.join(args.output_dir, sub), exist_ok=True)
    acc.wait_for_everyone()

    # prior + vae
    rprint("loading prior + vae...")
    t0 = time.time()
    model, model_ns = C.load_prior(args.checkpoint, device,
                                   strict_load=args.strict_load, is_main=is_main)
    scale_factor = getattr(model_ns, "scale_factor", None) or 0.18215
    vae_id = getattr(model_ns, "vae_id", None) or "stabilityai/sd-vae-ft-mse"
    vae = C.load_vae(vae_id, device)
    latent_shape = C.latent_shape_from_ns(model_ns)
    rprint(f"ready ({time.time() - t0:.1f}s)  latent={latent_shape}  "
           f"scale={scale_factor}")

    deg = C.get_degradation(
        args.task, args.image_size, device,
        box_size=args.box_size, mask_ratio=args.mask_ratio,
        mask_seed=args.mask_seed, scale=args.scale,
        blur_ksize=args.blur_ksize, blur_sigma=args.blur_sigma,
        motion_angle=args.motion_angle,
    )
    transform = C.make_load_transform(args.image_size)
    lpips_fn = C.make_lpips(device) if is_main else None  # build once; eval too

    if is_main:
        with open(os.path.join(args.output_dir, "config.json"), "w") as f:
            json.dump({**vars(args), "scale_factor": scale_factor,
                       "vae_id": vae_id, "latent_shape": list(latent_shape),
                       "checkpoint": os.path.abspath(args.checkpoint)},
                      f, indent=2)

    # select a contiguous absolute-index window [start, start+num), then shard
    all_paths = list_val_images(args.val_dir)
    end = (len(all_paths) if args.num_images <= 0
           else min(args.start_index + args.num_images, len(all_paths)))
    sel = list(range(args.start_index, end))
    my_idx = sel[rank::world]  # round-robin shard; idx = absolute index
    rprint(f"handling {len(my_idx)} / {len(sel)} images "
           f"(window [{args.start_index},{end}))")

    records = []
    for idx in my_idx:
        path = all_paths[idx]
        x_clean = C.load_image(path, transform).unsqueeze(0).to(device)

        # measurement: seeded per ABSOLUTE image index (shared across configs)
        m_gen = torch.Generator(device=device).manual_seed(10_000 + idx)
        y = deg.measure(x_clean, args.sigma, m_gen)

        C.save_image01(x_clean[0],
                       os.path.join(args.output_dir, "gt", f"{idx:06d}.png"))
        C.save_image01(deg.naive_adjoint(y)[0],
                       os.path.join(args.output_dir, "meas", f"{idx:06d}.png"))

        recons = []
        for k in range(args.num_recon):
            g = torch.Generator(device=device).manual_seed(
                args.seed + idx * 1000 + k)
            sched = C.make_schedule(args.nfe, shift=args.shift)
            if args.method == "flowdps":
                xr = solve_flowdps(
                    model, vae, deg, y, latent_shape, scale_factor, sched,
                    dc_steps=args.dc_steps, dc_lr=args.dc_lr, eta=args.eta,
                    grad_normalize=args.dc_grad_normalize,
                    device=device, generator=g)
            else:
                xr = solve_pnpflow(
                    model, vae, deg, y, latent_shape, scale_factor, sched,
                    alpha=args.alpha, pnp_lr=args.pnp_lr, n_avg=args.n_avg,
                    grad_normalize=args.pnp_grad_normalize,
                    device=device, generator=g)
            recons.append(xr)
            name = (f"{idx:06d}.png" if args.num_recon == 1
                    else f"{idx:06d}_k{k}.png")
            C.save_image01(xr[0], os.path.join(args.output_dir, "recon", name))

        # metrics on the first reconstruction (vs clean)
        xr0 = recons[0]
        rec = {
            "idx": idx, "path": path,
            "psnr": C.psnr(xr0, x_clean)[0],
            "ssim": C.ssim(xr0, x_clean)[0],
        }
        if lpips_fn is not None:
            rec["lpips"] = lpips_fn(xr0, x_clean)[0]
        records.append(rec)

    # per-rank dump
    with open(os.path.join(args.output_dir, f"metrics_rank{rank}.json"), "w") as f:
        json.dump(records, f, indent=2)
    rprint("done, barrier")
    acc.wait_for_everyone()

    # merge on rank 0
    if is_main:
        merged = []
        for r in range(world):
            p = os.path.join(args.output_dir, f"metrics_rank{r}.json")
            if os.path.exists(p):
                merged.extend(json.load(open(p)))
        merged.sort(key=lambda d: d["idx"])

        def mean(key):
            vals = [d[key] for d in merged if key in d and d[key] is not None]
            return sum(vals) / len(vals) if vals else None

        summary = {
            "method": args.method, "task": args.task,
            "num_images": len(merged), "num_recon": args.num_recon,
            "nfe": args.nfe, "sigma": args.sigma,
            "psnr": mean("psnr"), "ssim": mean("ssim"), "lpips": mean("lpips"),
            "checkpoint": os.path.abspath(args.checkpoint),
            "per_image": merged,
        }
        with open(os.path.join(args.output_dir, "metrics.json"), "w") as f:
            json.dump(summary, f, indent=2)
        print(f"[done] {len(merged)} imgs | "
              f"PSNR={summary['psnr']:.3f} SSIM={summary['ssim']:.4f} "
              f"LPIPS={summary['lpips'] if summary['lpips'] is None else round(summary['lpips'],4)} "
              f"-> {args.output_dir}/metrics.json", flush=True)


if __name__ == "__main__":
    main()
