"""
sample.py

Multi-GPU sampling from a trained LFM-style flow-matching checkpoint.

Supports two checkpoint formats:

  (1) train_flow_latent.py format
      dict with keys {"model", "ema", "optimizer", "step", "args"}
      → architecture is read from ckpt["args"], weights from ckpt["ema"]
      → no CLI architecture args needed

  (2) LFM official format
      raw state_dict (e.g., model_475.pth from LFM github)
      → state_dict loaded directly
      → architecture args MUST be supplied via CLI flags
      → use --model_type DiT-L/2 etc. matching LFM's run.sh

Solvers (--method):
    dopri5  Adaptive Dormand-Prince 5(4) via torchdiffeq.
            Matches LFM `sample_from_model` (atol=rtol=1e-5).
            For paper-comparable FID (CelebA-HQ DiT-L/2 reported FID ≈ 5.26).
    euler   Fixed-step Euler at --nfe. For NFE-sweep ablation.
    heun    Fixed-step Heun (RK2). Better accuracy than Euler per NFE.

Time direction: t = 1 -> 0  (noise -> data, LFM convention).
    Matches test_flow_latent.py sample_from_model (t = [1.0, 0.0]).
    Applies to ALL models, 1-stage and 2-stage (reflow), because
    generate_pairs.py stores x_0=data/x_1=noise so reflow uses the
    same path convention.
"""

import argparse
import datetime
import os
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
from accelerate import Accelerator
from accelerate.utils import InitProcessGroupKwargs
from diffusers.models import AutoencoderKL
from PIL import Image
from tqdm import tqdm

from vanila_lfm.models import create_network


# ─────────────────────────────────────────────────────────────────────────────
# Model wrapper for torchdiffeq.odeint  (matches LFM's model.func pattern)
# ─────────────────────────────────────────────────────────────────────────────
class NeuralODEWrapper(nn.Module):
    """Adapts a (t_batch, x, y) model to odeint's (t_scalar, x) signature.

    Also counts forward calls in `self.nfe`. dopri5_sample resets this
    before each ODE solve, so wrapper.nfe == NFE for that solve.
    """
    def __init__(self, model, y=None):
        super().__init__()
        self.func = model
        self.y = y
        self.nfe = 0

    def forward(self, t, x):
        self.nfe += 1
        t_batch = torch.full((x.shape[0],), float(t.item()),
                             device=x.device, dtype=x.dtype)
        return self.func(t_batch, x, self.y)


# ─────────────────────────────────────────────────────────────────────────────
# Samplers
# ─────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def euler_sample(wrapper, z_init, num_steps):
    # LFM convention: integrate t = 1 (noise) -> 0 (data).
    z = z_init.clone()
    device = z.device
    dt = -1.0 / num_steps
    for i in range(num_steps):
        t = torch.tensor(1.0 + i * dt, device=device, dtype=z.dtype)
        v = wrapper(t, z)
        z = z + v * dt
    return z


@torch.no_grad()
def heun_sample(wrapper, z_init, num_steps):
    # LFM convention: integrate t = 1 (noise) -> 0 (data).
    z = z_init.clone()
    device = z.device
    dt = -1.0 / num_steps
    for i in range(num_steps):
        t0 = torch.tensor(1.0 + i * dt, device=device, dtype=z.dtype)
        t1 = torch.tensor(1.0 + (i + 1) * dt, device=device, dtype=z.dtype)
        k1 = wrapper(t0, z)
        z_pred = z + k1 * dt
        k2 = wrapper(t1, z_pred)
        z = z + 0.5 * (k1 + k2) * dt
    return z


@torch.no_grad()
def dopri5_sample(wrapper, z_init, atol=1e-5, rtol=1e-5):
    # LFM convention: integrate t = 1 (noise) -> 0 (data). Matches
    # test_flow_latent.py sample_from_model: t = torch.tensor([1.0, 0.0]).
    from torchdiffeq import odeint
    wrapper.nfe = 0
    t = torch.tensor([1.0, 0.0], device=z_init.device, dtype=z_init.dtype)
    out = odeint(wrapper, z_init, t, method="dopri5", atol=atol, rtol=rtol, options={"dtype": torch.float64})
    return out[-1]


# ─────────────────────────────────────────────────────────────────────────────
# Args
# ─────────────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--num_samples", type=int, default=50000)
    p.add_argument("--method", type=str, default="dopri5",
                   choices=["dopri5", "euler", "heun"])
    p.add_argument("--nfe", type=int, default=64,
                   help="Steps for euler/heun. Ignored for dopri5.")
    p.add_argument("--atol", type=float, default=1e-5)
    p.add_argument("--rtol", type=float, default=1e-5)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--skip_existing", action="store_true")

    # Manual architecture args (required when checkpoint is raw state_dict).
    # When checkpoint has "args" field, these defaults are overridden.
    p.add_argument("--model_type", type=str, default="DiT-L/2")
    p.add_argument("--image_size", type=int, default=256)
    p.add_argument("--f", type=int, default=8)
    p.add_argument("--num_in_channels", type=int, default=4)
    p.add_argument("--num_out_channels", type=int, default=4)
    p.add_argument("--num_classes", type=int, default=1)
    p.add_argument("--label_dim", type=int, default=0)
    p.add_argument("--label_dropout", type=float, default=0.0)
    p.add_argument("--nf", type=int, default=256)
    p.add_argument("--ch_mult", nargs="+", type=int, default=[1, 2, 3, 4])
    p.add_argument("--attn_resolutions", nargs="+", type=int, default=[16, 8, 4])
    p.add_argument("--num_res_blocks", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--centered", action="store_false", default=True)
    p.add_argument("--use_scale_shift_norm", type=bool, default=True)
    p.add_argument("--resblock_updown", type=bool, default=False)
    p.add_argument("--num_heads", type=int, default=4)
    p.add_argument("--num_head_upsample", type=int, default=-1)
    p.add_argument("--num_head_channels", type=int, default=-1)
    p.add_argument("--use_new_attention_order", type=bool, default=False)
    p.add_argument("--resamp_with_conv", type=bool, default=True)
    p.add_argument("--use_origin_adm", action="store_true")
    p.add_argument("--layout", action="store_true")
    p.add_argument("--augment_dim", type=int, default=0)
    p.add_argument("--use_grad_checkpointing", action="store_true")

    p.add_argument("--vae_id", type=str, default="stabilityai/sd-vae-ft-mse")
    p.add_argument("--scale_factor", type=float, default=0.18215)


    # Loading control for raw state_dict format.
    p.add_argument("--strict_load", action="store_true", default=True)
    p.add_argument("--no_strict_load", dest="strict_load", action="store_false")
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Checkpoint loading: auto-detect format
# ─────────────────────────────────────────────────────────────────────────────
def _strip_prefix(state_dict, prefix):
    """If *every* key starts with `prefix`, strip it. Otherwise leave untouched."""
    if len(state_dict) == 0:
        return state_dict, False
    if all(k.startswith(prefix) for k in state_dict.keys()):
        return {k[len(prefix):]: v for k, v in state_dict.items()}, True
    return state_dict, False


def normalize_state_dict_keys(state_dict, is_main=True):
    """Strip common wrapper prefixes added during training.

    - `module.`     : added by torch.nn.parallel.DistributedDataParallel
    - `_orig_mod.`  : added by torch.compile
    Both occur in single nested form (DDP wraps once, compile wraps once).
    LFM's official checkpoints were saved while the model was wrapped in DDP,
    so all keys begin with `module.`.
    """
    for prefix in ("module.", "_orig_mod.", "_orig_mod.module.", "module._orig_mod."):
        state_dict, stripped = _strip_prefix(state_dict, prefix)
        if stripped and is_main:
            print(f"[load] stripped key prefix '{prefix}' from all keys")
    return state_dict


def load_state_and_args(ckpt_path, cli_args, is_main=True):
    """Returns (state_dict, model_namespace).

    Detects:
      1. train_flow_latent.py format -> has "args" + "ema" or "model" keys
      2. LFM content.pth format       -> has "model_dict" or "ema_dict"
      3. Raw state_dict               -> torch.load returns a plain dict of tensors
    """
    obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    # Heuristic: a raw state_dict has *all* values being tensors.
    looks_like_state_dict = (
        isinstance(obj, dict)
        and len(obj) > 0
        and all(isinstance(v, torch.Tensor) for v in obj.values())
    )

    if isinstance(obj, dict) and "args" in obj:
        # (1) train_flow_latent.py format
        fmt = "train_flow_latent (has 'args')"
        train_args_dict = obj["args"]
        # Prefer EMA if present, fall back to model
        if "ema" in obj:
            state_dict = obj["ema"]
            weight_kind = "EMA"
        elif "model" in obj:
            state_dict = obj["model"]
            weight_kind = "model (raw)"
        else:
            raise RuntimeError("'args' present but neither 'ema' nor 'model' found.")
        model_ns = SimpleNamespace(**train_args_dict)

    elif isinstance(obj, dict) and ("model_dict" in obj or "ema_dict" in obj):
        # (2) LFM content.pth format
        fmt = "LFM content.pth"
        state_dict = obj.get("ema_dict") or obj["model_dict"]
        weight_kind = "EMA" if "ema_dict" in obj else "model_dict"
        model_ns = SimpleNamespace(**vars(cli_args))   # CLI flags only

    elif looks_like_state_dict:
        # (3) Raw state_dict (LFM official model_<epoch>.pth)
        fmt = "raw state_dict (LFM model_<epoch>.pth)"
        state_dict = obj
        weight_kind = "as-loaded"
        model_ns = SimpleNamespace(**vars(cli_args))   # CLI flags only

    else:
        raise RuntimeError(
            f"Unrecognised checkpoint structure in {ckpt_path}. "
            f"Top-level type={type(obj)}.")

    if is_main:
        print(f"[load] format       = {fmt}")
        print(f"[load] weights      = {weight_kind}")
        print(f"[load] model_type   = {model_ns.model_type}")
        print(f"[load] image_size/f = {model_ns.image_size} / {model_ns.f}")
        print(f"[load] in/out ch    = {model_ns.num_in_channels} / "
              f"{model_ns.num_out_channels}", flush=True)

    # Strip wrapper prefixes (DDP `module.`, torch.compile `_orig_mod.`)
    state_dict = normalize_state_dict_keys(state_dict, is_main=is_main)

    return state_dict, model_ns


# ─────────────────────────────────────────────────────────────────────────────
# I/O
# ─────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def decode_and_save(z_latent, vae, scale_factor, output_dir, indices):
    """Decode latents and save as JPG (matching LFM's pre-computed stats).

    LFM's pytorch_fid/compute_dataset_stat.py saves real images as JPG:
        x = (x + 1.0) / 2.0
        torchvision.utils.save_image(x, "{}/{}.jpg".format(save_dir, index))
    The precomputed celebahq_stat.npy therefore reflects Inception features
    of JPG-compressed (lossy) images. Comparing PNG fakes against those stats
    inflates FID by ~10+ points. We must save fakes as JPG too.
    """
    import torchvision.utils as tvu

    # Decode in fp32 (LFM default; fp16 measurably hurts FID).
    z_dec = (z_latent / scale_factor).to(dtype=torch.float32)
    imgs = vae.decode(z_dec).sample          # approximately in [-1, 1]
    # Match LFM exactly: (x + 1) / 2 -> [0, 1], clamp for safety, save as JPG.
    imgs = ((imgs + 1.0) / 2.0).clamp(0.0, 1.0).detach().cpu().float()

    for k, idx in enumerate(indices):
        tvu.save_image(
            imgs[k],
            os.path.join(output_dir, f"{idx:06d}.jpg"),
        )


def main():
    args = parse_args()

    # Long adaptive ODE batches can keep the faster ranks waiting at a
    # collective.  Use a generous timeout so a valid slow batch is not
    # mistaken for a dead rank.
    pg_kwargs = InitProcessGroupKwargs(timeout=datetime.timedelta(hours=24))
    accelerator = Accelerator(kwargs_handlers=[pg_kwargs])
    rank = accelerator.process_index
    world_size = accelerator.num_processes
    device = accelerator.device
    is_main = accelerator.is_main_process

    # Per-rank diagnostic prints so a hang's location is visible.
    def rprint(msg):
        print(f"[rank {rank}] {msg}", flush=True)

    rprint(f"accelerator ready, world={world_size}, device={device}")

    if is_main:
        os.makedirs(args.output_dir, exist_ok=True)
    rprint("→ barrier(mkdir)")
    accelerator.wait_for_everyone()
    rprint("← barrier(mkdir) done")
    torch.manual_seed(args.seed + rank)

    if is_main:
        print(f"[load] checkpoint: {args.checkpoint}", flush=True)
    rprint(f"loading checkpoint...")
    t0 = time.time()
    state_dict, model_ns = load_state_and_args(args.checkpoint, args, is_main=is_main)
    rprint(f"checkpoint loaded in {time.time() - t0:.1f}s "
           f"({len(state_dict)} keys)")

    # Use CLI-provided VAE/scale_factor when the checkpoint doesn't carry them.
    vae_id = getattr(model_ns, "vae_id", None) or args.vae_id
    scale_factor = getattr(model_ns, "scale_factor", None)
    if scale_factor is None:
        scale_factor = args.scale_factor
    if is_main:
        print(f"[load] vae_id       = {vae_id}")
        print(f"[load] scale_factor = {scale_factor}")
        print("[sampler] time direction: t=1->0 (noise->data, LFM)", flush=True)
        if args.method == "dopri5":
            print(f"[sampler] dopri5 (adaptive)  atol={args.atol}  rtol={args.rtol}",
                  flush=True)
        else:
            print(f"[sampler] {args.method}  nfe={args.nfe}", flush=True)

    # Build model and load weights
    rprint("building model + loading state_dict...")
    t0 = time.time()
    model = create_network(model_ns).to(device)
    missing, unexpected = model.load_state_dict(state_dict, strict=args.strict_load)
    if is_main:
        if missing:
            print(f"[load] missing keys   ({len(missing)}): {missing[:3]}{' ...' if len(missing) > 3 else ''}",
                  flush=True)
        if unexpected:
            print(f"[load] unexpected keys({len(unexpected)}): {unexpected[:3]}{' ...' if len(unexpected) > 3 else ''}",
                  flush=True)
    model.eval()
    rprint(f"model ready ({time.time() - t0:.1f}s)")
    # Free the CPU copy of state_dict now that it's loaded onto GPU.
    del state_dict

    wrapper = NeuralODEWrapper(model, y=None).to(device)

    rprint(f"loading VAE: {vae_id}")
    t0 = time.time()
    # Load VAE in fp32. LFM uses fp32 for the decoder; fp16 measurably hurts FID.
    vae = AutoencoderKL.from_pretrained(vae_id)
    vae.eval().requires_grad_(False).to(device)
    rprint(f"VAE ready ({time.time() - t0:.1f}s, dtype={next(vae.parameters()).dtype})")

    latent_shape = (model_ns.num_in_channels,
                    model_ns.image_size // model_ns.f,
                    model_ns.image_size // model_ns.f)

    # Build stable global batch jobs, then distribute the still-incomplete jobs
    # round-robin.  This is intentionally global rather than a fixed per-rank
    # slice: after an interrupted run, GPUs that already finished their original
    # 12,500-image shard can help with another rank's unfinished shard.
    #
    # Each job keeps a stable seed based on its global batch start.  The legacy
    # resume path reset each rank's RNG and could therefore duplicate early
    # samples when it skipped over already-written files.
    all_jobs = []
    total_existing = 0
    for batch_start in range(0, args.num_samples, args.batch_size):
        full_indices = list(range(
            batch_start,
            min(batch_start + args.batch_size, args.num_samples),
        ))
        if args.skip_existing:
            missing_positions = []
            for pos, idx in enumerate(full_indices):
                if os.path.exists(os.path.join(
                        args.output_dir, f"{idx:06d}.jpg")):
                    total_existing += 1
                else:
                    missing_positions.append(pos)
        else:
            missing_positions = list(range(len(full_indices)))
        if missing_positions:
            all_jobs.append((batch_start, full_indices, missing_positions))

    my_jobs = all_jobs[rank::world_size]
    my_todo = sum(len(job[2]) for job in my_jobs)
    global_todo = args.num_samples - total_existing if args.skip_existing else args.num_samples
    if is_main:
        print(f"[resume] existing={total_existing}  todo={global_todo}  "
              f"pending_batches={len(all_jobs)}  workers={world_size}",
              flush=True)
    print(f"[rank {rank}] assigned {len(my_jobs)} pending batches / "
          f"{my_todo} missing images", flush=True)

    pbar = tqdm(total=my_todo, desc=f"[rank {rank}] {args.method}",
                disable=not is_main, dynamic_ncols=True, smoothing=0.05)
    nfe_per_batch = []
    for batch_start, full_indices, missing_positions in my_jobs:
        bs = len(full_indices)
        batch_generator = torch.Generator(device=device)
        batch_generator.manual_seed(args.seed + batch_start)
        z0 = torch.randn(
            bs,
            *latent_shape,
            device=device,
            dtype=torch.float32,
            generator=batch_generator,
        )

        if args.method == "dopri5":
            z = dopri5_sample(wrapper, z0, atol=args.atol, rtol=args.rtol)
            nfe_per_batch.append(wrapper.nfe)
        elif args.method == "euler":
            z = euler_sample(wrapper, z0, num_steps=args.nfe)
        else:
            z = heun_sample(wrapper, z0, num_steps=args.nfe)

        # A canonical batch can be only partly missing.  Decode and write just
        # those positions; already-complete JPGs are never overwritten.
        missing_indices = [full_indices[pos] for pos in missing_positions]
        missing_latents = z[missing_positions]
        decode_and_save(
            missing_latents,
            vae,
            scale_factor,
            args.output_dir,
            missing_indices,
        )
        pbar.update(len(missing_indices))
    pbar.close()

    # NFE statistics for adaptive solver (rank-local; mean over all ranks
    # is the "effective NFE" we report alongside the model).
    if args.method == "dopri5":
        nfe_arr = np.array(nfe_per_batch, dtype=np.float64)
        if len(nfe_arr) > 0:
            print(f"[rank {rank}] dopri5 NFE per batch (n={len(nfe_arr)}): "
                  f"mean={nfe_arr.mean():.1f}  median={np.median(nfe_arr):.0f}  "
                  f"std={nfe_arr.std():.1f}  min={nfe_arr.min():.0f}  "
                  f"max={nfe_arr.max():.0f}", flush=True)
        # Every rank must enter this collective, including ranks with zero
        # pending jobs.  Conditional entry can deadlock an interrupted resume.
        local_sum = torch.tensor(
            [float(nfe_arr.sum()), float(len(nfe_arr))],
            device=device,
            dtype=torch.float64,
        )
        if accelerator.num_processes > 1:
            local_sum = accelerator.reduce(local_sum, reduction="sum")
        if is_main and local_sum[1].item() > 0:
            global_mean = (local_sum[0] / local_sum[1]).item()
            print(f"[global] dopri5 mean NFE / batch = {global_mean:.1f}  "
                  f"(over {int(local_sum[1].item())} batches across "
                  f"{accelerator.num_processes} ranks)", flush=True)

    rprint("done generating, entering final barrier")
    accelerator.wait_for_everyone()
    rprint("final barrier passed")
    if is_main:
        existing = [f for f in os.listdir(args.output_dir) if f.endswith((".jpg", ".png"))]
        print(f"[done] {len(existing)} images in {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
