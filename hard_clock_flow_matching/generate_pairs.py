"""generate_pairs.py

Generate (x_0, x_1) latent pairs from a trained 1-stage flow model for
use as training data in Stage-2 (reflow) training.

  Canonical convention (matches train_flow_latent.py and flow_path.py):
      x_0 = DATA  = state at t=0  = ODE_solve(model, noise)
      x_1 = NOISE = state at t=1  = the N(0, I) sample we integrated from
  So a reflow model trained on these pairs uses the EXACT same path
  convention as the 1-stage model: x_t = (1-t)*x_0 + t*x_1, v = x_1 - x_0.
  No reverse-time handling is needed anywhere.

Multi-GPU via accelerate (each rank generates a shard). After all ranks
finish, rank 0 merges the shards into a single .pt file and cleans up.

Defaults match what we discussed:
  * 50,000 pairs (apples-to-apples with the 1-stage 50K FID eval).
  * dopri5 adaptive solver, atol=rtol=1e-5 (matches Stage-1 eval).
  * Same seed across algorithms => identical noise across (fm, async,
    nch_random) pair sets. Any difference at index i in the resulting
    x_1 latents is purely due to the algorithm.

Output: a single .pt file
    {
      "x_0":      tensor (N, C, H, W) fp32   # DATA  (t=0, ODE output)
      "x_1":      tensor (N, C, H, W) fp32   # NOISE (t=1, ODE input)
      "metadata": dict with source_ckpt, method, NFE, seed, etc.
    }

Usage:
    accelerate launch --num_processes 4 --multi_gpu generate_pairs.py \\
        --checkpoint results/celeba_hq/async/checkpoints/ckpt_step234000.pt \\
        --output_path results/celeba_hq/async/pairs_dopri5_50k.pt \\
        --num_pairs 50000 --method dopri5
"""

import argparse
import datetime
import os
import sys
import time

import numpy as np
import torch
from accelerate import Accelerator
from accelerate.utils import InitProcessGroupKwargs
from tqdm import tqdm

# Re-use sample.py's loader and ODE solvers.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hard_clock_flow_matching.sample import (
    NeuralODEWrapper, dopri5_sample, euler_sample, heun_sample,
    load_state_and_args, parse_args as sample_parse_args,
)
from vanila_lfm.models import create_network


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output_path", required=True,
                   help="Final merged pairs .pt file path.")
    p.add_argument("--num_pairs", type=int, default=50000)
    p.add_argument("--method", default="dopri5",
                   choices=["dopri5", "euler", "heun"])
    p.add_argument("--nfe", type=int, default=128,
                   help="Used by euler/heun; ignored by dopri5.")
    p.add_argument("--atol", type=float, default=1e-5)
    p.add_argument("--rtol", type=float, default=1e-5)
    p.add_argument("--batch_size", type=int, default=32,
                   help="Per-rank batch size.")
    p.add_argument("--seed", type=int, default=0,
                   help="Base seed; rank r uses seed+r so the same seed "
                        "across algorithms yields the same noise samples.")
    p.add_argument("--skip_existing", action="store_true",
                   help="Skip a rank if its shard file already exists.")
    p.add_argument("--strict_load", action="store_true", default=True)
    p.add_argument("--no_strict_load", dest="strict_load",
                   action="store_false")
    return p.parse_args()


def _build_loader_namespace(args):
    """Build the CLI namespace that sample.load_state_and_args expects."""
    sys.argv = ["sample.py",
                "--checkpoint", args.checkpoint,
                "--output_dir", "/tmp/_pairs_dummy",
                "--num_samples", "1"]
    cli = sample_parse_args()
    cli.strict_load = args.strict_load
    return cli


def _shard_path(out_path, rank):
    base, ext = os.path.splitext(out_path)
    return f"{base}.rank{rank}{ext}"


def main():
    args = parse_args()

    pg_kwargs = InitProcessGroupKwargs(timeout=datetime.timedelta(hours=4))
    accelerator = Accelerator(kwargs_handlers=[pg_kwargs])
    rank = accelerator.process_index
    world_size = accelerator.num_processes
    device = accelerator.device
    is_main = accelerator.is_main_process

    def rprint(msg):
        print(f"[rank {rank}] {msg}", flush=True)

    rprint(f"world={world_size}, device={device}")

    out_dir = os.path.dirname(args.output_path) or "."
    if is_main:
        os.makedirs(out_dir, exist_ok=True)
    accelerator.wait_for_everyone()

    # Deterministic per-rank noise (same seed across algorithms => same x_0).
    torch.manual_seed(args.seed + rank)

    # Load checkpoint via sample.py's auto-detecting loader.
    if is_main:
        print(f"[load] checkpoint: {args.checkpoint}", flush=True)
    rprint("loading checkpoint...")
    t0 = time.time()
    state_dict, model_ns = load_state_and_args(
        args.checkpoint,
        _build_loader_namespace(args),
        is_main=is_main,
    )
    rprint(f"checkpoint loaded ({time.time() - t0:.1f}s, "
           f"{len(state_dict)} keys)")

    # Build and load model.
    rprint("building model...")
    t0 = time.time()
    model = create_network(model_ns).to(device)
    missing, unexpected = model.load_state_dict(
        state_dict, strict=args.strict_load)
    if is_main:
        if missing:
            print(f"[load] missing keys   ({len(missing)}): "
                  f"{missing[:3]}{' ...' if len(missing) > 3 else ''}",
                  flush=True)
        if unexpected:
            print(f"[load] unexpected keys({len(unexpected)}): "
                  f"{unexpected[:3]}{' ...' if len(unexpected) > 3 else ''}",
                  flush=True)
    model.eval()
    del state_dict
    rprint(f"model ready ({time.time() - t0:.1f}s)")

    wrapper = NeuralODEWrapper(model, y=None).to(device)

    latent_shape = (model_ns.num_in_channels,
                    model_ns.image_size // model_ns.f,
                    model_ns.image_size // model_ns.f)
    if is_main:
        print(f"[info] latent_shape = {latent_shape}", flush=True)
        print(f"[info] method       = {args.method}"
              f"{' (atol=rtol=' + str(args.atol) + ')' if args.method == 'dopri5' else ' nfe=' + str(args.nfe)}",
              flush=True)
        print(f"[info] num_pairs    = {args.num_pairs}  "
              f"(per rank ~{args.num_pairs // world_size})", flush=True)

    # Per-rank work split.
    per_rank = (args.num_pairs + world_size - 1) // world_size
    start = rank * per_rank
    end = min(start + per_rank, args.num_pairs)
    n_local = max(0, end - start)
    rprint(f"will generate {n_local} pairs (global idx {start}..{end - 1})")

    shard_path = _shard_path(args.output_path, rank)

    if args.skip_existing and os.path.exists(shard_path) and n_local > 0:
        rprint(f"shard exists, skipping: {shard_path}")
    elif n_local > 0:
        x0_buf = torch.zeros((n_local, *latent_shape), dtype=torch.float32)
        x1_buf = torch.zeros((n_local, *latent_shape), dtype=torch.float32)
        nfes = []

        pbar = tqdm(total=n_local, desc=f"[rank {rank}] {args.method}",
                    disable=not is_main, dynamic_ncols=True, smoothing=0.05)
        pos = 0
        with torch.no_grad():
            while pos < n_local:
                bs = min(args.batch_size, n_local - pos)
                # noise = state at t=1; data = ODE_solve(noise) = state at t=0
                noise = torch.randn(bs, *latent_shape,
                                    device=device, dtype=torch.float32)
                if args.method == "dopri5":
                    data = dopri5_sample(wrapper, noise,
                                         atol=args.atol, rtol=args.rtol)
                    nfes.append(wrapper.nfe)
                elif args.method == "euler":
                    data = euler_sample(wrapper, noise, num_steps=args.nfe)
                else:
                    data = heun_sample(wrapper, noise, num_steps=args.nfe)

                # x_0 = DATA (t=0),  x_1 = NOISE (t=1)
                x0_buf[pos:pos + bs] = data.cpu().float()
                x1_buf[pos:pos + bs] = noise.cpu().float()
                pos += bs
                pbar.update(bs)
        pbar.close()

        avg_nfe = float(np.mean(nfes)) if nfes else None
        if avg_nfe is not None:
            rprint(f"avg NFE per batch = {avg_nfe:.1f}")

        torch.save(
            {
                "x_0": x0_buf,
                "x_1": x1_buf,
                "rank_metadata": {
                    "rank": rank,
                    "world_size": world_size,
                    "start_index": start,
                    "end_index": end,
                    "n_pairs": n_local,
                    "avg_nfe": avg_nfe,
                },
            },
            shard_path,
        )
        rprint(f"shard saved -> {shard_path} ({n_local} pairs)")

    # Wait for everyone before merging.
    rprint("→ barrier(merge)")
    accelerator.wait_for_everyone()
    rprint("← barrier(merge)")

    # Merge on rank 0.
    if is_main:
        print("[merge] combining per-rank shards...", flush=True)
        x0_chunks = []
        x1_chunks = []
        nfe_list = []
        for r in range(world_size):
            p = _shard_path(args.output_path, r)
            if not os.path.exists(p):
                print(f"[merge] WARN: shard missing for rank {r}: {p}",
                      flush=True)
                continue
            d = torch.load(p, map_location="cpu", weights_only=False)
            x0_chunks.append(d["x_0"])
            x1_chunks.append(d["x_1"])
            if d["rank_metadata"].get("avg_nfe") is not None:
                nfe_list.append(d["rank_metadata"]["avg_nfe"])

        x0_all = torch.cat(x0_chunks, dim=0)
        x1_all = torch.cat(x1_chunks, dim=0)
        merged = {
            "x_0": x0_all,
            "x_1": x1_all,
            "metadata": {
                "source_ckpt": os.path.abspath(args.checkpoint),
                "method": args.method,
                "atol": args.atol,
                "rtol": args.rtol,
                "nfe_param": args.nfe if args.method != "dopri5" else None,
                "seed_base": args.seed,
                "num_pairs": int(x0_all.shape[0]),
                "avg_nfe": (float(np.mean(nfe_list))
                            if nfe_list else None),
                "latent_shape": list(latent_shape),
                "image_size": getattr(model_ns, "image_size", None),
                "f": getattr(model_ns, "f", None),
                "scale_factor": getattr(model_ns, "scale_factor", None),
                "vae_id": getattr(model_ns, "vae_id", None),
            },
        }

        # Atomic save (write to .tmp, then rename).
        tmp_path = args.output_path + ".tmp"
        torch.save(merged, tmp_path)
        os.replace(tmp_path, args.output_path)

        size_mb = os.path.getsize(args.output_path) / 1024 / 1024
        print(f"[merge] total {x0_all.shape[0]} pairs  "
              f"({size_mb:.1f} MB)  ->  {args.output_path}", flush=True)
        if merged["metadata"]["avg_nfe"] is not None:
            print(f"[merge] avg dopri5 NFE / batch "
                  f"= {merged['metadata']['avg_nfe']:.1f}", flush=True)

        # Cleanup shards.
        for r in range(world_size):
            p = _shard_path(args.output_path, r)
            if os.path.exists(p):
                os.remove(p)
        print(f"[done] cleaned up {world_size} shards", flush=True)


if __name__ == "__main__":
    main()
