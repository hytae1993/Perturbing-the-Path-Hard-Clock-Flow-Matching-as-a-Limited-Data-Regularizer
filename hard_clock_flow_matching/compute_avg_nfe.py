#!/usr/bin/env python
"""compute_avg_nfe.py

Measure the average NFE (number of function evaluations) of the dopri5
adaptive ODE solver for a trained flow model, WITHOUT generating a full
50k eval set. Generates a small number of samples (default 1000) and
reports NFE statistics.

Reuses sample.py's checkpoint loader, model wrapper, and dopri5 sampler,
so the measurement matches EXACTLY what eval uses (same atol/rtol,
same t=[1,0] integration, same wrapper.nfe counter).

────────────────────────────────────────────────────────────────────────
IMPORTANT — how NFE is counted with a batch:
  dopri5 solves the whole batch jointly. The adaptive step size is chosen
  from the error norm over the ENTIRE batch state, so every sample in one
  batch shares the same step count. The reported number is therefore
  "NFE per joint-batch solve" = the effective NFE every sample in that
  batch experienced.
    * Larger --batch_size  -> usually slightly HIGHER NFE (error norm
      aggregates over more samples, solver takes smaller steps).
    * To match your real 50k generation, use the SAME --batch_size as eval.
    * For a near per-sample figure, use --batch_size 1.
    * For a fair fm-vs-async comparison, use the SAME --batch_size for both.
────────────────────────────────────────────────────────────────────────

Usage:
    # match eval (batch 64):
    python compute_avg_nfe.py \
        --checkpoint results/celeba_hq/async/checkpoints/ckpt_step0469000.pt \
        --num_samples 1000 --batch_size 64

    # per-sample NFE:
    python compute_avg_nfe.py --checkpoint <ckpt> --batch_size 1 --num_samples 200

    # save to json:
    python compute_avg_nfe.py --checkpoint <ckpt> --save_json results/fid/celeba_hq/nfe_async.json
  
  # run all 
    python compute_avg_nfe.py \
        --checkpoint results/celeba_hq/async/checkpoints/ckpt_step0469000.pt \
        --num_samples 1000 --batch_size 64 \
        --save_json results/fid/celeba_hq/nfe_async.json

    python compute_avg_nfe.py \
        --checkpoint results/celeba_hq/fm/checkpoints/ckpt_step0469000.pt \
        --num_samples 1000 --batch_size 64 \
        --save_json results/fid/celeba_hq/nfe_fm.json
"""
import argparse
import json
import os

import numpy as np
import torch

from vanila_lfm.models import create_network
from hard_clock_flow_matching.sample import load_state_and_args, NeuralODEWrapper, dopri5_sample


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--num_samples", type=int, default=1000,
                   help="Total samples to solve (rounded up to full batches).")
    p.add_argument("--batch_size", type=int, default=64,
                   help="Use the SAME value as eval to match its NFE; "
                        "use 1 for a per-sample figure.")
    p.add_argument("--atol", type=float, default=1e-5)
    p.add_argument("--rtol", type=float, default=1e-5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--strict_load", dest="strict_load", action="store_true",
                   default=True)
    p.add_argument("--no_strict_load", dest="strict_load", action="store_false")
    p.add_argument("--save_json", type=str, default=None)

    # Architecture fallback — only used for raw / LFM-official checkpoints
    # that do NOT embed train args. train_flow_latent.py ckpts ignore these
    # (architecture is read from ckpt["args"]).
    p.add_argument("--model_type", type=str, default="DiT-L/2")
    p.add_argument("--image_size", type=int, default=256)
    p.add_argument("--f", type=int, default=8)
    p.add_argument("--num_in_channels", type=int, default=4)
    p.add_argument("--num_out_channels", type=int, default=4)
    p.add_argument("--num_classes", type=int, default=1)
    p.add_argument("--label_dim", type=int, default=0)
    p.add_argument("--label_dropout", type=float, default=0.0)
    p.add_argument("--nf", type=int, default=256)
    p.add_argument("--ch_mult", type=int, nargs="+", default=[1, 2, 3, 4])
    p.add_argument("--attn_resolutions", type=int, nargs="+", default=[16, 8, 4])
    p.add_argument("--num_res_blocks", type=int, default=2)
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)

    # Reuse sample.py's loader: returns (state_dict, model_namespace).
    state_dict, model_ns = load_state_and_args(args.checkpoint, args,
                                               is_main=True)
    model = create_network(model_ns).to(device)
    model.load_state_dict(state_dict, strict=args.strict_load)
    model.eval()
    wrapper = NeuralODEWrapper(model, y=None).to(device)

    latent_shape = (model_ns.num_in_channels,
                    model_ns.image_size // model_ns.f,
                    model_ns.image_size // model_ns.f)

    # Full batches only (keeps every NFE observation at the same batch size).
    n_batches = (args.num_samples + args.batch_size - 1) // args.batch_size
    nfe_per_batch = []

    print(f"[nfe] dopri5  batch_size={args.batch_size}  "
          f"atol={args.atol}  rtol={args.rtol}  "
          f"batches={n_batches}  latent={latent_shape}", flush=True)

    with torch.no_grad():
        for b in range(n_batches):
            z0 = torch.randn(args.batch_size, *latent_shape,
                             device=device, dtype=torch.float32)
            _ = dopri5_sample(wrapper, z0, atol=args.atol, rtol=args.rtol)
            nfe_per_batch.append(wrapper.nfe)
            print(f"  batch {b + 1:3d}/{n_batches}  NFE={wrapper.nfe}",
                  flush=True)

    arr = np.array(nfe_per_batch, dtype=np.float64)
    result = {
        "checkpoint": os.path.abspath(args.checkpoint),
        "batch_size": args.batch_size,
        "num_batches": int(len(arr)),
        "num_samples_solved": int(len(arr) * args.batch_size),
        "atol": args.atol, "rtol": args.rtol,
        "nfe_mean": float(arr.mean()),
        "nfe_median": float(np.median(arr)),
        "nfe_std": float(arr.std()),
        "nfe_min": int(arr.min()),
        "nfe_max": int(arr.max()),
    }

    print("\n==================== dopri5 NFE ====================")
    print(f"  batches      : {result['num_batches']} (batch_size={args.batch_size})")
    print(f"  mean   NFE   : {result['nfe_mean']:.2f}")
    print(f"  median NFE   : {result['nfe_median']:.0f}")
    print(f"  std    NFE   : {result['nfe_std']:.2f}")
    print(f"  min/max NFE  : {result['nfe_min']} / {result['nfe_max']}")
    print("===================================================")
    print("  NFE is per joint-batch solve; all samples in a batch share it.")
    print("  Report alongside the batch_size used.", flush=True)

    if args.save_json:
        os.makedirs(os.path.dirname(args.save_json) or ".", exist_ok=True)
        with open(args.save_json, "w") as f:
            json.dump(result, f, indent=2)
        print(f"[done] -> {args.save_json}", flush=True)


if __name__ == "__main__":
    main()
