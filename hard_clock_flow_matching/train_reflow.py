"""train_reflow.py

Stage-2 (reflow) training for flow matching models.

Loads precomputed (x_0, x_1) pairs from a .pt file (produced by
generate_pairs.py) and trains a flow-matching model on them with the
standard FM loss:

    t ~ U[eps, 1-eps]
    Canonical convention (identical to train_flow_latent.py):
        x_0 = DATA (t=0),  x_1 = NOISE (t=1)   [from generate_pairs.py]
        x_t      = (1-t) * x_0 + t * x_1
        v_target = x_1 - x_0   (= noise - data)
    Uses flow_path.straight_path exactly like the 1-stage trainer, so the
    reflow model samples with the SAME direction (t=1 noise -> t=0 data).
    No reverse-time handling anywhere.

Key choices for Stage-2 (per the paper plan):
  - NO hardclock perturbation. Stage-2 is base FM regardless of which
    algorithm generated the pairs; the algorithm enters only via the
    pair source.
  - Init from the 1-stage checkpoint that generated the pairs
    (Rectified Flow paper Section 3.1: "We initialize Z^{k+1} with the
    parameters of Z^k"). Override with --init_ckpt or
    --init_from_scratch.
  - Pairs are in latent space (no VAE in the training loop).

Checkpoint format matches train_flow_latent.py so sample.py / eval
scripts work unchanged on Stage-2 checkpoints.

Usage:
    accelerate launch --num_processes 4 --multi_gpu train_reflow.py \\
        --pair_file /ssd1/dataset/celeba_hq/async_pairs_dopri5_50k.pt \\
        --save_dir results/celeba_hq/async_2rf/checkpoints \\
        --num_iter 200000 --batch_size 16
"""

import argparse
import datetime
import json
import os
import sys
import time
from copy import deepcopy
from types import SimpleNamespace

import torch
import torch.nn.functional as F
import torchvision.utils as tvu
from accelerate import Accelerator
from accelerate.utils import InitProcessGroupKwargs
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vanila_lfm.models import create_network
from hard_clock_flow_matching.flow_path import straight_path
from hard_clock_flow_matching.sample import NeuralODEWrapper, dopri5_sample, euler_sample


# ─────────────────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────────────────
class PairDataset(Dataset):
    """In-memory (x_0, x_1) pair dataset."""
    def __init__(self, x_0, x_1):
        assert x_0.shape == x_1.shape, \
            f"shape mismatch: {x_0.shape} vs {x_1.shape}"
        self.x_0 = x_0
        self.x_1 = x_1

    def __len__(self):
        return self.x_0.shape[0]

    def __getitem__(self, idx):
        return self.x_0[idx], self.x_1[idx]


# ─────────────────────────────────────────────────────────────────────────────
# EMA
# ─────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def ema_update(ema_model, model, decay):
    """In-place EMA update: ema = decay*ema + (1-decay)*model."""
    for ep, p in zip(ema_model.parameters(), model.parameters()):
        ep.data.mul_(decay).add_(p.data, alpha=1 - decay)


# ─────────────────────────────────────────────────────────────────────────────
# Checkpoint I/O (matches train_flow_latent.py format)
# ─────────────────────────────────────────────────────────────────────────────
def _strip_ddp_prefix(state_dict):
    if len(state_dict) > 0 and all(k.startswith("module.")
                                   for k in state_dict.keys()):
        return {k[len("module."):]: v for k, v in state_dict.items()}
    return state_dict


def save_checkpoint(path, model, ema, optimizer, train_args, model_ns,
                    iter_num):
    tmp = path + ".tmp"
    payload = {
        "args": (model_ns if isinstance(model_ns, dict)
                 else vars(model_ns)),
        "train_args": vars(train_args),
        "model": model.state_dict(),
        "ema": ema.state_dict(),
        "optimizer": optimizer.state_dict(),
        "iter": iter_num,
    }
    torch.save(payload, tmp)
    os.replace(tmp, path)


def find_latest_ckpt(save_dir):
    if not os.path.isdir(save_dir):
        return None
    files = [f for f in os.listdir(save_dir)
             if f.startswith("ckpt_step") and f.endswith(".pt")]
    if not files:
        return None
    files.sort(key=lambda n: int(n[len("ckpt_step"):-len(".pt")]))
    return os.path.join(save_dir, files[-1])


def load_init(args, pair_metadata, is_main):
    """Decide what to initialize from and return (state_dict, model_ns,
    optimizer_state, ema_state, start_iter)."""
    # Auto-resume from latest ckpt in save_dir
    if args.resume is None and not args.no_auto_resume:
        latest = find_latest_ckpt(args.save_dir)
        if latest is not None:
            args.resume = latest
            if is_main:
                print(f"[resume] auto-detected: {latest}", flush=True)

    if args.resume:
        if is_main:
            print(f"[resume] loading {args.resume}", flush=True)
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        model_ns = ck["args"]
        if isinstance(model_ns, dict):
            model_ns = SimpleNamespace(**model_ns)
        return (_strip_ddp_prefix(ck["model"]),
                model_ns,
                ck.get("optimizer"),
                ck.get("ema"),
                int(ck.get("iter", 0)))

    # Fresh start: init from 1-stage ckpt (default = pair source)
    if not args.init_from_scratch:
        if args.init_ckpt is None:
            args.init_ckpt = pair_metadata["source_ckpt"]
            if is_main:
                print(f"[init] auto from pair source: {args.init_ckpt}",
                      flush=True)
        else:
            if is_main:
                print(f"[init] from {args.init_ckpt}", flush=True)
        ck = torch.load(args.init_ckpt, map_location="cpu",
                        weights_only=False)
        if "args" not in ck:
            raise RuntimeError(
                f"init checkpoint {args.init_ckpt} has no 'args' key. "
                "Need a train_flow_latent.py-format checkpoint with "
                "embedded architecture, or use --init_from_scratch with "
                "explicit architecture arguments.")
        model_ns = ck["args"]
        if isinstance(model_ns, dict):
            model_ns = SimpleNamespace(**model_ns)
        # Prefer EMA for init (smoother starting point)
        state_dict = ck.get("ema", ck.get("model"))
        return _strip_ddp_prefix(state_dict), model_ns, None, None, 0

    # From scratch -- requires explicit architecture
    raise NotImplementedError(
        "--init_from_scratch requires explicit architecture arguments "
        "which are not implemented yet. Use --init_ckpt or leave it "
        "to auto-detect from pair metadata.")


# ─────────────────────────────────────────────────────────────────────────────
# Loss log (JSONL) + preview sample grid
# ─────────────────────────────────────────────────────────────────────────────
def _log_loss(path, record):
    """Append one JSON record (no flush guarantees but cheap)."""
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


@torch.no_grad()
def make_preview_grid(ema_model, vae, scale_factor, latent_shape, n, method,
                      nfe, atol, rtol, device, seed=42):
    """Sample n latents from EMA, decode through VAE, return uint8 grid (H, W, 3)."""
    wrapper = NeuralODEWrapper(ema_model, y=None).to(device).eval()
    g = torch.Generator(device=device).manual_seed(seed)
    z0 = torch.randn(n, *latent_shape, generator=g,
                     device=device, dtype=torch.float32)
    if method == "dopri5":
        z1 = dopri5_sample(wrapper, z0, atol=atol, rtol=rtol)
    else:
        z1 = euler_sample(wrapper, z0, num_steps=nfe)
    imgs = vae.decode((z1 / scale_factor).to(torch.float32)).sample
    imgs = ((imgs + 1.0) / 2.0).clamp(0.0, 1.0).detach().cpu().float()
    grid = tvu.make_grid(imgs, nrow=max(1, n // 4))
    return grid


# ─────────────────────────────────────────────────────────────────────────────
# Args
# ─────────────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser()

    # Data
    p.add_argument("--pair_file", required=True,
                   help="Path to .pt with 'x_0', 'x_1', 'metadata'.")

    # Init / resume
    p.add_argument("--init_ckpt", default=None,
                   help="1-stage checkpoint for init. "
                        "Default: pair file's source_ckpt.")
    p.add_argument("--init_from_scratch", action="store_true",
                   help="Random init instead of from 1-stage. "
                        "(Not recommended; doesn't follow Rectified Flow.)")
    p.add_argument("--resume", default=None,
                   help="Explicit stage-2 checkpoint to resume from.")
    p.add_argument("--no_auto_resume", action="store_true",
                   help="Disable auto-resume from latest ckpt in save_dir.")

    # Output
    p.add_argument("--save_dir", required=True)
    p.add_argument("--save_every", type=int, default=20000)
    p.add_argument("--log_every", type=int, default=100)
    p.add_argument("--log_file", default=None,
                   help="JSONL loss log. Default: <save_dir>/train_log.jsonl")

    # Sample preview during training
    p.add_argument("--sample_every", type=int, default=20000,
                   help="Generate a preview grid every N iters "
                        "(0 disables). Decodes via VAE.")
    p.add_argument("--sample_count", type=int, default=16,
                   help="Number of preview samples (grid: 4 x N/4).")
    p.add_argument("--sample_method", default="euler",
                   choices=["euler", "dopri5"],
                   help="Solver for preview. Euler is faster.")
    p.add_argument("--sample_nfe", type=int, default=50,
                   help="NFE for Euler preview (ignored for dopri5).")
    p.add_argument("--vae_id", default="stabilityai/sd-vae-ft-mse",
                   help="HuggingFace VAE id for decoding previews.")

    # Schedule
    p.add_argument("--num_iter", type=int, default=200000,
                   help="Total iterations (default 200K, ~256 visits/pair "
                        "at effective batch 64 and 50K pairs).")
    p.add_argument("--batch_size", type=int, default=16,
                   help="Per-rank batch size. With 4 GPUs, default 16 "
                        "yields effective batch 64 (matches 1-stage).")
    p.add_argument("--num_workers", type=int, default=4)

    # Optimization
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.999)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--ema_decay", type=float, default=0.9999)

    # Loss
    p.add_argument("--time_eps", type=float, default=1e-3,
                   help="Clip t into [eps, 1-eps] to avoid endpoint issues.")

    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()

    pg_kwargs = InitProcessGroupKwargs(timeout=datetime.timedelta(hours=4))
    accelerator = Accelerator(kwargs_handlers=[pg_kwargs])
    device = accelerator.device
    is_main = accelerator.is_main_process
    rank = accelerator.process_index
    world = accelerator.num_processes

    if is_main:
        os.makedirs(args.save_dir, exist_ok=True)

    def rprint(msg):
        print(f"[rank {rank}] {msg}", flush=True)

    rprint(f"world={world}, device={device}")

    # ── Load pairs ────────────────────────────────────────────────────────
    if is_main:
        print(f"[load] pairs: {args.pair_file}", flush=True)
    pair_data = torch.load(args.pair_file, map_location="cpu",
                           weights_only=False)
    x_0_all = pair_data["x_0"].contiguous()
    x_1_all = pair_data["x_1"].contiguous()
    pair_metadata = pair_data["metadata"]
    del pair_data
    if is_main:
        print(f"[load] {x_0_all.shape[0]} pairs  "
              f"latent {tuple(x_0_all.shape[1:])}", flush=True)
        print(f"[load] pair source : {pair_metadata['source_ckpt']}",
              flush=True)
        print(f"[load] pair method : {pair_metadata['method']}"
              f"  (avg NFE: {pair_metadata.get('avg_nfe')})", flush=True)

    dataset = PairDataset(x_0_all, x_1_all)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )

    # ── Init state ────────────────────────────────────────────────────────
    init_state, model_ns, opt_state, ema_state, start_iter = \
        load_init(args, pair_metadata, is_main)

    # Effective batch sanity
    effective_batch = args.batch_size * world
    if is_main:
        print(f"[setup] per-rank batch = {args.batch_size}, world = {world}, "
              f"effective batch = {effective_batch}", flush=True)
        print(f"[setup] num_iter = {args.num_iter}  "
              f"(starting at {start_iter})", flush=True)
        epochs = args.num_iter * effective_batch / len(dataset)
        print(f"[setup] ≈ {epochs:.1f} epochs over {len(dataset)} pairs "
              f"(~{epochs:.0f} visits per pair)", flush=True)

    # ── Build model + EMA ─────────────────────────────────────────────────
    rprint("building model...")
    t0 = time.time()
    model = create_network(model_ns)
    miss, unexp = model.load_state_dict(init_state, strict=False)
    if is_main:
        if miss:
            print(f"[init] missing  ({len(miss)}): {miss[:3]} ...",
                  flush=True)
        if unexp:
            print(f"[init] unexpect ({len(unexp)}): {unexp[:3]} ...",
                  flush=True)
    rprint(f"model ready ({time.time() - t0:.1f}s)")

    ema = deepcopy(model)
    ema.requires_grad_(False)
    if ema_state is not None:
        ema.load_state_dict(_strip_ddp_prefix(ema_state))
        if is_main:
            print("[init] EMA restored from checkpoint", flush=True)
    del init_state, ema_state

    # ── Optimizer ─────────────────────────────────────────────────────────
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(args.beta1, args.beta2),
        weight_decay=args.weight_decay,
    )
    if opt_state is not None:
        try:
            optimizer.load_state_dict(opt_state)
            if is_main:
                print("[init] optimizer state restored", flush=True)
        except Exception as e:
            if is_main:
                print(f"[init] optimizer restore failed ({e}); "
                      f"starting fresh", flush=True)
    del opt_state

    # ── Prepare with accelerate ───────────────────────────────────────────
    model, ema, optimizer, loader = accelerator.prepare(
        model, ema, optimizer, loader)

    # ── Loss log + VAE for previews (lazy, rank 0 only) ──────────────────
    log_path = args.log_file or os.path.join(args.save_dir, "train_log.jsonl")
    if is_main and start_iter == 0 and os.path.exists(log_path):
        # Fresh run: rotate previous log
        os.replace(log_path, log_path + f".bak-{int(time.time())}")

    vae = None
    sample_dir = os.path.join(args.save_dir, "previews")
    if is_main and args.sample_every > 0:
        os.makedirs(sample_dir, exist_ok=True)
        from diffusers.models import AutoencoderKL
        scale_factor = float(getattr(model_ns, "scale_factor", 0.18215))
        print(f"[init] loading VAE for previews: {args.vae_id}", flush=True)
        vae = AutoencoderKL.from_pretrained(args.vae_id).to(device).eval()
        for p in vae.parameters():
            p.requires_grad_(False)
        print("[init] VAE ready (fp32, rank 0 only)", flush=True)

    latent_shape_tuple = (model_ns.num_in_channels,
                          model_ns.image_size // model_ns.f,
                          model_ns.image_size // model_ns.f)

    # ── Training loop ─────────────────────────────────────────────────────
    model.train()
    ema.eval()

    def cycle(dl):
        while True:
            for batch in dl:
                yield batch
    data_iter = cycle(loader)

    it = start_iter
    pbar = tqdm(total=args.num_iter, initial=start_iter,
                disable=not is_main, dynamic_ncols=True, smoothing=0.05)
    loss_ema = None
    t_step = time.time()
    while it < args.num_iter:
        x0_b, x1_b = next(data_iter)
        x0_b = x0_b.to(device, non_blocking=True)
        x1_b = x1_b.to(device, non_blocking=True)
        bs = x0_b.shape[0]

        # t ~ U(eps, 1-eps)
        t = torch.rand(bs, device=device, dtype=x0_b.dtype)
        t = t * (1.0 - 2.0 * args.time_eps) + args.time_eps

        # Identical convention to 1-stage (flow_path.straight_path):
        #   x_0 = data (t=0), x_1 = noise (t=1)
        #   x_t      = (1-t)*x_0 + t*x_1
        #   v_target = x_1 - x_0 = noise - data
        # Reflow trains a STRAIGHT FM path on the (data, noise) pairs;
        # the algo only determined which 1-stage model produced the pairs.
        z_t, v_target = straight_path(x0_b, x1_b, t)

        v_pred = model(t, z_t, None)
        loss = F.mse_loss(v_pred, v_target)

        optimizer.zero_grad(set_to_none=True)
        accelerator.backward(loss)
        if args.grad_clip > 0:
            accelerator.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

        # EMA on unwrapped model parameters
        ema_update(
            accelerator.unwrap_model(ema),
            accelerator.unwrap_model(model),
            args.ema_decay,
        )

        it += 1

        lv = loss.item()
        loss_ema = lv if loss_ema is None else 0.99 * loss_ema + 0.01 * lv

        if is_main and it % args.log_every == 0:
            now = time.time()
            iter_per_sec = args.log_every / max(now - t_step, 1e-9)
            t_step = now
            pbar.set_description(
                f"it {it}/{args.num_iter}  loss={lv:.4f}  "
                f"ema={loss_ema:.4f}  it/s={iter_per_sec:.2f}")
            _log_loss(log_path, {
                "iter": it,
                "loss": lv,
                "loss_ema": loss_ema,
                "iter_per_sec": iter_per_sec,
                "time": now,
            })
        pbar.update(1)

        # Checkpoint
        if (it % args.save_every == 0) or (it == args.num_iter):
            accelerator.wait_for_everyone()
            if is_main:
                ckpt_path = os.path.join(args.save_dir, f"ckpt_step{it:07d}.pt")
                save_checkpoint(
                    ckpt_path,
                    accelerator.unwrap_model(model),
                    accelerator.unwrap_model(ema),
                    optimizer, args, model_ns, it,
                )
                print(f"[save] {ckpt_path}", flush=True)
            accelerator.wait_for_everyone()

        # Preview samples (rank 0 only; cheap because just N samples)
        if (is_main and vae is not None and args.sample_every > 0
                and (it % args.sample_every == 0 or it == args.num_iter)):
            try:
                ema_unwrapped = accelerator.unwrap_model(ema)
                grid = make_preview_grid(
                    ema_unwrapped, vae, scale_factor,
                    latent_shape_tuple,
                    n=args.sample_count,
                    method=args.sample_method,
                    nfe=args.sample_nfe,
                    atol=1e-5, rtol=1e-5,
                    device=device,
                    seed=42,                       # same seed -> visual progression
                )
                preview_path = os.path.join(sample_dir, f"step{it:08d}.jpg")
                tvu.save_image(grid, preview_path)
                print(f"[preview] {args.sample_count} samples -> "
                      f"{preview_path}", flush=True)
            except Exception as e:
                print(f"[preview] failed at iter {it}: {e}", flush=True)
            t_step = time.time()        # don't penalize next it/s with preview time

    pbar.close()
    if is_main:
        print(f"[done] training complete at iter {it}", flush=True)
        print(f"[done] loss log    : {log_path}", flush=True)
        if vae is not None:
            print(f"[done] previews    : {sample_dir}/", flush=True)


if __name__ == "__main__":
    main()
