# Upstream source: https://github.com/VinAIResearch/LFM/blob/main/train_flow_latent.py
# Kept directly in this package for user convenience; no separate download is required.
# Original copyright and license notices remain applicable.

"""
train_flow_latent.py

LFM-style latent flow-matching training with optional teacher-side path
perturbation (hard-clock).

Algorithm selected by --algo:
    fm            : baseline straight-path Flow Matching
    si_z          : Stochastic Interpolant with hidden z ~ N(0,I):
                    x_t=(1-t)x_0+t x_1+gamma(t)z and exact pathwise target
                    (x_1-x_0)+gamma'(t)z. The network receives only (t,x_t),
                    so MSE learns the conditional-mean SI velocity.
    async         : Hard-Clock with M ~ [B,1,H,W]  (1ch / spatial, random)
    nch_random    : Hard-Clock with M ~ [B,C,H,W]  (Cch / channel-wise, random)
    fg_hard_clock : Hard-Clock with M from per-image saliency [B,1,H,W]
                    (foreground-first; requires saliency in the latents .pt)
    det_schedule  : DETERMINISTIC mean-schedule control (experiment A).
                    Scalar schedule abar(t)=E_M[alpha_t], rhobar(t)=E_M[rho_t]
                    of the async path with the same (T, kappa); zero
                    randomness. Isolates schedule vs randomness effects.

LFM conventions (matched exactly):
    * z_0 = DATA, z_1 = NOISE. t=0 -> data, t=1 -> noise.
    * Target velocity u = z_1 - z_0.
    * Model call: model(t, z_t, y). t in [0,1].
    * Model built via `create_network(args)`.
    * Sampling: Euler ODE from t=1 to t=0.

VAE posterior sampling (if extract_latents stored mean+std):
    z = mean + std * eps, eps ~ N(0,I), then z *= scale_factor.

Outputs under <results_root>/<dataset_name>/<algo>/:
    loss.png                       -- live training loss plot (overwritten)
    loss_log.csv                   -- cumulative (step, loss, ema_loss)
    checkpoints/ckpt_step*.pt
    samples/sample_step*.png
"""

import argparse
import csv
import math
import os
import sys
import time
from copy import deepcopy
from datetime import timedelta

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.utils as tvu
from accelerate import Accelerator
from accelerate.utils import InitProcessGroupKwargs
from diffusers.models import AutoencoderKL
from tqdm import tqdm

from vanila_lfm.models import create_network
from hard_clock_flow_matching.flow_path import get_path


# ─────────────────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────────────────
class PrecomputedLatentDataset(torch.utils.data.Dataset):
    """Returns z = mean + std * eps  (when std present) or just mean.

    Posterior sampling restores LFM's per-step
    `vae.encode(x).latent_dist.sample()` stochasticity without re-running
    the VAE during training.
    """

    def __init__(self, latents_path, scale_factor=None, use_flipped=True,
                 use_mmap=True, subset_size=0, subset_seed=0):
        try:
            data = torch.load(latents_path, map_location="cpu", mmap=use_mmap)
        except TypeError:
            data = torch.load(latents_path, map_location="cpu")

        self.mean         = data["mean"]
        self.std          = data.get("std", None)
        self.mean_flipped = data.get("mean_flipped", None)
        self.std_flipped  = data.get("std_flipped", None)
        self.saliency         = data.get("saliency", None)
        self.saliency_flipped = data.get("saliency_flipped", None)
        self.use_flipped  = use_flipped and (self.mean_flipped is not None)
        self.sample_posterior = self.std is not None
        self.has_saliency = self.saliency is not None

        if self.use_flipped and self.sample_posterior:
            assert self.std_flipped is not None, (
                "mean_flipped present but std_flipped missing -- "
                "re-run extract_latents.sh with --save_flipped --store_std."
            )
        if self.use_flipped and self.has_saliency:
            assert self.saliency_flipped is not None, (
                "saliency present but saliency_flipped missing -- "
                "re-run extract_latents with --save_flipped --save_saliency."
            )

        # Fixed image subset for data-quantity experiments. A seeded
        # permutation makes subsets (a) NESTED across sizes (5k subset of 10k
        # ...) and (b) IDENTICAL across algorithms / reruns for the same
        # (subset_size, subset_seed) -- so only N varies. subset_size<=0 or
        # >= N uses the full set.
        self.subset_size = 0
        self.subset_seed = subset_seed
        n_total = self.mean.shape[0]
        if 0 < subset_size < n_total:
            g = torch.Generator().manual_seed(int(subset_seed))
            idx = torch.randperm(n_total, generator=g)[:subset_size]
            self.mean = self.mean[idx].contiguous()
            if self.std is not None:
                self.std = self.std[idx].contiguous()
            if self.mean_flipped is not None:
                self.mean_flipped = self.mean_flipped[idx].contiguous()
            if self.std_flipped is not None:
                self.std_flipped = self.std_flipped[idx].contiguous()
            if self.saliency is not None:
                self.saliency = self.saliency[idx].contiguous()
            if self.saliency_flipped is not None:
                self.saliency_flipped = self.saliency_flipped[idx].contiguous()
            self.subset_size = subset_size

        meta = data.get("meta", {})
        self.scale_factor = (
            scale_factor if scale_factor is not None
            else meta.get("scale_factor", 0.18215)
        )

    def __len__(self):
        return self.mean.shape[0]

    def __getitem__(self, idx):
        # Decide flip once so latent and saliency stay aligned.
        flipped = self.use_flipped and torch.rand(1).item() < 0.5
        if flipped:
            mean = self.mean_flipped[idx]
            std  = self.std_flipped[idx] if self.sample_posterior else None
            sal  = self.saliency_flipped[idx] if self.has_saliency else None
        else:
            mean = self.mean[idx]
            std  = self.std[idx] if self.sample_posterior else None
            sal  = self.saliency[idx] if self.has_saliency else None

        mean = mean.float()
        if std is not None:
            eps = torch.randn_like(mean)
            z = mean + std.float() * eps
        else:
            z = mean
        z = z * self.scale_factor

        if self.has_saliency:
            return z, sal.float()
        return z


# ─────────────────────────────────────────────────────────────────────────────
# Loss logger -- CSV history + matplotlib plot
# ─────────────────────────────────────────────────────────────────────────────
class LossLogger:
    """Append-only CSV log + live matplotlib plot of training loss.

    Maintains:
        steps[], losses[]      -- raw values from log_every-spaced points
        ema_losses[]           -- EMA-smoothed series (visual aid)
    On resume the CSV is read back so the plot includes pre-resume history.
    """

    def __init__(self, csv_path, ema_alpha: float = 0.05):
        self.csv_path = csv_path
        self.ema_alpha = ema_alpha
        self.steps, self.losses, self.ema_losses = [], [], []

        if os.path.exists(csv_path):
            try:
                with open(csv_path, "r") as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        self.steps.append(int(row["step"]))
                        self.losses.append(float(row["loss"]))
                        self.ema_losses.append(float(row["ema_loss"]))
            except Exception:
                # corrupted/legacy file -- start fresh
                self.steps, self.losses, self.ema_losses = [], [], []

        if not self.steps and not os.path.exists(csv_path):
            with open(csv_path, "w") as f:
                f.write("step,loss,ema_loss\n")

    def log(self, step: int, loss: float):
        ema = (
            self.ema_alpha * loss + (1.0 - self.ema_alpha) * self.ema_losses[-1]
            if self.ema_losses else loss
        )
        self.steps.append(step)
        self.losses.append(loss)
        self.ema_losses.append(ema)
        with open(self.csv_path, "a") as f:
            f.write(f"{step},{loss:.6f},{ema:.6f}\n")

    def plot(self, save_path: str, title: str = ""):
        # Lazy-import matplotlib so an import error never crashes training.
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        if not self.steps:
            return

        fig, ax = plt.subplots(figsize=(10, 4.5))
        ax.plot(self.steps, self.losses, color="C0",
                alpha=0.25, linewidth=0.8, label="raw")
        ax.plot(self.steps, self.ema_losses, color="C0",
                linewidth=1.8, label=f"EMA(α={self.ema_alpha})")
        ax.set_xlabel("step")
        ax.set_ylabel("loss")
        ax.set_yscale("log")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(loc="upper right")
        if not title:
            title = (f"step {self.steps[-1]}  "
                     f"loss={self.losses[-1]:.4f}  "
                     f"ema={self.ema_losses[-1]:.4f}")
        ax.set_title(title)
        fig.tight_layout()
        fig.savefig(save_path, dpi=80)
        plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# EMA
# ─────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def ema_update(ema_model, model, decay: float):
    for ep, p in zip(ema_model.parameters(), model.parameters()):
        ep.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
    for eb, b in zip(ema_model.buffers(), model.buffers()):
        eb.data.copy_(b.data)


# ─────────────────────────────────────────────────────────────────────────────
# Sampling
# ─────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def sample_euler_lfm(model, n_samples, latent_shape, num_steps, device):
    z = torch.randn(n_samples, *latent_shape, device=device)
    dt = -1.0 / num_steps
    for i in range(num_steps):
        t_val = 1.0 + i * dt
        t = torch.full((n_samples,), t_val, device=device)
        v = model(t, z, None)
        z = z + v * dt
    return z


@torch.no_grad()
def decode_and_save_grid(vae, latents, scale_factor, save_path, nrow):
    z = (latents / scale_factor).to(vae.dtype)
    imgs = vae.decode(z).sample
    imgs = (imgs.float() / 2.0 + 0.5).clamp(0.0, 1.0)
    grid = tvu.make_grid(imgs, nrow=nrow, padding=2)
    tvu.save_image(grid, save_path)


# ─────────────────────────────────────────────────────────────────────────────
# In-training FID (loss is near-useless for image generation; FID is the signal)
# Uses the SAME InceptionV3 + Frechet as pytorch_fid/metrics.py so the value is
# directly comparable to the eval pipeline. Runs on the MAIN process only.
# ─────────────────────────────────────────────────────────────────────────────
def _load_fid_stats(path):
    """Load (mu, sigma) from a precomputed FID stat file (.npy/.npz),
    matching pytorch_fid/metrics.py:load_precomputed_stats."""
    raw = np.load(path, allow_pickle=True)
    if hasattr(raw, "files"):
        return raw["mu"], raw["sigma"]
    if isinstance(raw, np.ndarray) and raw.dtype == object:
        d = raw.item()
        return d["mu"], d["sigma"]
    raise RuntimeError(f"Unknown stats format: {path}")


def _frechet_distance(mu1, sigma1, mu2, sigma2, eps=1e-6):
    from scipy import linalg
    mu1, mu2 = np.atleast_1d(mu1), np.atleast_1d(mu2)
    sigma1, sigma2 = np.atleast_2d(sigma1), np.atleast_2d(sigma2)
    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(diff.dot(diff) + np.trace(sigma1)
                 + np.trace(sigma2) - 2.0 * np.trace(covmean))


@torch.no_grad()
def compute_fid_distributed(accelerator, ema_model, vae, inception,
                            mu_r, sig_r, n_samples, latent_shape, num_steps,
                            scale_factor, device, batch_size, seed=0):
    """Distributed in-training FID. EVERY rank samples a shard with the EMA
    model, decodes, and extracts InceptionV3 features; features are gathered
    across ranks (a collective all ranks hit, so no single rank stalls and the
    NCCL barrier cannot time out). The main process returns the FID; others
    return None.

    Memory: vae + inception are moved to GPU only for this call and back to CPU
    afterwards, the cache is emptied before/after, and only one `batch_size`
    chunk is resident at a time. Each rank does n_samples/world_size of the work
    (~4x faster on 4 GPUs)."""
    world = accelerator.num_processes
    rank = accelerator.process_index
    per_rank = (n_samples + world - 1) // world      # equal shard per rank

    ema_model.eval()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    vae.to(device)
    inception.to(device)

    cpu_state = torch.get_rng_state()
    cuda_state = (torch.cuda.get_rng_state_all()
                  if torch.cuda.is_available() else None)
    torch.manual_seed(seed + rank)                   # distinct shard, paired

    local = []
    done = 0
    try:
        while done < per_rank:
            b = min(batch_size, per_rank - done)
            z = sample_euler_lfm(ema_model, b, latent_shape, num_steps, device)
            imgs = vae.decode((z / scale_factor).to(vae.dtype)).sample
            imgs = (imgs.float() / 2.0 + 0.5).clamp(0.0, 1.0)
            a = inception(imgs)[0].reshape(b, -1)
            local.append(a)
            done += b
            del z, imgs
        local = torch.cat(local, 0)                  # [per_rank, 2048]
        gathered = accelerator.gather(local)         # [world*per_rank, 2048]
    finally:
        torch.set_rng_state(cpu_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)
        vae.to("cpu")
        inception.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not accelerator.is_main_process:
        return None
    feats = gathered[:n_samples].float().cpu().numpy()
    mu_f = feats.mean(0)
    sig_f = np.cov(feats, rowvar=False)
    return _frechet_distance(mu_r, sig_r, mu_f, sig_f)


class FidLogger:
    """Append (step, fid) to fid_log.csv and render fid.png. Main-rank only."""

    def __init__(self, csv_path):
        self.csv_path = csv_path
        self.steps, self.fids = [], []
        if os.path.exists(csv_path):
            try:
                with open(csv_path) as f:
                    for row in csv.DictReader(f):
                        self.steps.append(int(row["step"]))
                        self.fids.append(float(row["fid"]))
            except Exception:
                self.steps, self.fids = [], []
        else:
            with open(csv_path, "w") as f:
                f.write("step,fid\n")

    def log(self, step, fid):
        self.steps.append(step)
        self.fids.append(fid)
        with open(self.csv_path, "a") as f:
            f.write(f"{step},{fid:.6f}\n")

    def plot(self, path, title=""):
        if not self.steps:
            return
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except Exception:
            return
        best = min(self.fids)
        bi = self.fids.index(best)
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(self.steps, self.fids, marker="o", linewidth=1.6, color="C3")
        ax.axhline(best, ls="--", lw=0.8, color="gray")
        ax.scatter([self.steps[bi]], [best], color="green", zorder=5,
                   label=f"best {best:.3f} @ {self.steps[bi]}")
        ax.set_xlabel("step")
        ax.set_ylabel("FID")
        ax.set_title(title)
        ax.legend()
        fig.tight_layout()
        fig.savefig(path, dpi=110)
        plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# Args
# ─────────────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument("--algo", type=str, required=True,
                   choices=["fm", "si_z", "async", "nch_random",
                            "fg_hard_clock", "det_schedule"])
    p.add_argument("--T", type=float, default=0.8)
    p.add_argument("--kappa", type=float, default=0.5)
    p.add_argument("--si_sigma", type=float, default=0.5,
                   help="SI-z bridge scale in gamma(t)=sigma*sqrt(t(1-t)).")
    p.add_argument("--si_time_eps", type=float, default=1e-5,
                   help="Endpoint guard for the singular derivative of the "
                        "sqrt SI-z bridge. SI-z samples t uniformly from "
                        "[eps,1-eps]; other algorithms are unchanged.")

    p.add_argument("--latents_path", type=str, required=True,
                   help="Pre-extracted latents (.pt). For LFM LMDB-based "
                        "datasets, generate with extract_latents_lfm.py first.")
    p.add_argument("--dataset_name", type=str, required=True)
    p.add_argument("--scale_factor", type=float, default=0.18215)
    p.add_argument("--no_flip", action="store_true")
    p.add_argument("--subset_size", type=int, default=0,
                   help="Train on a fixed random subset of this many images "
                        "(0=full). For data-quantity experiments. Subsets are "
                        "nested across sizes and identical across algorithms "
                        "for the same --subset_seed.")
    p.add_argument("--subset_seed", type=int, default=42,
                   help="Seed for the subset permutation (keep fixed across "
                        "sizes and algorithms).")

    p.add_argument("--model_type", type=str, default="DiT-L/2",
                   choices=["adm", "ncsn++", "ddpm++",
                            "DiT-B/2", "DiT-L/2", "DiT-L/4", "DiT-XL/2"])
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

    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--grad_accum_steps", type=int, default=1)
    p.add_argument("--num_iter", type=int, default=234000)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--warmup_steps", type=int, default=0)
    p.add_argument("--no_lr_decay", action="store_true", default=False,
                   help="Disable CosineAnnealingLR (matches LFM "
                        "--no_lr_decay). Default: decay ON (LFM-default; "
                        "T_max=num_epochs, eta_min=1e-5, stepped per epoch).")
    p.add_argument("--ema_decay", type=float, default=0.9999)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ddp_timeout", type=int, default=7200,
                   help="NCCL/process-group collective timeout in seconds "
                        "(default 7200=2h). Must exceed the in-training FID "
                        "duration so the barrier does not time out.")

    p.add_argument("--log_every", type=int, default=100,
                   help="Append a (step, loss, ema_loss) row to loss_log.csv.")
    p.add_argument("--plot_every", type=int, default=500,
                   help="Re-render loss.png every this many steps.")
    p.add_argument("--sample_every", type=int, default=2500)
    p.add_argument("--ckpt_every", type=int, default=5000)
    p.add_argument("--keep_last_ckpts", type=int, default=0)
    p.add_argument("--sample_nfe", type=int, default=50)
    p.add_argument("--n_sample_grid", type=int, default=16)
    p.add_argument("--vae_id", type=str, default="stabilityai/sd-vae-ft-mse")

    # In-training FID (loss is uninformative for image gen; track FID instead).
    p.add_argument("--fid_every", type=int, default=0,
                   help="Compute FID every this many steps (0=off). Runs on "
                        "the main process only; keep --fid_num_samples modest.")
    p.add_argument("--fid_num_samples", type=int, default=5000,
                   help="Samples per in-training FID. 5k-10k is enough for a "
                        "reliable TREND; use the eval script with 50k for the "
                        "publication number.")
    p.add_argument("--fid_nfe", type=int, default=50,
                   help="Euler steps for in-training FID sampling.")
    p.add_argument("--fid_batch", type=int, default=32,
                   help="Per-batch sample size during in-training FID. Keep "
                        "small (16-32) when GPU memory is tight; raise only "
                        "if there is headroom.")
    p.add_argument("--fid_seed", type=int, default=0,
                   help="Fixed seed for the FID draw -> paired, low-variance "
                        "trend across steps.")
    p.add_argument("--fid_stat_path", type=str, default=None,
                   help="Precomputed FID stat (.npy) for this dataset. "
                        "Required when --fid_every > 0.")

    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--results_root", type=str, default="./results")
    p.add_argument("--run_name", type=str, default=None,
                   help="Optional output subdirectory below "
                        "<results_root>/<dataset_name>. SI-z defaults to a "
                        "sigma-specific name so parallel sweeps cannot "
                        "overwrite one another.")

    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def maybe_warmup_lr(optimizer, step, warmup_steps, base_lr):
    if warmup_steps <= 0 or step >= warmup_steps:
        return
    lr = base_lr * (step + 1) / warmup_steps
    for g in optimizer.param_groups:
        g["lr"] = lr


def prune_old_ckpts(ckpt_dir, keep_last):
    if keep_last <= 0:
        return
    ckpts = sorted(
        [f for f in os.listdir(ckpt_dir) if f.startswith("ckpt_step")]
    )
    for f in ckpts[:-keep_last]:
        try:
            os.remove(os.path.join(ckpt_dir, f))
        except OSError:
            pass


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()
    if args.si_sigma < 0.0:
        raise ValueError(f"--si_sigma must be >= 0, got {args.si_sigma}")
    if not 0.0 < args.si_time_eps < 0.5:
        raise ValueError(
            f"--si_time_eps must be in (0,0.5), got {args.si_time_eps}"
        )
    if args.run_name is not None and (
        os.path.basename(args.run_name) != args.run_name
        or args.run_name in (".", "..")
    ):
        raise ValueError("--run_name must be a single directory name")
    accelerator = Accelerator(
        gradient_accumulation_steps=args.grad_accum_steps,
        kwargs_handlers=[
            InitProcessGroupKwargs(timeout=timedelta(seconds=args.ddp_timeout))
        ],
    )
    device = accelerator.device
    is_main = accelerator.is_main_process
    world_size = accelerator.num_processes

    if args.seed is not None:
        torch.manual_seed(args.seed + accelerator.process_index)

    if args.run_name is not None:
        run_name = args.run_name
    elif args.algo == "si_z":
        sigma_tag = f"{args.si_sigma:g}".replace(".", "p")
        run_name = f"si_z_sigma{sigma_tag}"
    else:
        run_name = args.algo
    out_dir = os.path.abspath(
        os.path.join(args.results_root, args.dataset_name, run_name)
    )
    ckpt_dir = os.path.join(out_dir, "checkpoints")
    sample_dir = os.path.join(out_dir, "samples")
    loss_plot_path = os.path.join(out_dir, "loss.png")
    loss_csv_path = os.path.join(out_dir, "loss_log.csv")
    fid_plot_path = os.path.join(out_dir, "fid.png")
    fid_csv_path = os.path.join(out_dir, "fid_log.csv")

    effective_batch = args.batch_size * world_size * args.grad_accum_steps

    if is_main:
        os.makedirs(ckpt_dir, exist_ok=True)
        os.makedirs(sample_dir, exist_ok=True)
        print("=" * 70)
        print(f"  Algo            : {args.algo}")
        if args.algo == "si_z":
            print(f"  SI sigma, eps   : {args.si_sigma}, {args.si_time_eps}")
        elif args.algo != "fm":
            print(f"  T, kappa        : {args.T}, {args.kappa}")
        print(f"  Model           : {args.model_type}")
        print(f"  Per-GPU batch   : {args.batch_size}")
        print(f"  GPUs            : {world_size}")
        print(f"  Grad accum      : {args.grad_accum_steps}")
        print(f"  Effective batch : {effective_batch}")
        print(f"  LR              : {args.lr}  "
              f"(warmup={args.warmup_steps}, ema={args.ema_decay})")
        print(f"  Iterations      : {args.num_iter}")
        print(f"  Latents         : {args.latents_path}")
        print(f"  Output          : {out_dir}")
        print("=" * 70, flush=True)

    dataset = PrecomputedLatentDataset(
        args.latents_path,
        scale_factor=args.scale_factor,
        use_flipped=not args.no_flip,
        subset_size=args.subset_size,
        subset_seed=args.subset_seed,
    )
    if is_main:
        if dataset.subset_size:
            print(f"[dataset] SUBSET {dataset.subset_size} images "
                  f"(seed={dataset.subset_seed}) of the full set", flush=True)
        print(f"[dataset] N={len(dataset)}  "
              f"shape={tuple(dataset.mean.shape[1:])}  "
              f"scale_factor={dataset.scale_factor}  "
              f"flipped={dataset.use_flipped}  "
              f"posterior_sample={dataset.sample_posterior}  "
              f"saliency={dataset.has_saliency}", flush=True)

    if args.algo == "fg_hard_clock" and not dataset.has_saliency:
        raise ValueError(
            "algo=fg_hard_clock requires saliency in the latents .pt. "
            "Re-extract with --save_saliency (extract_latents.py or "
            "extract_latents_lfm.py)."
        )

    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=(args.num_workers > 0),
    )

    model = create_network(args).to(device)
    if args.use_grad_checkpointing and "DiT" in args.model_type:
        model.set_gradient_checkpointing()

    ema_model = deepcopy(model)
    for p in ema_model.parameters():
        p.requires_grad_(False)
    ema_model.eval()

    if is_main:
        n_params = sum(p.numel() for p in model.parameters()) / 1e6
        print(f"[model] {args.model_type} -- {n_params:.1f}M parameters",
              flush=True)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr, betas=(0.9, 0.999), eps=1e-8,
        weight_decay=args.weight_decay,
    )
    path_fn = get_path(
        args.algo,
        T=args.T,
        kappa=args.kappa,
        si_sigma=args.si_sigma,
        si_time_eps=args.si_time_eps,
    )

    # Cosine LR decay matching LFM (T_max=num_epochs, eta_min=1e-5,
    # stepped per epoch). Disabled with --no_lr_decay (LFM CelebA-HQ /
    # LSUN-Church recipe). For LFM FFHQ this is ON (the recipe omits the
    # flag).
    iter_per_epoch = max(1, len(dataset) // effective_batch)
    total_epochs = max(1, (args.num_iter + iter_per_epoch - 1) // iter_per_epoch)
    lr_scheduler = None
    if not args.no_lr_decay:
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=total_epochs, eta_min=1e-5,
        )
    if is_main:
        if args.no_lr_decay:
            print(f"[lr] decay: OFF  (constant lr={args.lr})", flush=True)
        else:
            print(f"[lr] decay: cosine  T_max={total_epochs} epochs  "
                  f"eta_min=1e-5  iter_per_epoch={iter_per_epoch}",
                  flush=True)

    # VAE on EVERY rank (needed for distributed FID decode), kept on CPU and
    # moved to GPU only when decoding -> zero persistent GPU cost.
    vae = AutoencoderKL.from_pretrained(args.vae_id, torch_dtype=torch.float16)
    vae.eval().requires_grad_(False)

    # In-training FID setup -- on ALL ranks (distributed). Logging is main-only.
    fid_inception = None
    fid_mu_r = fid_sig_r = None
    fid_logger = None
    fid_ready = False
    if args.fid_every > 0:
        if not args.fid_stat_path or not os.path.exists(args.fid_stat_path):
            if is_main:
                print("[fid] WARNING: --fid_every > 0 but --fid_stat_path is "
                      f"missing ({args.fid_stat_path}); in-training FID "
                      "DISABLED. Create it with "
                      "pytorch_fid/compute_stat_from_folder.py.", flush=True)
        else:
            try:
                from vanila_lfm.pytorch_fid.inception import InceptionV3
                fid_inception = InceptionV3([3]).eval()   # CPU; -> GPU per eval
                for p in fid_inception.parameters():
                    p.requires_grad_(False)
                fid_mu_r, fid_sig_r = _load_fid_stats(args.fid_stat_path)
                if is_main:
                    fid_logger = FidLogger(fid_csv_path)
                fid_ready = True
                if is_main:
                    print(f"[fid] in-training FID ON (distributed) | every "
                          f"{args.fid_every} steps | {args.fid_num_samples} "
                          f"samples | nfe={args.fid_nfe} | "
                          f"stat={args.fid_stat_path}", flush=True)
            except Exception as e:
                fid_ready = False
                if is_main:
                    print(f"[fid] WARNING: could not initialise in-training FID "
                          f"({type(e).__name__}: {e}); DISABLED.", flush=True)

    model, optimizer, loader = accelerator.prepare(model, optimizer, loader)

    # Loss logger -- main rank only
    loss_logger = LossLogger(loss_csv_path) if is_main else None

    start_step = 0
    if args.resume is not None:
        if is_main:
            print(f"[resume] loading {args.resume}", flush=True)
        ckpt = torch.load(args.resume, map_location="cpu")
        accelerator.unwrap_model(model).load_state_dict(ckpt["model"])
        ema_model.load_state_dict(ckpt["ema"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = ckpt.get("step", 0)
        # Recompute scheduler state to match resumed step. CosineAnnealingLR
        # is deterministic in epoch count, so calling step() the right
        # number of times reproduces its state exactly.
        if lr_scheduler is not None and start_step > 0:
            n_epochs_done = start_step // iter_per_epoch
            for _ in range(n_epochs_done):
                lr_scheduler.step()
            if is_main:
                print(f"[resume] scheduler advanced by {n_epochs_done} "
                      f"epoch(s); current lr="
                      f"{optimizer.param_groups[0]['lr']:.3e}", flush=True)
        if is_main:
            print(f"[resume] resumed at step {start_step}", flush=True)

    latent_shape = (args.num_in_channels,
                    args.image_size // args.f, args.image_size // args.f)
    grid_nrow = max(1, int(math.sqrt(args.n_sample_grid)))

    model.train()
    global_step = start_step
    t_window = time.time()
    data_iter = iter(loader)

    pbar = tqdm(
        total=args.num_iter,
        initial=start_step,
        desc=f"[{args.algo}]",
        dynamic_ncols=True,
        disable=not is_main,
        smoothing=0.05,
    )

    while global_step < args.num_iter:
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            batch = next(data_iter)

        if dataset.has_saliency:
            z_0, sal = batch
            z_0 = z_0.to(device, non_blocking=True)
            sal = sal.to(device, non_blocking=True)
        else:
            z_0 = batch.to(device, non_blocking=True)
            sal = None

        B = z_0.shape[0]
        z_1 = torch.randn_like(z_0)
        t = torch.rand(B, device=device)
        if args.algo == "si_z":
            # gamma'(t) for sqrt(t(1-t)) is singular only at the endpoints.
            # This affine remapping keeps t uniform on the open numerical
            # interval while changing the intended U[0,1] law negligibly.
            t = args.si_time_eps + (1.0 - 2.0 * args.si_time_eps) * t

        x_t, v_star = path_fn(z_0, z_1, t, saliency=sal)

        with accelerator.accumulate(model):
            v_pred = model(t, x_t, None)
            loss = F.mse_loss(v_pred, v_star)

            maybe_warmup_lr(optimizer, global_step, args.warmup_steps, args.lr)
            optimizer.zero_grad(set_to_none=True)
            accelerator.backward(loss)
            if args.grad_clip > 0 and accelerator.sync_gradients:
                accelerator.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

        if accelerator.sync_gradients:
            ema_update(ema_model, accelerator.unwrap_model(model),
                       args.ema_decay)

        global_step += 1

        # Step cosine scheduler at epoch boundary (LFM-exact).
        if lr_scheduler is not None and global_step % iter_per_epoch == 0:
            lr_scheduler.step()

        if is_main:
            pbar.set_postfix(
                loss=f"{loss.item():.4f}",
                lr=f"{optimizer.param_groups[0]['lr']:.1e}",
            )
            pbar.update(1)

        # ── CSV log (every log_every) ──
        if is_main and global_step % args.log_every == 0:
            loss_logger.log(global_step, loss.item())
            dt = time.time() - t_window
            it_per_s = args.log_every / max(dt, 1e-9)
            tqdm.write(
                f"step {global_step:7d}  loss {loss.item():.4f}  "
                f"lr {optimizer.param_groups[0]['lr']:.2e}  "
                f"{it_per_s:.1f} it/s"
            )
            t_window = time.time()

        # ── Loss plot (every plot_every) ──
        if is_main and global_step % args.plot_every == 0:
            loss_logger.plot(
                loss_plot_path,
                title=f"{args.dataset_name} / {args.algo}  "
                      f"|  step {global_step}/{args.num_iter}  "
                      f"|  loss={loss.item():.4f}",
            )

        do_sample = (global_step % args.sample_every == 0
                     or global_step == args.num_iter)
        do_ckpt = (global_step % args.ckpt_every == 0
                   or global_step == args.num_iter)
        do_fid = (args.fid_every > 0
                  and (global_step % args.fid_every == 0
                       or global_step == args.num_iter))

        if is_main and do_sample:
            ema_model.eval()
            samples = sample_euler_lfm(
                ema_model,
                n_samples=args.n_sample_grid,
                latent_shape=latent_shape,
                num_steps=args.sample_nfe,
                device=device,
            )
            sample_path = os.path.join(
                sample_dir,
                f"sample_step{global_step:07d}_nfe{args.sample_nfe}.png",
            )
            vae.to(device)
            decode_and_save_grid(vae, samples, dataset.scale_factor,
                                 sample_path, nrow=grid_nrow)
            vae.to("cpu")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            tqdm.write(f"[sample] saved {sample_path}")

        if is_main and do_ckpt:
            ckpt_path = os.path.join(ckpt_dir, f"ckpt_step{global_step:07d}.pt")
            torch.save({
                "model": accelerator.unwrap_model(model).state_dict(),
                "ema": ema_model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "step": global_step,
                "args": vars(args),
            }, ckpt_path)
            prune_old_ckpts(ckpt_dir, args.keep_last_ckpts)
            tqdm.write(f"[ckpt] saved {ckpt_path}")

        if do_fid and fid_ready:
            try:
                t_fid = time.time()
                fid_val = compute_fid_distributed(
                    accelerator,
                    ema_model, vae, fid_inception, fid_mu_r, fid_sig_r,
                    n_samples=args.fid_num_samples,
                    latent_shape=latent_shape,
                    num_steps=args.fid_nfe,
                    scale_factor=dataset.scale_factor,
                    device=device,
                    batch_size=args.fid_batch,
                    seed=args.fid_seed,
                )
                if is_main and fid_val is not None:
                    fid_logger.log(global_step, fid_val)
                    fid_logger.plot(
                        fid_plot_path,
                        title=f"{args.dataset_name} / {args.algo}  |  "
                              f"FID ({args.fid_num_samples} samples, "
                              f"nfe={args.fid_nfe})",
                    )
                    tqdm.write(f"[fid] step {global_step:7d}  "
                               f"FID={fid_val:.4f}  "
                               f"({time.time() - t_fid:.0f}s)")
            except Exception as e:
                msg = str(e).lower()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if "out of memory" in msg or "cuda" in msg:
                    fid_ready = False      # disable to protect the run
                    if is_main:
                        tqdm.write(f"[fid] WARNING: OOM/CUDA error at step "
                                   f"{global_step}; in-training FID DISABLED "
                                   f"for the rest of the run. Lower "
                                   f"--fid_batch / --fid_num_samples and "
                                   f"restart to re-enable. ({type(e).__name__})")
                elif is_main:
                    tqdm.write(f"[fid] WARNING: FID eval failed at step "
                               f"{global_step} ({type(e).__name__}: {e})")

        if do_sample or do_ckpt or do_fid:
            accelerator.wait_for_everyone()

    # Final loss plot render so loss.png reflects the last step.
    if is_main and loss_logger is not None:
        loss_logger.plot(
            loss_plot_path,
            title=f"{args.dataset_name} / {args.algo}  |  "
                  f"final step {global_step}/{args.num_iter}",
        )
    if is_main and fid_logger is not None and fid_logger.steps:
        fid_logger.plot(
            fid_plot_path,
            title=f"{args.dataset_name} / {args.algo}  |  FID  "
                  f"(final step {global_step})",
        )

    pbar.close()
    if is_main:
        print(f"[done] {global_step} iterations complete.", flush=True)


if __name__ == "__main__":
    main()
