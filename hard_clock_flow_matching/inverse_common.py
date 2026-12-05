"""
inverse_common.py

Shared core for solving imaging inverse problems with our latent
flow-matching prior (FlowDPS and Latent PnP-Flow build on top of this).

CONVENTION (identical to train_flow_latent.py / sample.py / flow_path.py):
    x_0 = DATA  (t=0),  x_1 = NOISE (t=1)
    x_t = (1 - t) x_0 + t x_1,    v* = x_1 - x_0
    model call: model(t_batch, x_t, None)         # unconditional, label=None
    sampling time runs t: 1 -> 0  (noise -> data)

Because our path == FlowDPS's affine linear flow (a_t=1-t, b_t=t,
x_0=data, x_1=noise), the flow-Tweedie estimates are:
    x0_hat(z, t) = z - t      * v_theta(t, z)     # E[data  | z_t]  (clean latent)
    x1_hat(z, t) = z + (1 - t)* v_theta(t, z)     # E[noise | z_t]
PnP-Flow's denoiser D(x) = x - t*v_theta is the SAME clean estimator
(its paper-time s = 1 - t; we only ever call the model at our time t).

This module provides, all in fp32:
    * prior/VAE loading (reuses sample.load_state_and_args + create_network)
    * encode/decode with scale_factor; a grad-enabled decode for fidelity
    * the denoiser core (velocity, x0_hat, x1_hat)
    * a t-schedule (with optional SD3-style shift; default = none)
    * differentiable pixel-space degradation operators A (the measurement
      model y = A x + n); fidelity loss/grad that backprops ONLY through
      the VAE decoder (the model forward stays no_grad)
    * image I/O ([-1,1] domain) and PSNR/SSIM/LPIPS metrics

All images live in the [-1, 1] domain internally (matching extract_latents
normalization and the VAE decode range); we only map to [0, 1] for saving
and metric computation.
"""

import os
import sys
import math
import warnings

import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from PIL import Image

# Reuse the verified loader/architecture from the existing repo.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hard_clock_flow_matching.sample import load_state_and_args, parse_args as _sample_parse_args  # noqa: E402
from vanila_lfm.models import create_network  # noqa: E402
from diffusers.models import AutoencoderKL  # noqa: E402


# ─────────────────────────────────────────────────────────────────────────────
# Prior (flow model) + VAE loading
# ─────────────────────────────────────────────────────────────────────────────
def _loader_namespace(checkpoint, strict_load=True):
    """Build the CLI namespace that sample.load_state_and_args expects.

    For our train_flow_latent.py checkpoints the architecture is read from
    ckpt['args'], so these CLI defaults are overridden; we only need a valid
    namespace object.
    """
    argv_bak = sys.argv
    sys.argv = ["sample.py", "--checkpoint", checkpoint,
                "--output_dir", "/tmp/_inv_dummy", "--num_samples", "1"]
    try:
        cli = _sample_parse_args()
    finally:
        sys.argv = argv_bak
    cli.strict_load = strict_load
    return cli


def load_prior(checkpoint, device, strict_load=True, is_main=True):
    """Returns (model, model_ns). Weights are EMA when present. Frozen + eval."""
    cli = _loader_namespace(checkpoint, strict_load)
    state_dict, model_ns = load_state_and_args(checkpoint, cli, is_main=is_main)
    model = create_network(model_ns).to(device)
    missing, unexpected = model.load_state_dict(state_dict, strict=strict_load)
    if is_main and (missing or unexpected):
        print(f"[load] missing={len(missing)} unexpected={len(unexpected)}",
              flush=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    del state_dict
    return model, model_ns


def load_vae(vae_id, device):
    """Load SD-VAE in fp32 (LFM: fp16 measurably hurts), frozen + eval."""
    vae = AutoencoderKL.from_pretrained(vae_id)
    vae.eval().requires_grad_(False).to(device)
    return vae


def latent_shape_from_ns(model_ns):
    return (model_ns.num_in_channels,
            model_ns.image_size // model_ns.f,
            model_ns.image_size // model_ns.f)


# ─────────────────────────────────────────────────────────────────────────────
# VAE encode / decode  (scale_factor convention from sample.py / train)
# ─────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def decode(vae, z, scale_factor):
    """latent -> image in approx [-1, 1].  Matches sample.decode_and_save."""
    return vae.decode((z / scale_factor).to(torch.float32)).sample


def decode_grad(vae, z, scale_factor):
    """Grad-enabled decode. VAE params are frozen, but grad flows to input z.

    Caller is responsible for an enable_grad context and z.requires_grad_.
    """
    return vae.decode((z / scale_factor).to(torch.float32)).sample


@torch.no_grad()
def encode(vae, x, scale_factor):
    """image in [-1, 1] -> latent (posterior mean), * scale_factor."""
    return vae.encode(x.to(torch.float32)).latent_dist.mean * scale_factor


# ─────────────────────────────────────────────────────────────────────────────
# Denoiser core (shared by both solvers)
# ─────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def velocity(model, t, z):
    """v_theta(t, z, None). `t` is a python float in [0, 1] (broadcast to [B])."""
    t_batch = torch.full((z.shape[0],), float(t), device=z.device, dtype=z.dtype)
    return model(t_batch, z, None)


@torch.no_grad()
def x0_hat(model, t, z):
    """Clean-data latent estimate E[data | z_t] = z - t * v_theta(t, z)."""
    return z - float(t) * velocity(model, t, z)


@torch.no_grad()
def x1_hat(model, t, z):
    """Noise latent estimate E[noise | z_t] = z + (1 - t) * v_theta(t, z)."""
    return z + (1.0 - float(t)) * velocity(model, t, z)


# ─────────────────────────────────────────────────────────────────────────────
# Time schedule:  t from 1 -> 0, length nfe+1 (consecutive (t, t_next) pairs).
# shift = SD3-style timestep shift; default 1.0 (= none), since our model was
# trained with t ~ U[0,1].
# ─────────────────────────────────────────────────────────────────────────────
def make_schedule(nfe, shift=1.0):
    ts = torch.linspace(1.0, 0.0, nfe + 1)
    if shift != 1.0:
        ts = shift * ts / (1.0 + (shift - 1.0) * ts)
    return ts.tolist()


# ─────────────────────────────────────────────────────────────────────────────
# Degradation operators (measurement model y = A x + n), x,y in [-1, 1].
# Each exposes:
#   A(x)                      -> forward measurement (differentiable)
#   measure(x, sigma, gen)    -> y = A x + n  (inpaint keeps holes exactly 0)
#   naive_adjoint(y)          -> a cheap A^T-ish image for init/visualization
# A single fidelity F = 0.5 * ||A(x) - y||^2 / sigma^2 works for all ops.
# ─────────────────────────────────────────────────────────────────────────────
class _MaskOp:
    """Shared logic for box / random inpainting. mask: 1=observed, 0=hole."""
    def __init__(self, mask):
        self.mask = mask  # (1,1,H,W)

    def A(self, x):
        return x * self.mask

    def measure(self, x, sigma, gen=None):
        eps = torch.randn(x.shape, device=x.device, generator=gen)
        return self.mask * (x + sigma * eps)  # noise on observed pixels only

    def naive_adjoint(self, y):
        return y  # holes are already 0


class BoxInpaint(_MaskOp):
    def __init__(self, image_size, box_size, device):
        m = torch.ones(1, 1, image_size, image_size, device=device)
        c = image_size // 2
        h = box_size // 2
        m[..., c - h:c - h + box_size, c - h:c - h + box_size] = 0.0
        super().__init__(m)


class RandomInpaint(_MaskOp):
    def __init__(self, image_size, mask_ratio, device, mask_seed=0):
        # Fixed mask (seeded) so all test images share the same operator.
        g = torch.Generator(device="cpu").manual_seed(mask_seed)
        m = (torch.rand(1, 1, image_size, image_size, generator=g) > mask_ratio)
        super().__init__(m.float().to(device))


class SuperResAvgPool:
    def __init__(self, scale):
        self.s = scale

    def A(self, x):
        return F.avg_pool2d(x, self.s)

    def measure(self, x, sigma, gen=None):
        y = self.A(x)
        return y + sigma * torch.randn(y.shape, device=y.device, generator=gen)

    def naive_adjoint(self, y):
        return F.interpolate(y, scale_factor=self.s, mode="nearest")


class SuperResBicubic:
    def __init__(self, scale, image_size):
        self.s = scale
        self.size = image_size

    def A(self, x):
        return F.interpolate(x, scale_factor=1.0 / self.s, mode="bicubic",
                             align_corners=False, antialias=True)

    def measure(self, x, sigma, gen=None):
        y = self.A(x)
        return y + sigma * torch.randn(y.shape, device=y.device, generator=gen)

    def naive_adjoint(self, y):
        return F.interpolate(y, size=(self.size, self.size), mode="bicubic",
                             align_corners=False)


class GaussianBlur:
    def __init__(self, ksize, sigma, device):
        ax = torch.arange(ksize, dtype=torch.float32) - (ksize - 1) / 2.0
        k1 = torch.exp(-(ax ** 2) / (2.0 * sigma ** 2))
        k1 = k1 / k1.sum()
        k2 = torch.outer(k1, k1)
        self.kernel = k2.view(1, 1, ksize, ksize).repeat(3, 1, 1, 1).to(device)
        self.ksize = ksize

    def A(self, x):
        p = self.ksize // 2
        x = F.pad(x, (p, p, p, p), mode="reflect")
        return F.conv2d(x, self.kernel, groups=3)

    def measure(self, x, sigma, gen=None):
        y = self.A(x)
        return y + sigma * torch.randn(y.shape, device=y.device, generator=gen)

    def naive_adjoint(self, y):
        return y


class MotionBlur:
    """Simplified linear motion kernel (a normalized line at `angle_deg`).

    *** 확인 필요 ***: This is NOT guaranteed to match FlowDPS's exact motion
    kernel (their ksize=61, intensity=0.5 generator). Verify against their
    kernel before reporting motion-deblur numbers.
    """
    def __init__(self, ksize, angle_deg, device):
        k = torch.zeros(ksize, ksize, dtype=torch.float32)
        c = ksize // 2
        theta = math.radians(angle_deg)
        dx, dy = math.cos(theta), math.sin(theta)
        for r in range(-c, c + 1):
            x = int(round(c + r * dx))
            y = int(round(c + r * dy))
            if 0 <= x < ksize and 0 <= y < ksize:
                k[y, x] = 1.0
        k = k / k.sum()
        self.kernel = k.view(1, 1, ksize, ksize).repeat(3, 1, 1, 1).to(device)
        self.ksize = ksize

    def A(self, x):
        p = self.ksize // 2
        x = F.pad(x, (p, p, p, p), mode="reflect")
        return F.conv2d(x, self.kernel, groups=3)

    def measure(self, x, sigma, gen=None):
        y = self.A(x)
        return y + sigma * torch.randn(y.shape, device=y.device, generator=gen)

    def naive_adjoint(self, y):
        return y


class Colorization:
    """Grayscale measurement y = luminance(x), 1 channel.

    *** 확인 필요 ***: Very ill-posed; good for the diversity story. Confirm
    luminance weights / channel handling vs. whatever convention we adopt.
    """
    W = (0.299, 0.587, 0.114)

    def __init__(self, device):
        self.w = torch.tensor(self.W, device=device).view(1, 3, 1, 1)

    def A(self, x):
        return (x * self.w).sum(dim=1, keepdim=True)

    def measure(self, x, sigma, gen=None):
        y = self.A(x)
        return y + sigma * torch.randn(y.shape, device=y.device, generator=gen)

    def naive_adjoint(self, y):
        return y.repeat(1, 3, 1, 1)


def get_degradation(task, image_size, device, **kw):
    if task == "box_inpaint":
        return BoxInpaint(image_size, int(kw.get("box_size", 80)), device)
    if task == "random_inpaint":
        return RandomInpaint(image_size, float(kw.get("mask_ratio", 0.7)),
                             device, int(kw.get("mask_seed", 0)))
    if task == "sr_avgpool":
        return SuperResAvgPool(int(kw.get("scale", 8)))
    if task == "sr_bicubic":
        return SuperResBicubic(int(kw.get("scale", 8)), image_size)
    if task == "deblur_gauss":
        return GaussianBlur(int(kw.get("blur_ksize", 61)),
                            float(kw.get("blur_sigma", 3.0)), device)
    if task == "deblur_motion":
        return MotionBlur(int(kw.get("blur_ksize", 61)),
                          float(kw.get("motion_angle", 45.0)), device)
    if task == "colorization":
        return Colorization(device)
    raise ValueError(f"unknown task: {task!r}")


# ─────────────────────────────────────────────────────────────────────────────
# Data fidelity (backprops through the VAE decoder only)
# ─────────────────────────────────────────────────────────────────────────────
def fidelity_grad(vae, z, deg, y, scale_factor):
    """Returns (grad_z, loss) for F(z) = 0.5 * mean( (A(decode(z)) - y)^2 ).

    IMPORTANT (step-size sanity):
      * MEAN over measurement elements (not sum) -> gradient scale ~O(residual),
        so a single learning rate works across tasks/resolutions.
      * Measurement noise sigma is NOT folded in here. sigma only controls how
        y was synthesized; the optimization step size (dc_lr for FlowDPS,
        pnp_lr*gamma for PnP-Flow) is the ONLY knob. (FlowDPS's data-consistency
        objective is the plain residual argmin ||y - A D(z)||^2, no 1/sigma^2.)
    Gradient flows through the decoder to z only; the flow model is untouched.
    Safe to call inside an outer torch.no_grad() (enable_grad re-enables).
    """
    with torch.enable_grad():
        z = z.detach().requires_grad_(True)
        x = decode_grad(vae, z, scale_factor)
        r = deg.A(x) - y
        loss = 0.5 * (r ** 2).mean()
        g, = torch.autograd.grad(loss, z)
    return g.detach(), float(loss.detach())


def data_consistency_solve(vae, z_init, deg, y, scale_factor, n_steps, lr,
                           grad_normalize=True):
    """argmin_z 0.5*mean((A(decode(z)) - y)^2) by `n_steps` GD from z_init.

    Used by FlowDPS for the clean-estimate update (paper: a few GD/CG steps).
    With grad_normalize (default), each gradient is RMS-normalized so `lr` is
    the per-step latent move, decoupled from the decoder-Jacobian scale (same
    convention as the PnP-Flow step) -- otherwise the raw mean-loss gradient is
    tiny and data consistency is far too weak.
    """
    z = z_init
    for _ in range(n_steps):
        g, _ = fidelity_grad(vae, z, deg, y, scale_factor)
        if grad_normalize:
            g = g / (g.pow(2).mean().sqrt() + 1e-8)
        z = z - lr * g
    return z


# ─────────────────────────────────────────────────────────────────────────────
# Image I/O ([-1, 1] domain) — matches extract_latents preprocessing.
# ─────────────────────────────────────────────────────────────────────────────
def make_load_transform(image_size):
    return T.Compose([
        T.Resize(image_size, interpolation=T.InterpolationMode.BILINEAR),
        T.CenterCrop(image_size),
        T.ToTensor(),
        T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),  # [0,1] -> [-1,1]
    ])


def load_image(path, transform):
    img = Image.open(path).convert("RGB")
    return transform(img)  # (3,H,W) in [-1,1]


def to01(x):
    return ((x + 1.0) / 2.0).clamp(0.0, 1.0)


def save_image01(x_m11, path):
    """x in [-1,1] -> save PNG in [0,1] (lossless, for PSNR/SSIM/LPIPS)."""
    torchvision.utils.save_image(to01(x_m11.detach().cpu().float()), path)


# ─────────────────────────────────────────────────────────────────────────────
# Metrics (PSNR, SSIM local impl, optional LPIPS)
# ─────────────────────────────────────────────────────────────────────────────
def psnr(pred_m11, gt_m11, eps=1e-10):
    """PSNR on [0,1], per-image. Inputs in [-1,1]; shapes (B,3,H,W) or (3,H,W)."""
    p, g = to01(pred_m11), to01(gt_m11)
    if p.ndim == 3:
        p, g = p.unsqueeze(0), g.unsqueeze(0)
    mse = ((p - g) ** 2).flatten(1).mean(dim=1)
    return (10.0 * torch.log10(1.0 / (mse + eps))).tolist()


def _gaussian_window(ksize=11, sigma=1.5, channels=3, device="cpu"):
    ax = torch.arange(ksize, dtype=torch.float32, device=device) - (ksize - 1) / 2.0
    g = torch.exp(-(ax ** 2) / (2.0 * sigma ** 2))
    g = g / g.sum()
    w = torch.outer(g, g)
    return w.view(1, 1, ksize, ksize).repeat(channels, 1, 1, 1)


def ssim(pred_m11, gt_m11, ksize=11, sigma=1.5):
    """Standard SSIM on [0,1], gaussian window, per-image mean over channels."""
    p, g = to01(pred_m11), to01(gt_m11)
    if p.ndim == 3:
        p, g = p.unsqueeze(0), g.unsqueeze(0)
    C = p.shape[1]
    win = _gaussian_window(ksize, sigma, C, p.device)
    pad = ksize // 2

    def filt(x):
        return F.conv2d(F.pad(x, (pad, pad, pad, pad), mode="reflect"),
                        win, groups=C)

    mu_p, mu_g = filt(p), filt(g)
    mu_p2, mu_g2, mu_pg = mu_p ** 2, mu_g ** 2, mu_p * mu_g
    sig_p = filt(p * p) - mu_p2
    sig_g = filt(g * g) - mu_g2
    sig_pg = filt(p * g) - mu_pg
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * mu_pg + c1) * (2 * sig_pg + c2)) / \
        ((mu_p2 + mu_g2 + c1) * (sig_p + sig_g + c2))
    return s.flatten(1).mean(dim=1).tolist()


def make_lpips(device, net="alex"):
    """Returns a callable lpips(pred_m11, gt_m11) -> list[float], or None.

    Requires the `lpips` pip package (weights fetched from github on first use).
    """
    try:
        import lpips as _lpips
    except Exception as e:  # pragma: no cover
        warnings.warn(f"lpips unavailable ({e}); LPIPS will be skipped.")
        return None
    net_fn = _lpips.LPIPS(net=net).to(device).eval()
    for p in net_fn.parameters():
        p.requires_grad_(False)

    @torch.no_grad()
    def _fn(pred_m11, gt_m11):
        p, g = pred_m11.to(device), gt_m11.to(device)
        if p.ndim == 3:
            p, g = p.unsqueeze(0), g.unsqueeze(0)
        d = net_fn(p, g)  # lpips expects [-1,1]
        return d.flatten().tolist()

    return _fn
