#!/usr/bin/env python
"""saliency.py - foreground saliency backends for fg_hard_clock.

All extractors expose a uniform call:
    extractor(images, output_size) -> [B, 1, Ho, Wo] float32 in [0, 1]
where `images` is [B, 3, H, W] in either [-1, 1] or [0, 1]. HIGH value =
foreground (no inversion: LFM-convention fg_hard_clock maps high saliency
-> high q -> large tau -> settles to data first during t=1->0 sampling).

Backends:
  u2net             : U^2-Net salient object detection (Qin et al. 2020) via
                      the `rembg` package. Clean semantic foreground masks.
                      RECOMMENDED for the "foreground-first" ablation.
                          pip install rembg onnxruntime-gpu
  rmbg              : BRIA RMBG-1.4 via `transformers` (batched, GPU).
                      Modern matting model, very clean. Non-commercial license.
                          pip install transformers
  spectral_residual : FFT-based (Hou & Zhang 2007). No model. Edge/detail
                      oriented -- NOT clean foreground. Reference / fallback.

The chosen backend is run once at extraction time; the resulting 32x32 map is
stored in the latents .pt, so training cost is unaffected by the choice.
"""
import torch
import torch.nn.functional as F


def _to_uint8_hwc_list(images):
    """[B,3,H,W] in [-1,1] or [0,1] -> list of HWC uint8 numpy arrays."""
    import numpy as np
    x = images.detach().float().cpu()
    if x.min() < -0.01:                      # assume [-1, 1]
        x = (x + 1.0) / 2.0
    x = (x.clamp(0, 1) * 255).round().to(torch.uint8)
    return [x[i].permute(1, 2, 0).numpy() for i in range(x.shape[0])]


def _per_sample_minmax(sal):
    B = sal.shape[0]
    flat = sal.reshape(B, -1)
    mn = flat.min(dim=1, keepdim=True).values[..., None, None]
    mx = flat.max(dim=1, keepdim=True).values[..., None, None]
    return (sal - mn) / (mx - mn + 1e-8)


# ---------------------------------------------------------------------------
# 1) U^2-Net via rembg  (recommended)
# ---------------------------------------------------------------------------
class U2NetSaliency:
    name = "u2net"

    def __init__(self, model_name="u2net", **_):
        # model_name options: "u2net" (full, best), "u2netp" (light),
        # "isnet-general-use" (DIS, very sharp).
        from rembg import new_session
        self.session = new_session(model_name)
        self.model_name = model_name

    @torch.no_grad()
    def __call__(self, images, output_size):
        import numpy as np
        from PIL import Image
        from rembg import remove
        arrs = _to_uint8_hwc_list(images)
        masks = []
        for arr in arrs:
            pil = Image.fromarray(arr, mode="RGB")
            m = remove(pil, session=self.session,
                       only_mask=True, post_process_mask=True)  # PIL 'L'
            t = torch.from_numpy(np.asarray(m, dtype=np.float32)) / 255.0
            masks.append(t.unsqueeze(0))                         # [1,H,W]
        sal = torch.stack(masks, dim=0)                          # [B,1,H,W]
        if sal.shape[-2:] != tuple(output_size):
            sal = F.adaptive_avg_pool2d(sal, output_size)
        return sal.clamp(0, 1)


# ---------------------------------------------------------------------------
# 2) BRIA RMBG-1.4 via transformers  (batched GPU, optional)
# ---------------------------------------------------------------------------
class RMBGSaliency:
    name = "rmbg"

    def __init__(self, model_id="briaai/RMBG-1.4", device="cuda",
                 infer_size=1024, **_):
        from transformers import AutoModelForImageSegmentation
        self.model = AutoModelForImageSegmentation.from_pretrained(
            model_id, trust_remote_code=True).eval().to(device)
        self.device = device
        self.infer_size = int(infer_size)

    @torch.no_grad()
    def __call__(self, images, output_size):
        x = images.detach().float()
        if x.min() < -0.01:
            x = (x + 1.0) / 2.0                  # -> [0,1]
        x = x.clamp(0, 1).to(self.device)
        xr = F.interpolate(x, size=(self.infer_size, self.infer_size),
                           mode="bilinear", align_corners=False)
        xr = (xr - 0.5) / 1.0                    # RMBG-1.4 normalization
        out = self.model(xr)
        # transformers RMBG returns a list of multi-scale logits; finest last.
        logits = out[-1] if isinstance(out, (list, tuple)) else out
        if isinstance(logits, (list, tuple)):
            logits = logits[-1]
        sal = logits.sigmoid()                   # [B,1,infer,infer]
        sal = F.interpolate(sal, size=tuple(output_size),
                            mode="bilinear", align_corners=False)
        return _per_sample_minmax(sal).clamp(0, 1).cpu()


# ---------------------------------------------------------------------------
# 3) Spectral residual (Hou & Zhang 2007)  (no model; reference/fallback)
# ---------------------------------------------------------------------------
class SpectralResidualSaliency:
    name = "spectral_residual"

    def __init__(self, **_):
        pass

    @torch.no_grad()
    def __call__(self, images, output_size):
        gray = images.float().mean(dim=1, keepdim=True)
        f = torch.fft.fft2(gray)
        log_amp = torch.log(f.abs() + 1e-8)
        phase = f.angle()
        avg = F.avg_pool2d(log_amp, kernel_size=3, stride=1, padding=1)
        recon = torch.fft.ifft2(torch.exp(log_amp - avg) * torch.exp(1j * phase))
        sal = recon.abs().pow(2)
        sal = F.avg_pool2d(sal, kernel_size=7, stride=1, padding=3)
        sal = _per_sample_minmax(sal)
        if sal.shape[-2:] != tuple(output_size):
            sal = F.adaptive_avg_pool2d(sal, output_size)
        return sal


_BACKENDS = {
    "u2net": U2NetSaliency,
    "rmbg": RMBGSaliency,
    "spectral_residual": SpectralResidualSaliency,
}


def get_saliency_extractor(method="u2net", **kwargs):
    """Factory. method in {u2net, rmbg, spectral_residual}."""
    method = method.lower()
    if method not in _BACKENDS:
        raise ValueError(
            f"Unknown saliency method {method!r}. "
            f"Choose from: {', '.join(_BACKENDS)}."
        )
    return _BACKENDS[method](**kwargs)
