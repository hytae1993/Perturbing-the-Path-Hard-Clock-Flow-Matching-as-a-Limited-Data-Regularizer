"""pytorch_fid/metrics.py

LFM-compatible image-generation metrics.

  FID    (always)
         InceptionV3 (use_fid_inception=True), pool3 features (2048-dim).
         Replicates LFM's pytorch_fid/fid_score.py.

  Recall (default ON; toggle off with --compute_recall=0)
         Improved Recall (Kynkäänniemi et al. 2019), k-NN manifold-based.
         Uses VGG-16 FC2 features, **L2-normalized to unit length per
         image** as the paper specifies. Real and fake are subsampled
         to the same count (default: min of the two) so fake-side k-NN
         radii are not artificially compressed by extra samples.

  IS     (optional, --compute_is)
         Uninformative on face datasets; OFF by default.

Output JSON:
    {"fid", "recall", "is_mean", "is_std",
     "num_fake", "num_real", "num_pr_samples",
     "fake_path", "algo", "method", "nfe",
     "stats_source", "recall_features"}
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from PIL import Image
from scipy import linalg
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vanila_lfm.pytorch_fid.inception import InceptionV3, fid_inception_v3  # noqa: E402


# ─────────────────────────────────────────────────────────────────────────────
# Dataset: ToTensor only; the models do their own resize.
# ─────────────────────────────────────────────────────────────────────────────
class _ImgFolder(Dataset):
    EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp",
            ".pgm", ".ppm", ".tif", ".tiff")

    def __init__(self, folder, max_n=None, resize=None):
        paths = sorted(
            p for p in glob.glob(os.path.join(folder, "*"))
            if p.lower().endswith(self.EXTS)
        )
        if not paths:
            paths = sorted(
                p for p in glob.glob(os.path.join(folder, "**", "*"),
                                     recursive=True)
                if os.path.isfile(p) and p.lower().endswith(self.EXTS)
            )
        if not paths:
            raise RuntimeError(f"No images under {folder}")
        if max_n is not None and len(paths) > max_n:
            paths = paths[:max_n]
        self.paths = paths
        # If resize is given, Resize(shorter side)->CenterCrop(square) so that
        # variable-size source images (e.g. LSUN) can be collated into a
        # batch. For already-square 256 datasets (CelebA-HQ/FFHQ) this is a
        # no-op. None keeps the legacy ToTensor-only behavior.
        if resize is not None and resize > 0:
            self.transform = transforms.Compose([
                transforms.Resize(resize),
                transforms.CenterCrop(resize),
                transforms.ToTensor(),
            ])
        else:
            self.transform = transforms.ToTensor()

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.transform(img)


# ─────────────────────────────────────────────────────────────────────────────
# Inception (FID, optionally IS)
# ─────────────────────────────────────────────────────────────────────────────
class _InceptionFID(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = InceptionV3([3]).eval()
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x):
        return self.net(x)[0].flatten(1), None


class _InceptionFIDPlusIS(nn.Module):
    def __init__(self):
        super().__init__()
        self.inception = fid_inception_v3().eval()
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x):
        x = F.interpolate(x, size=(299, 299),
                          mode="bilinear", align_corners=False)
        x = 2 * x - 1
        m = self.inception
        x = m.Conv2d_1a_3x3(x); x = m.Conv2d_2a_3x3(x); x = m.Conv2d_2b_3x3(x)
        x = F.max_pool2d(x, kernel_size=3, stride=2)
        x = m.Conv2d_3b_1x1(x); x = m.Conv2d_4a_3x3(x)
        x = F.max_pool2d(x, kernel_size=3, stride=2)
        x = m.Mixed_5b(x); x = m.Mixed_5c(x); x = m.Mixed_5d(x)
        x = m.Mixed_6a(x); x = m.Mixed_6b(x); x = m.Mixed_6c(x)
        x = m.Mixed_6d(x); x = m.Mixed_6e(x)
        x = m.Mixed_7a(x); x = m.Mixed_7b(x); x = m.Mixed_7c(x)
        feats = F.adaptive_avg_pool2d(x, output_size=(1, 1)).flatten(1)
        probs = F.softmax(m.fc(feats), dim=1)
        return feats, probs


# ─────────────────────────────────────────────────────────────────────────────
# VGG-16 FC2 features, L2-normalized per Kynkäänniemi 2019:
#   "4096-dimensional unit-length feature vector per image"
# ─────────────────────────────────────────────────────────────────────────────
class _VGG16FC2(nn.Module):
    def __init__(self):
        super().__init__()
        vgg = torchvision.models.vgg16(weights="IMAGENET1K_V1")
        self.features = vgg.features
        self.avgpool = vgg.avgpool
        # classifier: [Linear, ReLU, Dropout, Linear, ReLU, Dropout, Linear]
        #              FC1     -    -        FC2    -    -        FC3
        # Take through FC2 + ReLU.
        self.classifier = nn.Sequential(*list(vgg.classifier.children())[:5])
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer(
            "std",  torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        x = F.interpolate(x, size=(224, 224),
                          mode="bilinear", align_corners=False)
        x = (x - self.mean) / self.std
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)                       # (B, 4096), post-ReLU
        x = F.normalize(x, p=2, dim=1)               # L2 -> unit length
        return x


# ─────────────────────────────────────────────────────────────────────────────
# Extractors
# ─────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def _run_inception(folder, model, device, batch_size, num_workers,
                   max_n, desc, want_probs):
    ds = _ImgFolder(folder, max_n=max_n)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=True)
    feats = np.zeros((len(ds), 2048), dtype=np.float64)
    probs = np.zeros((len(ds), 1008), dtype=np.float32) if want_probs else None
    pos = 0
    for x in tqdm(loader, desc=f"{desc} inception ({len(ds)})",
                  dynamic_ncols=True):
        x = x.to(device, non_blocking=True)
        f, p = model(x)
        b = f.shape[0]
        feats[pos:pos + b] = f.cpu().numpy()
        if want_probs:
            probs[pos:pos + b] = p.cpu().numpy()
        pos += b
    return feats[:pos], (probs[:pos] if want_probs else None)


@torch.no_grad()
def _run_vgg(folder, model, device, batch_size, num_workers, max_n, desc,
             resize=None):
    ds = _ImgFolder(folder, max_n=max_n, resize=resize)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=True)
    feats = np.zeros((len(ds), 4096), dtype=np.float32)
    pos = 0
    for x in tqdm(loader, desc=f"{desc} vgg16 ({len(ds)})",
                  dynamic_ncols=True):
        x = x.to(device, non_blocking=True)
        f = model(x)
        b = f.shape[0]
        feats[pos:pos + b] = f.cpu().numpy()
        pos += b
    return feats[:pos]


# ─────────────────────────────────────────────────────────────────────────────
# Alternative recall feature nets (selected via --recall_feat_net).
#   vgg        : torchvision VGG-16 FC2, L2-normalized (default; _VGG16FC2)
#   inception  : InceptionV3 pool3 (2048-d), raw (FID backbone)
#   nvlabs_vgg : NVIDIA StyleGAN2-ADA vgg16.pt detector, 4096-d (most citable)
# ─────────────────────────────────────────────────────────────────────────────
class _InceptionRecall(nn.Module):
    """InceptionV3 pool3 (2048-d) features for the recall manifold."""

    def __init__(self):
        super().__init__()
        self.net = InceptionV3([3]).eval()
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x):
        return self.net(x)[0].flatten(1)


class _NVLabsVGG(nn.Module):
    """NVIDIA StyleGAN2-ADA VGG-16 feature detector (vgg16.pt, TorchScript).

    Returns the 4096-d features used by the official precision/recall.
    Expects images in [0, 1]; rescales to [0, 255] internally.
    """

    def __init__(self, path):
        super().__init__()
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"nvlabs_vgg requires vgg16.pt but it was not found at '{path}'. "
                f"Download it from the NVIDIA stylegan2-ada-pytorch release, "
                f"or use --recall_feat_net vgg.")
        self.net = torch.jit.load(path).eval()
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x):                       # x in [0, 1], NCHW
        x = (x * 255.0).clamp(0, 255)
        return self.net(x, return_features=True)


def build_recall_net(name, device, nvlabs_path=None):
    """Return (model, feature_dim) for the requested recall feature net."""
    if name == "vgg":
        return _VGG16FC2().to(device), 4096
    if name == "inception":
        return _InceptionRecall().to(device), 2048
    if name == "nvlabs_vgg":
        return _NVLabsVGG(nvlabs_path).to(device), 4096
    raise ValueError(f"unknown --recall_feat_net: {name}")


@torch.no_grad()
def _run_feats(folder, model, out_dim, device, batch_size, num_workers,
               max_n, desc, resize=None):
    """Generic feature extractor over an image folder -> (N, out_dim) float32."""
    ds = _ImgFolder(folder, max_n=max_n, resize=resize)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=True)
    feats = np.zeros((len(ds), out_dim), dtype=np.float32)
    pos = 0
    name = model.__class__.__name__
    for x in tqdm(loader, desc=f"{desc} {name} ({len(ds)})",
                  dynamic_ncols=True):
        x = x.to(device, non_blocking=True)
        f = model(x)
        b = f.shape[0]
        feats[pos:pos + b] = f.detach().cpu().numpy()
        pos += b
    return feats[:pos]


# ─────────────────────────────────────────────────────────────────────────────
# FID (LFM/pytorch_fid identical)
# ─────────────────────────────────────────────────────────────────────────────
def calculate_frechet_distance(mu1, sigma1, mu2, sigma2, eps=1e-6):
    mu1 = np.atleast_1d(mu1); mu2 = np.atleast_1d(mu2)
    sigma1 = np.atleast_2d(sigma1); sigma2 = np.atleast_2d(sigma2)
    assert mu1.shape == mu2.shape
    assert sigma1.shape == sigma2.shape

    diff = mu1 - mu2
    covmean = linalg.sqrtm(sigma1.dot(sigma2))
    if not np.isfinite(covmean).all():
        print(f"[fid] singular product; adding eps={eps} to diag", flush=True)
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))
    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            raise ValueError(
                f"Imaginary FID component: {np.max(np.abs(covmean.imag))}")
        covmean = covmean.real
    return float(diff.dot(diff)
                 + np.trace(sigma1) + np.trace(sigma2)
                 - 2 * np.trace(covmean))


def load_precomputed_stats(path):
    raw = np.load(path, allow_pickle=True)
    if hasattr(raw, "files"):
        return raw["mu"], raw["sigma"]
    if isinstance(raw, np.ndarray) and raw.dtype == object:
        d = raw.item()
        return d["mu"], d["sigma"]
    raise RuntimeError(f"Unknown stats format: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Inception Score
# ─────────────────────────────────────────────────────────────────────────────
def inception_score(probs, n_splits=10):
    N = probs.shape[0]
    n_splits = max(1, min(n_splits, N))
    chunk = N // n_splits
    scores = []
    for k in range(n_splits):
        part = probs[k * chunk:(k + 1) * chunk]
        py = part.mean(axis=0, keepdims=True) + 1e-16
        kl = (part * (np.log(part + 1e-16) - np.log(py))).sum(axis=1).mean()
        scores.append(np.exp(kl))
    return float(np.mean(scores)), float(np.std(scores))


# ─────────────────────────────────────────────────────────────────────────────
# Improved Recall (Kynkäänniemi 2019).
# Assumes unit-length input features (L2-normalized by _VGG16FC2).
# ─────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def _manifold_radii(features_np, k, batch_size, device, desc=""):
    feats = torch.from_numpy(features_np).to(device, dtype=torch.float32)
    n = feats.shape[0]
    radii = torch.zeros(n, device=device)
    for i in tqdm(range(0, n, batch_size),
                  desc=f"  {desc} radii ({n})", dynamic_ncols=True):
        chunk = feats[i:i + batch_size]
        dists = torch.cdist(chunk, feats)
        topk, _ = dists.topk(k + 1, dim=1, largest=False)
        radii[i:i + batch_size] = topk[:, k]
    return radii


@torch.no_grad()
def recall_only(real_feats, fake_feats, k=3, batch_size=10000, device="cuda"):
    n_real, n_fake = real_feats.shape[0], fake_feats.shape[0]
    print(f"[recall] n_real={n_real}  n_fake={n_fake}  k={k}", flush=True)
    print(f"[recall] feature norms: real={np.linalg.norm(real_feats, axis=1).mean():.4f}"
          f"  fake={np.linalg.norm(fake_feats, axis=1).mean():.4f}",
          flush=True)

    fake_r = _manifold_radii(fake_feats, k, batch_size, device, "fake")
    print(f"[recall] fake_radii median={fake_r.median().item():.4f}  "
          f"mean={fake_r.mean().item():.4f}  "
          f"max={fake_r.max().item():.4f}", flush=True)

    real = torch.from_numpy(real_feats).to(device, dtype=torch.float32)
    fake = torch.from_numpy(fake_feats).to(device, dtype=torch.float32)
    in_count = 0
    for i in tqdm(range(0, real.shape[0], batch_size),
                  desc="  recall   ", dynamic_ncols=True):
        chunk = real[i:i + batch_size]
        dists = torch.cdist(chunk, fake)
        covered = (dists <= fake_r[None, :]).any(dim=1)
        in_count += covered.sum().item()
    return float(in_count / real.shape[0])


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--fake_path", required=True)
    p.add_argument("--num_fake", type=int, default=50000)
    p.add_argument("--precomputed_stats", type=str, default=None)
    p.add_argument("--real_path", type=str, default=None)
    p.add_argument("--num_real", type=int, default=None)
    p.add_argument("--real_resize", type=int, default=0,
                   help="Resize+center-crop real images to this size before "
                        "VGG (Recall). Needed for variable-size datasets like "
                        "LSUN (use 256). 0 = no resize (OK for 256-square "
                        "datasets like CelebA-HQ/FFHQ).")
    p.add_argument("--cache_real", type=str, default=None)

    p.add_argument("--compute_recall", type=int, default=1)
    p.add_argument("--compute_is", action="store_true")
    p.add_argument("--is_splits", type=int, default=10)
    p.add_argument("--recall_k", type=int, default=3)
    p.add_argument("--recall_batch_size", type=int, default=10000)
    p.add_argument("--pr_num_samples", type=int, default=0,
                   help="Subsample real and fake to this size for recall. "
                        "Default 0 = min(num_real, num_fake). Use the same "
                        "count for both, per Kynkäänniemi 2019. Ignored when "
                        "--pr_no_equalize is set.")
    p.add_argument("--recall_feat_net", type=str, default="vgg",
                   choices=["vgg", "inception", "nvlabs_vgg"],
                   help="Feature network for the Recall manifold. "
                        "vgg (default, VGG-16 FC2 L2-normalized) / inception "
                        "(InceptionV3 pool3) / nvlabs_vgg (StyleGAN2-ADA "
                        "vgg16.pt, most citable).")
    p.add_argument("--recall_resize", type=int, default=None,
                   help="Resize+center-crop real images to this size before "
                        "the recall feature net. Falls back to --real_resize "
                        "when unset. Use 256 to match 256-res generations.")
    p.add_argument("--nvlabs_vgg_path", type=str, default="vgg16.pt",
                   help="Path to StyleGAN2-ADA vgg16.pt "
                        "(only used with --recall_feat_net nvlabs_vgg).")
    p.add_argument("--pr_no_equalize", action="store_true",
                   help="Do NOT subsample real/fake to equal size. Use ALL "
                        "real as query and ALL fake as manifold "
                        "(StyleGAN precision/recall style). Tends to raise "
                        "recall vs the equalized default.")

    p.add_argument("--batch_size", type=int, default=50)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--save_json", required=True)
    p.add_argument("--algo", type=str, default=None)
    p.add_argument("--method", type=str, default=None)
    p.add_argument("--nfe", type=int, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    if not args.precomputed_stats and not args.real_path:
        sys.exit("Need either --precomputed_stats or --real_path.")
    want_recall = bool(args.compute_recall)
    if want_recall and not args.real_path and not (
            args.cache_real and os.path.exists(args.cache_real)):
        sys.exit("Recall requires --real_path (or populated --cache_real).")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    want_is = args.compute_is

    # ── 1) Inception side: FID + optionally IS ────────────────────────────
    print(f"[init] Inception (TF-FID); IS={'on' if want_is else 'off'}",
          flush=True)
    inc_model = (_InceptionFIDPlusIS() if want_is else _InceptionFID()
                 ).to(device)

    mu_r = sig_r = None
    num_real_used = None
    real_inc_feats = None
    if args.precomputed_stats:
        print(f"[real] precomputed: {args.precomputed_stats}", flush=True)
        mu_r, sig_r = load_precomputed_stats(args.precomputed_stats)

    # Try cache (new keys; old "features" or "inception_features" still readable)
    cache = None
    if args.cache_real and os.path.exists(args.cache_real):
        try:
            cache = np.load(args.cache_real)
            print(f"[real] cache loaded: {args.cache_real}  "
                  f"keys={list(cache.keys())}", flush=True)
        except Exception as e:
            print(f"[real] cache load failed ({e}); recomputing", flush=True)
            cache = None

    if mu_r is None:
        if cache is not None and "inception_features" in cache.files:
            real_inc_feats = cache["inception_features"]
        else:
            print(f"[real] inception from: {args.real_path}", flush=True)
            real_inc_feats, _ = _run_inception(
                args.real_path, inc_model, device,
                args.batch_size, args.num_workers,
                args.num_real, "real", want_probs=False)
        num_real_used = int(len(real_inc_feats))
        mu_r = real_inc_feats.mean(axis=0)
        sig_r = np.cov(real_inc_feats, rowvar=False)

    print(f"[fake] inception from: {args.fake_path}", flush=True)
    fake_inc_feats, fake_probs = _run_inception(
        args.fake_path, inc_model, device,
        args.batch_size, args.num_workers,
        args.num_fake, "fake", want_probs=want_is)
    mu_f = fake_inc_feats.mean(axis=0)
    sig_f = np.cov(fake_inc_feats, rowvar=False)

    print("[fid] computing", flush=True)
    fid = calculate_frechet_distance(mu_r, sig_r, mu_f, sig_f)
    print(f"[fid] = {fid:.4f}", flush=True)

    is_mean = is_std = None
    if want_is and fake_probs is not None:
        is_mean, is_std = inception_score(fake_probs, n_splits=args.is_splits)
        print(f"[is]  = {is_mean:.4f} ± {is_std:.4f}  "
              f"(note: low on faces by construction)", flush=True)

    del inc_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ── 2) Recall (feature net selected by --recall_feat_net) ─────────────
    recall = None
    num_pr = None
    recall_features_str = None
    if want_recall:
        recall_resize = (args.recall_resize if args.recall_resize is not None
                         else args.real_resize)
        print(f"[init] recall: feat_net={args.recall_feat_net}  "
              f"k={args.recall_k}  resize={recall_resize}  "
              f"no_equalize={args.pr_no_equalize}", flush=True)
        feat_model, feat_dim = build_recall_net(
            args.recall_feat_net, device, args.nvlabs_vgg_path)

        # Cache key encodes the protocol so different feat-nets / resizes
        # do not collide in the same .npz.
        cache_key = f"recall_{args.recall_feat_net}_r{recall_resize}"

        # Real recall features (from cache only under this exact protocol key).
        if cache is not None and cache_key in cache.files:
            real_rec_feats = cache[cache_key]
            print(f"[real] recall cache '{cache_key}': "
                  f"{real_rec_feats.shape}", flush=True)
        else:
            print(f"[real] recall feats from: {args.real_path}  "
                  f"resize={recall_resize}", flush=True)
            real_rec_feats = _run_feats(
                args.real_path, feat_model, feat_dim, device,
                args.batch_size, args.num_workers,
                args.num_real, "real", resize=recall_resize)

        print(f"[fake] recall feats from: {args.fake_path}", flush=True)
        fake_rec_feats = _run_feats(
            args.fake_path, feat_model, feat_dim, device,
            args.batch_size, args.num_workers,
            args.num_fake, "fake", resize=None)

        real_full = real_rec_feats           # keep full real for the cache
        n_r, n_f = real_rec_feats.shape[0], fake_rec_feats.shape[0]

        if args.pr_no_equalize:
            # StyleGAN pr style: ALL real (query) + ALL fake (manifold).
            rr, ff = real_rec_feats, fake_rec_feats
            num_pr = None
            print(f"[recall] no-equalize: real(query)={n_r}  "
                  f"fake(manifold)={n_f}", flush=True)
        else:
            # Kynkäänniemi 2019: equal real/fake (subsample to min by default).
            n_match = (args.pr_num_samples
                       if args.pr_num_samples > 0
                       else min(n_r, n_f))
            rr = real_rec_feats[:n_match] if n_r > n_match else real_rec_feats
            ff = fake_rec_feats[:n_match] if n_f > n_match else fake_rec_feats
            num_pr = int(n_match)
            print(f"[recall] equalized to {num_pr} per side "
                  f"(from real={n_r}, fake={n_f})", flush=True)

        recall = recall_only(rr, ff,
                             k=args.recall_k,
                             batch_size=args.recall_batch_size,
                             device=device)
        print(f"[recall] = {recall:.4f}", flush=True)
        recall_features_str = (
            f"{args.recall_feat_net}_k{args.recall_k}_"
            f"{'noeq' if args.pr_no_equalize else 'eq'}_r{recall_resize}")

        if num_real_used is None:
            num_real_used = n_r

        if args.cache_real:
            os.makedirs(os.path.dirname(args.cache_real) or ".",
                        exist_ok=True)
            # Preserve any existing keys (e.g. other feat-nets / FID feats).
            to_save = {}
            if cache is not None:
                try:
                    for kk in cache.files:
                        to_save[kk] = cache[kk]
                except Exception:
                    to_save = {}
            to_save[cache_key] = real_full          # cache the FULL real feats
            if real_inc_feats is not None:
                to_save["inception_features"] = real_inc_feats
            np.savez(args.cache_real, **to_save)
            print(f"[cache] -> {args.cache_real}  "
                  f"keys={list(to_save.keys())}", flush=True)

    # ── 3) Save ───────────────────────────────────────────────────────────
    result = {
        "fid": fid,
        "recall": recall,
        "is_mean": is_mean,
        "is_std": is_std,
        "num_fake": int(len(fake_inc_feats)),
        "num_real": num_real_used,
        "num_pr_samples": num_pr,
        "fake_path": os.path.abspath(args.fake_path),
        "algo": args.algo,
        "method": args.method,
        "nfe": args.nfe,
        "stats_source": (f"precomputed:{args.precomputed_stats}"
                         if args.precomputed_stats
                         else f"real_path:{args.real_path}"),
        "recall_features": recall_features_str,
    }
    tmp = args.save_json + ".tmp"
    os.makedirs(os.path.dirname(args.save_json) or ".", exist_ok=True)
    with open(tmp, "w") as f:
        json.dump(result, f, indent=2)
    os.replace(tmp, args.save_json)
    print(f"[done] -> {args.save_json}", flush=True)


if __name__ == "__main__":
    main()