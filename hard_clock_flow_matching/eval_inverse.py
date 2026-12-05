"""
eval_inverse.py

Aggregate inverse-problem reconstruction metrics from a solved output folder
(produced by inverse_solve.py). Two modes, both optional:

  1. Fidelity/perceptual (--fidelity): PSNR / SSIM / LPIPS of recon vs gt,
     averaged over images. Uses the first recon (`<idx>.png` or `<idx>_k0.png`).

  2. Diversity (--diversity): for runs with num_recon>1, measures the spread
     of the K reconstructions of each image (do different noise seeds give
     genuinely different valid reconstructions?). Reports:
       * mean pairwise LPIPS among the K recons (if lpips available)
       * mean pairwise pixel RMSE ([0,1]) among the K recons
       * mean per-pixel std (averaged over pixels), in [0,1]
     This ties directly to the unconditional Recall result: a diversity-prior
     (async/nch) should spread valid reconstructions more on ill-posed tasks.

FID is intentionally left to the existing pytorch_fid/metrics.py (it needs
many images and JPG-domain stats); with 100-300 test images treat any FID as
indicative only.

Usage:
    python eval_inverse.py \\
        --output_dir results/inverse/celeba_hq/async/box_inpaint/flowdps \\
        --fidelity --diversity --save_json <dir>/eval.json
"""

import argparse
import glob
import json
import os
import re
import sys
from collections import defaultdict

import torch
from PIL import Image
import torchvision.transforms as T

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hard_clock_flow_matching import inverse_common as C  # noqa: E402

_TO_TENSOR = T.ToTensor()  # PNGs saved in [0,1]; load back to [0,1]


def _load01(path, device):
    img = Image.open(path).convert("RGB")
    return _TO_TENSOR(img).unsqueeze(0).to(device)  # (1,3,H,W) in [0,1]


def _to_m11(x01):
    return x01 * 2.0 - 1.0


def _idx_of(fname):
    m = re.match(r"(\d+)", os.path.basename(fname))
    return int(m.group(1)) if m else None


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--output_dir", required=True,
                   help="Folder containing gt/ and recon/ (from inverse_solve).")
    p.add_argument("--save_json", default=None)
    p.add_argument("--fidelity", action="store_true")
    p.add_argument("--diversity", action="store_true")
    p.add_argument("--no_lpips", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    if not (args.fidelity or args.diversity):
        args.fidelity = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gt_dir = os.path.join(args.output_dir, "gt")
    rec_dir = os.path.join(args.output_dir, "recon")
    lpips_fn = None if args.no_lpips else C.make_lpips(device)

    # group recon files by image idx
    rec_files = sorted(glob.glob(os.path.join(rec_dir, "*.png")))
    groups = defaultdict(list)
    for f in rec_files:
        idx = _idx_of(f)
        if idx is not None:
            groups[idx].append(f)
    for idx in groups:
        groups[idx].sort()
    print(f"[info] {len(groups)} images, "
          f"{sum(len(v) for v in groups.values())} recon files", flush=True)

    result = {"output_dir": os.path.abspath(args.output_dir),
              "num_images": len(groups)}

    # ── fidelity ──
    if args.fidelity:
        ps, ss, lp = [], [], []
        for idx, files in groups.items():
            gt_path = os.path.join(gt_dir, f"{idx:06d}.png")
            if not os.path.exists(gt_path):
                continue
            gt = _to_m11(_load01(gt_path, device))
            rec = _to_m11(_load01(files[0], device))  # first recon
            ps.append(C.psnr(rec, gt)[0])
            ss.append(C.ssim(rec, gt)[0])
            if lpips_fn is not None:
                lp.append(lpips_fn(rec, gt)[0])

        def m(v):
            return sum(v) / len(v) if v else None
        result["fidelity"] = {"psnr": m(ps), "ssim": m(ss),
                              "lpips": m(lp) if lp else None,
                              "n": len(ps)}
        print(f"[fidelity] PSNR={m(ps):.3f}  SSIM={m(ss):.4f}  "
              f"LPIPS={None if not lp else round(m(lp),4)}  (n={len(ps)})",
              flush=True)

    # ── diversity ──
    if args.diversity:
        multi = {i: fs for i, fs in groups.items() if len(fs) >= 2}
        if not multi:
            print("[diversity] need num_recon>1; nothing to do.", flush=True)
            result["diversity"] = None
        else:
            rmse_all, lpips_all, std_all = [], [], []
            for idx, files in multi.items():
                imgs = torch.cat([_load01(f, device) for f in files], dim=0)  # (K,3,H,W) [0,1]
                K = imgs.shape[0]
                # per-pixel std over the K recons, mean over pixels
                std_all.append(imgs.std(dim=0, unbiased=False).mean().item())
                # pairwise pixel RMSE and LPIPS
                pr_rmse, pr_lp = [], []
                for a in range(K):
                    for b in range(a + 1, K):
                        pr_rmse.append(
                            torch.sqrt(((imgs[a] - imgs[b]) ** 2).mean()).item())
                        if lpips_fn is not None:
                            pr_lp.append(
                                lpips_fn(_to_m11(imgs[a:a+1]),
                                         _to_m11(imgs[b:b+1]))[0])
                if pr_rmse:
                    rmse_all.append(sum(pr_rmse) / len(pr_rmse))
                if pr_lp:
                    lpips_all.append(sum(pr_lp) / len(pr_lp))

            def m(v):
                return sum(v) / len(v) if v else None
            result["diversity"] = {
                "n_images": len(multi),
                "pairwise_rmse": m(rmse_all),
                "pairwise_lpips": m(lpips_all) if lpips_all else None,
                "perpixel_std": m(std_all),
            }
            print(f"[diversity] pairwise_RMSE={m(rmse_all):.4f}  "
                  f"perpixel_std={m(std_all):.4f}  "
                  f"pairwise_LPIPS="
                  f"{None if not lpips_all else round(m(lpips_all),4)}  "
                  f"(n={len(multi)})", flush=True)

    out = args.save_json or os.path.join(args.output_dir, "eval.json")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"[done] -> {out}", flush=True)


if __name__ == "__main__":
    main()
