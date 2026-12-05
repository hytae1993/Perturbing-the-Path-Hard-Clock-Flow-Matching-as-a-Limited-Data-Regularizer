#!/usr/bin/env python3
"""
Memorization analysis: how close are generated samples to their nearest
TRAINING image?

Claim under test: in the small-data regime base FM reproduces training
images (which FID does not penalize -- replicas score well -- but recall
does), while the hard-clock perturbation blocks this shortcut. The full-N
setting is the control: if FM's neighbours are equally close at N=30k, the
effect is not specific to limited data and the claim fails.

Why we compare against VAE-DECODED training latents rather than the original
JPEGs: the model is trained on `celeba_hq_latents.pt`, and that file stores no
filenames, so a latent index cannot be mapped to a file on disk with certainty.
Decoding the exact latents the model was trained on removes that risk, and it
also removes the VAE reconstruction gap as a confounder, since generated and
training images then pass through the same decoder. Pass --real_dir to use an
image folder instead (only if you have verified it is ordered exactly like the
latents tensor).

Two-stage nearest-neighbour search:
  stage 1 -- VGG-16 fc2 embeddings, L2, keep top-k candidates per sample
  stage 2 -- LPIPS on those k only; report the minimum

Outputs:
  - JSON containing nearest-neighbour distances and matched training indices
  - closest-pair image panels for each setting

Usage
-----
python memorization_nn.py \
    --latents /ssd1/dataset/celeba_hq/celeba_hq_latents.pt \
    --settings 2500:fm:../results/celeba_hq_n2500/fm/eval_samples_step0110000 \
               2500:async:../results/celeba_hq_n2500/async/eval_samples_step0060000 \
               5000:fm:../results/celeba_hq_n5000/fm/eval_samples_step0070000 \
               5000:async:../results/celeba_hq_n5000/async/eval_samples_step0100000 \
               0:fm:../results/celeba_hq/fm/eval_samples_dopri5_nfe064 \
               0:async:../results/celeba_hq/async/eval_samples_dopri5_nfe064 \
    --out_dir ../results/memorization/celeba_hq \
    --n_gen 50000
    
N=0 means the full training set.
"""

"""

python memorization_nn.py \
    --latents /ssd1/dataset/afhq_cat/afhq_cat_latents.pt \
    --settings 0:fm:../results/afhq_cat/fm/eval_samples_step0080000 \
               0:async:../results/afhq_cat/async/eval_samples_dopri5_nfe064 \
    --out_dir ../results/memorization/afhq_cat \
    --n_gen 50000
    
python memorization_nn.py \
    --latents /ssd1/dataset/celeba_hq/celeba_hq_latents.pt \
    --settings 5000:cdcfm:../cdcfm/results/celeba_hq_n5000/cdcfm/eval_samples_dopri5_nfe064 \
    --out_dir ../results/memorization/celeba_hq/cdcfm \
    --n_gen 50000
    
python memorization_nn.py \
    --latents /ssd1/dataset/afhq_cat/afhq_cat_latents.pt \
    --settings 5000:si:../results/afhq_cat/si_z_sigma1/eval_samples_dopri5_step0140000 \
    --out_dir ../results/memorization/afhq_cat/si10 \
    --n_gen 50000
    

"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


# --------------------------------------------------------------------------
# Training subset selection
# Replicates train_flow_latent.py:
#
#   g = torch.Generator().manual_seed(subset_seed)
#   idx = torch.randperm(n_total, generator=g)[:subset_size]
# --------------------------------------------------------------------------
def load_train_latents(latents_path, subset_size, subset_seed=42):
    data = torch.load(latents_path, map_location="cpu")

    if "mean" not in data:
        raise KeyError(f"'mean' not found in latent file: {latents_path}")

    mean = data["mean"]
    scale_factor = data.get("meta", {}).get("scale_factor", 0.18215)

    n_total = mean.shape[0]

    if 0 < subset_size < n_total:
        g = torch.Generator().manual_seed(int(subset_seed))
        idx = torch.randperm(n_total, generator=g)[:subset_size]
    else:
        idx = torch.arange(n_total)

    return mean[idx].contiguous(), idx, float(scale_factor)


def build_vae(device, vae_id="stabilityai/sd-vae-ft-mse"):
    from diffusers import AutoencoderKL

    vae = AutoencoderKL.from_pretrained(vae_id)
    vae = vae.to(device).eval()

    for parameter in vae.parameters():
        parameter.requires_grad_(False)

    return vae


@torch.no_grad()
def decode(vae, z_mean, device, batch=16):
    """
    Decode VAE posterior means into image tensors in [-1, 1].

    The stored mean is already in the VAE latent space. The flow-model
    scale factor must not be applied before VAE decoding.
    """
    outputs = []

    for i in range(0, z_mean.shape[0], batch):
        z = z_mean[i:i + batch].to(
            device=device,
            dtype=torch.float32,
            non_blocking=True,
        )

        image = vae.decode(z).sample
        image = image.clamp(-1, 1)

        outputs.append(image.cpu())

    return torch.cat(outputs, dim=0)


# --------------------------------------------------------------------------
# Stage 1: VGG-16 fc2 embeddings
# --------------------------------------------------------------------------
class VGGEmbed(torch.nn.Module):
    def __init__(self, device):
        super().__init__()

        import torchvision

        weights = torchvision.models.VGG16_Weights.IMAGENET1K_V1
        vgg = torchvision.models.vgg16(weights=weights).eval()

        self.features = vgg.features
        self.avgpool = vgg.avgpool
        self.fc = torch.nn.Sequential(
            *list(vgg.classifier.children())[:5]
        )

        # Buffers must be registered before self.to(device), otherwise they
        # remain on CPU while the model parameters are moved to CUDA.
        self.register_buffer(
            "mu",
            torch.tensor(
                [0.485, 0.456, 0.406],
                dtype=torch.float32,
            ).view(1, 3, 1, 1),
        )

        self.register_buffer(
            "sd",
            torch.tensor(
                [0.229, 0.224, 0.225],
                dtype=torch.float32,
            ).view(1, 3, 1, 1),
        )

        self.to(device).eval()

        for parameter in self.parameters():
            parameter.requires_grad_(False)

    @torch.no_grad()
    def forward(self, x_pm1):
        x = (x_pm1 + 1.0) / 2.0

        x = F.interpolate(
            x,
            size=(224, 224),
            mode="bilinear",
            align_corners=False,
        )

        x = (x - self.mu) / self.sd

        h = self.features(x)
        h = self.avgpool(h)
        h = h.flatten(1)

        return self.fc(h)


@torch.no_grad()
def embed_all(model, imgs, device, batch=64):
    outputs = []

    for i in range(0, imgs.shape[0], batch):
        x = imgs[i:i + batch].to(
            device=device,
            dtype=torch.float32,
            non_blocking=True,
        )

        embedding = model(x)
        outputs.append(embedding.cpu())

    return torch.cat(outputs, dim=0)


def load_generated(sample_dir, n_max, image_size=256):
    sample_dir = Path(sample_dir)

    if not sample_dir.exists():
        raise FileNotFoundError(f"sample directory does not exist: {sample_dir}")

    files = sorted(
        p
        for p in sample_dir.iterdir()
        if p.suffix.lower() in (".png", ".jpg", ".jpeg")
    )

    if not files:
        raise FileNotFoundError(f"no images found in: {sample_dir}")

    rng = np.random.default_rng(0)

    if n_max > 0 and len(files) > n_max:
        selected = rng.choice(
            len(files),
            size=n_max,
            replace=False,
        )
        selected = sorted(selected.tolist())
        files = [files[i] for i in selected]

    images = []

    for path in files:
        with Image.open(path) as image:
            image = image.convert("RGB")
            image = image.resize(
                (image_size, image_size),
                Image.Resampling.BICUBIC,
            )

            array = np.asarray(image, dtype=np.float32).copy()

        tensor = torch.from_numpy(array)
        tensor = tensor.permute(2, 0, 1)
        tensor = tensor / 127.5 - 1.0

        images.append(tensor)

    return torch.stack(images, dim=0), [str(path) for path in files]


# --------------------------------------------------------------------------
# Stage 2: LPIPS over shortlisted candidates
# --------------------------------------------------------------------------
@torch.no_grad()
def nn_lpips(
    gen,
    train_imgs,
    cand_idx,
    device,
    lpips_net,
    batch=32,
):
    """
    Compute the minimum LPIPS distance over each row of cand_idx.

    Returns:
        best_dist:
            Tensor of shape (n_generated,).

        best_train_idx:
            Indices into train_imgs, not indices into the original full
            latent tensor.
    """
    n_generated, n_candidates = cand_idx.shape

    best_dist = torch.full(
        (n_generated,),
        float("inf"),
        dtype=torch.float32,
    )

    best_train_idx = torch.zeros(
        n_generated,
        dtype=torch.long,
    )

    for i in range(0, n_generated, batch):
        gen_batch = gen[i:i + batch].to(
            device=device,
            dtype=torch.float32,
            non_blocking=True,
        )

        candidate_batch = cand_idx[i:i + batch]

        batch_size = gen_batch.shape[0]

        current_best_dist = torch.full(
            (batch_size,),
            float("inf"),
            device=device,
        )

        current_best_idx = torch.zeros(
            batch_size,
            dtype=torch.long,
            device=device,
        )

        for candidate_position in range(n_candidates):
            local_train_idx = candidate_batch[:, candidate_position]

            train_batch = train_imgs[local_train_idx].to(
                device=device,
                dtype=torch.float32,
                non_blocking=True,
            )

            distance = lpips_net(
                gen_batch,
                train_batch,
            ).flatten()

            update = distance < current_best_dist

            current_best_dist = torch.where(
                update,
                distance,
                current_best_dist,
            )

            current_best_idx = torch.where(
                update,
                local_train_idx.to(device),
                current_best_idx,
            )

        best_dist[i:i + batch_size] = current_best_dist.cpu()
        best_train_idx[i:i + batch_size] = current_best_idx.cpu()

    return best_dist, best_train_idx


@torch.no_grad()
def find_vgg_candidates(
    generated_embeddings,
    train_embeddings,
    device,
    topk,
    batch=256,
):
    train_embeddings_gpu = train_embeddings.to(
        device=device,
        dtype=torch.float32,
        non_blocking=True,
    )

    k = min(topk, train_embeddings_gpu.shape[0])
    candidate_chunks = []

    for i in range(0, generated_embeddings.shape[0], batch):
        generated_batch = generated_embeddings[i:i + batch].to(
            device=device,
            dtype=torch.float32,
            non_blocking=True,
        )

        distances = torch.cdist(
            generated_batch,
            train_embeddings_gpu,
        )

        candidate_indices = distances.topk(
            k=k,
            largest=False,
            dim=1,
        ).indices

        candidate_chunks.append(candidate_indices.cpu())

        del generated_batch
        del distances
        del candidate_indices

    del train_embeddings_gpu

    return torch.cat(candidate_chunks, dim=0)


def save_closest_pairs(
    output_path,
    generated_images,
    train_images,
    distances,
    matched_indices,
    n_pairs=8,
):
    n_pairs = min(
        n_pairs,
        generated_images.shape[0],
    )

    order = distances.argsort()[:n_pairs]

    pairs = []

    for generated_idx in order.tolist():
        train_idx = int(matched_indices[generated_idx])

        pair = torch.cat(
            [
                generated_images[generated_idx],
                train_images[train_idx],
            ],
            dim=2,
        )

        pairs.append(pair)

    grid = torch.cat(pairs, dim=1)

    array = (
        (grid.permute(1, 2, 0).numpy() + 1.0) * 127.5
    ).clip(0, 255).astype(np.uint8)

    Image.fromarray(array).save(output_path)


def parse_setting(spec):
    try:
        n_str, algorithm, sample_dir = spec.split(":", 2)
        subset_size = int(n_str)
    except ValueError as error:
        raise ValueError(
            f"invalid setting '{spec}'. Expected N:algo:sample_dir"
        ) from error

    return subset_size, algorithm, sample_dir


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--latents",
        required=True,
    )

    parser.add_argument(
        "--settings",
        nargs="+",
        required=True,
        help="N:algo:sample_dir, where N=0 means the full training set",
    )

    parser.add_argument(
        "--out_dir",
        required=True,
    )

    parser.add_argument(
        "--subset_seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--n_gen",
        type=int,
        default=5000,
        help="maximum generated samples used per setting",
    )

    parser.add_argument(
        "--topk",
        type=int,
        default=16,
        help="number of stage-1 VGG nearest neighbours evaluated with LPIPS",
    )

    parser.add_argument(
        "--real_dir",
        default=None,
        help=(
            "use an image directory instead of decoding latents; "
            "requires a verified latent-index to file mapping"
        ),
    )

    parser.add_argument(
        "--device",
        default="cuda",
    )

    parser.add_argument(
        "--decode_batch",
        type=int,
        default=16,
    )

    parser.add_argument(
        "--embed_batch",
        type=int,
        default=64,
    )

    parser.add_argument(
        "--lpips_batch",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--cdist_batch",
        type=int,
        default=256,
    )

    args = parser.parse_args()

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            f"CUDA device requested but CUDA is unavailable: {args.device}"
        )

    output_dir = Path(args.out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)

    import lpips

    lpips_net = lpips.LPIPS(net="alex")
    lpips_net = lpips_net.to(device).eval()

    for parameter in lpips_net.parameters():
        parameter.requires_grad_(False)

    vgg = VGGEmbed(device)

    vae = None

    # N -> (decoded images, VGG embeddings, original latent indices)
    train_cache = {}

    results = {}

    for spec in args.settings:
        subset_size, algorithm, sample_dir = parse_setting(spec)

        tag = f"N{subset_size}_{algorithm}"

        print(
            f"\n=== {tag} <- {sample_dir}",
            flush=True,
        )

        if subset_size not in train_cache:
            z_mean, original_indices, scale_factor = load_train_latents(
                latents_path=args.latents,
                subset_size=subset_size,
                subset_seed=args.subset_seed,
            )

            print(
                f"[train] {z_mean.shape[0]} latents "
                f"(subset_size={subset_size}, "
                f"seed={args.subset_seed}, "
                f"scale_factor={scale_factor})",
                flush=True,
            )

            if args.real_dir is not None:
                raise NotImplementedError(
                    "--real_dir requires a verified index-to-file mapping. "
                    "Decode-from-latents is used by default."
                )

            if vae is None:
                vae = build_vae(device)

            train_images = decode(
                vae=vae,
                z_mean=z_mean,
                device=device,
                batch=args.decode_batch,
            )

            train_embeddings = embed_all(
                model=vgg,
                imgs=train_images,
                device=device,
                batch=args.embed_batch,
            )

            train_cache[subset_size] = (
                train_images,
                train_embeddings,
                original_indices,
            )

            print(
                f"[train] decoded and embedded: "
                f"images={tuple(train_images.shape)}, "
                f"embeddings={tuple(train_embeddings.shape)}",
                flush=True,
            )

            del z_mean

            if device.type == "cuda":
                torch.cuda.empty_cache()

        train_images, train_embeddings, original_indices = train_cache[
            subset_size
        ]

        generated_images, generated_files = load_generated(
            sample_dir=sample_dir,
            n_max=args.n_gen,
        )

        generated_embeddings = embed_all(
            model=vgg,
            imgs=generated_images,
            device=device,
            batch=args.embed_batch,
        )

        print(
            f"[gen] images={tuple(generated_images.shape)}, "
            f"embeddings={tuple(generated_embeddings.shape)}",
            flush=True,
        )

        # Stage 1: nearest neighbours in VGG feature space.
        candidate_indices = find_vgg_candidates(
            generated_embeddings=generated_embeddings,
            train_embeddings=train_embeddings,
            device=device,
            topk=args.topk,
            batch=args.cdist_batch,
        )

        # Stage 2: LPIPS over shortlisted candidates.
        distances, matched_local_indices = nn_lpips(
            gen=generated_images,
            train_imgs=train_images,
            cand_idx=candidate_indices,
            device=device,
            lpips_net=lpips_net,
            batch=args.lpips_batch,
        )

        # Convert subset-local indices into indices of the full latent tensor.
        matched_original_indices = original_indices[
            matched_local_indices
        ]

        median_distance = float(distances.median().item())
        mean_distance = float(distances.mean().item())
        frac_below_0p1 = float(
            (distances < 0.1).float().mean().item()
        )
        frac_below_0p2 = float(
            (distances < 0.2).float().mean().item()
        )

        results[tag] = {
            "N": subset_size,
            "algo": algorithm,
            "sample_dir": sample_dir,
            "num_generated": int(generated_images.shape[0]),
            "topk": int(candidate_indices.shape[1]),
            "dist": distances.tolist(),
            "match_local": matched_local_indices.tolist(),
            "match_original": matched_original_indices.tolist(),
            "gen_files": generated_files,
            "median": median_distance,
            "mean": mean_distance,
            "frac_below_0p1": frac_below_0p1,
            "frac_below_0p2": frac_below_0p2,
        }

        print(
            f"[{tag}] "
            f"median LPIPS-NN={median_distance:.4f}, "
            f"mean={mean_distance:.4f}, "
            f"frac<0.1={frac_below_0p1:.3f}, "
            f"frac<0.2={frac_below_0p2:.3f}",
            flush=True,
        )

        save_closest_pairs(
            output_path=output_dir / f"pairs_{tag}.png",
            generated_images=generated_images,
            train_images=train_images,
            distances=distances,
            matched_indices=matched_local_indices,
            n_pairs=8,
        )

        # Save after every setting so completed work is retained if a later
        # setting fails.
        json_path = output_dir / "nn_distances.json"

        with open(json_path, "w", encoding="utf-8") as file:
            json.dump(
                results,
                file,
                indent=2,
                ensure_ascii=False,
            )

        del generated_images
        del generated_embeddings
        del candidate_indices
        del distances
        del matched_local_indices
        del matched_original_indices

        if device.type == "cuda":
            torch.cuda.empty_cache()

    json_path = output_dir / "nn_distances.json"

    # ---- replication summary ----------------------------------------------
    # The per-setting lines above scroll past during the run and report
    # fractions; this repeats them as one table in percent, which is the form
    # quoted in the paper and drawn in fig_memorization.
    subset_sizes = sorted(
        {record["N"] for record in results.values()},
        key=lambda n: (n == 0, n),
    )

    print("\n" + "=" * 62, flush=True)
    print("replication summary  (LPIPS to nearest TRAINING image)", flush=True)
    print("=" * 62, flush=True)
    print(
        f"{'N':>8}  {'algo':<6}{'n_gen':>7}"
        f"{'median':>9}{'<0.1':>9}{'<0.2':>9}",
        flush=True,
    )
    print("-" * 62, flush=True)

    for subset_size in subset_sizes:
        label = "full" if subset_size == 0 else str(subset_size)
        for algorithm in ("fm", "async"):
            tag = f"N{subset_size}_{algorithm}"
            if tag not in results:
                continue
            record = results[tag]
            print(
                f"{label:>8}  {algorithm:<6}{record['num_generated']:>7}"
                f"{record['median']:>9.4f}"
                f"{100 * record['frac_below_0p1']:>8.1f}%"
                f"{100 * record['frac_below_0p2']:>8.1f}%",
                flush=True,
            )
        print("", flush=True)

    print(
        "'<0.2' is the near-replica mass plotted in fig_memorization; "
        "the full-N rows are the control.",
        flush=True,
    )
    print("=" * 62, flush=True)

    print(f"\n[done] {json_path}", flush=True)
    print(
        f"Next: python make_memorization_figs.py --json {json_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()