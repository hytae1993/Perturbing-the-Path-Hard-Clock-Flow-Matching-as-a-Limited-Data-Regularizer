#!/usr/bin/env python3
"""Deterministic contrastive nearest-neighbor selection.

For every training image, retrieve the nearest generation from Base FM and
Ours using the same two-stage VGG-fc2 -> LPIPS protocol as the main analysis.
Select only anchors satisfying

    d(Base FM) < base_max_lpips
    d(Ours)    >= ours_min_lpips

and rank them deterministically by the LPIPS separation
``d(Ours) - d(Base FM)``. This produces examples of Base-FM replication that
are not replicated by Ours without random or manual image selection.
"""
import argparse
import json
from pathlib import Path

import torch
from PIL import Image

from hard_clock_flow_matching.figures.memorization_nn import (
    VGGEmbed,
    build_vae,
    decode,
    load_generated,
    load_train_latents,
)
from hard_clock_flow_matching.figures.nn_train_anchored import embed_u8, nn_min, to_u8


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--latents", required=True)
    parser.add_argument("--subset_size", type=int, required=True)
    parser.add_argument("--gen", nargs="+", required=True,
                        help="algo:sample_dir entries")
    parser.add_argument("--base_algo", default="fm")
    parser.add_argument("--ours_algo", default="async")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--output_name", default=None)
    parser.add_argument("--subset_seed", type=int, default=42)
    parser.add_argument("--n_gen", type=int, default=5000)
    parser.add_argument("--topk", type=int, default=64)
    parser.add_argument("--n_show", type=int, default=8)
    parser.add_argument("--base_max_lpips", type=float, default=0.2)
    parser.add_argument("--ours_min_lpips", type=float, default=0.2)
    parser.add_argument("--allow_repeated_base_generation", action="store_true")
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_name = args.output_name or f"trainanchor_contrast_N{args.subset_size}"

    device = args.device
    import lpips
    lpips_net = lpips.LPIPS(net="alex").to(device).eval()
    vgg = VGGEmbed(device)

    # Identical nested training subset used during training.
    latents, subset_indices, _scale_factor = load_train_latents(
        args.latents, args.subset_size, args.subset_seed
    )
    vae = build_vae(device)
    training = to_u8(decode(vae, latents, device))
    training_embeddings = embed_u8(vgg, training, device)
    print(
        f"[train] {training.shape[0]} images "
        f"(subset={args.subset_size}, seed={args.subset_seed})"
    )

    pools = {}
    distances = {}
    matches = {}
    generated_files = {}
    algorithms = []

    for specification in args.gen:
        algorithm, sample_dir = specification.split(":", 1)
        generated, files = load_generated(sample_dir, args.n_gen)
        pool = to_u8(generated)
        generated_embedding = embed_u8(vgg, pool, device)
        algorithms.append(algorithm)
        pools[algorithm] = pool
        generated_files[algorithm] = [str(path) for path in files]
        print(f"[gen:{algorithm}] {pool.shape[0]} images from {sample_dir}")

        candidates = []
        generated_embedding_device = generated_embedding.to(device)
        for start in range(0, training_embeddings.shape[0], 256):
            vgg_distance = torch.cdist(
                training_embeddings[start:start + 256].to(device),
                generated_embedding_device,
            )
            candidates.append(
                vgg_distance.topk(
                    min(args.topk, generated_embedding_device.shape[0]),
                    largest=False,
                ).indices.cpu()
            )
        candidate_indices = torch.cat(candidates)
        lpips_distance, nearest_index = nn_min(
            training, pool, candidate_indices, device, lpips_net
        )
        distances[algorithm] = lpips_distance
        matches[algorithm] = nearest_index
        print(
            f"[{algorithm}] train-anchor mass<0.2="
            f"{100.0 * float((lpips_distance < 0.2).float().mean()):.3f}%"
        )

    if args.base_algo not in algorithms or args.ours_algo not in algorithms:
        raise ValueError(
            f"--base_algo={args.base_algo} and --ours_algo={args.ours_algo} "
            f"must both appear in --gen; received {algorithms}"
        )

    base_distance = distances[args.base_algo]
    ours_distance = distances[args.ours_algo]
    eligible_mask = (
        (base_distance < args.base_max_lpips)
        & (ours_distance >= args.ours_min_lpips)
    )
    eligible = torch.nonzero(eligible_mask, as_tuple=False).flatten().tolist()
    eligible.sort(
        key=lambda index: (
            -float(ours_distance[index] - base_distance[index]),
            float(base_distance[index]),
            int(index),
        )
    )

    # Avoid presenting the same Base-FM generation multiple times when it is
    # nearest to more than one highly similar training image.
    selected = []
    used_base_generations = set()
    for index in eligible:
        base_generation = int(matches[args.base_algo][index])
        if (
            not args.allow_repeated_base_generation
            and base_generation in used_base_generations
        ):
            continue
        selected.append(index)
        used_base_generations.add(base_generation)
        if len(selected) == args.n_show:
            break

    print(
        f"[selection] eligible={len(eligible)}, "
        f"unique selected={len(selected)}, requested={args.n_show}"
    )
    if len(selected) < args.n_show:
        raise RuntimeError(
            f"Only {len(selected)} distinct anchors satisfy "
            f"Base FM LPIPS < {args.base_max_lpips} and "
            f"Ours LPIPS >= {args.ours_min_lpips}; requested {args.n_show}. "
            "Do not fill the figure with non-matching examples. Increase the "
            "evaluated sample pool or reduce --n_show and report the count."
        )

    order = torch.tensor(selected, dtype=torch.long)
    row_images = [
        training[order],
        pools[args.base_algo][matches[args.base_algo][order]],
        pools[args.ours_algo][matches[args.ours_algo][order]],
    ]
    stacked = torch.cat(
        [
            torch.cat(list(row.permute(0, 2, 3, 1)), dim=1)
            for row in row_images
        ],
        dim=0,
    )
    image_path = output_dir / f"{output_name}.png"
    Image.fromarray(stacked.numpy()).save(image_path)

    if isinstance(subset_indices, torch.Tensor):
        global_indices = subset_indices.tolist()
    else:
        global_indices = list(subset_indices)

    records = []
    for rank, index in enumerate(selected):
        base_match = int(matches[args.base_algo][index])
        ours_match = int(matches[args.ours_algo][index])
        records.append({
            "rank": rank,
            "subset_row": int(index),
            "dataset_index": int(global_indices[index]),
            "base_lpips": float(base_distance[index]),
            "ours_lpips": float(ours_distance[index]),
            "lpips_gap": float(ours_distance[index] - base_distance[index]),
            "base_generation_index": base_match,
            "ours_generation_index": ours_match,
            "base_generation_file": generated_files[args.base_algo][base_match],
            "ours_generation_file": generated_files[args.ours_algo][ours_match],
        })

    metadata = {
        "selection": "deterministic contrastive train-anchor selection",
        "subset_size": args.subset_size,
        "subset_seed": args.subset_seed,
        "n_generated_per_method": args.n_gen,
        "shortlist_topk": args.topk,
        "base_algo": args.base_algo,
        "ours_algo": args.ours_algo,
        "base_max_lpips": args.base_max_lpips,
        "ours_min_lpips": args.ours_min_lpips,
        "eligible_count": len(eligible),
        "selected_count": len(selected),
        "unique_base_generations": not args.allow_repeated_base_generation,
        "records": records,
    }
    json_path = output_dir / f"{output_name}.json"
    with open(json_path, "w") as handle:
        json.dump(metadata, handle, indent=2)

    print(f"[done] {image_path}")
    print(f"[done] {json_path}")


if __name__ == "__main__":
    main()
