#!/usr/bin/env python3
"""Select 5k contrastive examples using the paper's generated-anchor metric.

1. For every Base-FM generation, retrieve its nearest training image.
2. Keep Base-FM generations with LPIPS < ``base_max_lpips``.
3. Fix their matched training images as shared anchors.
4. Retrieve Ours' nearest generation for each identical training anchor.
5. Keep anchors for which Ours has LPIPS >= ``ours_min_lpips``.
6. Rank deterministically by d(Ours) - d(Base FM), with no manual sampling.

This direction matches the reported ``LPIPS to nearest training image`` mass.
"""
import argparse
import json
from pathlib import Path

import numpy as np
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


def shortlist(query_embeddings, pool_embeddings, device, topk, batch=256):
    pool_device = pool_embeddings.to(device)
    chunks = []
    for start in range(0, query_embeddings.shape[0], batch):
        distance = torch.cdist(
            query_embeddings[start:start + batch].to(device), pool_device
        )
        chunks.append(
            distance.topk(
                min(topk, pool_device.shape[0]), largest=False
            ).indices.cpu()
        )
    return torch.cat(chunks)


def nearest_lpips(query_images, query_embeddings, pool_images,
                  pool_embeddings, device, lpips_net, topk):
    candidates = shortlist(
        query_embeddings, pool_embeddings, device=device, topk=topk
    )
    return nn_min(query_images, pool_images, candidates, device, lpips_net)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--latents", required=True)
    parser.add_argument("--subset_size", type=int, required=True)
    parser.add_argument("--subset_seed", type=int, default=42)
    parser.add_argument("--base_samples")
    parser.add_argument("--ours_samples")
    parser.add_argument(
        "--memorization_json",
        help=(
            "nn_distances.json used to make fig_memorization. When supplied, "
            "Base replica distances, matches, sample paths, and the Ours "
            "sample list are read directly from this cache."
        ),
    )
    parser.add_argument("--base_key", default=None)
    parser.add_argument("--ours_key", default=None)
    parser.add_argument(
        "--repo_root",
        help="Root used to resolve relative sample paths stored in the JSON.",
    )
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--output_name", default=None)
    parser.add_argument("--n_gen", type=int, default=5000)
    parser.add_argument(
        "--topk",
        type=int,
        default=None,
        help="VGG shortlist size; cache value is used by default.",
    )
    parser.add_argument("--n_show", type=int, default=8)
    parser.add_argument("--base_max_lpips", type=float, default=0.2)
    parser.add_argument("--ours_min_lpips", type=float, default=0.2)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def infer_repo_root(json_path):
    for parent in [json_path.parent, *json_path.parents]:
        if parent.name == "results":
            return parent.parent
    raise ValueError(
        "Could not infer repository root from the JSON path. Pass --repo_root."
    )


def resolve_path(path, repo_root):
    path = Path(path)
    return path if path.is_absolute() else repo_root / path


def load_exact_files(files):
    """Load the exact ordered image list recorded by memorization_nn.py."""
    images = []
    for filename in files:
        with Image.open(filename) as image:
            array = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
        images.append(torch.from_numpy(array).permute(2, 0, 1))
    if not images:
        raise ValueError("The cached generated-image list is empty.")
    return torch.stack(images)


def main():
    args = parse_args()
    output_dir = Path(args.out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_name = args.output_name or f"trainanchor_contrast_N{args.subset_size}"
    device = args.device

    cache = None
    base_record = None
    ours_record = None
    if args.memorization_json:
        json_path = Path(args.memorization_json).resolve()
        with json_path.open() as handle:
            cache = json.load(handle)
        base_key = args.base_key or f"N{args.subset_size}_fm"
        ours_key = args.ours_key or f"N{args.subset_size}_async"
        if base_key not in cache or ours_key not in cache:
            raise KeyError(
                f"Missing {base_key!r} or {ours_key!r} in {json_path}"
            )
        base_record = cache[base_key]
        ours_record = cache[ours_key]
        repo_root = (
            Path(args.repo_root).resolve()
            if args.repo_root
            else infer_repo_root(json_path)
        )
        base_files = [
            str(resolve_path(path, repo_root)) for path in base_record["gen_files"]
        ]
        ours_files = [
            str(resolve_path(path, repo_root)) for path in ours_record["gen_files"]
        ]
        if len(base_files) != int(base_record["num_generated"]):
            raise ValueError("Base cache has inconsistent num_generated/gen_files.")
        if len(ours_files) != int(ours_record["num_generated"]):
            raise ValueError("Ours cache has inconsistent num_generated/gen_files.")
        if args.n_gen != len(base_files) or args.n_gen != len(ours_files):
            raise ValueError(
                f"The reported result uses {len(base_files)} Base and "
                f"{len(ours_files)} Ours images; pass --n_gen "
                f"{len(base_files)} to reproduce it exactly."
            )
        topk = args.topk if args.topk is not None else int(base_record["topk"])
        if topk != int(base_record["topk"]):
            raise ValueError(
                f"The memorization cache used topk={base_record['topk']}; "
                f"received --topk {topk}."
            )
        if int(ours_record["topk"]) != topk:
            raise ValueError("Base and Ours cache entries use different topk values.")
        base_samples_label = base_record["sample_dir"]
        ours_samples_label = ours_record["sample_dir"]
    else:
        if not args.base_samples or not args.ours_samples:
            raise ValueError(
                "Pass either --memorization_json or both --base_samples and "
                "--ours_samples."
            )
        topk = args.topk if args.topk is not None else 64
        base_samples_label = args.base_samples
        ours_samples_label = args.ours_samples

    import lpips
    lpips_net = lpips.LPIPS(net="alex").to(device).eval()
    vgg = VGGEmbed(device)

    latent, subset_indices, _scale_factor = load_train_latents(
        args.latents, args.subset_size, args.subset_seed
    )
    vae = build_vae(device)
    training = to_u8(decode(vae, latent, device))
    training_embeddings = embed_u8(vgg, training, device)
    print(
        f"[train] {training.shape[0]} images "
        f"(subset={args.subset_size}, seed={args.subset_seed})"
    )

    if cache is None:
        base_generated, base_file_paths = load_generated(
            args.base_samples, args.n_gen
        )
        ours_generated, ours_file_paths = load_generated(
            args.ours_samples, args.n_gen
        )
        base_generated = to_u8(base_generated)
        ours_generated = to_u8(ours_generated)
        base_files = [str(path) for path in base_file_paths]
        ours_files = [str(path) for path in ours_file_paths]
        base_embeddings = embed_u8(vgg, base_generated, device)
    else:
        # Only Ours needs to be searched. Base replica identities, LPIPS
        # distances, and training matches are already the exact values used
        # by fig_memorization.
        missing = [path for path in base_files + ours_files if not Path(path).is_file()]
        if missing:
            raise FileNotFoundError(
                f"Missing cached generated image: {missing[0]}"
            )
        ours_generated = load_exact_files(ours_files)
    ours_embeddings = embed_u8(vgg, ours_generated, device)
    print(f"[gen:fm] {len(base_files)} cached images from {base_samples_label}")
    print(f"[gen:ours] {len(ours_files)} images from {ours_samples_label}")

    # This is the exact direction used by fig:memorization:
    # generated sample -> nearest training image.
    if cache is None:
        base_to_train_distance, base_to_train_match = nearest_lpips(
            base_generated,
            base_embeddings,
            training,
            training_embeddings,
            device,
            lpips_net,
            topk,
        )
        ours_to_train_distance, _ours_to_train_match = nearest_lpips(
            ours_generated,
            ours_embeddings,
            training,
            training_embeddings,
            device,
            lpips_net,
            topk,
        )
    else:
        base_to_train_distance = torch.tensor(base_record["dist"])
        base_to_train_match = torch.tensor(base_record["match_local"])
        ours_to_train_distance = torch.tensor(ours_record["dist"])
        if len(base_to_train_distance) != len(base_files):
            raise ValueError("Base cache has inconsistent dist/gen_files lengths.")
        if len(base_to_train_match) != len(base_files):
            raise ValueError("Base cache has inconsistent match/gen_files lengths.")
        if len(ours_to_train_distance) != len(ours_files):
            raise ValueError("Ours cache has inconsistent dist/gen_files lengths.")
    base_mass = 100.0 * float(
        (base_to_train_distance < args.base_max_lpips).float().mean()
    )
    ours_mass = 100.0 * float(
        (ours_to_train_distance < args.base_max_lpips).float().mean()
    )
    print(
        f"[generated-anchor mass<{args.base_max_lpips:g}] "
        f"Base FM={base_mass:.3f}%  Ours={ours_mass:.3f}%"
    )

    base_replica_indices = torch.nonzero(
        base_to_train_distance < args.base_max_lpips, as_tuple=False
    ).flatten().tolist()
    if not base_replica_indices:
        raise RuntimeError(
            f"This Base-FM sample pool contains no generated sample with "
            f"LPIPS < {args.base_max_lpips}. It is not the pool that produced "
            "the reported 5k replication mass; use the exact checkpoint and "
            "sample directory used for fig:memorization."
        )

    # Several Base-FM generations may match the same training image. Retain
    # the closest Base-FM generation for every distinct training anchor.
    best_base_for_training = {}
    for generated_index in base_replica_indices:
        training_index = int(base_to_train_match[generated_index])
        previous = best_base_for_training.get(training_index)
        if (
            previous is None
            or float(base_to_train_distance[generated_index])
            < float(base_to_train_distance[previous])
        ):
            best_base_for_training[training_index] = generated_index

    anchor_indices = sorted(best_base_for_training.keys())
    anchor_tensor = torch.tensor(anchor_indices, dtype=torch.long)
    anchor_images = training[anchor_tensor]
    anchor_embeddings = training_embeddings[anchor_tensor]

    # Same training anchors -> nearest Ours generations.
    ours_distance, ours_match = nearest_lpips(
        anchor_images,
        anchor_embeddings,
        ours_generated,
        ours_embeddings,
        device,
        lpips_net,
        topk,
    )

    candidates = []
    for local_index, training_index in enumerate(anchor_indices):
        if float(ours_distance[local_index]) < args.ours_min_lpips:
            continue
        base_index = best_base_for_training[training_index]
        base_distance = float(base_to_train_distance[base_index])
        ours_dist = float(ours_distance[local_index])
        candidates.append({
            "training_index": training_index,
            "base_generation_index": base_index,
            "ours_generation_index": int(ours_match[local_index]),
            "base_lpips": base_distance,
            "ours_lpips": ours_dist,
            "lpips_gap": ours_dist - base_distance,
        })

    candidates.sort(
        key=lambda record: (
            -record["lpips_gap"],
            record["base_lpips"],
            record["training_index"],
        )
    )
    print(
        f"[selection] Base replicas={len(base_replica_indices)} generated, "
        f"distinct anchors={len(anchor_indices)}, contrastive={len(candidates)}, "
        f"requested={args.n_show}"
    )
    if len(candidates) < args.n_show:
        raise RuntimeError(
            f"Only {len(candidates)} distinct anchors satisfy Base FM LPIPS "
            f"< {args.base_max_lpips} and Ours LPIPS >= "
            f"{args.ours_min_lpips}; requested {args.n_show}. Do not fill the "
            "remaining columns with non-matching examples. Increase the "
            "evaluated sample pool or present the actual available count."
        )

    selected = candidates[:args.n_show]
    selected_training = torch.tensor(
        [record["training_index"] for record in selected], dtype=torch.long
    )
    selected_ours = torch.tensor(
        [record["ours_generation_index"] for record in selected], dtype=torch.long
    )
    if cache is None:
        selected_base_images = base_generated[
            torch.tensor(
                [record["base_generation_index"] for record in selected],
                dtype=torch.long,
            )
        ]
    else:
        selected_base_images = load_exact_files(
            [base_files[record["base_generation_index"]] for record in selected]
        )
    rows = [
        training[selected_training],
        selected_base_images,
        ours_generated[selected_ours],
    ]
    stacked = torch.cat(
        [
            torch.cat(list(row.permute(0, 2, 3, 1)), dim=1)
            for row in rows
        ],
        dim=0,
    )
    image_path = output_dir / f"{output_name}.png"
    Image.fromarray(stacked.numpy()).save(image_path)

    if isinstance(subset_indices, torch.Tensor):
        global_indices = subset_indices.tolist()
    else:
        global_indices = list(subset_indices)
    for rank, record in enumerate(selected):
        record["rank"] = rank
        record["dataset_index"] = int(
            global_indices[record["training_index"]]
        )
        record["base_generation_file"] = base_files[
            record["base_generation_index"]
        ]
        record["ours_generation_file"] = ours_files[
            record["ours_generation_index"]
        ]

    metadata = {
        "selection": "generated-anchor Base-FM replication contrast",
        "subset_size": args.subset_size,
        "subset_seed": args.subset_seed,
        "n_generated_per_method": args.n_gen,
        "shortlist_topk": topk,
        "memorization_json": args.memorization_json,
        "base_samples": base_samples_label,
        "ours_samples": ours_samples_label,
        "base_max_lpips": args.base_max_lpips,
        "ours_min_lpips": args.ours_min_lpips,
        "base_generated_mass_percent": base_mass,
        "ours_generated_mass_percent": ours_mass,
        "base_replica_generated_count": len(base_replica_indices),
        "distinct_base_anchor_count": len(anchor_indices),
        "eligible_contrastive_count": len(candidates),
        "selected_count": len(selected),
        "records": selected,
    }
    json_path = output_dir / f"{output_name}.json"
    with open(json_path, "w") as handle:
        json.dump(metadata, handle, indent=2)

    print(f"[done] {image_path}")
    print(f"[done] {json_path}")


if __name__ == "__main__":
    main()
