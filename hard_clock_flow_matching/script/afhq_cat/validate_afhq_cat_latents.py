"""Validate the full 5,065-image AFHQ-Cat VAE posterior cache."""

from __future__ import annotations

import argparse

import torch


EXPECTED_COUNT = 5065
EXPECTED_SHAPE = (4, 32, 32)
EXPECTED_VAE = "stabilityai/sd-vae-ft-mse"
EXPECTED_SCALE = 0.18215


def load_torch(path: str):
    kwargs = {"map_location": "cpu", "mmap": True}
    try:
        return torch.load(path, weights_only=False, **kwargs)
    except TypeError:
        kwargs.pop("mmap", None)
        return torch.load(path, **kwargs)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--latents_path", required=True)
    args = parser.parse_args()

    payload = load_torch(args.latents_path)
    required = (
        "mean",
        "std",
        "mean_flipped",
        "std_flipped",
        "paths",
        "meta",
    )
    missing = [key for key in required if key not in payload]
    if missing:
        raise KeyError(f"AFHQ-Cat latent cache missing fields: {missing}")
    for key in required[:4]:
        tensor = payload[key]
        expected = (EXPECTED_COUNT, *EXPECTED_SHAPE)
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{key} must be a tensor")
        if tuple(tensor.shape) != expected:
            raise ValueError(
                f"{key} shape must be {expected}, got {tuple(tensor.shape)}"
            )
        if not tensor.is_floating_point():
            raise TypeError(f"{key} must be floating point")
    paths = list(map(str, payload["paths"]))
    if len(paths) != EXPECTED_COUNT or len(set(paths)) != EXPECTED_COUNT:
        raise ValueError(
            "AFHQ-Cat paths must contain 5,065 unique aligned entries"
        )
    meta = payload["meta"]
    if meta.get("vae_id") != EXPECTED_VAE:
        raise ValueError(f"VAE must be {EXPECTED_VAE}")
    if float(meta.get("scale_factor", -1)) != EXPECTED_SCALE:
        raise ValueError(f"scale_factor must be {EXPECTED_SCALE}")
    if not meta.get("has_flipped") or not meta.get("has_std"):
        raise ValueError("posterior std and flipped posterior are required")
    print(
        "[AFHQ-Cat] latent cache contract OK: "
        "5,065 x 4x32x32, posterior std, flipped, scale=0.18215",
        flush=True,
    )


if __name__ == "__main__":
    main()
