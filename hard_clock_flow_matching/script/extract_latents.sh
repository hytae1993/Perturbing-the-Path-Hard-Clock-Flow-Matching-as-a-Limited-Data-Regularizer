#!/bin/bash
#
# extract_latents.sh
# -------------------------------------------------------------------
# Pre-compute and save VAE latents for LFM-style flow matching.
# Targets a 4-GPU server. Run once per dataset before training.
#
# All datasets are assumed to live under /ssd1/dataset/.
# The script uses a generic recursive image-folder loader (no LMDB).
# Adjust --datadir to the actual subdirectory containing image files.
# -------------------------------------------------------------------

set -e

SCRIPT_FILE="$(realpath "${BASH_SOURCE[0]}")"
SCRIPT_DIR="$(dirname "$SCRIPT_FILE")"
REGISTRATION_ROOT="${SCRIPT_FILE%%/src/hard_clock_flow_matching/*}"
LFM_ROOT="$REGISTRATION_ROOT"
PROJECT_ROOT="$REGISTRATION_ROOT"
cd "$REGISTRATION_ROOT"
export PYTHONPATH="$REGISTRATION_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

# ───────────────── shared settings ─────────────────
VAE_ID="stabilityai/sd-vae-ft-mse"   # matches LFM's scale_factor 0.18215
SCALE_FACTOR=0.18215
NUM_GPUS=4

# Per-GPU encode batch size. SD VAE at 256x256 fp16: 64 fits on 24GB easily.
BATCH=64
WORKERS=4

# ─────────────── CelebA-HQ 256 (active) ───────────────
# Adjust --datadir to the exact folder of CelebA-HQ images.
# The loader recursively finds .png/.jpg/.jpeg/.webp/.bmp files.
# accelerate launch --num_processes ${NUM_GPUS} --multi_gpu src/hard_clock_flow_matching/extract_latents.py \
#     --dataset celeba_hq \
#     --datadir /ssd1/dataset/celeba_hq \
#     --image_size 256 \
#     --batch_size ${BATCH} \
#     --num_workers ${WORKERS} \
#     --scale_factor ${SCALE_FACTOR} \
#     --vae_id ${VAE_ID} \
#     --vae_dtype fp16 \
#     --save_dir /home/hyuntae/celeba_hq \
#     --save_flipped \
#     --store_std

# ─────────────── LSUN-Church 256 (template) ───────────────
accelerate launch --num_processes ${NUM_GPUS} --multi_gpu src/hard_clock_flow_matching/extract_latents.py \
    --dataset lsun_church \
    --datadir /ssd1/dataset/lsun_church \
    --image_size 256 \
    --batch_size ${BATCH} \
    --num_workers ${WORKERS} \
    --scale_factor ${SCALE_FACTOR} \
    --vae_id ${VAE_ID} \
    --vae_dtype fp16 \
    --save_dir /home/hyuntae/lsun_church \
    --save_flipped \
    --store_std

# ─────────────── FFHQ 256 (template) ───────────────
# accelerate launch --num_processes ${NUM_GPUS} --multi_gpu src/hard_clock_flow_matching/extract_latents.py \
#     --dataset ffhq \
#     --datadir /ssd1/dataset/ffhq \
#     --image_size 256 \
#     --batch_size ${BATCH} \
#     --num_workers ${WORKERS} \
#     --scale_factor ${SCALE_FACTOR} \
#     --vae_id ${VAE_ID} \
#     --vae_dtype fp16 \
#     --save_dir /home/hyuntae/ffhq \
#     --save_flipped

# ─────────────── AFHQ-Cat 256 (template) ───────────────
# accelerate launch --num_processes ${NUM_GPUS} --multi_gpu src/hard_clock_flow_matching/extract_latents.py \
#     --dataset afhq_cat \
#     --datadir /ssd1/dataset/afhq_cat/train/cat \
#     --image_size 256 \
#     --batch_size ${BATCH} \
#     --num_workers ${WORKERS} \
#     --scale_factor ${SCALE_FACTOR} \
#     --vae_id ${VAE_ID} \
#     --vae_dtype fp16 \
#     --save_dir /home/hyuntae/afhq_cat \
#     --save_flipped

# -------------------------------------------------------------------
# Sanity-check tip
# -------------------------------------------------------------------
# Before launching, confirm the image count quickly:
#   find /ssd1/dataset/celeba_hq -type f \( -iname "*.png" -o -iname "*.jpg" \
#       -o -iname "*.jpeg" -o -iname "*.webp" \) | wc -l
# This number must match the "[main] found N images" line printed by the
# script. If it doesn't, your --datadir is pointing at the wrong subdir.