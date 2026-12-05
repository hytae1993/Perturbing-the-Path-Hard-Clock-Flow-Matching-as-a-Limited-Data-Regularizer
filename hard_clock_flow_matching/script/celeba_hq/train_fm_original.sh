#!/bin/bash
# src/hard_clock_flow_matching/script/celeba_hq/train_fm_lfm_exact.sh
# Match LFM official: 1 GPU × batch 32 × 469K iter (= 500 epoch).
# lr 2e-4 constant. Pre-extracted latents are mathematically equivalent
# to LFM's on-the-fly VAE encoding when extracted with --store_std --save_flipped.

set -e

SCRIPT_FILE="$(realpath "${BASH_SOURCE[0]}")"
SCRIPT_DIR="$(dirname "$SCRIPT_FILE")"
REGISTRATION_ROOT="${SCRIPT_FILE%%/src/hard_clock_flow_matching/*}"
LFM_ROOT="$REGISTRATION_ROOT"
PROJECT_ROOT="$REGISTRATION_ROOT"
cd "$REGISTRATION_ROOT"
export PYTHONPATH="$REGISTRATION_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

LATENTS_PATH="${LATENTS_PATH:-/ssd1/dataset/celeba_hq/celeba_hq_latents.pt}"
RESULTS_ROOT="${RESULTS_ROOT:-./results_lfm_exact}"   # 기존 results/와 분리

if [ ! -f "$LATENTS_PATH" ]; then
    echo "[error] latents not found: $LATENTS_PATH"
    echo "        Re-extract with --store_std --save_flipped if missing."
    exit 1
fi

# 30000 / 32 = 938 iter/epoch, 938 × 500 = 469000 iter
accelerate launch --num_processes 2 src/vanila_lfm/train_flow_latent.py \
    --algo fm \
    --latents_path "$LATENTS_PATH" \
    --dataset_name celeba_hq \
    --image_size 256 --f 8 \
    --num_in_channels 4 --num_out_channels 4 \
    --num_classes 1 --label_dim 0 --label_dropout 0.0 \
    --nf 256 --ch_mult 1 2 3 4 --attn_resolutions 16 8 4 --num_res_blocks 2 \
    --model_type DiT-L/2 \
    --batch_size 8 \
    --lr 2e-4 \
    --num_iter 900000 \
    --scale_factor 0.18215 \
    --results_root "$RESULTS_ROOT" \
    --ckpt_every 10000 \
    --keep_last_ckpts 10 \
    --sample_every 5000