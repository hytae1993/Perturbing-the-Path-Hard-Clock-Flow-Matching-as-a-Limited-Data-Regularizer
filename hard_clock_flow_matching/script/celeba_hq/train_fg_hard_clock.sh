#!/bin/bash
# src/hard_clock_flow_matching/script/celeba_hq/train_fg_hard_clock.sh
# 1-stage training (foreground-first ablation), needs saliency in latents, LFM-exact: effective batch 32 (4 GPU x 8), 469K iter (= 500 epoch).
# Output: results/celeba_hq/fg_hard_clock/{checkpoints,samples}
set -e

SCRIPT_FILE="$(realpath "${BASH_SOURCE[0]}")"
SCRIPT_DIR="$(dirname "$SCRIPT_FILE")"
REGISTRATION_ROOT="${SCRIPT_FILE%%/src/hard_clock_flow_matching/*}"
LFM_ROOT="$REGISTRATION_ROOT"
PROJECT_ROOT="$REGISTRATION_ROOT"
cd "$REGISTRATION_ROOT"
export PYTHONPATH="$REGISTRATION_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

ALGO="fg_hard_clock"
DATASET="celeba_hq"
LATENTS_PATH="${LATENTS_PATH:-/ssd1/dataset/celeba_hq/celeba_hq_latents.pt}"
CKPT_DIR="results/${DATASET}/${ALGO}/checkpoints"

if [ ! -f "$LATENTS_PATH" ]; then
    echo "[error] latents not found: $LATENTS_PATH"
    echo "        extract with --store_std --save_flipped first."
    exit 1
fi

# Pre-flight: ensure the .pt has saliency (fg_hard_clock requires it).
HAS_SAL=$(python -c "import torch,sys; d=torch.load(sys.argv[1], map_location='cpu', weights_only=False); print('1' if d.get('saliency') is not None else '0')" "$LATENTS_PATH")
if [ "$HAS_SAL" != "1" ]; then
    echo "[error] latents at $LATENTS_PATH has no saliency field."
    echo "        Re-extract with --save_saliency:"
    echo "          (image folder)  add --save_saliency to src/hard_clock_flow_matching/extract_latents.py command"
    echo "          (LMDB / FFHQ)   add --save_saliency to extract_latents_lfm.py command"
    exit 1
fi
mkdir -p "$CKPT_DIR"

# Auto-resume from latest ckpt (numeric sort)
LATEST_CKPT=$(ls -1 ${CKPT_DIR}/ckpt_step*.pt 2>/dev/null | sort -V | tail -1)
RESUME_ARGS=()
if [ -n "$LATEST_CKPT" ]; then
    echo "[resume] $LATEST_CKPT"
    RESUME_ARGS=(--resume "$LATEST_CKPT")
else
    echo "[fresh ] no ckpt under $CKPT_DIR"
fi

# CelebA-HQ 30000 imgs / 32 = 938 iter/epoch, x500 = 469000 iter
accelerate launch --num_processes 4 --multi_gpu src/vanila_lfm/train_flow_latent.py \
    --algo "${ALGO}" --T 0.8 --kappa 0.5 \
    --latents_path "$LATENTS_PATH" \
    --dataset_name "${DATASET}" \
    --results_root ./results \
    --scale_factor 0.18215 \
    --model_type DiT-L/2 \
    --image_size 256 --f 8 \
    --num_in_channels 4 --num_out_channels 4 \
    --num_classes 1 --label_dim 0 --label_dropout 0.0 \
    --nf 256 --ch_mult 1 2 3 4 --attn_resolutions 16 8 4 --num_res_blocks 2 \
    --batch_size 8 --grad_accum_steps 1 \
    --num_iter 469000 \
    --lr 2e-4 --weight_decay 0.0 --grad_clip 1.0 --warmup_steps 0 --no_lr_decay \
    --ema_decay 0.9999 \
    --num_workers 16 --seed 42 \
    --log_every 100 --sample_every 5000 --ckpt_every 10000 \
    --keep_last_ckpts 0 \
    --sample_nfe 50 --n_sample_grid 16 \
    "${RESUME_ARGS[@]}" \
    "$@"
