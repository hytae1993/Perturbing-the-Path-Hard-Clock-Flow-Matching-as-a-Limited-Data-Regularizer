#!/bin/bash
# CelebA-HQ 5k SI-z baseline, matched to src/hard_clock_flow_matching/script/celeba_hq/train_sweep.sh.
#
# Training set:
#   fixed 5,000-image subset, seed 42
# Proxy FID:
#   every 10,000 iterations, generate 5,000 samples and compare against
#   the FULL CelebA-HQ statistic (pytorch_fid/celebahq_stat.npy)
#
# Usage from the repository root:
#   bash src/hard_clock_flow_matching/script/celeba_hq/train_si.sh 0.5 0,1,2,3 29501
#   bash src/hard_clock_flow_matching/script/celeba_hq/train_si.sh 1.0 4,5,6,7 29502
set -euo pipefail

SCRIPT_FILE="$(realpath "${BASH_SOURCE[0]}")"
SCRIPT_DIR="$(dirname "$SCRIPT_FILE")"
REGISTRATION_ROOT="${SCRIPT_FILE%%/src/hard_clock_flow_matching/*}"
LFM_ROOT="$REGISTRATION_ROOT"
PROJECT_ROOT="$REGISTRATION_ROOT"
cd "$REGISTRATION_ROOT"
export PYTHONPATH="$REGISTRATION_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

if [ "$#" -lt 3 ]; then
    echo "usage: bash $0 SIGMA GPU_IDS PORT [extra train args]"
    echo "example: bash $0 0.5 0,1,2,3 29501"
    exit 2
fi

SIGMA="$1"
GPU_IDS="$2"
PORT="$3"
shift 3

case "$SIGMA" in
    0.5) SIGMA_TAG="0p5" ;;
    1.0|1) SIGMA_TAG="1p0" ;;
    *)
        echo "[error] planned sweep uses SIGMA=0.5 or 1.0; got: $SIGMA"
        exit 2
        ;;
esac

NPROC=$(awk -F',' '{print NF}' <<< "$GPU_IDS")
if [ "$NPROC" -ne 4 ]; then
    echo "[error] matched Base FM run uses four GPUs; got: $GPU_IDS"
    exit 2
fi


DATASET="celeba_hq_n5000"
RUN_NAME="si_z_sigma${SIGMA_TAG}"
LATENTS_PATH="/ssd1/dataset/celeba_hq/celeba_hq_latents.pt"
FID_STAT="pytorch_fid/celebahq_stat.npy"
CKPT_DIR="results/${DATASET}/${RUN_NAME}/checkpoints"

if [ ! -f "$LATENTS_PATH" ]; then
    echo "[error] latents not found: $LATENTS_PATH"
    exit 1
fi
if [ ! -f "$FID_STAT" ]; then
    echo "[error] full CelebA-HQ FID statistic not found: $FID_STAT"
    echo "        Proxy FID is required for this run, so training was not started."
    exit 1
fi

mkdir -p "$CKPT_DIR"
RESUME_ARGS=()
if [ "${FRESH:-0}" = "1" ]; then
    echo "[fresh] FRESH=1 -> starting from scratch"
else
    LATEST=$(find "$CKPT_DIR" -maxdepth 1 -type f \
        -name 'ckpt_step*.pt' -print 2>/dev/null | sort -V | tail -1)
    if [ -n "$LATEST" ]; then
        echo "[resume] $LATEST"
        RESUME_ARGS=(--resume "$LATEST")
    else
        echo "[fresh] no checkpoint under $CKPT_DIR"
    fi
fi

echo "[CelebA-HQ SI-z] sigma=$SIGMA"
echo "  train subset : 5000 images (seed=42)"
echo "  output       : results/$DATASET/$RUN_NAME"
echo "  schedule     : 400000-step cap, constant lr=2e-4"
echo "  proxy FID    : every 10000 steps, 5000 generated samples, FULL statistic"

accelerate launch \
    --num_processes "$NPROC" \
    --multi_gpu \
    --gpu_ids "$GPU_IDS" \
    --main_process_port "$PORT" \
    src/vanila_lfm/train_flow_latent.py \
    --algo si_z \
    --si_sigma "$SIGMA" \
    --si_time_eps 1e-5 \
    --run_name "$RUN_NAME" \
    --latents_path "$LATENTS_PATH" \
    --dataset_name "$DATASET" \
    --subset_size 5000 --subset_seed 42 \
    --results_root ./results \
    --scale_factor 0.18215 \
    --model_type DiT-L/2 \
    --image_size 256 --f 8 \
    --num_in_channels 4 --num_out_channels 4 \
    --num_classes 1 --label_dim 0 --label_dropout 0.0 \
    --nf 256 --ch_mult 1 2 3 4 --attn_resolutions 16 8 4 --num_res_blocks 2 \
    --batch_size 8 --grad_accum_steps 1 \
    --num_iter 400000 \
    --lr 2e-4 --no_lr_decay --weight_decay 0.0 --grad_clip 1.0 --warmup_steps 0 \
    --ema_decay 0.9999 \
    --num_workers 16 --seed 42 \
    --log_every 100 --sample_every 5000 --ckpt_every 10000 \
    --keep_last_ckpts 0 \
    --sample_nfe 50 --n_sample_grid 16 \
    --fid_every 10000 --fid_num_samples 5000 \
    --fid_nfe 50 --fid_batch 32 --fid_stat_path "$FID_STAT" \
    "${RESUME_ARGS[@]}" \
    "$@"
