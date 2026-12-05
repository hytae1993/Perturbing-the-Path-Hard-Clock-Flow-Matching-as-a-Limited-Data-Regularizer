#!/bin/bash
# src/hard_clock_flow_matching/script/afhq/train_det_schedule.sh
# EXPERIMENT A -- schedule-vs-randomness disentanglement, AFHQ point.
#
# Deterministic mean-schedule control (algo=det_schedule) on one AFHQ
# category. AFHQ categories are already ~5k images, so NO subsetting is used
# (--subset_size 0 = full). Pick the category where async's win over fm is
# largest; the paper reports async > fg on cat, so CAT=cat is the natural
# choice, but dog/wild work identically.
#
# ---------------------------------------------------------------------------
# SITE-SPECIFIC: verify these against your afhq scripts before launching.
# ---------------------------------------------------------------------------
CAT="${CAT:-cat}"                                   # cat | dog | wild
LATENTS_PATH="${LATENTS_PATH:-/ssd1/dataset/afhq_${CAT}/afhq_${CAT}_latents.pt}"
FID_STAT="${FID_STAT:-pytorch_fid/afhq_${CAT}_stat.npy}"
# ---------------------------------------------------------------------------
#
# Usage (from repo root):
#   bash src/hard_clock_flow_matching/script/afhq/train_det_schedule.sh
#   CAT=dog bash src/hard_clock_flow_matching/script/afhq/train_det_schedule.sh
set -e

SCRIPT_FILE="$(realpath "${BASH_SOURCE[0]}")"
SCRIPT_DIR="$(dirname "$SCRIPT_FILE")"
REGISTRATION_ROOT="${SCRIPT_FILE%%/src/hard_clock_flow_matching/*}"
LFM_ROOT="$REGISTRATION_ROOT"
PROJECT_ROOT="$REGISTRATION_ROOT"
cd "$REGISTRATION_ROOT"
export PYTHONPATH="$REGISTRATION_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

ALGO="det_schedule"
DATASET="afhq_${CAT}"
SEED="${SEED:-42}"
RUN_NAME="${RUN_NAME:-${ALGO}}"          # e.g. RUN_NAME=det_schedule_seed1
CKPT_DIR="results/${DATASET}/${RUN_NAME}/checkpoints"

NUM_ITER="${NUM_ITER:-400000}"
BATCH="${BATCH:-8}"; NUM_GPUS="${NUM_GPUS:-4}"
FID_EVERY="${FID_EVERY:-10000}"
FID_NUM_SAMPLES="${FID_NUM_SAMPLES:-5000}"
FID_NFE="${FID_NFE:-50}"; FID_BATCH="${FID_BATCH:-32}"

if [ ! -f "$LATENTS_PATH" ]; then echo "[error] latents not found: $LATENTS_PATH"; exit 1; fi
if [ ! -f "$FID_STAT" ]; then echo "[warn] FID stat not found: $FID_STAT -> in-training FID OFF."; fi

mkdir -p "$CKPT_DIR"
RESUME_ARGS=()
if [ "${FRESH:-1}" = "1" ]; then
    echo "[fresh] FRESH=1 -> from scratch"
else
    LATEST=$(ls -1 ${CKPT_DIR}/ckpt_step*.pt 2>/dev/null | sort -V | tail -1)
    if [ -n "$LATEST" ]; then echo "[resume] $LATEST"; RESUME_ARGS=(--resume "$LATEST"); fi
fi

echo "[afhq] algo=$ALGO cat=$CAT run=$RUN_NAME seed=$SEED -> results/$DATASET/$RUN_NAME"
echo "[note] T/kappa MUST match the async run being controlled for (0.8 / 0.5)."
accelerate launch --num_processes "$NUM_GPUS" --multi_gpu src/vanila_lfm/train_flow_latent.py \
    --algo det_schedule --T 0.8 --kappa 0.5 \
    --latents_path "$LATENTS_PATH" \
    --dataset_name "$DATASET" \
    --subset_size 0 --subset_seed 42 \
    --results_root ./results \
    --scale_factor 0.18215 \
    --model_type DiT-L/2 \
    --image_size 256 --f 8 \
    --num_in_channels 4 --num_out_channels 4 \
    --num_classes 1 --label_dim 0 --label_dropout 0.0 \
    --nf 256 --ch_mult 1 2 3 4 --attn_resolutions 16 8 4 --num_res_blocks 2 \
    --batch_size "$BATCH" --grad_accum_steps 1 \
    --num_iter "$NUM_ITER" \
    --lr 2e-4 --no_lr_decay --weight_decay 0.0 --grad_clip 1.0 --warmup_steps 0 \
    --ema_decay 0.9999 \
    --num_workers 16 --seed "$SEED" --run_name "$RUN_NAME" \
    --log_every 100 --sample_every 5000 --ckpt_every 10000 \
    --keep_last_ckpts 0 \
    --sample_nfe 50 --n_sample_grid 16 \
    --fid_every "$FID_EVERY" --fid_num_samples "$FID_NUM_SAMPLES" \
    --fid_nfe "$FID_NFE" --fid_batch "$FID_BATCH" --fid_stat_path "$FID_STAT" \
    "${RESUME_ARGS[@]}" \
    "$@"