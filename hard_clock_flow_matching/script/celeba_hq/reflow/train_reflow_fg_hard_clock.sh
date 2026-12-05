#!/bin/bash
# src/hard_clock_flow_matching/script/celeba_hq/reflow/train_reflow_fg_hard_clock.sh
# 2-stage (reflow): (1) generate 50K (data,noise) pairs from the 1-stage
# async model, then (2) train a straight-FM reflow model on them.
# Output: results/celeba_hq/fg_hard_clock/reflow/{checkpoints,samples,pairs}
#
# Convention is identical to 1-stage (x_0=data@t=0, x_1=noise@t=1), so the
# reflow model is sampled the SAME way (t=1->0). No reverse-time anywhere.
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

STAGE1_CKPT_DIR="results/${DATASET}/${ALGO}/checkpoints"
REFLOW_DIR="results/${DATASET}/${ALGO}/reflow"
SAVE_DIR="${REFLOW_DIR}/checkpoints"
PAIR_FILE="${PAIR_FILE:-${REFLOW_DIR}/pairs_dopri5_50k.pt}"

NUM_PAIRS="${NUM_PAIRS:-50000}"
NUM_ITER="${NUM_ITER:-200000}"
NUM_GPUS="${NUM_GPUS:-4}"

mkdir -p "$SAVE_DIR"

# ---- pick the 1-stage checkpoint to reflow from (latest, numeric sort) ----
STAGE1_CKPT="${STAGE1_CKPT:-$(ls -1 ${STAGE1_CKPT_DIR}/ckpt_step*.pt 2>/dev/null | sort -V | tail -1)}"
if [ -z "$STAGE1_CKPT" ]; then
    echo "[error] no 1-stage ckpt under $STAGE1_CKPT_DIR"
    echo "        train the 1-stage model first: bash src/hard_clock_flow_matching/script/celeba_hq/${ALGO}.sh"
    exit 1
fi
echo "[stage1] $STAGE1_CKPT"

# ---- Step 1: generate pairs (skip if already present) ----
if [ -f "$PAIR_FILE" ]; then
    echo "[pairs ] exists, skip generation: $PAIR_FILE"
else
    echo "[pairs ] generating $NUM_PAIRS pairs (dopri5) -> $PAIR_FILE"
    accelerate launch --num_processes "$NUM_GPUS" --multi_gpu src/hard_clock_flow_matching/generate_pairs.py \
        --checkpoint "$STAGE1_CKPT" \
        --output_path "$PAIR_FILE" \
        --num_pairs "$NUM_PAIRS" \
        --method dopri5 \
        --batch_size 32 \
        --seed 0 \
        --skip_existing
fi

# ---- Step 2: train reflow (straight FM on the pairs) ----
# init_ckpt auto-detected from pair metadata (= STAGE1_CKPT).
# effective batch 32 = 4 GPU x 8.
accelerate launch --num_processes "$NUM_GPUS" --multi_gpu src/hard_clock_flow_matching/train_reflow.py \
    --pair_file "$PAIR_FILE" \
    --save_dir "$SAVE_DIR" \
    --num_iter "$NUM_ITER" \
    --batch_size 8 \
    --num_workers 16 \
    --lr 2e-4 --weight_decay 0.0 --grad_clip 1.0 \
    --ema_decay 0.9999 \
    --log_every 100 --save_every 10000 --sample_every 5000 \
    --sample_method euler --sample_nfe 8 --sample_count 16 \
    "$@"
