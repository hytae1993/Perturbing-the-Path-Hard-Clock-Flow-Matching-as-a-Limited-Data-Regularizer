#!/bin/bash
# src/hard_clock_flow_matching/script/celeba_hq/train_sweep.sh
# DATA-QUANTITY SWEEP for celeba_hq (full=30000). Trains ONE algorithm on a
# fixed random subset of SUBSET_SIZE images and monitors FID vs the FULL
# celeba_hq statistic (overfitting to the subset shows up as worse FID vs the
# true distribution -- that is the signal).
#
#   ALGO=fm|async   SUBSET_SIZE=<K or 0=full>   [FRESH=1]   [DATASET=<name>]
#
# Subsets are nested (5k subset of 10k ...) and identical across algorithms for
# the same SUBSET_SEED, so only N varies. Recipe is identical to every other
# run (constant lr 2e-4, eff batch 32, EMA 0.9999). NUM_ITER is an upper bound;
# pick the best checkpoint per (size, algo) from fid.png.
#
# Override DATASET to give a run its own results dir (e.g. regularizer sweeps);
# save AND resume then both use results/$DATASET/$ALGO/checkpoints.
#
# Example (CelebA decreasing):
#   for K in 2500 5000 10000 20000 0; do for A in fm async; do
#     SUBSET_SIZE=$K ALGO=$A FRESH=1 bash src/hard_clock_flow_matching/script/celeba_hq/train_sweep.sh; done; done
#
# Example (weight-decay baseline, isolated dir):
#   DATASET=celeba_hq_n5000_fm_wd001 SUBSET_SIZE=5000 ALGO=fm FRESH=1 \
#     bash src/hard_clock_flow_matching/script/celeba_hq/train_sweep.sh --weight_decay 0.01
set -e

SCRIPT_FILE="$(realpath "${BASH_SOURCE[0]}")"
SCRIPT_DIR="$(dirname "$SCRIPT_FILE")"
REGISTRATION_ROOT="${SCRIPT_FILE%%/src/hard_clock_flow_matching/*}"
LFM_ROOT="$REGISTRATION_ROOT"
PROJECT_ROOT="$REGISTRATION_ROOT"
cd "$REGISTRATION_ROOT"
export PYTHONPATH="$REGISTRATION_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

ALGO="${ALGO:?set ALGO=fm or ALGO=async}"
SUBSET_SIZE="${SUBSET_SIZE:?set SUBSET_SIZE (e.g. 5000; 0=full)}"
SUBSET_SEED="${SUBSET_SEED:-42}"
if [ "$SUBSET_SIZE" = "0" ]; then TAG="full"; else TAG="n${SUBSET_SIZE}"; fi

DATASET="${DATASET:-celeba_hq_${TAG}}"     # -> results/celeba_hq_n10000/<algo>; override for isolated dirs
LATENTS_PATH="${LATENTS_PATH:-/ssd1/dataset/celeba_hq/celeba_hq_latents.pt}"
CKPT_DIR="results/${DATASET}/${ALGO}/checkpoints"

case "$ALGO" in
  fm) KFLAGS=(--algo fm) ;;
  *)  KFLAGS=(--algo "$ALGO" --T 0.8 --kappa 0.5) ;;
esac

NUM_ITER="${NUM_ITER:-400000}"          # upper bound; fid.png decides best
BATCH="${BATCH:-8}"; NUM_GPUS="${NUM_GPUS:-4}"

# FID vs the FULL celeba_hq stat (NOT a subset stat).
FID_STAT="${FID_STAT:-pytorch_fid/celebahq_stat.npy}"
FID_EVERY="${FID_EVERY:-10000}"
FID_NUM_SAMPLES="${FID_NUM_SAMPLES:-5000}"
FID_NFE="${FID_NFE:-50}"; FID_BATCH="${FID_BATCH:-32}"

if [ ! -f "$LATENTS_PATH" ]; then echo "[error] latents not found: $LATENTS_PATH"; exit 1; fi
if [ ! -f "$FID_STAT" ]; then echo "[warn] FID stat not found: $FID_STAT -> FID OFF."; fi

mkdir -p "$CKPT_DIR"
RESUME_ARGS=()
if [ "${FRESH:-0}" = "1" ]; then
    echo "[fresh] FRESH=1 -> from scratch"
else
    LATEST=$(ls -1 ${CKPT_DIR}/ckpt_step*.pt 2>/dev/null | sort -V | tail -1)
    if [ -n "$LATEST" ]; then echo "[resume] $LATEST"; RESUME_ARGS=(--resume "$LATEST"); fi
fi

echo "[celeba_hq sweep] algo=$ALGO subset=$SUBSET_SIZE (seed=$SUBSET_SEED) -> $DATASET  num_iter(cap)=$NUM_ITER  stat=$FID_STAT(FULL)"
accelerate launch --num_processes "$NUM_GPUS" --multi_gpu src/vanila_lfm/train_flow_latent.py \
    "${KFLAGS[@]}" \
    --latents_path "$LATENTS_PATH" \
    --dataset_name "$DATASET" \
    --subset_size "$SUBSET_SIZE" --subset_seed "$SUBSET_SEED" \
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
    --num_workers 16 --seed 42 \
    --log_every 100 --sample_every 5000 --ckpt_every 10000 \
    --keep_last_ckpts 0 \
    --sample_nfe 50 --n_sample_grid 16 \
    --fid_every "$FID_EVERY" --fid_num_samples "$FID_NUM_SAMPLES" \
    --fid_nfe "$FID_NFE" --fid_batch "$FID_BATCH" --fid_stat_path "$FID_STAT" \
    "${RESUME_ARGS[@]}" \
    "$@"