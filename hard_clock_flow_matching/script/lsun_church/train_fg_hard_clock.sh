#!/bin/bash
# src/hard_clock_flow_matching/script/lsun_church/train_fg_hard_clock.sh
# lsun_church (256), DiT-L/2 -- limited-data study. FROM SCRATCH: FRESH=1 bash <this>
#
# DESIGN (why these settings):
#   * Recipe is fixed & identical across ALL datasets (fair): lr 2e-4,
#     eff batch 32, EMA 0.9999, DiT-L/2.
#   * CONSTANT lr (--no_lr_decay): the right training length per dataset is
#     unknown a priori, and cosine would force a horizon. Constant lr removes
#     the horizon entirely -> just train and read the best checkpoint off the
#     FID curve. NUM_ITER below is only an UPPER BOUND, not a target.
#   * In-training FID (distributed) every FID_EVERY steps -> fid.png. Each
#     dataset converges at a DIFFERENT step; pick its own best from the curve.
#     Tiny datasets peak early (overfit) -> stop there (Ctrl-C ok).
#   * fm vs async share identical settings within a dataset -> valid compare.
#   * REQUIRES latents with --save_flipped (h-flip aug).
#   * fg path REQUIRES --save_saliency in the latents.
# Output: results/lsun_church/fg_hard_clock/{checkpoints,samples,fid.png}
set -e

SCRIPT_FILE="$(realpath "${BASH_SOURCE[0]}")"
SCRIPT_DIR="$(dirname "$SCRIPT_FILE")"
REGISTRATION_ROOT="${SCRIPT_FILE%%/src/hard_clock_flow_matching/*}"
LFM_ROOT="$REGISTRATION_ROOT"
PROJECT_ROOT="$REGISTRATION_ROOT"
cd "$REGISTRATION_ROOT"
export PYTHONPATH="$REGISTRATION_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

ALGO="fg_hard_clock"
DATASET="lsun_church"
LATENTS_PATH="${LATENTS_PATH:-/ssd1/dataset/lsun_church/lsun_church_latents.pt}"
CKPT_DIR="results/${DATASET}/${ALGO}/checkpoints"

# Upper bound on steps (NOT a tuned target). Stop earlier via fid.png; raise
# only if the curve is still clearly improving at the end.
NUM_ITER="${NUM_ITER:-400000}"
N="${N:-126227}"
BATCH="${BATCH:-8}"
NUM_GPUS="${NUM_GPUS:-4}"
EFF=$(( BATCH * NUM_GPUS ))
EPOCHS_EQUIV=$(( NUM_ITER * EFF / N ))

# --- in-training FID (distributed) ---
FID_STAT="${FID_STAT:-pytorch_fid/lsun_church_stat.npy}"
FID_EVERY="${FID_EVERY:-10000}"
FID_NUM_SAMPLES="${FID_NUM_SAMPLES:-5000}"
FID_NFE="${FID_NFE:-50}"
FID_BATCH="${FID_BATCH:-32}"

if [ ! -f "$LATENTS_PATH" ]; then
    echo "[error] latents not found: $LATENTS_PATH"
    echo "        Extract WITH flip aug + saliency:"
    echo "          accelerate launch src/hard_clock_flow_matching/extract_latents.py \\"
    echo "              --dataset lsun_church --datadir /ssd1/dataset/lsun_church/train \\"
    echo "              --save_dir /ssd1/dataset/lsun_church --image_size 256 \\"
    echo "              --store_std --save_flipped --save_saliency --saliency_method u2net"
    exit 1
fi

HAS_SAL=$(python -c "import torch,sys; d=torch.load(sys.argv[1], map_location='cpu', weights_only=False); print('1' if d.get('saliency') is not None else '0')" "$LATENTS_PATH")
if [ "$HAS_SAL" != "1" ]; then
    echo "[error] latents at $LATENTS_PATH has no saliency. Re-extract with --save_saliency."
    exit 1
fi

if [ ! -f "$FID_STAT" ]; then
    echo "[warn] FID stat not found: $FID_STAT -> in-training FID will be OFF."
    echo "       create: python src/hard_clock_flow_matching/pytorch_fid/compute_stat_from_folder.py \\"
    echo "                   --datadir /ssd1/dataset/lsun_church/train --save_path $FID_STAT --image_size 256"
fi

mkdir -p "$CKPT_DIR"

RESUME_ARGS=()
if [ "${FRESH:-0}" = "1" ]; then
    echo "[fresh] FRESH=1 -> train from scratch"
else
    LATEST_CKPT=$(ls -1 ${CKPT_DIR}/ckpt_step*.pt 2>/dev/null | sort -V | tail -1)
    if [ -n "$LATEST_CKPT" ]; then
        echo "[resume] $LATEST_CKPT"; RESUME_ARGS=(--resume "$LATEST_CKPT")
    else
        echo "[fresh ] no ckpt under $CKPT_DIR"
    fi
fi

echo "[${DATASET}/${ALGO}] N=$N eff_batch=$EFF  NUM_ITER(cap)=$NUM_ITER (~${EPOCHS_EQUIV} ep)  lr=CONSTANT 2e-4"
echo "[fid] every=$FID_EVERY samples=$FID_NUM_SAMPLES nfe=$FID_NFE stat=$FID_STAT"
echo "[note] training length is decided by fid.png, NOT by NUM_ITER. Stop at the best."
accelerate launch --num_processes "$NUM_GPUS" --multi_gpu src/vanila_lfm/train_flow_latent.py \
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