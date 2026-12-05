#!/bin/bash
set -euo pipefail

SCRIPT_FILE="$(realpath "${BASH_SOURCE[0]}")"
SCRIPT_DIR="$(dirname "$SCRIPT_FILE")"
REGISTRATION_ROOT="${SCRIPT_FILE%%/src/hard_clock_flow_matching/*}"
LFM_ROOT="$REGISTRATION_ROOT"
PROJECT_ROOT="$REGISTRATION_ROOT"
cd "$REGISTRATION_ROOT"
export PYTHONPATH="$REGISTRATION_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"


SIGMA="${1:?usage: bash src/hard_clock_flow_matching/script/afhq_cat/train_si_afhq_cat.sh 0.5|1.0}"
case "$SIGMA" in
  0.5) RUN_NAME="si_z_sigma0p5" ;;
  1|1.0) SIGMA="1.0"; RUN_NAME="si_z_sigma1" ;;
  *)
    echo "[error] this experiment fixes sigma to 0.5 or 1.0" >&2
    exit 2
    ;;
esac

LATENTS_PATH="${LATENTS_PATH:-/ssd1/dataset/afhq_cat/afhq_cat_latents.pt}"
FID_STAT="${FID_STAT:-/nas/users/hyuntae/code/doctor/LFM/pytorch_fid/afhq_cat_stat.npy}"
RESULTS_ROOT="${RESULTS_ROOT:-$LFM_ROOT/results}"
CKPT_DIR="$RESULTS_ROOT/afhq_cat/$RUN_NAME/checkpoints"
GPU_IDS="${GPU_IDS:-0,1,2,3}"
PORT="${PORT:-29701}"

if [ ! -f "$LATENTS_PATH" ]; then
  echo "[error] missing AFHQ-Cat latent cache: $LATENTS_PATH" >&2
  echo "        override with LATENTS_PATH=/actual/path" >&2
  exit 1
fi
if [ ! -f "$FID_STAT" ]; then
  echo "[error] missing full AFHQ-Cat FID statistics: $FID_STAT" >&2
  echo "        override with FID_STAT=/actual/path" >&2
  exit 1
fi
python "$SCRIPT_DIR/validate_afhq_cat_latents.py" \
  --latents_path "$LATENTS_PATH"

mkdir -p "$CKPT_DIR"
LATEST=$(find "$CKPT_DIR" -maxdepth 1 -type f -name 'ckpt_step*.pt' | sort -V | tail -1)
RESUME_ARGS=()
if [ -n "$LATEST" ]; then
  echo "[resume] $LATEST"
  RESUME_ARGS=(--resume "$LATEST")
else
  echo "[fresh] SI-z sigma=$SIGMA / full AFHQ-Cat (5,065 images)"
fi

accelerate launch \
  --num_processes 4 \
  --multi_gpu \
  --gpu_ids "$GPU_IDS" \
  --main_process_port "$PORT" \
  src/vanila_lfm/train_flow_latent.py \
  --algo si_z \
  --si_sigma "$SIGMA" \
  --si_time_eps 1e-5 \
  --latents_path "$LATENTS_PATH" \
  --dataset_name afhq_cat \
  --run_name "$RUN_NAME" \
  --subset_size 0 \
  --subset_seed 42 \
  --results_root "$RESULTS_ROOT" \
  --scale_factor 0.18215 \
  --model_type DiT-L/2 \
  --image_size 256 --f 8 \
  --num_in_channels 4 --num_out_channels 4 \
  --num_classes 1 --label_dim 0 --label_dropout 0.0 \
  --nf 256 --ch_mult 1 2 3 4 --attn_resolutions 16 8 4 \
  --num_res_blocks 2 \
  --batch_size 8 --grad_accum_steps 1 \
  --num_iter 400000 \
  --lr 2e-4 --no_lr_decay --weight_decay 0.0 \
  --grad_clip 1.0 --warmup_steps 0 \
  --ema_decay 0.9999 \
  --num_workers 16 --seed 42 \
  --log_every 100 --plot_every 500 \
  --sample_every 5000 --ckpt_every 10000 \
  --keep_last_ckpts 0 \
  --sample_nfe 50 --n_sample_grid 16 \
  --vae_id stabilityai/sd-vae-ft-mse \
  --fid_every 10000 --fid_num_samples 5000 \
  --fid_nfe 50 --fid_batch 32 --fid_seed 0 \
  --fid_stat_path "$FID_STAT" \
  "${RESUME_ARGS[@]}"
