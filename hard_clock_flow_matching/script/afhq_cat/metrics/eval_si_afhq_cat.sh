#!/bin/bash
set -euo pipefail

SCRIPT_FILE="$(realpath "${BASH_SOURCE[0]}")"
SCRIPT_DIR="$(dirname "$SCRIPT_FILE")"
REGISTRATION_ROOT="${SCRIPT_FILE%%/src/hard_clock_flow_matching/*}"
LFM_ROOT="$REGISTRATION_ROOT"
PROJECT_ROOT="$REGISTRATION_ROOT"
cd "$REGISTRATION_ROOT"
export PYTHONPATH="$REGISTRATION_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"


SIGMA="${1:?usage: bash src/hard_clock_flow_matching/script/afhq_cat/metrics/eval_si_afhq_cat.sh 0.5|1.0 [BEST_STEP]}"
case "$SIGMA" in
  0.5) RUN_NAME="si_z_sigma0p5" ;;
  1|1.0) SIGMA="1.0"; RUN_NAME="si_z_sigma1" ;;
  *)
    echo "[error] this experiment fixes sigma to 0.5 or 1.0" >&2
    exit 2
    ;;
esac

RESULTS_ROOT="${RESULTS_ROOT:-$LFM_ROOT/results}"
RESULT_DIR="$RESULTS_ROOT/afhq_cat/$RUN_NAME"
FID_CSV="$RESULT_DIR/fid_log.csv"
STEP="${2:-}"
if [ -z "$STEP" ]; then
  if [ ! -f "$FID_CSV" ]; then
    echo "[error] missing proxy FID log: $FID_CSV" >&2
    exit 1
  fi
  STEP=$(awk -F, '
    NR > 1 && $1 ~ /^[0-9]+$/ && $2 != "" {
      if (!found || ($2 + 0) < best) {
        best = $2 + 0
        step = $1
        found = 1
      }
    }
    END { if (found) print step }
  ' "$FID_CSV")
  if [ -z "$STEP" ]; then
    echo "[error] no valid proxy FID row in $FID_CSV" >&2
    exit 1
  fi
  echo "[best] selected lowest proxy FID step=$STEP from $FID_CSV"
fi
if ! [[ "$STEP" =~ ^[0-9]+$ ]]; then
  echo "[error] BEST_STEP must be an integer, got: $STEP" >&2
  exit 2
fi

printf -v PADDED_STEP "%07d" "$STEP"
CHECKPOINT="$RESULT_DIR/checkpoints/ckpt_step${PADDED_STEP}.pt"
FAKE_PATH="${FAKE_PATH:-$RESULT_DIR/eval_samples_dopri5_step${PADDED_STEP}}"
OUT_JSON="${OUT_JSON:-$RESULT_DIR/metrics_dopri5_step${PADDED_STEP}.json}"
SAMPLE_SCRIPT="${SAMPLE_SCRIPT:-$LFM_ROOT/sample.py}"
METRICS_SCRIPT="${METRICS_SCRIPT:-$LFM_ROOT/src/hard_clock_flow_matching/pytorch_fid/metrics.py}"
PRECOMPUTED_STATS="${PRECOMPUTED_STATS:-$LFM_ROOT/pytorch_fid/afhq_cat_stat.npy}"
REAL_PATH="${REAL_PATH:-/ssd1/dataset/afhq_cat/train}"
CACHE_REAL="${CACHE_REAL:-$LFM_ROOT/pytorch_fid/afhq_cat_features.npz}"
SAMPLE_BATCH="${SAMPLE_BATCH:-64}"
GPU_IDS="${GPU_IDS:-0,1,2,3}"
PORT="${PORT:-29801}"

for REQUIRED_FILE in \
  "$CHECKPOINT" "$SAMPLE_SCRIPT" "$METRICS_SCRIPT" "$PRECOMPUTED_STATS"; do
  if [ ! -f "$REQUIRED_FILE" ]; then
    echo "[error] missing file: $REQUIRED_FILE" >&2
    exit 1
  fi
done
if [ ! -d "$REAL_PATH" ] && [ ! -f "$CACHE_REAL" ]; then
  echo "[error] both AFHQ-Cat real images and VGG cache are missing" >&2
  echo "        override REAL_PATH and/or CACHE_REAL" >&2
  exit 1
fi
mkdir -p "$FAKE_PATH"

echo "[sample] AFHQ-Cat $RUN_NAME EMA / Dopri5 / 50k / step=$STEP"
accelerate launch \
  --num_processes 4 \
  --multi_gpu \
  --gpu_ids "$GPU_IDS" \
  --main_process_port "$PORT" \
  "$SAMPLE_SCRIPT" \
  --checkpoint "$CHECKPOINT" \
  --output_dir "$FAKE_PATH" \
  --num_samples 50000 \
  --method dopri5 \
  --nfe 64 \
  --atol 1e-5 --rtol 1e-5 \
  --batch_size "$SAMPLE_BATCH" \
  --seed 0 \
  --skip_existing \
  --vae_id stabilityai/sd-vae-ft-mse \
  --scale_factor 0.18215

echo "[eval] original LFM metrics.py / full AFHQ-Cat references"
python "$METRICS_SCRIPT" \
  --algo "$RUN_NAME" \
  --method dopri5 \
  --nfe 64 \
  --precomputed_stats "$PRECOMPUTED_STATS" \
  --fake_path "$FAKE_PATH" \
  --num_fake 50000 \
  --save_json "$OUT_JSON" \
  --compute_recall 1 \
  --recall_feat_net vgg \
  --recall_k 3 \
  --recall_resize 256 \
  --pr_no_equalize \
  --real_path "$REAL_PATH" \
  --cache_real "$CACHE_REAL"

echo "[done] $OUT_JSON"
