#!/bin/bash
# src/hard_clock_flow_matching/script/celeba_hq/metrics/eval_si.sh
# Final SI-z evaluation on the fixed CelebA-HQ 5k experiment.
# Generates 50k samples, then computes FID against the FULL CelebA-HQ
# statistic and recall against the FULL real-image set.
#
# Usage:
#   bash src/hard_clock_flow_matching/script/celeba_hq/metrics/eval_si.sh 0.5 70000
#   bash src/hard_clock_flow_matching/script/celeba_hq/metrics/eval_si.sh 1.0 70000
set -euo pipefail

SCRIPT_FILE="$(realpath "${BASH_SOURCE[0]}")"
SCRIPT_DIR="$(dirname "$SCRIPT_FILE")"
REGISTRATION_ROOT="${SCRIPT_FILE%%/src/hard_clock_flow_matching/*}"
LFM_ROOT="$REGISTRATION_ROOT"
PROJECT_ROOT="$REGISTRATION_ROOT"
cd "$REGISTRATION_ROOT"
export PYTHONPATH="$REGISTRATION_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

if [ "$#" -lt 1 ]; then
    echo "usage: bash $0 SIGMA [STEP]"
    echo "example: bash $0 0.5 70000"
    exit 2
fi

SIGMA="$1"
STEP="${2:-70000}"
case "$SIGMA" in
    0.5) SIGMA_TAG="0p5" ;;
    1.0|1) SIGMA_TAG="1p0" ;;
    *) echo "[error] SIGMA must be 0.5 or 1.0; got: $SIGMA"; exit 2 ;;
esac

if ! [[ "$STEP" =~ ^[0-9]+$ ]]; then
    echo "[error] STEP must be an integer; got: $STEP"
    exit 2
fi

ALGO="si_z"
DATASET="celeba_hq_n5000"
RUN_NAME="si_z_sigma${SIGMA_TAG}"
METHOD="${METHOD:-dopri5}"
NFE="${NFE:-64}"
STEP_TAG=$(printf '%07d' "$STEP")

CKPT_DIR="results/${DATASET}/${RUN_NAME}/checkpoints"
CHECKPOINT="${CHECKPOINT:-${CKPT_DIR}/ckpt_step${STEP_TAG}.pt}"
FAKE_PATH="${FAKE_PATH:-results/${DATASET}/${RUN_NAME}/eval_samples_step${STEP_TAG}}"
OUT_JSON="${OUT_JSON:-results/fid/${DATASET}/metrics_${RUN_NAME}_step${STEP_TAG}.json}"

# FID and recall must use the full CelebA-HQ distribution, not the 5k subset.
PRECOMPUTED_STATS="${PRECOMPUTED_STATS:-pytorch_fid/celebahq_stat.npy}"
REAL_PATH="${REAL_PATH:-/ssd1/dataset/celeba_hq/train}"
CACHE_REAL="${CACHE_REAL:-pytorch_fid/celeba_hq_features.npz}"

NUM_FAKE="${NUM_FAKE:-50000}"
SAMPLE_BATCH="${SAMPLE_BATCH:-64}"
NUM_GPUS="${NUM_GPUS:-4}"
COMPUTE_RECALL="${COMPUTE_RECALL:-1}"
COMPUTE_IS="${COMPUTE_IS:-0}"

# Recall protocol: identical to the existing FM/async evaluation.
RECALL_FEAT_NET="${RECALL_FEAT_NET:-vgg}"
RECALL_K="${RECALL_K:-3}"
RECALL_RESIZE="${RECALL_RESIZE:-256}"
NVLABS_VGG_PATH="${NVLABS_VGG_PATH:-vgg16.pt}"
PR_NO_EQUALIZE="${PR_NO_EQUALIZE:-1}"

if [ ! -f "$CHECKPOINT" ]; then
    echo "[error] checkpoint not found: $CHECKPOINT"
    exit 1
fi
if [ ! -f "$PRECOMPUTED_STATS" ]; then
    echo "[error] stats not found: $PRECOMPUTED_STATS"
    exit 1
fi
if [ "$COMPUTE_RECALL" = "1" ] && [ ! -d "$REAL_PATH" ] && [ ! -f "$CACHE_REAL" ]; then
    echo "[error] recall requires either the full real-image directory or cache"
    echo "        REAL_PATH=$REAL_PATH"
    echo "        CACHE_REAL=$CACHE_REAL"
    echo "        Set REAL_PATH to the actual full CelebA-HQ image directory."
    exit 1
fi

mkdir -p "$(dirname "$OUT_JSON")" "$FAKE_PATH"

echo "[eval] ${ALGO} sigma=${SIGMA} step=${STEP_TAG} ${METHOD} nfe=${NFE}"
echo "       checkpoint=${CHECKPOINT}"
echo "       samples=${FAKE_PATH} (${NUM_FAKE})"
echo "       FID stats=${PRECOMPUTED_STATS}"
echo "       recall: real=${REAL_PATH} cache=${CACHE_REAL} net=${RECALL_FEAT_NET} k=${RECALL_K}"

accelerate launch --num_processes "$NUM_GPUS" --multi_gpu src/hard_clock_flow_matching/sample.py \
    --checkpoint "$CHECKPOINT" --output_dir "$FAKE_PATH" \
    --num_samples "$NUM_FAKE" --method "$METHOD" --nfe "$NFE" \
    --batch_size "$SAMPLE_BATCH" --seed 0 --skip_existing

EXTRA=(--compute_recall "$COMPUTE_RECALL")
[ "$COMPUTE_IS" = "1" ] && EXTRA+=(--compute_is)
if [ "$COMPUTE_RECALL" = "1" ]; then
    EXTRA+=(--recall_feat_net "$RECALL_FEAT_NET" --recall_k "$RECALL_K" \
            --recall_resize "$RECALL_RESIZE")
    [ "$RECALL_FEAT_NET" = "nvlabs_vgg" ] && EXTRA+=(--nvlabs_vgg_path "$NVLABS_VGG_PATH")
    [ "$PR_NO_EQUALIZE" = "1" ] && EXTRA+=(--pr_no_equalize)
    EXTRA+=(--real_path "$REAL_PATH" --cache_real "$CACHE_REAL")
fi

python src/hard_clock_flow_matching/pytorch_fid/metrics.py \
    --algo "$ALGO" --method "$METHOD" --nfe "$NFE" \
    --precomputed_stats "$PRECOMPUTED_STATS" \
    --fake_path "$FAKE_PATH" --num_fake "$NUM_FAKE" \
    --save_json "$OUT_JSON" \
    "${EXTRA[@]}" "${@:3}"

echo "[done] $OUT_JSON"
