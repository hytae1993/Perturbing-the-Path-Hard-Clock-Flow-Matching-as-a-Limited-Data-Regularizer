#!/bin/bash
# src/hard_clock_flow_matching/script/celeba_hq/metrics/reflow/eval_reflow_fg_hard_clock.sh
# 2-stage (reflow) eval on celeba_hq. Same sampling dir as 1-stage (t=1->0).
# Recall protocol (MUST match across all algos):
#   VGG-16 FC2 (L2) | k=3 | resize 256 | no-equalize (StyleGAN pr).
# Default METHOD=euler NFE=8 (few-step regime where reflow shines).
# Samples : results/celeba_hq/fg_hard_clock/reflow/eval_samples_<tag>
# FID json: results/fid/celeba_hq/reflow/metrics_fg_hard_clock_<tag>.json
'''
for nfe in 1 2 4 8 16; do
  METHOD=euler NFE=$nfe bash src/hard_clock_flow_matching/script/celeba_hq/metrics/reflow/eval_reflow_fg_hard_clock.sh
done
'''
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
METHOD="${METHOD:-euler}"
NFE="${NFE:-8}"
TAG="${METHOD}_nfe$(printf '%03d' "$NFE")"

CKPT_DIR="results/${DATASET}/${ALGO}/reflow/checkpoints"
CHECKPOINT="${CHECKPOINT:-$(ls -1 ${CKPT_DIR}/ckpt_step*.pt 2>/dev/null | sort -V | tail -1)}"
if [ -z "$CHECKPOINT" ]; then
    echo "[error] no reflow ckpt under $CKPT_DIR"
    echo "        train reflow first: bash src/hard_clock_flow_matching/script/${DATASET}/reflow/train_reflow_${ALGO}.sh"
    exit 1
fi

FAKE_PATH="${FAKE_PATH:-results/${DATASET}/${ALGO}/reflow/eval_samples_${TAG}}"
OUT_JSON="${OUT_JSON:-results/fid/${DATASET}/reflow/metrics_${ALGO}_${TAG}.json}"
PRECOMPUTED_STATS="${PRECOMPUTED_STATS:-pytorch_fid/celebahq_stat.npy}"
REAL_PATH="${REAL_PATH:-/ssd1/dataset/celeba_hq}"
CACHE_REAL="${CACHE_REAL:-pytorch_fid/${DATASET}_features.npz}"
NUM_FAKE="${NUM_FAKE:-50000}"
SAMPLE_BATCH="${SAMPLE_BATCH:-64}"
NUM_GPUS="${NUM_GPUS:-4}"
COMPUTE_RECALL="${COMPUTE_RECALL:-1}"
COMPUTE_IS="${COMPUTE_IS:-0}"

# --- recall protocol ---
RECALL_FEAT_NET="${RECALL_FEAT_NET:-vgg}"
RECALL_K="${RECALL_K:-3}"
RECALL_RESIZE="${RECALL_RESIZE:-256}"
NVLABS_VGG_PATH="${NVLABS_VGG_PATH:-vgg16.pt}"
PR_NO_EQUALIZE="${PR_NO_EQUALIZE:-1}"

if [ ! -f "$PRECOMPUTED_STATS" ]; then
    echo "[error] stats not found: $PRECOMPUTED_STATS"
    exit 1
fi
mkdir -p "$(dirname "$OUT_JSON")" "$FAKE_PATH"

echo "[REFLOW eval] ${ALGO} ${METHOD} nfe=${NFE}  recall:net=${RECALL_FEAT_NET} k=${RECALL_K} noeq=${PR_NO_EQUALIZE}"
echo "       ckpt=${CHECKPOINT}"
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
    if [ -d "$REAL_PATH" ] || [ -f "$CACHE_REAL" ]; then
        EXTRA+=(--real_path "$REAL_PATH" --cache_real "$CACHE_REAL")
    fi
fi
python src/hard_clock_flow_matching/pytorch_fid/metrics.py \
    --algo "$ALGO" --method "$METHOD" --nfe "$NFE" \
    --precomputed_stats "$PRECOMPUTED_STATS" \
    --fake_path "$FAKE_PATH" --num_fake "$NUM_FAKE" \
    --save_json "$OUT_JSON" \
    "${EXTRA[@]}" "$@"
echo "[done] $OUT_JSON"
