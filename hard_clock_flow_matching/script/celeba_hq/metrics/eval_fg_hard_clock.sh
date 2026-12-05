#!/bin/bash
# src/hard_clock_flow_matching/script/celeba_hq/metrics/eval_fg_hard_clock.sh
# 1-stage eval on celeba_hq. Sample -> FID + Recall.
# Recall protocol (MUST match across all algos for comparability):
#   VGG-16 FC2 (L2) | k=3 (Kynkaanniemi 2019) | resize 256 | no-equalize (StyleGAN pr).
# Override any knob via env, e.g.  RECALL_K=5 PR_NO_EQUALIZE=0 bash <this>.
# Samples : results/celeba_hq/fg_hard_clock/eval_samples_<tag>
# FID json: results/fid/celeba_hq/metrics_fg_hard_clock_<tag>.json
# Needs pytorch_fid/celebahq_stat.npy and REAL_PATH (image folder) for Recall.
'''
bash src/hard_clock_flow_matching/script/celeba_hq/metrics/eval_fg_hard_clock.sh

METHOD=euler NFE=8 bash src/hard_clock_flow_matching/script/celeba_hq/metrics/eval_fg_hard_clock.sh

for nfe in 1 2 4 8 16 32 64 128; do
  METHOD=euler NFE=$nfe bash src/hard_clock_flow_matching/script/celeba_hq/metrics/eval_fg_hard_clock.sh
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
METHOD="${METHOD:-dopri5}"
NFE="${NFE:-64}"
TAG="${METHOD}_nfe$(printf '%03d' "$NFE")"

CKPT_DIR="results/${DATASET}/${ALGO}/checkpoints"
CHECKPOINT="${CHECKPOINT:-$(ls -1 ${CKPT_DIR}/ckpt_step*.pt 2>/dev/null | sort -V | tail -1)}"
if [ -z "$CHECKPOINT" ]; then echo "[error] no ckpt under $CKPT_DIR (set CHECKPOINT=...)"; exit 1; fi

FAKE_PATH="${FAKE_PATH:-results/${DATASET}/${ALGO}/eval_samples_${TAG}}"
OUT_JSON="${OUT_JSON:-results/fid/${DATASET}/metrics_${ALGO}_${TAG}.json}"
PRECOMPUTED_STATS="${PRECOMPUTED_STATS:-pytorch_fid/celebahq_stat.npy}"
REAL_PATH="${REAL_PATH:-/ssd1/dataset/celeba_hq}"
CACHE_REAL="${CACHE_REAL:-pytorch_fid/${DATASET}_features.npz}"
NUM_FAKE="${NUM_FAKE:-50000}"
SAMPLE_BATCH="${SAMPLE_BATCH:-32}"
NUM_GPUS="${NUM_GPUS:-4}"
COMPUTE_RECALL="${COMPUTE_RECALL:-1}"
COMPUTE_IS="${COMPUTE_IS:-0}"

# --- recall protocol ---
RECALL_FEAT_NET="${RECALL_FEAT_NET:-vgg}"     # vgg | inception | nvlabs_vgg
RECALL_K="${RECALL_K:-3}"                      # 3 = Kynkaanniemi 2019 ; 5 = prdc/Naeem 2020
RECALL_RESIZE="${RECALL_RESIZE:-256}"          # resize real to the GEN resolution (256)
NVLABS_VGG_PATH="${NVLABS_VGG_PATH:-vgg16.pt}"
PR_NO_EQUALIZE="${PR_NO_EQUALIZE:-1}"          # 1 = all real (query) + all fake (manifold)

if [ ! -f "$PRECOMPUTED_STATS" ]; then
    echo "[error] stats not found: $PRECOMPUTED_STATS"
    echo "        create: python src/hard_clock_flow_matching/pytorch_fid/compute_stat_from_folder.py --folder $REAL_PATH --output $PRECOMPUTED_STATS"
    exit 1
fi
mkdir -p "$(dirname "$OUT_JSON")" "$FAKE_PATH"

echo "[eval] ${ALGO} ${METHOD} nfe=${NFE}  recall:net=${RECALL_FEAT_NET} k=${RECALL_K} noeq=${PR_NO_EQUALIZE}"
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
