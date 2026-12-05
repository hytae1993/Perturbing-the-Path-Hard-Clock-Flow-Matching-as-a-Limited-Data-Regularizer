#!/bin/bash
# src/hard_clock_flow_matching/script/metrics/eval_det_schedule.sh
# EXPERIMENT A eval -- det_schedule, any dataset point. Sample -> FID + Recall.
#
# Recall protocol is IDENTICAL to eval_fm.sh / eval_async.sh (this is what
# makes the three-way comparison valid):
#   VGG-16 FC2 (L2) | k=3 (Kynkaanniemi 2019) | resize 256 | no-equalize.
#
# BEST-CHECKPOINT PROTOCOL (required for the paper number):
#   Read the FID minimum off results/<DATASET>/det_schedule/fid.png, then pass
#   that step explicitly. The default (latest ckpt) is a fallback only --
#   det_schedule may peak at a different step than fm or async, exactly as
#   async peaks later than fm.
#
# Usage (from repo root):
#   # FFHQ 5k (below N*)
#   DATASET=ffhq_n5000 FID_STAT=pytorch_fid/ffhq_stat.npy \
#     REAL_PATH=/ssd1/dataset/ffhq/ffhq_images \
#     CHECKPOINT=results/ffhq_n5000/det_schedule/checkpoints/ckpt_step0150000.pt \
#     bash src/hard_clock_flow_matching/script/metrics/eval_det_schedule.sh
#
#   # FFHQ 20k (above N*)
#   DATASET=ffhq_n20000 FID_STAT=pytorch_fid/ffhq_stat.npy \
#     REAL_PATH=/ssd1/dataset/ffhq/ffhq_images \
#     CHECKPOINT=... bash src/hard_clock_flow_matching/script/metrics/eval_det_schedule.sh
#
#   # CelebA-HQ 5k
#   DATASET=celeba_hq_n5000 FID_STAT=pytorch_fid/celeba_hq_stat.npy \
#     REAL_PATH=/ssd1/dataset/celeba_hq/celeba_hq_images \
#     CHECKPOINT=... bash src/hard_clock_flow_matching/script/metrics/eval_det_schedule.sh
#
#   # AFHQ cat
#   DATASET=afhq_cat FID_STAT=pytorch_fid/afhq_cat_stat.npy \
#     REAL_PATH=/ssd1/dataset/afhq/cat \
#     CHECKPOINT=... bash src/hard_clock_flow_matching/script/metrics/eval_det_schedule.sh
#
# NOTE: FID_STAT / REAL_PATH must be the FULL-distribution stat and the FULL
# real image folder, never a subset -- same as every sweep point.
set -e

SCRIPT_FILE="$(realpath "${BASH_SOURCE[0]}")"
SCRIPT_DIR="$(dirname "$SCRIPT_FILE")"
REGISTRATION_ROOT="${SCRIPT_FILE%%/src/hard_clock_flow_matching/*}"
LFM_ROOT="$REGISTRATION_ROOT"
PROJECT_ROOT="$REGISTRATION_ROOT"
cd "$REGISTRATION_ROOT"
export PYTHONPATH="$REGISTRATION_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

ALGO="det_schedule"
DATASET="${DATASET:?set DATASET, e.g. ffhq_n5000 | ffhq_n20000 | celeba_hq_n5000 | afhq_cat}"
METHOD="${METHOD:-dopri5}"
NFE="${NFE:-64}"
TAG="${METHOD}_nfe$(printf '%03d' "$NFE")"

CKPT_DIR="results/${DATASET}/${ALGO}/checkpoints"
CHECKPOINT="${CHECKPOINT:-$(ls -1 ${CKPT_DIR}/ckpt_step*.pt 2>/dev/null | sort -V | tail -1)}"
if [ -z "$CHECKPOINT" ]; then echo "[error] no ckpt under $CKPT_DIR (set CHECKPOINT=...)"; exit 1; fi
if [ -z "${CHECKPOINT_EXPLICIT:-}" ] && [ -z "${CHECKPOINT_OVERRIDE:-}" ]; then
    echo "[warn] using $(basename "$CHECKPOINT") -- confirm this is the fid.png MINIMUM,"
    echo "       not merely the last step, before reporting this number."
fi

FAKE_PATH="${FAKE_PATH:-results/${DATASET}/${ALGO}/eval_samples_${TAG}}"
OUT_JSON="${OUT_JSON:-results/fid/${DATASET}/metrics_${ALGO}_${TAG}.json}"
PRECOMPUTED_STATS="${FID_STAT:?set FID_STAT to the FULL-distribution stat .npy}"
REAL_PATH="${REAL_PATH:?set REAL_PATH to the FULL real image folder (for recall)}"
CACHE_REAL="${CACHE_REAL:-pytorch_fid/${DATASET%%_n*}_features.npz}"
NUM_FAKE="${NUM_FAKE:-50000}"
SAMPLE_BATCH="${SAMPLE_BATCH:-64}"
NUM_GPUS="${NUM_GPUS:-4}"
COMPUTE_RECALL="${COMPUTE_RECALL:-1}"
COMPUTE_IS="${COMPUTE_IS:-0}"

# --- recall protocol (MUST match eval_fm.sh / eval_async.sh) ---
RECALL_FEAT_NET="${RECALL_FEAT_NET:-vgg}"
RECALL_K="${RECALL_K:-3}"
RECALL_RESIZE="${RECALL_RESIZE:-256}"
NVLABS_VGG_PATH="${NVLABS_VGG_PATH:-vgg16.pt}"
PR_NO_EQUALIZE="${PR_NO_EQUALIZE:-1}"

if [ ! -f "$PRECOMPUTED_STATS" ]; then
    echo "[error] stats not found: $PRECOMPUTED_STATS"
    echo "        create: python src/hard_clock_flow_matching/pytorch_fid/compute_stat_from_folder.py --datadir $REAL_PATH --save_path $PRECOMPUTED_STATS --image_size 256"
    exit 1
fi
mkdir -p "$(dirname "$OUT_JSON")" "$FAKE_PATH"

echo "[eval] ${ALGO} on ${DATASET}  ${METHOD} nfe=${NFE}  recall:net=${RECALL_FEAT_NET} k=${RECALL_K} noeq=${PR_NO_EQUALIZE}"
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