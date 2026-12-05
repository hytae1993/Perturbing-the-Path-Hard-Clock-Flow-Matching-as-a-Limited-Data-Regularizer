#!/bin/bash
# src/hard_clock_flow_matching/script/celeba_hq/metrics/screen_ckpts.sh
#
# Light FID screening across all checkpoints in a directory.
# Uses small sample count (5K) for speed.
#
# Usage:
#   bash src/hard_clock_flow_matching/script/celeba_hq/metrics/screen_ckpts.sh <ckpt_dir> [out_csv]
#
# --reverse_time is opt-in via REVERSE_TIME=1 env var:
#   REVERSE_TIME=1 bash src/hard_clock_flow_matching/script/celeba_hq/metrics/screen_ckpts.sh \
#       results/celeba_hq/reflow/async/checkpoints

set -e

SCRIPT_FILE="$(realpath "${BASH_SOURCE[0]}")"
SCRIPT_DIR="$(dirname "$SCRIPT_FILE")"
REGISTRATION_ROOT="${SCRIPT_FILE%%/src/hard_clock_flow_matching/*}"
LFM_ROOT="$REGISTRATION_ROOT"
PROJECT_ROOT="$REGISTRATION_ROOT"
cd "$REGISTRATION_ROOT"
export PYTHONPATH="$REGISTRATION_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

cd "$PROJECT_ROOT"

CKPT_DIR="${1:-$CKPT_DIR}"
OUT_CSV="${2:-${CKPT_DIR}/screen_fid.csv}"

if [ -z "$CKPT_DIR" ]; then
    echo "[error] no ckpt_dir given."
    echo "  usage:   bash $0 <ckpt_dir> [out_csv]"
    echo "  or:      CKPT_DIR=<ckpt_dir> bash $0"
    exit 1
fi
if [ ! -d "$CKPT_DIR" ]; then
    echo "[error] not a directory: $CKPT_DIR"
    exit 1
fi

# Auto-detect dataset from path: results/<dataset>/.../checkpoints
if [ -z "$DATASET" ]; then
    DATASET=$(echo "$CKPT_DIR" | sed -n 's|.*results/\([^/]*\)/.*|\1|p')
fi
if [ -z "$DATASET" ]; then
    echo "[error] could not auto-detect DATASET from path: $CKPT_DIR"
    echo "        Expected: results/<dataset>/.../checkpoints   (or set DATASET=)"
    exit 1
fi

# --reverse_time is opt-in. Set REVERSE_TIME=1 to enable.
REVERSE_TIME="${REVERSE_TIME:-0}"
REVERSE_FLAG=()
[ "$REVERSE_TIME" = "1" ] && REVERSE_FLAG=(--reverse_time)

case "$DATASET" in
    celeba_hq) DEFAULT_STATS="pytorch_fid/celebahq_stat.npy" ;;
    *)         DEFAULT_STATS="pytorch_fid/${DATASET}_stat.npy" ;;
esac

METHOD="${METHOD:-euler}"
NFE="${NFE:-8}"
NUM_FAKE="${NUM_FAKE:-5000}"
SAMPLE_BATCH="${SAMPLE_BATCH:-64}"
NUM_GPUS="${NUM_GPUS:-4}"
COMPUTE_RECALL="${COMPUTE_RECALL:-0}"
SEED="${SEED:-0}"
PRECOMPUTED_STATS="${PRECOMPUTED_STATS:-$DEFAULT_STATS}"
REAL_PATH="${REAL_PATH:-/ssd1/dataset/${DATASET}}"
CACHE_REAL="${CACHE_REAL:-pytorch_fid/${DATASET}_features.npz}"

if [ ! -f "$PRECOMPUTED_STATS" ]; then
    echo "[error] precomputed stats not found: $PRECOMPUTED_STATS"
    echo "        Create with: python src/hard_clock_flow_matching/pytorch_fid/compute_stat_from_folder.py \\"
    echo "            --folder $REAL_PATH --output $PRECOMPUTED_STATS"
    echo "        Or set PRECOMPUTED_STATS env var."
    exit 1
fi

TAG="${METHOD}_nfe$(printf '%03d' "$NFE")"
SCREEN_DIR="${CKPT_DIR}/_screen_${TAG}"
mkdir -p "$SCREEN_DIR"

if [ ! -f "$OUT_CSV" ]; then
    echo "iter,fid,recall,nfe,method,num_fake,ckpt" > "$OUT_CSV"
fi

echo "=================================================================="
echo "  Dataset       : ${DATASET}   (override with DATASET=)"
echo "  reverse_time  : ${REVERSE_TIME}   (set REVERSE_TIME=1 to enable)"
echo "  Screening dir : ${CKPT_DIR}"
echo "  Output CSV    : ${OUT_CSV}"
echo "  Method / NFE  : ${METHOD} / ${NFE}"
echo "  Num samples   : ${NUM_FAKE}   (light screen)"
echo "  Compute recall: ${COMPUTE_RECALL}"
echo "  Stats file    : ${PRECOMPUTED_STATS}"
echo "=================================================================="

CKPTS=( $(ls -1 ${CKPT_DIR}/ckpt_step*.pt 2>/dev/null | sort) )
if [ ${#CKPTS[@]} -eq 0 ]; then
    echo "[error] no ckpt_step*.pt under $CKPT_DIR"
    exit 1
fi
echo "Found ${#CKPTS[@]} checkpoints."
echo ""

for ckpt in "${CKPTS[@]}"; do
    iter=$(basename "$ckpt" .pt | sed 's/ckpt_step//')
    if grep -q "^${iter}," "$OUT_CSV" 2>/dev/null; then
        echo "[skip] iter=$iter  (already in CSV)"
        continue
    fi

    echo "==> Screening iter=${iter}  ($(basename $ckpt))"
    fake_path="${SCREEN_DIR}/iter${iter}"
    json_path="${SCREEN_DIR}/iter${iter}.json"
    mkdir -p "$fake_path"

    accelerate launch --num_processes "$NUM_GPUS" --multi_gpu src/hard_clock_flow_matching/sample.py \
        --checkpoint "$ckpt" \
        --output_dir "$fake_path" \
        --num_samples "$NUM_FAKE" \
        --method "$METHOD" \
        --nfe "$NFE" \
        --batch_size "$SAMPLE_BATCH" \
        --seed "$SEED" \
        --skip_existing \
        "${REVERSE_FLAG[@]}"

    EXTRA=(--compute_recall "$COMPUTE_RECALL")
    if [ "$COMPUTE_RECALL" = "1" ]; then
        if [ -d "$REAL_PATH" ] || [ -f "$CACHE_REAL" ]; then
            EXTRA+=(--real_path "$REAL_PATH" --cache_real "$CACHE_REAL")
        fi
    fi
    python src/hard_clock_flow_matching/pytorch_fid/metrics.py \
        --method "$METHOD" --nfe "$NFE" \
        --precomputed_stats "$PRECOMPUTED_STATS" \
        --fake_path "$fake_path" \
        --num_fake "$NUM_FAKE" \
        --save_json "$json_path" \
        "${EXTRA[@]}" \
        "$@"

    fid=$(python3 -c "import json; d=json.load(open('$json_path')); print(f\"{d['fid']:.4f}\")")
    recall=$(python3 -c "import json; d=json.load(open('$json_path')); v=d.get('recall'); print(f\"{v:.4f}\" if v is not None else '')")
    echo "${iter},${fid},${recall},${NFE},${METHOD},${NUM_FAKE},${ckpt}" >> "$OUT_CSV"

    echo "  -> iter=${iter}  FID=${fid}  Recall=${recall:-N/A}"
    rm -rf "$fake_path"
    echo ""
done

echo ""
echo "=================================================================="
echo "  Best 5 checkpoints by FID (lower is better)"
echo "=================================================================="
(head -1 "$OUT_CSV"; tail -n +2 "$OUT_CSV" | sort -t, -k2 -g) | column -t -s, | head -6
echo ""

BEST_LINE=$(tail -n +2 "$OUT_CSV" | sort -t, -k2 -g | head -1)
BEST_ITER=$(echo "$BEST_LINE" | cut -d, -f1)
BEST_CKPT=$(echo "$BEST_LINE" | cut -d, -f7)
echo "Best by screening: iter=${BEST_ITER}"
echo "  ckpt: ${BEST_CKPT}"
echo ""
echo "Next: full eval on top ckpt:"
echo "  CHECKPOINT=${BEST_CKPT} bash src/hard_clock_flow_matching/script/${DATASET}/metrics/eval_<algo>.sh"
echo "  (if buggy-convention ckpt: add REVERSE_TIME=1)"
