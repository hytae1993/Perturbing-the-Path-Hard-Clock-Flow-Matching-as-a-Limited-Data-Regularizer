#!/bin/bash
# src/hard_clock_flow_matching/script/celeba_hq/inverse/sr/sr.sh
# Inverse problem: super-resolution (avgpool or bicubic), latent FM prior.
#   solve (src/hard_clock_flow_matching/inverse_solve.py, multi-GPU) -> eval (src/hard_clock_flow_matching/eval_inverse.py)
#
# Select via env vars:
#   METHOD : flowdps | pnpflow          (default flowdps)
#   ALGO   : fm | async | nch_random    (default async)
#   STAGE  : stage1 | reflow            (default reflow)  <-- reflow for valid Tweedie
#   KIND   : avgpool | bicubic          (default avgpool)
#   SCALE  : 4 | 8 | 16                 (default 8)
# Example sweep over degradation strength:
#   for s in 4 8 16; do SCALE=$s bash src/hard_clock_flow_matching/script/celeba_hq/inverse/sr/sr.sh; done
set -e

SCRIPT_FILE="$(realpath "${BASH_SOURCE[0]}")"
SCRIPT_DIR="$(dirname "$SCRIPT_FILE")"
REGISTRATION_ROOT="${SCRIPT_FILE%%/src/hard_clock_flow_matching/*}"
LFM_ROOT="$REGISTRATION_ROOT"
PROJECT_ROOT="$REGISTRATION_ROOT"
cd "$REGISTRATION_ROOT"
export PYTHONPATH="$REGISTRATION_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

METHOD="${METHOD:-flowdps}"
ALGO="${ALGO:-async}"
STAGE="${STAGE:-reflow}"
KIND="${KIND:-avgpool}"
SCALE="${SCALE:-8}"
DATASET="celeba_hq"

case "$KIND" in
    avgpool) TASK="sr_avgpool" ;;
    bicubic) TASK="sr_bicubic" ;;
    *) echo "[error] KIND must be avgpool|bicubic"; exit 1 ;;
esac

# FlowDPS/PnP-Flow SR uses Gaussian measurement noise; keep small.
SIGMA="${SIGMA:-0.03}"
NUM_IMAGES="${NUM_IMAGES:-100}"
NUM_RECON="${NUM_RECON:-1}"
START_INDEX="${START_INDEX:-0}"
NUM_GPUS="${NUM_GPUS:-4}"
VAL_DIR="${VAL_DIR:-/ssd1/dataset/${DATASET}/val}"

if [ "$STAGE" = "reflow" ]; then
    CKPT_DIR="results/${DATASET}/${ALGO}/reflow/checkpoints"
else
    CKPT_DIR="results/${DATASET}/${ALGO}/checkpoints"
fi
CHECKPOINT="${CHECKPOINT:-$(ls -1 ${CKPT_DIR}/ckpt_step*.pt 2>/dev/null | sort -V | tail -1)}"
if [ -z "$CHECKPOINT" ]; then
    echo "[error] no checkpoint under $CKPT_DIR (set CHECKPOINT=...)"
    exit 1
fi

TAG="${KIND}_x${SCALE}"
OUT_DIR="${OUT_DIR:-results/inverse/${DATASET}/sr_${TAG}/${METHOD}_${ALGO}_${STAGE}}"
mkdir -p "$OUT_DIR"

echo "=================================================================="
echo "  [INVERSE] task   : SR ${KIND} x${SCALE}  (sigma=${SIGMA})"
echo "  method/algo/stage : ${METHOD} / ${ALGO} / ${STAGE}"
echo "  checkpoint        : ${CHECKPOINT}"
echo "  out_dir           : ${OUT_DIR}   (start=${START_INDEX}, n=${NUM_IMAGES}, K=${NUM_RECON})"
echo "=================================================================="

accelerate launch --num_processes "$NUM_GPUS" --multi_gpu src/hard_clock_flow_matching/inverse_solve.py \
    --method "$METHOD" --task "$TASK" \
    --checkpoint "$CHECKPOINT" \
    --val_dir "$VAL_DIR" \
    --output_dir "$OUT_DIR" \
    --start_index "$START_INDEX" \
    --num_images "$NUM_IMAGES" --num_recon "$NUM_RECON" \
    --image_size 256 \
    --scale "$SCALE" --sigma "$SIGMA" \
    --prior_algo "$ALGO" --prior_stage "$STAGE" \
    --seed 0 \
    "$@"

EVAL_ARGS=(--fidelity)
[ "$NUM_RECON" -gt 1 ] && EVAL_ARGS+=(--diversity)
python src/hard_clock_flow_matching/eval_inverse.py --output_dir "$OUT_DIR" \
    --save_json "${OUT_DIR}/eval.json" "${EVAL_ARGS[@]}"

echo "[done] ${OUT_DIR}/metrics.json , ${OUT_DIR}/eval.json"
