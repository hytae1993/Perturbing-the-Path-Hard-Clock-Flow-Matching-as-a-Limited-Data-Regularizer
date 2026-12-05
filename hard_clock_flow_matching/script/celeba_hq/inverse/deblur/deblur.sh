#!/bin/bash
# src/hard_clock_flow_matching/script/celeba_hq/inverse/deblur/deblur.sh
# Inverse problem: deblurring (gaussian or motion), latent FM prior.
#   solve (src/hard_clock_flow_matching/inverse_solve.py, multi-GPU) -> eval (src/hard_clock_flow_matching/eval_inverse.py)
#
# Select via env vars:
#   METHOD : flowdps | pnpflow          (default flowdps)
#   ALGO   : fm | async | nch_random    (default async)
#   STAGE  : stage1 | reflow            (default reflow)  <-- reflow for valid Tweedie
#   KIND   : gauss | motion             (default gauss)
# Example:
#   METHOD=flowdps ALGO=async KIND=gauss bash src/hard_clock_flow_matching/script/celeba_hq/inverse/deblur/deblur.sh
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
KIND="${KIND:-gauss}"
DATASET="celeba_hq"

case "$KIND" in
    gauss)  TASK="deblur_gauss" ;;
    motion) TASK="deblur_motion" ;;   # NOTE: motion kernel is approximate (확인 필요)
    *) echo "[error] KIND must be gauss|motion"; exit 1 ;;
esac

BLUR_KSIZE="${BLUR_KSIZE:-61}"
BLUR_SIGMA="${BLUR_SIGMA:-3.0}"
MOTION_ANGLE="${MOTION_ANGLE:-45}"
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

OUT_DIR="${OUT_DIR:-results/inverse/${DATASET}/deblur_${KIND}/${METHOD}_${ALGO}_${STAGE}}"
mkdir -p "$OUT_DIR"

echo "=================================================================="
echo "  [INVERSE] task   : deblur ${KIND}  (ksize=${BLUR_KSIZE}, sigma_b=${BLUR_SIGMA}, sigma=${SIGMA})"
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
    --blur_ksize "$BLUR_KSIZE" --blur_sigma "$BLUR_SIGMA" \
    --motion_angle "$MOTION_ANGLE" --sigma "$SIGMA" \
    --prior_algo "$ALGO" --prior_stage "$STAGE" \
    --seed 0 \
    "$@"

EVAL_ARGS=(--fidelity)
[ "$NUM_RECON" -gt 1 ] && EVAL_ARGS+=(--diversity)
python src/hard_clock_flow_matching/eval_inverse.py --output_dir "$OUT_DIR" \
    --save_json "${OUT_DIR}/eval.json" "${EVAL_ARGS[@]}"

echo "[done] ${OUT_DIR}/metrics.json , ${OUT_DIR}/eval.json"
