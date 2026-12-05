#!/bin/bash
# src/hard_clock_flow_matching/script/celeba_hq/inverse/inpainting/random.sh
# Inverse problem: random pixel inpainting (fixed seeded mask), latent FM prior.
#   solve (src/hard_clock_flow_matching/inverse_solve.py, multi-GPU) -> eval (src/hard_clock_flow_matching/eval_inverse.py)
#
# Select via env vars:
#   METHOD : flowdps | pnpflow          (default flowdps)
#   ALGO   : fm | async | nch_random    (default async)
#   STAGE  : stage1 | reflow            (default reflow)  <-- reflow for valid Tweedie
# Example:
#   METHOD=flowdps ALGO=async STAGE=reflow bash src/hard_clock_flow_matching/script/celeba_hq/inverse/inpainting/random.sh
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
DATASET="celeba_hq"
TASK="random_inpaint"

# PnP-Flow random inpainting: 70% masked, sigma=0.01
MASK_RATIO="${MASK_RATIO:-0.7}"
MASK_SEED="${MASK_SEED:-0}"
SIGMA="${SIGMA:-0.01}"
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

OUT_DIR="${OUT_DIR:-results/inverse/${DATASET}/${ALGO}/${TASK}/${METHOD}_${STAGE}}"
mkdir -p "$OUT_DIR"

echo "=================================================================="
echo "  [INVERSE] task   : ${TASK}  (ratio=${MASK_RATIO}, sigma=${SIGMA})"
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
    --mask_ratio "$MASK_RATIO" --mask_seed "$MASK_SEED" --sigma "$SIGMA" \
    --prior_algo "$ALGO" --prior_stage "$STAGE" \
    --seed 0 \
    "$@"

EVAL_ARGS=(--fidelity)
[ "$NUM_RECON" -gt 1 ] && EVAL_ARGS+=(--diversity)
python src/hard_clock_flow_matching/eval_inverse.py --output_dir "$OUT_DIR" \
    --save_json "${OUT_DIR}/eval.json" "${EVAL_ARGS[@]}"

echo "[done] ${OUT_DIR}/metrics.json , ${OUT_DIR}/eval.json"
