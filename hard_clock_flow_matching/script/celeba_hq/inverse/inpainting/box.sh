#!/bin/bash
# src/hard_clock_flow_matching/script/celeba_hq/inverse/inpainting/box.sh
# Inverse problem: box inpainting, with our latent FM prior.
#   solve (src/hard_clock_flow_matching/inverse_solve.py, multi-GPU) -> eval (src/hard_clock_flow_matching/eval_inverse.py)
# Time runs t=1->0 for both solvers (same as 1-stage/reflow sampling); no reverse.
#
# Select via env vars:
#   METHOD : flowdps | pnpflow          (default flowdps)
#   ALGO   : fm | async | nch_random    (default async)
#   STAGE  : stage1 | reflow            (default stage1)
# Examples:
#   METHOD=flowdps ALGO=async STAGE=stage1 bash src/hard_clock_flow_matching/script/celeba_hq/inverse/inpainting/box.sh
#   for a in fm async nch_random; do for m in flowdps pnpflow; do
#     METHOD=$m ALGO=$a bash src/hard_clock_flow_matching/script/celeba_hq/inverse/inpainting/box.sh
#   done; done
#   # diversity (K recons per image):
#   NUM_RECON=8 bash src/hard_clock_flow_matching/script/celeba_hq/inverse/inpainting/box.sh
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
STAGE="${STAGE:-stage1}"
DATASET="celeba_hq"
TASK="box_inpaint"

# task / measurement params (PnP-Flow box-inpaint uses sigma=0.05)
BOX_SIZE="${BOX_SIZE:-80}"
SIGMA="${SIGMA:-0.05}"
NUM_IMAGES="${NUM_IMAGES:-100}"
NUM_RECON="${NUM_RECON:-1}"
NUM_GPUS="${NUM_GPUS:-4}"
VAL_DIR="${VAL_DIR:-/ssd1/dataset/${DATASET}/val}"

# checkpoint dir by stage (latest, numeric sort -- same pattern as eval_fm.sh)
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
START_INDEX="${START_INDEX:-0}"
mkdir -p "$OUT_DIR"

echo "=================================================================="
echo "  [INVERSE] task   : ${TASK}  (box=${BOX_SIZE}, sigma=${SIGMA})"
echo "  method/algo/stage : ${METHOD} / ${ALGO} / ${STAGE}"
echo "  checkpoint        : ${CHECKPOINT}"
echo "  out_dir           : ${OUT_DIR}   (start=${START_INDEX}, n=${NUM_IMAGES}, K=${NUM_RECON})"
echo "=================================================================="

# Step 1: solve
accelerate launch --num_processes "$NUM_GPUS" --multi_gpu src/hard_clock_flow_matching/inverse_solve.py \
    --method "$METHOD" --task "$TASK" \
    --checkpoint "$CHECKPOINT" \
    --val_dir "$VAL_DIR" \
    --output_dir "$OUT_DIR" \
    --start_index "$START_INDEX" \
    --num_images "$NUM_IMAGES" --num_recon "$NUM_RECON" \
    --image_size 256 \
    --box_size "$BOX_SIZE" --sigma "$SIGMA" \
    --prior_algo "$ALGO" --prior_stage "$STAGE" \
    --seed 0 \
    "$@"

# Step 2: eval (fidelity always; diversity when K>1)
EVAL_ARGS=(--fidelity)
[ "$NUM_RECON" -gt 1 ] && EVAL_ARGS+=(--diversity)
python src/hard_clock_flow_matching/eval_inverse.py --output_dir "$OUT_DIR" \
    --save_json "${OUT_DIR}/eval.json" "${EVAL_ARGS[@]}"

echo "[done] ${OUT_DIR}/metrics.json , ${OUT_DIR}/eval.json"
