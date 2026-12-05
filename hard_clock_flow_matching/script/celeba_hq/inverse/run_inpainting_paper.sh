#!/bin/bash
# src/hard_clock_flow_matching/script/celeba_hq/inverse/run_inpainting_paper.sh
# Produce the full paper-ready inpainting results:
#   priors  : fm-reflow, async-reflow, nch_random-reflow  (straight => valid Tweedie)
#   methods : flowdps, pnpflow
#   tasks   : box_inpaint (80x80), random_inpaint (70%)
#
#   (A) Fidelity/perceptual : TEST window [TEST_START, TEST_START+TEST_N), K=1
#                             -> PSNR / SSIM / LPIPS (mean +/- 95% CI)
#   (B) Diversity           : DIV window, K=DIV_K recons/image
#                             -> pairwise LPIPS/RMSE, per-pixel std
#   (C) collect_results -> CSV + LaTeX ;  make_figures -> comparison grids
#
# HYPERPARAMETERS: set the env vars below to the values you tuned on the
# VAL window [0, TEST_START) (grid search, pick best PSNR) BEFORE running this.
# The test window is disjoint, so the test set is never tuned on.
set -e

SCRIPT_FILE="$(realpath "${BASH_SOURCE[0]}")"
SCRIPT_DIR="$(dirname "$SCRIPT_FILE")"
REGISTRATION_ROOT="${SCRIPT_FILE%%/src/hard_clock_flow_matching/*}"
LFM_ROOT="$REGISTRATION_ROOT"
PROJECT_ROOT="$REGISTRATION_ROOT"
cd "$REGISTRATION_ROOT"
export PYTHONPATH="$REGISTRATION_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

DATASET="celeba_hq"
STAGE="reflow"
ALGOS=(${ALGOS:-fm async nch_random})
METHODS=(${METHODS:-flowdps pnpflow})

# ---- evaluation protocol (counts) ----
TEST_START="${TEST_START:-32}"   # [0,32) reserved for hyper tuning
TEST_N="${TEST_N:-300}"          # main fidelity/perceptual table
DIV_START="${DIV_START:-400}"    # disjoint window for diversity
DIV_N="${DIV_N:-50}"
DIV_K="${DIV_K:-10}"
NUM_GPUS="${NUM_GPUS:-4}"

# ---- tuned hyperparameters per (method, task) ----
# REPLACE with the best values from tune_inpainting.sh (val window).
# Priors share scale, so one value per (method, task) is reused across fm/async/nch.
FLOWDPS_DCLR_BOX="${FLOWDPS_DCLR_BOX:-0.1}";   FLOWDPS_ETA_BOX="${FLOWDPS_ETA_BOX:-0.0}"
FLOWDPS_DCLR_RAND="${FLOWDPS_DCLR_RAND:-0.1}"; FLOWDPS_ETA_RAND="${FLOWDPS_ETA_RAND:-0.0}"
FLOWDPS_NFE="${FLOWDPS_NFE:-28}"
PNP_LR_BOX="${PNP_LR_BOX:-0.4}";   PNP_ALPHA_BOX="${PNP_ALPHA_BOX:-0.5}"
PNP_LR_RAND="${PNP_LR_RAND:-0.4}"; PNP_ALPHA_RAND="${PNP_ALPHA_RAND:-0.5}"
PNP_NFE="${PNP_NFE:-100}"

INV_ROOT="results/inverse/${DATASET}"
DIV_ROOT="results/inverse/${DATASET}_div"
TAB_DIR="${INV_ROOT}/_tables"
FIG_DIR="${INV_ROOT}/_figs"
mkdir -p "$TAB_DIR" "$FIG_DIR"

# method-specific extra args appended to the task script (-> src/hard_clock_flow_matching/inverse_solve.py)
method_args() {  # $1=method  $2=task(box|random)
    if [ "$1" = "flowdps" ]; then
        if [ "$2" = "box" ]; then
            echo "--dc_lr ${FLOWDPS_DCLR_BOX} --eta ${FLOWDPS_ETA_BOX} --nfe ${FLOWDPS_NFE}"
        else
            echo "--dc_lr ${FLOWDPS_DCLR_RAND} --eta ${FLOWDPS_ETA_RAND} --nfe ${FLOWDPS_NFE}"
        fi
    else
        if [ "$2" = "box" ]; then
            echo "--pnp_lr ${PNP_LR_BOX} --alpha ${PNP_ALPHA_BOX} --nfe ${PNP_NFE} --n_avg 1"
        else
            echo "--pnp_lr ${PNP_LR_RAND} --alpha ${PNP_ALPHA_RAND} --nfe ${PNP_NFE} --n_avg 1"
        fi
    fi
}

run_task() {  # $1=script(box|random)  rest via env
    bash "src/hard_clock_flow_matching/script/${DATASET}/inverse/inpainting/$1.sh" $EXTRA
}

echo "############ (A) FIDELITY  (test [$TEST_START,$((TEST_START+TEST_N))), K=1) ############"
for TASK in box random; do
  for M in "${METHODS[@]}"; do
    for A in "${ALGOS[@]}"; do
      EXTRA="$(method_args "$M" "$TASK")"
      METHOD="$M" ALGO="$A" STAGE="$STAGE" \
      START_INDEX="$TEST_START" NUM_IMAGES="$TEST_N" NUM_RECON=1 \
      NUM_GPUS="$NUM_GPUS" \
      run_task "$TASK"
    done
  done
done

echo "############ (B) DIVERSITY (div [$DIV_START,$((DIV_START+DIV_N))), K=$DIV_K) ############"
for TASK in box random; do
  TASKNAME=$([ "$TASK" = "box" ] && echo box_inpaint || echo random_inpaint)
  for M in "${METHODS[@]}"; do
    for A in "${ALGOS[@]}"; do
      EXTRA="$(method_args "$M" "$TASK")"
      METHOD="$M" ALGO="$A" STAGE="$STAGE" \
      START_INDEX="$DIV_START" NUM_IMAGES="$DIV_N" NUM_RECON="$DIV_K" \
      NUM_GPUS="$NUM_GPUS" \
      OUT_DIR="${DIV_ROOT}/${A}/${TASKNAME}/${M}_${STAGE}" \
      run_task "$TASK"
    done
  done
done

echo "############ (C) TABLES + FIGURES ############"
python src/hard_clock_flow_matching/collect_results.py --roots "$INV_ROOT" \
    --out_csv "${TAB_DIR}/inpainting_fidelity.csv" \
    --out_tex "${TAB_DIR}/inpainting_fidelity.tex"

python src/hard_clock_flow_matching/collect_results.py --roots "$DIV_ROOT" --diversity \
    --out_csv "${TAB_DIR}/inpainting_diversity.csv" \
    --out_tex "${TAB_DIR}/inpainting_diversity.tex"

# comparison grids: priors side by side, per method, per task
IDX=("$TEST_START" "$((TEST_START+1))" "$((TEST_START+2))" "$((TEST_START+3))")
for TASK in box_inpaint random_inpaint; do
  for M in "${METHODS[@]}"; do
    CFG=()
    for A in "${ALGOS[@]}"; do
      CFG+=("${M} ${A}=${INV_ROOT}/${A}/${TASK}/${M}_${STAGE}")
    done
    python src/hard_clock_flow_matching/figures/make_figures.py \
      --gt_from "${INV_ROOT}/${ALGOS[0]}/${TASK}/${M}_${STAGE}" \
      --configs "${CFG[@]}" \
      --indices "${IDX[@]}" \
      --out "${FIG_DIR}/${TASK}_${M}.png"
  done
done

echo "[ALL DONE]"
echo "  tables : ${TAB_DIR}/inpainting_fidelity.{csv,tex}"
echo "           ${TAB_DIR}/inpainting_diversity.{csv,tex}"
echo "  figures: ${FIG_DIR}/{box_inpaint,random_inpaint}_{flowdps,pnpflow}.png"