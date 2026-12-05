#!/bin/bash
# src/hard_clock_flow_matching/script/celeba_hq/inverse/tune_inpainting.sh
# Hyperparameter grid search on the VAL window [VAL_START, VAL_START+VAL_N).
# Covers BOTH methods x ALL priors x BOTH inpainting tasks, so you can pick the
# best (method, prior, task) cell by PSNR before the disjoint test run.
#
# Grids (override via env):
#   FlowDPS : dc_lr x eta          (dc_steps=3, nfe=28 fixed)
#   PnP-Flow: pnp_lr x alpha       (nfe=100, n_avg=1 fixed)
#
# Output : results/inverse/celeba_hq_tune/<algo>/<task>/<method>_<hptag>/
# Table  : results/inverse/celeba_hq_tune/_tables/tune.{csv,tex} (--show_hparams)
#
# NOTE: priors share architecture/scale, so optimal lr is ~the same across
#   fm/async/nch. To tune once and reuse, set ALGOS=async (then apply the best
#   lr to all priors). We tune all three by default for completeness.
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
VAL_START="${VAL_START:-0}"
VAL_N="${VAL_N:-32}"
NUM_GPUS="${NUM_GPUS:-4}"

FLOWDPS_DCLRS=(${FLOWDPS_DCLRS:-0.05 0.1 0.3 0.5})
FLOWDPS_ETAS=(${FLOWDPS_ETAS:-0 1})
PNP_LRS=(${PNP_LRS:-0.2 0.4 0.8})
PNP_ALPHAS=(${PNP_ALPHAS:-0.3 0.5})

TUNE_ROOT="results/inverse/${DATASET}_tune"

run_one() {  # $1=task(box|random) $2=method $3=algo $4=tag  rest=extra args
    local task="$1" method="$2" algo="$3" tag="$4"; shift 4
    local taskname; taskname=$([ "$task" = box ] && echo box_inpaint || echo random_inpaint)
    METHOD="$method" ALGO="$algo" STAGE="$STAGE" \
    START_INDEX="$VAL_START" NUM_IMAGES="$VAL_N" NUM_RECON=1 NUM_GPUS="$NUM_GPUS" \
    OUT_DIR="${TUNE_ROOT}/${algo}/${taskname}/${method}_${tag}" \
    bash "src/hard_clock_flow_matching/script/${DATASET}/inverse/inpainting/${task}.sh" "$@"
}

for TASK in box random; do
  for ALGO in "${ALGOS[@]}"; do
    for M in "${METHODS[@]}"; do
      if [ "$M" = flowdps ]; then
        for lr in "${FLOWDPS_DCLRS[@]}"; do for eta in "${FLOWDPS_ETAS[@]}"; do
          run_one "$TASK" flowdps "$ALGO" "dclr${lr}_eta${eta}" \
            --dc_lr "$lr" --eta "$eta"
        done; done
      else
        for lr in "${PNP_LRS[@]}"; do for a in "${PNP_ALPHAS[@]}"; do
          run_one "$TASK" pnpflow "$ALGO" "lr${lr}_a${a}" \
            --pnp_lr "$lr" --alpha "$a"
        done; done
      fi
    done
  done
done

mkdir -p "${TUNE_ROOT}/_tables"
python src/hard_clock_flow_matching/collect_results.py --roots "$TUNE_ROOT" --show_hparams \
    --out_csv "${TUNE_ROOT}/_tables/tune.csv" \
    --out_tex "${TUNE_ROOT}/_tables/tune.tex"

echo "[tune done] ${TUNE_ROOT}/_tables/tune.csv"
echo "  -> pick the highest-PSNR row within each (method, prior, task) group,"
echo "     then plug those into run_inpainting_paper.sh (per-task env vars)."
