#!/bin/bash
# src/hard_clock_flow_matching/script/celeba_hq/inverse/tune_sr_deblur.sh
# Hyperparameter grid search for SR/deblur on the VAL window [VAL_START, +VAL_N).
# Covers BOTH methods x ALL priors x ALL tasks, so you pick the best
# (method, prior, task) cell by PSNR before the disjoint test run.
#
# Output : results/inverse/celeba_hq/sr_deblur_tune/<taskfolder>/<method>_<algo>_<hptag>/
# Table  : results/inverse/celeba_hq/sr_deblur_tune/_tables/tune.{csv,tex} (--show_hparams)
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
ALGOS=(${ALGOS:-fm async})
METHODS=(${METHODS:-flowdps pnpflow})
TASKS=(${TASKS:-sr_bicubic:4 sr_bicubic:8 deblur_gauss:})
VAL_START="${VAL_START:-0}"
VAL_N="${VAL_N:-32}"
NUM_GPUS="${NUM_GPUS:-4}"

FLOWDPS_DCLRS=(${FLOWDPS_DCLRS:-0.1 0.2 0.3})
FLOWDPS_ETAS=(${FLOWDPS_ETAS:-0 1})
PNP_LRS=(${PNP_LRS:-0.2 0.4})
PNP_ALPHAS=(${PNP_ALPHAS:-0.3 0.5})

ROOT="results/inverse/${DATASET}/sr_deblur_tune"

folder_of() { local k="${1%%:*}" p="${1#*:}"
    case "$k" in
        sr_bicubic) echo "sr_bicubic_x${p}" ;;
        sr_avgpool) echo "sr_avgpool_x${p}" ;;
        deblur_gauss) echo "deblur_gauss" ;;
        deblur_motion) echo "deblur_motion" ;;
        *) echo "BAD"; return 1 ;;
    esac
}

run_one() {  # $1=spec $2=method $3=algo $4=hptag  rest=extra args
    local spec="$1" method="$2" algo="$3" tag="$4"; shift 4
    local kind="${spec%%:*}" param="${spec#*:}"
    local tf; tf="$(folder_of "$spec")"
    local script kenv senv
    case "$kind" in
        sr_bicubic)   script="sr/sr"; kenv="bicubic"; senv="$param" ;;
        sr_avgpool)   script="sr/sr"; kenv="avgpool"; senv="$param" ;;
        deblur_gauss) script="deblur/deblur"; kenv="gauss";  senv="0" ;;
        deblur_motion)script="deblur/deblur"; kenv="motion"; senv="0" ;;
    esac
    METHOD="$method" ALGO="$algo" STAGE="$STAGE" KIND="$kenv" SCALE="$senv" \
    START_INDEX="$VAL_START" NUM_IMAGES="$VAL_N" NUM_RECON=1 NUM_GPUS="$NUM_GPUS" \
    OUT_DIR="${ROOT}/${tf}/${method}_${algo}_${tag}" \
    bash "src/hard_clock_flow_matching/script/${DATASET}/inverse/${script}.sh" "$@"
}

for spec in "${TASKS[@]}"; do
  for ALGO in "${ALGOS[@]}"; do
    for M in "${METHODS[@]}"; do
      if [ "$M" = "flowdps" ]; then
        for lr in "${FLOWDPS_DCLRS[@]}"; do for eta in "${FLOWDPS_ETAS[@]}"; do
          run_one "$spec" flowdps "$ALGO" "dclr${lr}_eta${eta}" \
            --dc_lr "$lr" --eta "$eta"
        done; done
      else
        for lr in "${PNP_LRS[@]}"; do for a in "${PNP_ALPHAS[@]}"; do
          run_one "$spec" pnpflow "$ALGO" "lr${lr}_a${a}" \
            --pnp_lr "$lr" --alpha "$a"
        done; done
      fi
    done
  done
done

mkdir -p "${ROOT}/_tables"
python src/hard_clock_flow_matching/collect_results.py --roots "$ROOT" --show_hparams \
    --out_csv "${ROOT}/_tables/tune.csv" \
    --out_tex "${ROOT}/_tables/tune.tex"

echo "[tune done] ${ROOT}/_tables/tune.csv"
echo "  -> pick highest-PSNR row per (task, method, prior); plug into"
echo "     run_sr_deblur_paper.sh via DCLR_<taskfolder> / ETA_<taskfolder> /"
echo "     PNPLR_<taskfolder> / PNPA_<taskfolder> (or the global defaults)."
