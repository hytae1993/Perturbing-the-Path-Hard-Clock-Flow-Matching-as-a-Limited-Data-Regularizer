#!/bin/bash
# src/hard_clock_flow_matching/script/celeba_hq/inverse/run_sr_deblur_paper.sh
# Paper-ready SR + deblur results, with a clean experiment/task/config layout:
#
#   results/inverse/celeba_hq/sr_deblur/
#     test/<taskfolder>/<method>_<algo>_<stage>/   # fidelity, TEST_N imgs, K=1
#     div/ <taskfolder>/<method>_<algo>_<stage>/   # diversity, DIV_N imgs, K=DIV_K
#     _tables/   sr_deblur_fidelity.{csv,tex}  sr_deblur_diversity.{csv,tex}
#     _figs/     <taskfolder>_<method>.png
#
#   taskfolder in {sr_bicubic_x4, sr_bicubic_x8, deblur_gauss, ...}
#
# Tasks: SR (less ill-posed -> high-freq guidance everywhere -> sharp) and
# deblur, where latent inverse is far less cartoonized than inpainting.
#
# HYPERS: per-task override via env named DCLR_<taskfolder>/ETA_<taskfolder>
# (FlowDPS) and PNPLR_<taskfolder>/PNPA_<taskfolder> (PnP), else the global
# defaults below. Tune first with tune_sr_deblur.sh on the val window.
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

TEST_START="${TEST_START:-32}"; TEST_N="${TEST_N:-300}"
DIV_START="${DIV_START:-400}";  DIV_N="${DIV_N:-50}"; DIV_K="${DIV_K:-10}"
DIV_ETA="${DIV_ETA:-1.0}"        # stochastic for the diversity runs (FlowDPS)
NUM_GPUS="${NUM_GPUS:-4}"

# global default hypers (override per task via DCLR_<taskfolder> etc.)
FLOWDPS_DCLR="${FLOWDPS_DCLR:-0.2}"; FLOWDPS_ETA="${FLOWDPS_ETA:-0.0}"; FLOWDPS_NFE="${FLOWDPS_NFE:-28}"
PNP_LR="${PNP_LR:-0.4}"; PNP_ALPHA="${PNP_ALPHA:-0.5}"; PNP_NFE="${PNP_NFE:-100}"

ROOT="results/inverse/${DATASET}/sr_deblur"
TAB_DIR="${ROOT}/_tables"; FIG_DIR="${ROOT}/_figs"
mkdir -p "$TAB_DIR" "$FIG_DIR"

# taskspec "kind:param" -> taskfolder + the KIND/SCALE env for the task script
folder_of() { local k="${1%%:*}" p="${1#*:}"
    case "$k" in
        sr_bicubic) echo "sr_bicubic_x${p}" ;;
        sr_avgpool) echo "sr_avgpool_x${p}" ;;
        deblur_gauss) echo "deblur_gauss" ;;
        deblur_motion) echo "deblur_motion" ;;
        *) echo "BAD"; return 1 ;;
    esac
}

hp_for() {  # $1=method $2=taskfolder  -> extra CLI args (per-task override)
    local m="$1" tf="$2"
    if [ "$m" = "flowdps" ]; then
        local dn="DCLR_${tf}" en="ETA_${tf}"
        echo "--dc_lr ${!dn:-$FLOWDPS_DCLR} --eta ${!en:-$FLOWDPS_ETA} --nfe $FLOWDPS_NFE"
    else
        local ln="PNPLR_${tf}" an="PNPA_${tf}"
        echo "--pnp_lr ${!ln:-$PNP_LR} --alpha ${!an:-$PNP_ALPHA} --nfe $PNP_NFE --n_avg 1"
    fi
}

run_cfg() {  # $1=split $2=spec $3=method $4=algo  $5=start $6=n $7=k  rest=extra
    local split="$1" spec="$2" method="$3" algo="$4" start="$5" n="$6" k="$7"; shift 7
    local kind="${spec%%:*}" param="${spec#*:}"
    local tf; tf="$(folder_of "$spec")"
    local script kenv senv
    case "$kind" in
        sr_bicubic)   script="sr/sr"; kenv="bicubic"; senv="$param" ;;
        sr_avgpool)   script="sr/sr"; kenv="avgpool"; senv="$param" ;;
        deblur_gauss) script="deblur/deblur"; kenv="gauss";  senv="0" ;;
        deblur_motion)script="deblur/deblur"; kenv="motion"; senv="0" ;;
    esac
    local out="${ROOT}/${split}/${tf}/${method}_${algo}_${STAGE}"
    METHOD="$method" ALGO="$algo" STAGE="$STAGE" KIND="$kenv" SCALE="$senv" \
    START_INDEX="$start" NUM_IMAGES="$n" NUM_RECON="$k" NUM_GPUS="$NUM_GPUS" \
    OUT_DIR="$out" \
    bash "src/hard_clock_flow_matching/script/${DATASET}/inverse/${script}.sh" $(hp_for "$method" "$tf") "$@"
}

echo "########### (A) FIDELITY  test [$TEST_START,$((TEST_START+TEST_N))) K=1 ###########"
for spec in "${TASKS[@]}"; do
  for M in "${METHODS[@]}"; do
    for A in "${ALGOS[@]}"; do
      run_cfg test "$spec" "$M" "$A" "$TEST_START" "$TEST_N" 1
    done
  done
done

echo "########### (B) DIVERSITY div [$DIV_START,$((DIV_START+DIV_N))) K=$DIV_K ###########"
for spec in "${TASKS[@]}"; do
  for M in "${METHODS[@]}"; do
    for A in "${ALGOS[@]}"; do
      # FlowDPS diversity uses stochastic eta (override last -> wins in argparse)
      EXTRA=""; [ "$M" = "flowdps" ] && EXTRA="--eta $DIV_ETA"
      run_cfg div "$spec" "$M" "$A" "$DIV_START" "$DIV_N" "$DIV_K" $EXTRA
    done
  done
done

echo "########### (C) TABLES + FIGURES ###########"
python src/hard_clock_flow_matching/collect_results.py --roots "${ROOT}/test" \
    --out_csv "${TAB_DIR}/sr_deblur_fidelity.csv" \
    --out_tex "${TAB_DIR}/sr_deblur_fidelity.tex"
python src/hard_clock_flow_matching/collect_results.py --roots "${ROOT}/div" --diversity \
    --out_csv "${TAB_DIR}/sr_deblur_diversity.csv" \
    --out_tex "${TAB_DIR}/sr_deblur_diversity.tex"

IDX=("$TEST_START" "$((TEST_START+1))" "$((TEST_START+2))" "$((TEST_START+3))")
for spec in "${TASKS[@]}"; do
  tf="$(folder_of "$spec")"
  for M in "${METHODS[@]}"; do
    CFG=()
    for A in "${ALGOS[@]}"; do
      CFG+=("${M} ${A}=${ROOT}/test/${tf}/${M}_${A}_${STAGE}")
    done
    python src/hard_clock_flow_matching/figures/make_figures.py \
      --gt_from "${ROOT}/test/${tf}/${M}_${ALGOS[0]}_${STAGE}" \
      --configs "${CFG[@]}" --indices "${IDX[@]}" \
      --out "${FIG_DIR}/${tf}_${M}.png"
  done
done

echo "[ALL DONE]"
echo "  tables : ${TAB_DIR}/sr_deblur_{fidelity,diversity}.{csv,tex}"
echo "  figures: ${FIG_DIR}/<task>_<method>.png"
