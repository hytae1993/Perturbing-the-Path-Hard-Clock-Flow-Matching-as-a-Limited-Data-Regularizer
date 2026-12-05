#!/bin/bash
# src/hard_clock_flow_matching/script/{dataset}/metrics/reflow/screen_reflow.sh
# Screen ALL reflow checkpoints for one algo at a few-step NFE on a SMALL
# sample count, to find the best ckpt cheaply. Then run full eval on the winner.
#
# Screening FID (small N) is for RANKING only — values run high and are not
# for reporting. Confirm the winner with the full eval script (50k + recall).
#
# Apply the SAME rule to fm and async (same METHOD/NFE/N_SCREEN) for fairness.
#
# Usage:
#   ALGO=async bash src/hard_clock_flow_matching/script/celeba_hq/metrics/reflow/screen_reflow.sh
#   ALGO=fm NFE=4 N_SCREEN=5000 bash src/hard_clock_flow_matching/script/celeba_hq/metrics/reflow/screen_reflow.sh
#   DATASET=lsun_church ALGO=async bash .../screen_reflow.sh
set -e

SCRIPT_FILE="$(realpath "${BASH_SOURCE[0]}")"
SCRIPT_DIR="$(dirname "$SCRIPT_FILE")"
REGISTRATION_ROOT="${SCRIPT_FILE%%/src/hard_clock_flow_matching/*}"
LFM_ROOT="$REGISTRATION_ROOT"
PROJECT_ROOT="$REGISTRATION_ROOT"
cd "$REGISTRATION_ROOT"
export PYTHONPATH="$REGISTRATION_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

ALGO="${ALGO:-async}"
DATASET="${DATASET:-celeba_hq}"
METHOD="${METHOD:-euler}"
NFE="${NFE:-1}"                       # headline few-step NFE to select on
N_SCREEN="${N_SCREEN:-5000}"          # small count for ranking
KEEP_SAMPLES="${KEEP_SAMPLES:-0}"     # 1 = keep screen images (else delete)

CKPT_DIR="results/${DATASET}/${ALGO}/reflow/checkpoints"
SCREEN_DIR="results/fid/${DATASET}/reflow/screen"
SUMMARY="${SCREEN_DIR}/summary_${ALGO}_${METHOD}_nfe$(printf '%03d' "$NFE").csv"
mkdir -p "$SCREEN_DIR"

CKPTS=$(ls -1 ${CKPT_DIR}/ckpt_step*.pt 2>/dev/null | sort -V)
if [ -z "$CKPTS" ]; then
    echo "[error] no reflow ckpt under $CKPT_DIR"; exit 1
fi

echo "step,fid" > "$SUMMARY"
for ckpt in $CKPTS; do
    step=$(basename "$ckpt" | sed 's/ckpt_step0*//; s/\.pt$//')
    tag="screen_${METHOD}_nfe$(printf '%03d' "$NFE")_step${step}"
    fake="results/${DATASET}/${ALGO}/reflow/${tag}"
    out="${SCREEN_DIR}/${ALGO}_${tag}.json"
    echo "================= [$ALGO] step $step  NFE=$NFE  n=$N_SCREEN ================="
    CHECKPOINT="$ckpt" METHOD="$METHOD" NFE="$NFE" \
        NUM_FAKE="$N_SCREEN" COMPUTE_RECALL=0 \
        FAKE_PATH="$fake" OUT_JSON="$out" \
        bash "src/hard_clock_flow_matching/script/${DATASET}/metrics/reflow/eval_reflow_${ALGO}.sh"
    fid=$(python -c "import json;print(json.load(open('$out'))['fid'])")
    echo "${step},${fid}" >> "$SUMMARY"
    [ "$KEEP_SAMPLES" = "0" ] && rm -rf "$fake"
done

echo ""
echo "=========== screen summary: $ALGO  $METHOD NFE=$NFE  (n=$N_SCREEN) ==========="
printf "%-10s %s\n" "step" "fid(screen)"
tail -n +2 "$SUMMARY" | sort -t, -k1 -n | while IFS=, read -r s f; do
    printf "%-10s %s\n" "$s" "$f"
done
best=$(tail -n +2 "$SUMMARY" | sort -t, -k2 -n | head -1)
echo "-----------------------------------------------------------------"
echo "[BEST] step,fid = ${best}   <-- run full eval on this ckpt"
echo "summary csv -> $SUMMARY"
echo ""
best_step=$(echo "$best" | cut -d, -f1)
echo "Full eval on the winner (50k + recall, all NFEs you report):"
echo "  CHECKPOINT=${CKPT_DIR}/ckpt_step$(printf '%07d' "$best_step").pt \\"
echo "    METHOD=euler NFE=8 bash src/hard_clock_flow_matching/script/${DATASET}/metrics/reflow/eval_reflow_${ALGO}.sh"
