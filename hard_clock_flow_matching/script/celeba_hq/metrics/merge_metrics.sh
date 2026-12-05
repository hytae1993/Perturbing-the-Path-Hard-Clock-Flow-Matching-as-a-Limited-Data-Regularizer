#!/bin/bash
# src/hard_clock_flow_matching/script/celeba_hq/metrics/merge_metrics.sh
# Manually merge all per-(algo, nfe) metric JSONs into:
#   results/celeba_hq/all_metrics.json
#   results/celeba_hq/all_metrics.xlsx
# Run after every server finishes its eval for a definitive combined table.

set -e

SCRIPT_FILE="$(realpath "${BASH_SOURCE[0]}")"
SCRIPT_DIR="$(dirname "$SCRIPT_FILE")"
REGISTRATION_ROOT="${SCRIPT_FILE%%/src/hard_clock_flow_matching/*}"
LFM_ROOT="$REGISTRATION_ROOT"
PROJECT_ROOT="$REGISTRATION_ROOT"
cd "$REGISTRATION_ROOT"
export PYTHONPATH="$REGISTRATION_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

python metrics_merge.py --dataset celeba_hq
python metrics_merge.py --dataset celeba_hq --merge_root /nas/users/hyuntae/code/doctor/LFM/results/celeba_hq/fid/reflow
