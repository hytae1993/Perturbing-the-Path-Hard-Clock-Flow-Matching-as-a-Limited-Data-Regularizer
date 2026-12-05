#!/bin/bash
# src/hard_clock_flow_matching/script/celeba_hq/train_det_schedule.sh
# EXPERIMENT A -- schedule-vs-randomness disentanglement, CelebA-HQ point.
#
# Deterministic mean-schedule control (algo=det_schedule): identical average
# time allocation abar(t) and target-magnitude profile rhobar(t) as async at
# the SAME (T=0.8, kappa=0.5), but zero randomness.
#
# Delegates to src/hard_clock_flow_matching/script/celeba_hq/train_sweep.sh VERBATIM, so the subset seed /
# nesting, DiT-L/2, constant lr 2e-4, eff batch 32, EMA 0.9999, the FULL-
# distribution FID stat and the best-checkpoint protocol are bit-identical to
# the existing fm/async runs at the same size. Only --algo differs.
#
# NOTE train_sweep.sh passes `--T 0.8 --kappa 0.5` for every non-fm algo,
# which is exactly what the control requires -- do NOT tune them separately.
#
# Usage (from repo root):
#   bash src/hard_clock_flow_matching/script/celeba_hq/train_det_schedule.sh                 # 5k (default)
#   SUBSET_SIZE=2500 bash src/hard_clock_flow_matching/script/celeba_hq/train_det_schedule.sh
set -e

SCRIPT_FILE="$(realpath "${BASH_SOURCE[0]}")"
SCRIPT_DIR="$(dirname "$SCRIPT_FILE")"
REGISTRATION_ROOT="${SCRIPT_FILE%%/src/hard_clock_flow_matching/*}"
LFM_ROOT="$REGISTRATION_ROOT"
PROJECT_ROOT="$REGISTRATION_ROOT"
cd "$REGISTRATION_ROOT"
export PYTHONPATH="$REGISTRATION_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

SUBSET_SIZE="${SUBSET_SIZE:-5000}" \
SUBSET_SEED="${SUBSET_SEED:-42}" \
ALGO=det_schedule \
FRESH="${FRESH:-1}" \
bash "/train_sweep.sh" "$@"