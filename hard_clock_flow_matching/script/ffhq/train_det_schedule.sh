#!/bin/bash
# src/hard_clock_flow_matching/script/ffhq/train_det_schedule.sh
# EXPERIMENT A -- schedule-vs-randomness disentanglement, FFHQ points.
#
# Trains the DETERMINISTIC mean-schedule control (algo=det_schedule):
# identical average time allocation abar(t) and target-magnitude profile
# rhobar(t) as async at the SAME (T=0.8, kappa=0.5), but zero randomness.
#
# Delegates to train_sweep.sh VERBATIM so subset seed/nesting, DiT-L/2,
# constant lr 2e-4, eff batch 32, EMA 0.9999, full-distribution FID stat and
# the best-checkpoint protocol are bit-identical to the existing fm/async runs
# at the same size. Only --algo differs.
#
# Two points are needed (N* ~ 12k for FFHQ, so one below and one above):
#   SUBSET_SIZE=5000   -> below N*  : expect det ~= fm  (async wins)
#   SUBSET_SIZE=20000  -> above N*  : expect det ~= fm  (async loses)
# Together these attribute BOTH the small-data gain and the large-data loss
# to the randomness component rather than to the schedule.
#
# Usage (from repo root):
#   SUBSET_SIZE=5000  bash src/hard_clock_flow_matching/script/ffhq/train_det_schedule.sh
#   SUBSET_SIZE=20000 bash src/hard_clock_flow_matching/script/ffhq/train_det_schedule.sh
#
# Reference numbers already in hand (FID / recall, best-ckpt, 50k samples):
#   FFHQ  5k : fm 18.0588 / 0.2357   async 12.7902 / 0.3071
#   FFHQ 20k : fm  6.4684 / 0.4302   async  6.9850 / 0.4407
set -e

SCRIPT_FILE="$(realpath "${BASH_SOURCE[0]}")"
SCRIPT_DIR="$(dirname "$SCRIPT_FILE")"
REGISTRATION_ROOT="${SCRIPT_FILE%%/src/hard_clock_flow_matching/*}"
LFM_ROOT="$REGISTRATION_ROOT"
PROJECT_ROOT="$REGISTRATION_ROOT"
cd "$REGISTRATION_ROOT"
export PYTHONPATH="$REGISTRATION_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

SUBSET_SIZE="${SUBSET_SIZE:?set SUBSET_SIZE=5000 or 20000}" \
SUBSET_SEED="${SUBSET_SEED:-42}" \
ALGO=det_schedule \
FRESH="${FRESH:-1}" \
bash "/train_sweep.sh" "$@"