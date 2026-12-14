#!/bin/bash
# Round-2 analysis F (reviewer 1 comment 7): every Table I model on resampled known-class samples.
# Samples: ctuk_r1..r4 (06_make_kfs_splits.py --sample-seed N --tag _rN, the main split's 31-feature list)
# and cicr_r1..r4 (04_make_splits_ciciot23.py --sample-seed N --name cicr_rN, the main split's scaler).
# The unknown pool is the same in every sample; seeds 0-4 per model, as in the main runs.
#
# usage: bash round2/run_resamples.sh TAG DEVICE PART
#   PART  cbm    MLP and CBM variants (cbm.run_multiseed, resumable)
#         cbm1   MLP, JointCBM g0, g0.1, g0.5 (rows to the _p1 seed file; merged by post)
#         cbm2   JointCBM g1.0, SequentialCBM, HybridCBM (rows to the _p2 seed file)
#         nesy   NeSy-NIDS, NeSy + alpha-reg, rule-only (nesy/run_kfs_control.sh)
#         post   merge seed files, Post-hoc CBM/DT/RF, NeSy shared evaluation, open-set at tau
set -eu
cd "$(dirname "$0")/.." || exit 1
PY="${PYTHON:-python}"
TAG=$1; DEV=$2; PART=$3
LOG=results/round2/logs/resample
mkdir -p "$LOG"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
case $PART in
  cbm)  "$PY" -m cbm.run_multiseed --dataset "$TAG" --seeds 5 --device "$DEV" ;;
  cbm1) "$PY" -m cbm.run_multiseed --dataset "$TAG" --seeds 5 --device "$DEV" --seeds-suffix _p1 \
          --variants MLPBaseline JointCBM_g0 JointCBM_g0.1 JointCBM_g0.5 ;;
  cbm2) "$PY" -m cbm.run_multiseed --dataset "$TAG" --seeds 5 --device "$DEV" --seeds-suffix _p2 \
          --variants JointCBM_g1.0 SequentialCBM HybridCBM ;;
  nesy) PYTHON="$PY" DEVICE="$DEV" bash nesy/run_kfs_control.sh "$TAG" ;;
  post)
    sfx=(); for s in _p1 _p2; do [ -f "results/cbm/multiseed_${TAG}_v2_seeds${s}.json" ] && sfx+=("$s"); done
    if [ ${#sfx[@]} -gt 0 ]; then "$PY" -m cbm.run_multiseed --dataset "$TAG" --merge "${sfx[@]}"; fi
    OMP_NUM_THREADS=8 "$PY" -m cbm.run_baselines --datasets "$TAG" --device "$DEV"
    "$PY" -m nesy.run_shared_eval --datasets "$TAG" --device "$DEV"
    # no cbm.run_multiseed --aggregate here: it rewrites every dataset's summary file; the resample
    # summary reads the per-seed files directly
    OMP_NUM_THREADS=8 "$PY" -m round2.openset_all --datasets "$TAG" --device cpu --save-scores ;;
  *) echo "unknown part $PART"; exit 1 ;;
esac
echo "[$TAG] $PART COMPLETE"
