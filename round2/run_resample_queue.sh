#!/bin/bash
# Runs round2/run_resamples.sh over a list of resample tags on one GPU: per tag, the CBM/MLP and the
# NeSy trainings in parallel, then the post step (baselines, shared evaluation, open-set at tau) in the
# background while the next tag trains. Waits for each split's vocab.json before starting it.
#
# usage: PYTHON=... bash round2/run_resample_queue.sh DEVICE TAG [TAG ...]
set -u
cd "$(dirname "$0")/.." || exit 1
DEV=$1; shift
LOG=results/round2/logs/resample
mkdir -p "$LOG"
posts=()
for t in "$@"; do
  while [ ! -f "data/$t/vocab.json" ]; do sleep 30; done
  echo "$(date +%F_%T) [$t] start on $DEV"
  bash round2/run_resamples.sh "$t" "$DEV" cbm  > "$LOG/${t}_cbm.log"  2>&1 &
  p1=$!
  bash round2/run_resamples.sh "$t" "$DEV" nesy > "$LOG/${t}_nesy.log" 2>&1 &
  p2=$!
  wait $p1 || echo "[$t] cbm FAILED"
  wait $p2 || echo "[$t] nesy FAILED"
  echo "$(date +%F_%T) [$t] trained; post"
  bash round2/run_resamples.sh "$t" "$DEV" post > "$LOG/${t}_post.log" 2>&1 &
  posts+=($!)
done
for p in "${posts[@]}"; do wait "$p" || echo "post $p FAILED"; done
echo "$(date +%F_%T) QUEUE $DEV COMPLETE"
