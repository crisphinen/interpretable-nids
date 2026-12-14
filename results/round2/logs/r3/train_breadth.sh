#!/bin/bash
# training-breadth models (round 3, reviewer 2 question 8): documented 31-feature list (_o) on every split
cd /mnt/4tbnvme/Ngari/projects/interpretable-nids || exit 1
PY=~/miniconda3/envs/nids/bin/python; DEV=${1:-cuda:1}
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
L=results/round2/logs/r3/period_breadth
for p in jul18 sep18 dec18; do
  case $p in jul18) Q="sep18 dec18";; sep18) Q="jul18 dec18";; dec18) Q="jul18 sep18";; esac
  for t in $Q both; do
    ds=ctup_o_b_${p}_${t}
    echo "$(date +%T) $ds"
    $PY -m cbm.run_multiseed --dataset $ds --seeds 5 --device $DEV \
        --variants MLPBaseline JointCBM_g0 SequentialCBM HybridCBM > $L/${ds}_cbm.log 2>&1 || echo "cbm FAILED $ds"
    for s in 0 1 2 3 4; do
      [ -f results/nesy/${ds}_nesy_s${s}.pt ] || $PY -m nesy.train --dataset $ds --seed $s --model nesy \
          --lambda_alpha 0 --device $DEV > $L/${ds}_nesy_s${s}.log 2>&1 || echo "nesy FAILED $ds $s"
    done
  done
done
echo "$(date +%T) BREADTH TRAINING COMPLETE"
