#!/bin/bash
# training-breadth splits (round 3, reviewer 2 question 8)
cd /mnt/4tbnvme/Ngari/projects/interpretable-nids || exit 1
PY=~/miniconda3/envs/nids/bin/python
declare -A N=([jul18]=6698 [sep18]=5778 [dec18]=5778)
declare -A Q=([jul18]="sep18 dec18" [sep18]="jul18 dec18" [dec18]="jul18 sep18")
for p in jul18 sep18 dec18; do
  set -- ${Q[$p]}
  for t in "$1" "$2" both; do
    tp=$t; [ "$t" = both ] && tp="$1 $2"
    $PY 06_make_kfs_splits.py --split period --holdout-period $p --train-periods $tp --class-n ${N[$p]} \
        --tag _b_${p}_${t} > results/round2/logs/r3/period_breadth/split_${p}_${t}.log 2>&1 || echo "FAILED $p $t"
    grep "split:" results/round2/logs/r3/period_breadth/split_${p}_${t}.log
  done
done
