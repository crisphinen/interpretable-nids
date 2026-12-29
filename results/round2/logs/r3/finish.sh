#!/bin/bash
cd "$(dirname "$0")/../../../.." || exit 1   # repo root
PY=~/miniconda3/envs/nids/bin/python; L=results/round2/logs/r3
until grep -q "QUEUE cuda:0 COMPLETE" $L/device/queue.log; do sleep 60; done
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 $PY -m round2.table1_tie --datasets ctud_h195 ctud_h196 ctud_h197 --device cpu --lenient PostHocCBM > $L/device/table1_tie_new.log 2>&1 || echo "table1_tie new FAILED"
$PY -m round2.group_summary > $L/device/group_summary.log 2>&1 || echo "group_summary FAILED"
echo "GROUP SUMMARY DONE"
until grep -q "BREADTH TRAINING COMPLETE" $L/period_breadth/train.log; do sleep 60; done
OMP_NUM_THREADS=8 MKL_NUM_THREADS=4 $PY -m round2.period_breadth --device cpu > $L/period_breadth/eval.log 2>&1 || echo "period_breadth FAILED"
echo "BREADTH DONE"
while pgrep -f round2.conventional_nids >/dev/null; do sleep 60; done
echo "ALL DONE"
