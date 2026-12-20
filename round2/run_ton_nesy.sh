#!/bin/bash
# Round-2 pre-submission: NeSy-NIDS and the rule-only model on TON_IoT (TON_RULES in nesy/model.py), five seeds.
set -e
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"
mkdir -p logs
for s in 0 1 2 3 4; do
  $PY -m nesy.train --dataset ton --model nesy --seed $s --device cuda:0 > logs/ton_nesy_s$s.txt 2>&1 &
  $PY -m nesy.train --dataset ton --model rule_only --seed $s --device cuda:1 > logs/ton_rule_s$s.txt 2>&1
  wait
done
