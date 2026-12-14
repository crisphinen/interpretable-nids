#!/bin/bash
# open-set scores and tie-aware Table III TPR for the folds trained in round 2 (R1.7 group summary)
cd /mnt/4tbnvme/Ngari/projects/interpretable-nids || exit 1
PY=~/miniconda3/envs/nids/bin/python
L=results/round2/logs/r3/device
# (openset_all already done)
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 $PY -m round2.table1_tie --datasets ctud_h108 ctud_h111 ctud_h198 ctup_jul18 ctup_sep18 ctup_dec18 --device cpu --lenient PostHocCBM > $L/table1_tie_existing.log 2>&1 || echo "table1_tie FAILED"
echo DONE
