#!/bin/bash
# H: CBM variants on CTU flows with the shared Zeek vocabulary (ctuk_zv), then open-set and fidelity analyses
cd /mnt/4tbnvme/Ngari/projects/interpretable-nids || exit 1
PY=~/miniconda3/envs/nids/bin/python
L=results/round2/logs/shared_vocab
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
$PY -u -m cbm.run_multiseed --dataset ctuk_zv --seeds 5 --device cuda:0 \
  --variants JointCBM_g0 JointCBM_g0.1 JointCBM_g0.5 JointCBM_g1.0 SequentialCBM HybridCBM > $L/train.log 2>&1 || { echo TRAIN FAILED; exit 1; }
OMP_NUM_THREADS=8 $PY -u -m round2.openset_all --datasets ctuk_zv --device cpu --save-scores > $L/openset_all.log 2>&1 || echo OPENSET FAILED
OMP_NUM_THREADS=8 $PY -u -m round2.concept_fidelity --datasets ctuk_zv --device cpu > $L/concept_fidelity.log 2>&1 || echo FIDELITY FAILED
echo "SHARED VOCAB COMPLETE"
