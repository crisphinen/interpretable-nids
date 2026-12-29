#!/usr/bin/env bash
# Rerun every result in results/round2/ that applies the rejection threshold, with the tie-aware rule (round2/common.py).
# Each split runs with the BLAS thread settings it was first scored with, so that the paper-rule keys reproduce
# the earlier output exactly (Post-hoc CBM's non-converged probes depend on the thread count).
set -u
cd "$(dirname "$0")/.."
PY=~/miniconda3/envs/nids/bin/python
L=results/round2/logs/ties; mkdir -p $L
T4="env OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4"
T8="env -u OPENBLAS_NUM_THREADS OMP_NUM_THREADS=8 MKL_NUM_THREADS=2"     # as round2/run_resamples.sh
TD="env -u OMP_NUM_THREADS -u MKL_NUM_THREADS -u OPENBLAS_NUM_THREADS"   # default (all cores)
step() { echo "$(date +%F_%T) $*" >> $L/rerun.log; }
# 1. open-set at tau (D, E) for every split; per-flow scores rewritten unchanged
( $T4 $PY -u -m round2.openset_all --datasets ctuk --device cpu > $L/openset_all_ctuk.log 2>&1 || step "FAILED openset_all ctuk" ) &
( $TD $PY -u -m round2.openset_all --datasets cicr ton --device cpu > $L/openset_all_cicr_ton.log 2>&1 || step "FAILED openset_all cicr ton" ) &
( $T8 $PY -u -m round2.openset_all --datasets ctuk_r1 ctuk_r2 ctuk_r3 ctuk_r4 ctuk_zv ctup_jul18 ctup_sep18 ctup_dec18 \
      ctup_o_jul18 ctup_o_sep18 ctup_o_dec18 --device cpu --save-scores > $L/openset_all_ctu_other.log 2>&1 || step "FAILED openset_all ctu other" ) &
( $T8 $PY -u -m round2.openset_all --datasets cicr_r1 cicr_r2 cicr_r3 cicr_r4 --device cpu --save-scores \
      > $L/openset_all_cic_resamples.log 2>&1 || step "FAILED openset_all cic resamples" ) &
wait; step "openset_all done"
# 2. consumers of openset_all and the other analyses at tau
( $T4 $PY -u -m round2.unknown_redraw --datasets ctuk --device cpu > results/round2/logs/redraw/unknown_redraw_ctuk.log 2>&1 \
  && $TD $PY -u -m round2.unknown_redraw --datasets cicr --device cpu > results/round2/logs/redraw/unknown_redraw_cicr.log 2>&1 \
  || step "FAILED unknown_redraw" ) &
( $T4 $PY -u -m round2.period_holdout --device cpu > results/round2/logs/period/period_holdout.log 2>&1 || step "FAILED period_holdout" ) &
( $T4 $PY -u -m round2.concept_fidelity --datasets ctuk cicr ton ctuk_zv --parts seen_patterns --device cpu \
      > $L/concept_fidelity_seen_patterns.log 2>&1 || step "FAILED concept_fidelity" ) &
( $T4 $PY -u -m round2.explain_flows --datasets ctuk cicr ton --device cpu > $L/explain_flows.log 2>&1 || step "FAILED explain_flows" ) &
( $T4 $PY -u -m round2.resample_summary > results/round2/logs/resample/resample_summary.log 2>&1 || step "FAILED resample_summary" ) &
( $PY -u -m round2.openset_ties --saved > $L/openset_ties_saved.log 2>&1 || step "FAILED openset_ties" ) &
wait; step "COMPLETE"
