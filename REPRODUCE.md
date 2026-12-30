# Reproducing the results

Commands in run order, from the repository root, with Python 3.10, the packages in
`requirements.txt` and the source databases under `data/` (`iot23_3.duckdb`, `ciciot23.duckdb`; see
the README). Every split script is deterministic: a rerun gives byte-identical parquet files. Every training driver is resumable (finished runs are skipped)
and writes results with the dataset tag in the file name. `checks/paper_values.py` prints every
table value of the manuscript and supplement from these results.

Set `PY=python` (or the full path to your interpreter) and pick a GPU with `CUDA_VISIBLE_DEVICES`.

## CTU-IoT-23 splits

```bash
$PY 06_make_kfs_splits.py                        # data/ctuk (known-only features), data/ctuko (submitted list)
$PY 06_make_kfs_splits.py --split alt            # data/ctualt, data/ctualt_o
$PY 06_make_kfs_splits.py --split temporal       # data/ctut, data/ctut_o
$PY 06_make_kfs_splits.py --split device --holdout-host 192.168.1.198 --tag _h198     # data/ctud_h198, data/ctud_o_h198
$PY 06_make_kfs_splits.py --split device --holdout-host 192.168.100.111 --tag _h111   # data/ctud_h111, data/ctud_o_h111
$PY 06_make_kfs_splits.py --split device --holdout-host 192.168.100.108 --tag _h108   # data/ctud_h108, data/ctud_o_h108
$PY 08_make_ctuk_n.py                            # data/ctuk_n: ctuk rows, MLP/CBM input = NeSy-NIDS's 33 columns
```

## CTU-IoT-23 main runs, scorers and post-hoc detectors

```bash
$PY -m cbm.run_kfs_control --device cuda        # MLP and CBM variants, 5 seeds, ctuk + ctuko
bash nesy/run_kfs_control.sh ctuk ctuko         # NeSy-NIDS, NeSy + alpha-reg, rule-only, 5 seeds
$PY -m cbm.run_multiseed --aggregate
$PY -m cbm.run_scorer_factorial --datasets ctuk ctuko
$PY -m nesy.scorer_ablation --datasets ctuk ctuko
$PY -m nesy.run_shared_eval --datasets ctuk ctuko   # NeSy-NIDS rows on the evaluation flows of the CBM rows
$PY -m cbm.run_ood_baselines --datasets ctuk --seeds 5 --device cuda
```

## CIC-IoT-2023 split and runs

```bash
$PY 04_make_splits_ciciot23.py --name cicr --order-by-rowid     # ~60 GB RAM, ~2 min
$PY -m cbm.run_multiseed --dataset cicr --seeds 5 --device cuda
bash nesy/run_kfs_control.sh cicr
$PY -m cbm.run_multiseed --aggregate
$PY -m cbm.run_baselines --datasets ctuk ctuko cicr             # Post-hoc CBM, DT, RF
$PY -m nesy.run_shared_eval --datasets cicr                     # NeSy-NIDS rows and scorer table, CIC
$PY -m cbm.run_ood_baselines --datasets cicr --seeds 5 --device cuda   # CIC row of the post-hoc detector table
```

The Post-hoc CBM classifier is fit on the training split; rerun `cbm.run_baselines` after any
change to `cbm/run_baselines.py`.

## Robustness splits

```bash
$PY 04_make_splits_ciciot23.py --name cicr_alt --order-by-rowid --alt
for ds in ctualt ctut ctualt_o ctut_o; do $PY -m cbm.run_multiseed --dataset $ds --seeds 5 --device cuda; done
$PY -m cbm.run_multiseed --dataset cicr_alt --seeds 5 --device cuda \
    --variants MLPBaseline JointCBM_g0 JointCBM_g0.1 JointCBM_g0.5 JointCBM_g1.0
bash nesy/run_kfs_control.sh ctut ctut_o
$PY -m nesy.run_shared_eval --datasets ctut
```

## Device-disjoint splits and controls

```bash
for ds in ctud_h198 ctud_o_h198 ctud_h111 ctud_o_h111 ctud_h108 ctud_o_h108 tond_a30 tond_a31; do
  $PY -m cbm.run_multiseed --dataset $ds --seeds 5 --device cuda; done
bash nesy/run_kfs_control.sh ctud_h198 ctud_o_h198 ctud_h111 ctud_o_h111 ctud_h108 ctud_o_h108
$PY -m nesy.run_shared_eval --datasets ctud_h198 ctud_o_h198 ctud_h111 ctud_o_h111 ctud_h108 ctud_o_h108
$PY -m cbm.run_device_openset --device cuda      # known and unknown flows from the held-out device
$PY -m cbm.run_device_openset --reference        # seen-address baselines (CTU C&C, TON_IoT DoS)
$PY -m cbm.run_device_openset --mitm             # TON_IoT MITM flows of the held-out addresses, separately
$PY -m cbm.run_split_overlap                     # same-class train/test duplicate shares
$PY -m cbm.run_bottleneck_control --datasets ctuk cicr ton --device cuda   # 8-unit bottleneck, no concept labels
$PY -m cbm.run_multiseed --dataset ctuk_n --seeds 5 --device cuda \
    --variants MLPBaseline JointCBM_g0 SequentialCBM HybridCBM              # restored-features control
$PY -m cbm.run_multiseed --aggregate
```

## TON_IoT

Needs the TON_IoT `Processed_Network_dataset` CSVs under `downloads/TON_IoT/`, or set `TON_CSV_GLOB`
to their `Network_dataset_*.csv` glob.

```bash
$PY 07_make_splits_ton.py                        # data/ton, ~35 s
$PY 07_make_splits_ton.py --holdout-attacker 192.168.1.30 --holdout-normal 192.168.1.195 --tag _a30   # data/tond_a30
$PY 07_make_splits_ton.py --holdout-attacker 192.168.1.31 --holdout-normal 192.168.1.190 --tag _a31   # data/tond_a31
$PY -m cbm.run_multiseed --dataset ton --seeds 5 --device cuda
```

## Fidelity

```bash
bash nesy/run_alpha_sweep.sh ctuk               # lambda_alpha {0,...,1.0} x 5 seeds (0 and 0.1 reused)
bash nesy/run_alpha_sweep.sh cicr
$PY -m cbm.run_fidelity --datasets ctuk cicr    # concept intervention, CBM rows of the fidelity table
$PY -m nesy.run_fidelity --datasets ctuk cicr   # branch agreement, NeSy rows, rule quality, drift r,
                                                # hard_pred (predictions changed by hard activations)
$PY -m nesy.run_rule_init --datasets ctuk cicr  # rule quality at the initial expert thresholds
$PY -m nesy.make_fidelity_figures               # results/figures/threshold_drift5_*, rule_selectivity1_*
```

## Open-set (C+1) evaluation

```bash
$PY -m cbm.run_openset --datasets ctuk cicr
```

## Leave-family-out scorer selection

```bash
$PY -m cbm.run_lofo --make-folds                # data/{ctuk,cicr}_lofo_*/ (CTU folds re-select features)
$PY -m cbm.run_lofo --train --device cuda       # JointCBM gamma=0, 5 seeds per fold
$PY -m cbm.run_lofo --score --device cuda
$PY -m cbm.run_scorer_factorial --datasets cicr # true-best CIC scorer; CIC column of the scorer table
$PY -m cbm.run_scorer_factorial --datasets ton  # TON_IoT column of the scorer table
$PY -m cbm.run_scorer_selection --datasets ctuk cicr ton --device cuda   # synthetic-outlier selection rule
```

## Known-class geometry

```bash
bash nesy/run_kt_sweep.sh ctuk                  # NeSy k_T in {2,5,20} x 5 seeds (k_T=10 is the main model)
bash nesy/run_kt_sweep.sh cicr
$PY -m cbm.run_geometry --device cuda           # signflip and LOCO tables, confounding figure, NeSy r
$PY -m cbm.run_geometry_transfer                # leave-one-corpus-out prediction test
```

## Sweeps and per-class F1

```bash
$PY -m cbm.run_lambda_grid --dataset ctuk --device cuda   # lambda x gamma x 5 seeds; gamma=0 is the lambda table
$PY -m cbm.run_lambda_grid --dataset cicr --device cuda
$PY -m cbm.run_perclass --datasets ctuk cicr
```

The lambda = 0.5 cells reuse the main-table JointCBM checkpoints, so that column reproduces the
main results table exactly.

## Manuscript tables and figures

```bash
$PY -m cbm.run_bootstrap_ci --device cuda                     # 95% CIs of the AUROC comparisons
$PY checks/ctu_label_counts.py                                # CTU retained labels, unmatched (zero-filled) flows
$PY checks/paper_values.py                                    # every table value, mean and seed std
$PY -m nesy.aggregate_alpha_sweep --datasets ctuk:ctu cicr:cic --out results/nesy/alpha_sweep_main.json
$PY -m cbm.make_alpha_figure --input results/nesy/alpha_sweep_main.json   # paper/figures/alpha_sweep
$PY -m cbm.make_paper_figures --main                          # paper/figures/auroc_vs_f1
cp results/figures/*.pdf results/figures/*.png paper/figures/ # confounding, rule selectivity, drift
```

## Second-revision analyses (round2/)

Every script prints the values it adds to the manuscript and writes a JSON file to `results/round2/`.
Rates at the rejection threshold use the tie-aware threshold of `round2/common.py`.

```bash
# resampled training sets and their intervals (Table III intervals, Sections IV-A and IV-B)
for n in 1 2 3 4; do
  $PY 06_make_kfs_splits.py --sample-seed $n --tag _r$n                                      # data/ctuk_r1..r4
  $PY 04_make_splits_ciciot23.py --name cicr_r$n --order-by-rowid --sample-seed $n; done     # data/cicr_r1..r4
PYTHON=$PY bash round2/run_resample_queue.sh cuda:0 ctuk_r1 ctuk_r2 ctuk_r3 ctuk_r4 cicr_r1 cicr_r2 cicr_r3 cicr_r4
$PY -m round2.openset_all --datasets ctuk cicr ton --device cuda:0             # Table VIII, open-set rows
$PY -m round2.table1_tie --datasets ctuk cicr --device cpu                     # Table III TPR at exactly 5% FPR
$PY -m round2.table1_tie --datasets ctuk_r1 ctuk_r2 ctuk_r3 ctuk_r4 cicr_r1 cicr_r2 cicr_r3 cicr_r4 --device cuda:0
$PY -m round2.resample_summary                                                 # intervals over samples, seeds, families
$PY -m round2.unknown_redraw --datasets ctuk cicr --device cpu                 # ten redraws of the unknown flows
# conventional detectors (Table III and VIII rows 1D-CNN, LSTM)
$PY -m round2.conventional_nids --datasets ctuk cicr ton --device cuda:0
# held-out hosts and capture periods (Section IV-B and Table X; per-group values in the supplement)
for h in 195 196 197; do $PY 06_make_kfs_splits.py --split device --holdout-host 192.168.1.$h --tag _h$h; done
for p in jul18 sep18 dec18; do $PY 06_make_kfs_splits.py --split period --holdout-period $p; done   # data/ctup_*, data/ctup_o_*
PYTHON=$PY bash round2/run_resample_queue.sh cuda:0 ctud_h195 ctud_h196 ctud_h197 ctup_jul18 ctup_sep18 ctup_dec18 ctup_o_jul18 ctup_o_sep18 ctup_o_dec18
$PY -m cbm.run_baselines --datasets ctud_h108 ctud_h111 ctud_h198               # trained under "Device-disjoint splits"
$PY -m round2.openset_all --datasets ctud_h108 ctud_h111 ctud_h198 --device cpu --save-scores
$PY -m round2.table1_tie --datasets ctud_h108 ctud_h111 ctud_h195 ctud_h196 ctud_h197 ctud_h198 ctup_jul18 ctup_sep18 ctup_dec18 --device cpu --lenient PostHocCBM
$PY -m round2.period_holdout --device cpu
$PY -m round2.period_pool_share                                               # share of the evaluated unknown pool from other captures
$PY -m round2.period_recalibrate --device cpu                                  # Table X reset recall
$PY -m round2.period_adapt --device cuda:0                                     # Table X refit recall, Own column
breadth() {                                                                    # data/ctup_o_b_*: one or two training periods
  $PY 06_make_kfs_splits.py --split period --holdout-period $1 --train-periods $4 --class-n $2 --tag _b_$1_$3
  $PY -m cbm.run_multiseed --dataset ctup_o_b_$1_$3 --seeds 5 --device cuda:0 --variants MLPBaseline JointCBM_g0 SequentialCBM HybridCBM
  for s in 0 1 2 3 4; do $PY -m nesy.train --dataset ctup_o_b_$1_$3 --seed $s --model nesy --lambda_alpha 0 --device cuda:0; done; }
breadth jul18 6698 sep18 sep18; breadth jul18 6698 dec18 dec18; breadth jul18 6698 both "sep18 dec18"
breadth sep18 5778 jul18 jul18; breadth sep18 5778 dec18 dec18; breadth sep18 5778 both "jul18 dec18"
breadth dec18 5778 jul18 jul18; breadth dec18 5778 sep18 sep18; breadth dec18 5778 both "jul18 sep18"
$PY -m round2.period_breadth --device cpu                                      # training on two periods
$PY -m round2.group_summary                                                    # six hosts, three periods
# the same folds trained only on the two other periods (Section IV-D, strict check); writes *_strict.json
for p in jul18 sep18 dec18; do $PY 06_make_kfs_splits.py --split period --holdout-period $p --strict-periods --tag _s_$p; done
PYTHON=$PY bash round2/run_resample_queue.sh cuda:0 ctup_s_jul18 ctup_s_sep18 ctup_s_dec18 ctup_o_s_jul18 ctup_o_s_sep18 ctup_o_s_dec18
$PY -m round2.table1_tie --datasets ctup_s_jul18 ctup_s_sep18 ctup_s_dec18 --device cpu --lenient PostHocCBM
$PY -m round2.period_holdout --strict --device cpu
$PY -m round2.period_recalibrate --strict --device cpu
$PY -m round2.period_adapt --strict --device cuda:0
$PY -m round2.group_summary --strict
# capture overlap of the main CTU split (Section IV-B)
$PY round2/capture_overlap.py && $PY round2/capture_auroc_resample.py cpu
# why unknown attacks are missed (Section IV-C, Table IX) and the alignment test
$PY -m round2.concept_fidelity --datasets ctuk cicr ton --device cuda:0        # also the vocabulary ceiling
$PY -m round2.alignment_mechanism --datasets ctuk cicr --device cuda:0
# shared concept vocabulary and transfer between CTU-IoT-23 and TON_IoT (Section IV-D, supplement)
$PY -m cbm.run_multiseed --dataset ctuk_zv --seeds 5 --device cuda:0 \
    --variants JointCBM_g0 JointCBM_g0.1 JointCBM_g0.5 JointCBM_g1.0 SequentialCBM HybridCBM   # ctuk flows, TON_IoT concepts
$PY -m round2.openset_all --datasets ctuk_zv --device cpu --save-scores
$PY -m round2.concept_fidelity --datasets ctuk_zv --device cuda:0
$PY -m round2.cross_corpus --device cuda:0                                     # train on one corpus, test on the other
$PY -m round2.ton_s1_share                                                     # established connections among is_incomplete_handshake flows (Table II note)
# fidelity and explanations (Section IV-E, Table XI)
$PY -m round2.nesy_influence --datasets ctuk cicr --device cuda:0
$PY -m round2.explain_flows --datasets ctuk cicr ton --device cpu
$PY -m round2.label_conflicts --datasets ctuk cicr ton                        # label-conflict ceiling (Section IV-A)
# NeSy-NIDS on TON_IoT (TON_RULES in nesy/model.py)
PYTHON=$PY bash round2/run_ton_nesy.sh && $PY -m nesy.run_shared_eval --datasets ton --device cuda
$PY -m round2.nesy_influence --datasets ton --lambdas 0 --device cuda:0   # TON branch contributions
$PY -m round2.nesy_wcv --device cuda:0                                       # rule-activation variance vs AUROC, 15 models (Section IV-F)
$PY -m nesy.run_fidelity --datasets ton --device cuda:0                      # TON rule quality (Supplementary rule-quality table)
$PY -m nesy.run_rule_init --datasets ton --device cuda:0                     # TON rule quality at the initial thresholds
$PY -m round2.ton_rule_coverage --device cuda:0                              # TON rule coverage, initial vs learned (Section IV-B)
# untrained-rule and direct-concept controls (Section IV-B)
$PY -m round2.fixed_controls --datasets ctuk ctuk_r1 ctuk_r2 ctuk_r3 ctuk_r4 cicr cicr_r1 cicr_r2 cicr_r3 cicr_r4 ton \
    ctud_h108 ctud_h111 ctud_h195 ctud_h196 ctud_h197 ctud_h198 ctup_jul18 ctup_sep18 ctup_dec18
$PY -m round2.tie_brackets --datasets ctuk cicr ton --device cuda:0           # strict and inclusive thresholds
# duplicate-group-disjoint CTU splits (Section IV-B); need data/iot23_3.duckdb
$PY 09_make_group_splits.py                                                   # data/ctug, results/round2/grouped_split.json
$PY 09_make_group_splits.py --split-seed 1 --tag 2                            # data/ctug2, results/round2/grouped_split2.json
PYTHON=$PY bash round2/run_resample_queue.sh cuda:0 ctug ctug2
$PY -m round2.table1_tie --datasets ctug ctug2 --device cpu
$PY 08_make_ctuk_n.py --src ctug2                                             # data/ctug2_n: the MLP reads NeSy-NIDS's columns
$PY -m cbm.run_multiseed --dataset ctug2_n --seeds 5 --device cuda:0 --variants MLPBaseline
$PY -m round2.fixed_controls --datasets ctug ctug2
$PY -m round2.grouped_summary
$PY -m round2.control_intervals                                               # intervals of the control contrasts
# operating point, duplicate shares and unmatched flows (Sections IV-A and IV-B)
$PY -m round2.budget_rates --datasets ctuk cicr ton ctug ctug2 --device cpu   # benign false alarms, 1% budget
$PY -m round2.benign_false_alarms --device cuda:0                              # benign flows rejected or labelled as a known attack (after budget_rates)
$PY -m round2.knn_operating --datasets ctuk cicr ton --device cuda:0          # kNN at tau
$PY -m round2.overlap_audit                                                   # exact and four-decimal duplicate shares
$PY -m round2.overlap_audit --datasets ctup_jul18 ctup_sep18 ctup_dec18 ctud_h198 ctud_h111 ctud_h108 \
    tond_a30 tond_a31 --out overlap_audit_groups.json
$PY -m round2.join_sensitivity --device cuda:0                                # flows without a DPKT match removed
# computational cost (Section V)
$PY -m round2.latency
```
