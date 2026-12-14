#!/usr/bin/env python3
# Round-2: Table I's TPR at 5% FPR at exactly 5% FPR (tie-aware), on Table I's own evaluation flows and fits.
#
# Table I sets the threshold at the 95th percentile of all known-test scores and counts unknown flows strictly
# above it. NeSy-NIDS and the rule-only model score binary rule vectors (about 22 distinct values), and DT/RF
# scores tie too, so that rule realises less than 5% FPR. Here the same threshold is kept and flows tied with it
# are counted with the probability that makes the known-test FPR exactly 5% (round2/common.py), i.e. the point
# of the ROC curve that AUROC integrates (ties split evenly).
#
# Flows and fits are replayed exactly as the Table I pipelines draw them (cbm/run_multiseed.py, cbm/run_baselines.py,
# nesy/run_shared_eval.py): np.random.seed(42), the AUROC subsets (20,000 fit / 5,000 known / 5,000 unknown), then
# the TPR fit subset (next 20,000 training flows); threshold over all known-test flows, TPR over the whole unknown
# draw. The paper-rule TPR is asserted to reproduce the stored value to within 5 unknown flows (CTU: exactly;
# CIC differs by at most a few flows, its stored values having been scored on GPU; RF: not reproducible, n_jobs
# ties; reported).
# Writes results/round2/table1_tie.json.
#
# usage: OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -m round2.table1_tie --datasets ctuk --device cpu
#        (cicr with default threads; Post-hoc CBM's probes depend on the thread count, see round2/openset_all.py)
#        resampled splits: OMP_NUM_THREADS=8 MKL_NUM_THREADS=2 ... --device cuda:0, as round2/run_resamples.sh
#        scored them (their Post-hoc CBM probes were fitted on GPU embeddings)
import argparse
import json

import numpy as np
import pandas as pd
import torch

from cbm.evaluate import mahalanobis_scores
from dsets import load_vocab, is_ctu, nesy_feature_cols
from nesy.evaluate import _mahalanobis_scores_perclass
from nesy.run_shared_eval import rows, subsets
from round2.common import OUT, dump, tie_threshold, reject_weight
from round2.openset_all import adapter
from round2.resample_summary import table1

MODELS = ["MLPBaseline", "JointCBM_g0", "JointCBM_g0.1", "JointCBM_g0.5", "JointCBM_g1.0", "SequentialCBM",
          "HybridCBM", "PostHocCBM", "NeSy", "NeSy_a0.1", "RuleOnly", "DT", "RF"]
NESY = ("NeSy", "NeSy_a0.1", "RuleOnly")


def tprs(sk, su):
    paper = float((su > np.percentile(sk, 95)).mean())
    tau, q = tie_threshold(sk)
    return paper, float(reject_weight(su, tau, q).mean()), float((sk > np.percentile(sk, 95)).mean())


def run(ds, device, models, lenient=()):
    v = load_vocab(ds)
    stored = table1(ds)
    out = {}
    for name in models:
        cols = nesy_feature_cols(ds) if (name in NESY and is_ctu(ds)) else v["feature_cols"]
        Xtr, ytr, Xk, _, Xu = rows(ds, cols)
        it, ik, iu, it2 = subsets(len(Xtr), len(Xk), len(Xu))
        D = lambda X: pd.DataFrame(X, columns=cols)
        res = []
        for s in (range(1) if name == "DT" else range(5)):
            ad = adapter(ds, name, s, device)
            if ad is None:
                continue
            if "score" in ad:                                    # RF: direct score on all flows
                sk, su = ad["score"](D(Xk)), ad["score"](D(Xu))
            else:
                E = lambda X: np.asarray(ad["emb"](D(X)), dtype=np.float32)
                htr, hk, hu = E(Xtr[it2]), E(Xk), E(Xu)
                if name in NESY:
                    sk = _mahalanobis_scores_perclass(htr, ytr[it2], hk)
                    su = _mahalanobis_scores_perclass(htr, ytr[it2], hu)
                else:
                    sk = mahalanobis_scores(htr, hk, train_labels=ytr[it2])
                    su = mahalanobis_scores(htr, hu, train_labels=ytr[it2])
            paper, tie, fpr = tprs(np.asarray(sk, np.float64), np.asarray(su, np.float64))
            ref = stored[name][s][1]
            if name not in ("RF", *lenient):   # CTU reproduces exactly; CIC was scored on GPU first, so allow a few of ~58k flows
                assert abs(paper - ref) <= 5 / len(Xu), (ds, name, s, paper, ref)
            res.append({"seed": s, "tpr5_paper": paper, "tpr5_stored": ref, "tpr5_tie": tie,
                        "fpr_paper_rule": fpr, "n_distinct_known": int(len(np.unique(np.round(sk, 9))))})
            print(f"[{ds}] {name:14s} s{s}: TPR paper {paper:.4f} (stored {ref:.4f}) tie-aware {tie:.4f}; "
                  f"realised FPR {fpr:.4f}; distinct known scores {res[-1]['n_distinct_known']}", flush=True)
        g = lambda k: np.array([r[k] for r in res])
        out[name] = {"rows": res, **{k: [float(g(k).mean()), float(g(k).std())]
                                     for k in ("tpr5_paper", "tpr5_stored", "tpr5_tie", "fpr_paper_rule")}}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["ctuk", "cicr"])
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--lenient", nargs="*", default=[],
                    help="models whose stored TPR is recorded but not asserted (Post-hoc CBM on the group splits: "
                         "its probes are not reproducible across thread counts)")
    args = ap.parse_args()
    device = torch.device(args.device)
    torch.set_grad_enabled(False)
    f = OUT / "table1_tie.json"
    for ds in args.datasets:
        out = json.loads(f.read_text()) if f.exists() else {}
        out.setdefault(ds, {}).update(run(ds, device, args.models, tuple(args.lenient)))
        dump("table1_tie.json", out)


if __name__ == "__main__":
    main()
