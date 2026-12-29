#!/usr/bin/env python3
# CTU headline sensitivity to the Zeek/DPKT join. Zeek records without a DPKT match
# keep their DPKT features at 0 (Supplementary Section S9): 2.2% of training, 2.0% of known test and 0.4% of
# unknown flows in the main split, mostly DDoS, so missingness itself carries class information. A flow is
# unmatched when its DPKT packet count (Number) is 0; this reproduces the supplement's shares exactly.
# The Table III protocol (round2/fixed_controls.table3_frames, nesy/run_shared_eval.subsets) is replayed for the
# main CTU split and the four resampled training sets:
#   full       every flow (reproduces Table III AUROC; checked)
#   drop_eval  unmatched flows removed from the known test and unknown flows; scorer fit unchanged
#   drop_all   unmatched flows also removed from the scorer's training flows
# AUROC on the Table III subsets and the tie-aware TPR at exactly 5% FPR (threshold over all retained known test
# flows). Writes results/round2/join_sensitivity.json.
#
# usage: python -m round2.join_sensitivity --device cuda:0
import argparse

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from cbm.evaluate import mahalanobis_scores
from nesy.run_shared_eval import subsets
from round2.common import dump, tie_threshold, reject_weight
from round2.fixed_controls import CONTROLS, table3_frames
from round2.openset_all import adapter
from round2.resample_summary import table1

MODELS = ["MLPBaseline", "JointCBM_g0", "SequentialCBM", "HybridCBM", "NeSy", "NeSy_a0.1", "RuleOnly"]
TAGS = ["ctuk", "ctuk_r1", "ctuk_r2", "ctuk_r3", "ctuk_r4"]


def auroc(sk, su):
    return float(roc_auc_score(np.r_[np.zeros(len(sk)), np.ones(len(su))], np.r_[sk, su]))


def evaluate(E, tr, te, u, it, ik, iu, it2):
    Etr, Ete, Eu = E(tr), E(te), E(u)
    mtr, mte, mu = (d.Number.values != 0 for d in (tr, te, u))
    y = tr.y.values
    out = {}
    for v in ("full", "drop_eval", "drop_all"):
        fit = it if v != "drop_all" else it[mtr[it]]
        fit2 = it2 if v != "drop_all" else it2[mtr[it2]]
        k, un = (ik, iu) if v == "full" else (ik[mte[ik]], iu[mu[iu]])
        kall = np.arange(len(te)) if v == "full" else np.where(mte)[0]
        uall = np.arange(len(u)) if v == "full" else np.where(mu)[0]
        sk = mahalanobis_scores(Etr[fit], Ete[k], train_labels=y[fit])
        su = mahalanobis_scores(Etr[fit], Eu[un], train_labels=y[fit])
        sk2 = mahalanobis_scores(Etr[fit2], Ete[kall], train_labels=y[fit2])
        su2 = mahalanobis_scores(Etr[fit2], Eu[uall], train_labels=y[fit2])
        tau, q = tie_threshold(sk2)
        out[v] = {"auroc": auroc(sk, su), "tpr5_tie": float(reject_weight(su2, tau, q).mean())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    dev = torch.device(args.device)
    res = {}
    for tag in TAGS:
        tr, te, u = table3_frames(tag)
        it, ik, iu, it2 = subsets(len(tr), len(te), len(u))
        t1 = table1(tag)
        res[tag] = {"unmatched_share": {"train": float((tr.Number == 0).mean()), "test_known": float((te.Number == 0).mean()),
                                        "unknown_draw": float((u.Number == 0).mean())}, "models": {}}
        for m in MODELS + list(CONTROLS):
            rows = []
            for s in ([0] if m in CONTROLS else range(5)):
                if m in CONTROLS:
                    E = lambda df, fn=CONTROLS[m]: fn(tag, df)
                else:
                    ad = adapter(tag, m, s, dev)
                    if ad is None:
                        break
                    E = lambda df, e=ad["emb"]: np.asarray(e(df), np.float64)
                r = evaluate(E, tr, te, u, it, ik, iu, it2)
                if m in t1:
                    r["check_full_vs_table3"] = abs(r["full"]["auroc"] - t1[m][s][0])
                rows.append({"seed": s, **r})
            if not rows:
                continue
            agg = {v: {k: float(np.mean([r[v][k] for r in rows])) for k in ("auroc", "tpr5_tie")} for v in ("full", "drop_eval", "drop_all")}
            chk = max((r.get("check_full_vs_table3", 0) for r in rows), default=0)
            res[tag]["models"][m] = {"rows": rows, **agg, "max_check": chk}
            print(f"[{tag}] {m:16s} AUROC full {agg['full']['auroc']:.3f} drop_eval {agg['drop_eval']['auroc']:.3f} "
                  f"drop_all {agg['drop_all']['auroc']:.3f} | TPR5 {agg['full']['tpr5_tie']:.3f} {agg['drop_eval']['tpr5_tie']:.3f} "
                  f"{agg['drop_all']['tpr5_tie']:.3f} | check vs Table III {chk:.1e}", flush=True)
        dump("join_sensitivity.json", res)


if __name__ == "__main__":
    main()
