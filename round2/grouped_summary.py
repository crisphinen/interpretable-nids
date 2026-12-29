#!/usr/bin/env python3
# Main CTU split (ctuk) against the two duplicate-group-disjoint splits (ctug, ctug2; 09_make_group_splits.py),
# every Table III model plus the two controls of round2/fixed_controls.py.
# Per model, mean (std over seeds; the DT and the controls are deterministic):
#   F1            weighted F1 on the full known test split
#   AUROC, TPR5   Table III protocol (cbm/multiseed, cbm/baselines, nesy/shared_eval; TPR at exactly 5% FPR,
#                 round2/table1_tie.json)
#   at tau        tie-aware validation threshold, 5% and 1% targets (round2/budget_rates.json): known, benign and
#                 known-attack rejection, pooled and equal-family unknown recall; equal-family AUROC (openset_all)
#   n100          the same equal-family AUROC and recall over the families with at least 100 evaluated flows
#                 (CTU: C&C, Attack, C&C-HeartBeat-Attack), a sensitivity check: the cut was chosen after seeing
#                 that six of the nine families have 2-53 flows
# Also the NeSy-NIDS - MLP and FixedRules - NeSy-NIDS differences per split.
# Writes results/round2/grouped_summary.json and prints the table.
#
# usage: python -m round2.grouped_summary [--tags ctuk ctug ctug2]
import argparse
import json

import numpy as np

from sklearn.metrics import roc_auc_score

from round2.common import OUT, dump, frames, tie_threshold, reject_weight
from round2.budget_rates import rates
from round2.fixed_controls import CONTROLS
from round2.resample_summary import table1
from cbm.evaluate import mahalanobis_scores

MODELS = ["MLPBaseline", "JointCBM_g0", "SequentialCBM", "HybridCBM", "PostHocCBM", "NeSy", "NeSy_a0.1", "RuleOnly",
          "DT", "RF"]
N_BIG = 100


def ms(x):
    x = np.asarray(x, float)
    return [float(x.mean()), float(x.std())]


def learned(tag):
    osa = json.loads((OUT / f"openset_all_{tag}.json").read_text())["models"]
    br = json.loads((OUT / "budget_rates.json").read_text())[tag]
    t1 = table1(tag)
    tt = json.loads((OUT / "table1_tie.json").read_text()).get(tag, {})
    out = {}
    for m in MODELS:
        if m not in osa:
            continue
        rows = osa[m]["rows"]
        seeds = [r["seed"] for r in rows]
        o = {"F1": ms([r["w_f1"] for r in rows]),
             "AUROC": ms([t1[m][s][0] for s in seeds]) if m in t1 else None,
             "TPR5": ms([r["tpr5_tie"] for r in tt[m]["rows"]]) if m in tt else None,
             "eqfam_auroc": ms([r["eqfam_auroc"] for r in rows])}
        for b in ("5pct", "1pct"):
            for k in ("known_rej", "benign_rej", "attack_rej", "pooled_recall", "eqfam_recall"):
                o[f"{k}_{b}"] = br[m][b][k]
        big = [f for f, v in rows[0]["families"].items() if v["n"] >= N_BIG]
        for key, fk in (("eqfam_auroc_n100", "auroc"), ("eqfam_recall_n100_5pct", "recall"),
                        ("eqfam_recall_n100_1pct", "recall_1pct")):
            o[key] = ms([np.mean([r["families"][f][fk] for f in big]) for r in rows])
        out[m] = o
    return out


def controls(tag):
    fc = json.loads((OUT / "fixed_controls.json").read_text())[tag]
    fr, classes, _ = frames(tag)
    benign = next(i for i, c in enumerate(classes) if "enign" in c)
    y, fam = fr["test_known"].y.values, fr["unknown"].label_id.values
    out = {}
    for name, fn in CONTROLS.items():
        tr = fn(tag, fr["train"])
        sv, sk, su = (mahalanobis_scores(tr, fn(tag, fr[k]), train_labels=fr["train"].y.values)
                      for k in ("val", "test_known", "unknown"))
        o = {"F1": [fc[name]["closed_set"]["w_f1"], 0.0], "AUROC": [fc[name]["auroc"], 0.0],
             "TPR5": [fc[name]["tpr5_tie"], 0.0], "eqfam_auroc": [fc[name]["openset"]["eqfam_auroc"], 0.0]}
        for b, t in (("5pct", 0.05), ("1pct", 0.01)):
            for k, v in rates(sv, sk, su, y, benign, fam, t).items():
                o[f"{k}_{b}"] = [v, 0.0]
        big = [f for f in np.unique(fam) if (fam == f).sum() >= N_BIG]
        o["eqfam_auroc_n100"] = [float(np.mean([roc_auc_score(np.r_[np.zeros(len(sk)), np.ones((fam == f).sum())],
                                                              np.r_[sk, su[fam == f]]) for f in big])), 0.0]
        for b, t in (("5pct", 0.05), ("1pct", 0.01)):
            tau, q = tie_threshold(sv, t)
            w = reject_weight(su, tau, q)
            o[f"eqfam_recall_n100_{b}"] = [float(np.mean([w[fam == f].mean() for f in big])), 0.0]
        out[name] = o
    return out


def fmt(v, pct=False, d=3):
    if v is None:
        return "--"
    m, s = v
    if pct:
        return f"{100 * m:.1f}"
    return f"{m:.{d}f}" + (f"±{s:.{d}f}" if s > 0 else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", default=["ctuk", "ctug", "ctug2"])
    args = ap.parse_args()
    res = {}
    for tag in args.tags:
        res[tag] = {**learned(tag), **controls(tag)}
    dump("grouped_summary.json", res)
    cols = [("F1", "F1", False), ("AUROC", "AUROC", False), ("TPR5", "TPR5", False),
            ("eqfam_auroc", "eqAUC", False),
            ("known_rej_5pct", "rej5", True), ("benign_rej_5pct", "ben5", True), ("attack_rej_5pct", "atk5", True),
            ("pooled_recall_5pct", "pool5", False), ("eqfam_recall_5pct", "eq5", False),
            ("known_rej_1pct", "rej1", True), ("benign_rej_1pct", "ben1", True),
            ("pooled_recall_1pct", "pool1", False), ("eqfam_recall_1pct", "eq1", False),
            ("eqfam_auroc_n100", "eqAUC100", False), ("eqfam_recall_n100_5pct", "eq5_100", False),
            ("eqfam_recall_n100_1pct", "eq1_100", False)]
    for tag, d in res.items():
        print(f"\n== {tag}")
        print(f"{'model':16s} " + " ".join(f"{h:>13s}" if k in ("F1", "AUROC", "TPR5", "eqfam_auroc", "eqfam_auroc_n100") else f"{h:>6s}"
                                           for k, h, _ in cols))
        for m, o in d.items():
            cells = []
            for k, h, p in cols:
                v = o.get(k)
                if k in ("F1", "AUROC", "TPR5", "eqfam_auroc", "eqfam_auroc_n100"):
                    cells.append(f"{fmt(v):>13s}")
                else:
                    cells.append(f"{fmt(v, p, 2):>6s}")
            print(f"{m:16s} " + " ".join(cells))
        for a, b in (("NeSy", "MLPBaseline"), ("FixedRules", "NeSy"), ("FixedRules", "MLPBaseline")):
            if a in d and b in d:
                print(f"  {a} - {b}: AUROC {d[a]['AUROC'][0] - d[b]['AUROC'][0]:+.3f}, "
                      f"TPR5 {d[a]['TPR5'][0] - d[b]['TPR5'][0]:+.3f}, "
                      f"eq recall 5% {d[a]['eqfam_recall_5pct'][0] - d[b]['eqfam_recall_5pct'][0]:+.2f}, "
                      f"eqAUROC all {d[a]['eqfam_auroc'][0] - d[b]['eqfam_auroc'][0]:+.3f}, "
                      f"eqAUROC n>=100 {d[a]['eqfam_auroc_n100'][0] - d[b]['eqfam_auroc_n100'][0]:+.3f}, "
                      f"eq recall n>=100 5% {d[a]['eqfam_recall_n100_5pct'][0] - d[b]['eqfam_recall_n100_5pct'][0]:+.2f}")


if __name__ == "__main__":
    main()
