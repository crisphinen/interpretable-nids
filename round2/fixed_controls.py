#!/usr/bin/env python3
# Two controls without learned representations:
#   DirectPredicates  the eight declared concepts computed from their definitions (cbm/concepts.py), a
#                     logistic-regression classifier on these binary values, and per-class Mahalanobis on them
#   FixedRules        the eight expert rule templates at their initial thresholds (nesy/model.py, hard
#                     conjunction as Eq. binarise), a logistic-regression classifier on the rule vector, and
#                     per-class Mahalanobis on it (the NeSy-NIDS rejection score without any training)
# Both are deterministic (no seeds). Each is scored exactly as the learned models:
#   Table III   F1/accuracy/macro precision on the full known test split; AUROC on the Table III subsets
#               (20,000 fit / 5,000 known / 5,000 unknown, nesy/run_shared_eval.subsets); TPR at exactly 5% FPR
#               (fit on the second 20,000 training flows, threshold over all known test flows, tie-aware;
#               round2/table1_tie.py)
#   Table V     the open-set decision at the tie-aware validation threshold on the deployed frames
#               (round2/openset_all.openset): known rejection, pooled and equal-family recall, equal-family AUROC
# Writes results/round2/fixed_controls.json.
#
# usage: python -m round2.fixed_controls --datasets ctuk cicr ton
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from cbm.concepts import concept_labels_for
from cbm.evaluate import mahalanobis_scores
from dsets import data_dir, is_ctu, nesy_feature_cols
from nesy.model import rules_for
from nesy.run_shared_eval import subsets
from round2.common import OUT, dump, frames, known_df, tie_threshold, reject_weight
from round2.openset_all import openset, closed_set


def fixed_rules(ds, df):
    X = df[nesy_feature_cols(ds)].values.astype(np.float64)
    out = []
    for t in rules_for(ds):
        a = np.ones(len(X), bool)
        for i, c, th in zip(t.feature_indices, t.condition_types, t.init_thresholds):
            a &= (X[:, i] > th) if c == "gt" else (X[:, i] < th)
        out.append(a)
    return np.stack(out, 1).astype(np.float64)


CONTROLS = {"DirectPredicates": lambda ds, df: concept_labels_for(ds, df).astype(np.float64),
            "FixedRules": fixed_rules}


def table3_frames(ds):
    """The Table III rows as DataFrames, in the order of nesy/run_shared_eval.rows."""
    d = data_dir(ds)
    tr, te = known_df(ds, "train"), known_df(ds, "test_known")
    if is_ctu(ds):
        u = pd.read_parquet(d / "test_unknown.parquet")
        if len(u) > 10000:
            u = u.sample(n=10000, random_state=42).reset_index(drop=True)
    else:
        ids = pd.read_parquet(d / "test_unknown.parquet", columns=["label_id"])
        rng = np.random.default_rng(42); parts = []
        for lid in ids["label_id"].unique():
            idx = np.where(ids["label_id"].values == lid)[0]
            parts.append(rng.choice(idx, 2000, replace=False) if len(idx) > 2000 else idx)
        u = pd.read_parquet(d / "test_unknown.parquet").iloc[np.sort(np.concatenate(parts))].reset_index(drop=True)
    return tr, te, u


def run(ds):
    tr, te, u = table3_frames(ds)
    it, ik, iu, it2 = subsets(len(tr), len(te), len(u))
    fr, classes, _ = frames(ds)
    out = {}
    for name, fn in CONTROLS.items():
        Vtr, Vte, Vu = fn(ds, tr), fn(ds, te), fn(ds, u)
        clf = LogisticRegression(max_iter=2000).fit(Vtr, tr.y.values)
        cs = closed_set(te.y.values, clf.predict(Vte), len(classes))
        sk = mahalanobis_scores(Vtr[it], Vte[ik], train_labels=tr.y.values[it])
        su = mahalanobis_scores(Vtr[it], Vu[iu], train_labels=tr.y.values[it])
        auroc = float(roc_auc_score(np.r_[np.zeros(len(sk)), np.ones(len(su))], np.r_[sk, su]))
        sk2 = mahalanobis_scores(Vtr[it2], Vte, train_labels=tr.y.values[it2])
        su2 = mahalanobis_scores(Vtr[it2], Vu, train_labels=tr.y.values[it2])
        tau, q = tie_threshold(sk2)
        tpr_tie = float(reject_weight(su2, tau, q).mean())
        tpr_strict = float((su2 > np.percentile(sk2, 95)).mean())
        ad = {"emb": lambda df, fn=fn: fn(ds, df), "pred": lambda df, fn=fn, clf=clf: clf.predict(fn(ds, df))}
        os_ = openset(fr, ad, len(classes))
        out[name] = {"closed_set": cs, "auroc": auroc, "tpr5_tie": tpr_tie, "tpr5_strict": tpr_strict,
                     "n_distinct_known_scores": int(len(np.unique(np.round(sk2, 9)))), "openset": os_}
        print(f"[{ds}] {name:16s} F1 {cs['w_f1']:.3f} acc {cs['accuracy']:.3f} P {cs['m_precision']:.3f} | "
              f"AUROC {auroc:.3f} TPR5 {tpr_tie:.3f} (strict {tpr_strict:.3f}) | at tau: rej {os_['known_rej']:.3f} "
              f"pooled {os_['pooled_recall']:.2f} eq {os_['eqfam_recall']:.2f} eqAUROC {os_['eqfam_auroc']:.3f} "
              f"OS-F1 {os_['macro_f1']:.3f}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["ctuk", "cicr", "ton"])
    args = ap.parse_args()
    f = OUT / "fixed_controls.json"
    for ds in args.datasets:
        res = json.loads(f.read_text()) if f.exists() else {}
        res[ds] = run(ds)
        dump("fixed_controls.json", res)


if __name__ == "__main__":
    main()
