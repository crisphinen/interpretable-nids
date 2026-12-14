#!/usr/bin/env python3
# Round-2 check: are the known-class errors shared by every accurate model caused by flows whose input
# feature vector is identical but whose labels differ?
#   optimum      group the known test flows by their exact feature vector; the majority class of each
#                group is the best any deterministic classifier on these features can do on this split
#                (accuracy and weighted F1 upper bound)
#   conflicting  share of test flows whose exact feature vector occurs with more than one class among the
#                training and test flows together, and the class pairs involved
#   errors       share of the MLP's and NeSy-NIDS's test errors that fall on conflicting vectors
# Feature vectors are the model inputs: the dataset's feature list (CBM/MLP/DT/RF) and, on CTU, the
# NeSy-NIDS list as well.
# Writes results/round2/label_conflicts_{ds}.json.
#
# usage: python -m round2.label_conflicts --datasets ctuk cicr ton
import argparse
from collections import Counter

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, accuracy_score

import cbm.run_openset as ro
from dsets import load_vocab, nesy_feature_cols
from round2.common import known_df, batched, tens, dump, ROOT


def group_keys(df, cols):
    return pd.util.hash_pandas_object(df[cols].round(9), index=False).values


def analyse(ds, cols, tag, classes, preds):
    tr, te = known_df(ds, "train"), known_df(ds, "test_known")
    ktr, kte = group_keys(tr, cols), group_keys(te, cols)
    yte = te.y.values
    # in-sample optimum on test
    g = pd.DataFrame({"k": kte, "y": yte})
    maj = g.groupby("k").y.agg(lambda s: s.value_counts().idxmax())
    opt = maj.loc[kte].values
    # classes per vector over train + test
    allk = np.r_[ktr, kte]; ally = np.r_[tr.y.values, yte]
    ncls = pd.DataFrame({"k": allk, "y": ally}).groupby("k").y.nunique()
    conf = ncls.loc[kte].values > 1
    pairs = Counter()
    cls_sets = pd.DataFrame({"k": allk, "y": ally}).groupby("k").y.agg(lambda s: tuple(sorted(set(s))))
    for k in np.unique(kte[conf]):
        pairs[" | ".join(classes[c] for c in cls_sets.loc[k])] += int((kte == k).sum())
    out = {"features": tag, "n_features": len(cols),
           "n_distinct_test_vectors": int(len(np.unique(kte))),
           "optimum_accuracy": float(accuracy_score(yte, opt)),
           "optimum_weighted_f1": float(f1_score(yte, opt, average="weighted", zero_division=0)),
           "share_test_conflicting": float(conf.mean()),
           "share_test_conflicting_by_class": {classes[c]: float(conf[yte == c].mean()) for c in range(len(classes))},
           "conflict_class_sets_test_flows": dict(pairs.most_common(10)), "models": {}}
    for name, p in preds.items():
        err = p != yte
        out["models"][name] = {"accuracy": float(1 - err.mean()), "n_errors": int(err.sum()),
                               "share_errors_on_conflicting": float(conf[err].mean()) if err.any() else None,
                               "error_rate_on_conflicting": float(err[conf].mean()) if conf.any() else None,
                               "error_rate_elsewhere": float(err[~conf].mean())}
    print(f"[{ds}/{tag}] {len(cols)} features: optimum acc={out['optimum_accuracy']:.4f} wF1={out['optimum_weighted_f1']:.4f}; "
          f"test flows on conflicting vectors {out['share_test_conflicting']:.3f} "
          f"{ {k: round(v, 3) for k, v in out['share_test_conflicting_by_class'].items()} }")
    for k, v in out["conflict_class_sets_test_flows"].items():
        print(f"    {v:6d} test flows on vectors labelled {k}")
    for name, m in out["models"].items():
        print(f"    {name:12s} acc={m['accuracy']:.4f} errors={m['n_errors']} on conflicting vectors "
              f"{m['share_errors_on_conflicting']:.3f}; error rate there {m['error_rate_on_conflicting']:.3f} "
              f"vs elsewhere {m['error_rate_elsewhere']:.4f}")
    return out


def predictions(ds, device):
    te = known_df(ds, "test_known")
    out = {}
    for name in ("MLPBaseline", "NeSy"):
        try:
            _, logit, cols = ro.model_fns(ds, name, 0, device)
        except FileNotFoundError:
            continue
        out[f"{name}_s0"] = batched(logit, tens(te, cols, device)).argmax(1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["ctuk", "cicr", "ton"])
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    for ds in args.datasets:
        v = load_vocab(ds)
        ids = sorted(v["known_ids"] if "known_ids" in v else [v["label_to_id"][c] for c in v["known_classes"]])
        i2l = ({int(k): l for k, l in v["id_to_label"].items()} if "id_to_label" in v
               else {i: l for l, i in v["label_to_id"].items()})
        classes = [i2l[i] for i in ids]
        preds = predictions(ds, torch.device(args.device))
        res = {"dataset": ds, "model_inputs": analyse(ds, v["feature_cols"], "feature_cols", classes, preds)}
        if nesy_feature_cols(ds) != v["feature_cols"]:
            res["nesy_inputs"] = analyse(ds, nesy_feature_cols(ds), "nesy_feature_cols", classes, preds)
        dump(f"label_conflicts_{ds}.json", res)


if __name__ == "__main__":
    main()
