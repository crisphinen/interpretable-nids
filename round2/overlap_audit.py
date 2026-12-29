#!/usr/bin/env python3
# Vector overlap between splits on the final model inputs.
# A duplicate is an identical model-input vector (vocab feature_cols; the NeSy-NIDS list is checked as well).
# CIC and TON inputs are standardised column by column, which leaves equality unchanged, so stored values are
# compared. Exact equality is the definition; the four-decimal rounding of cbm/run_split_overlap.py is
# reported beside it for reconciliation with the earlier figures (CTU 84%, TON 88%).
# Per split:
#   known test flows with a same-class training duplicate (mean over classes, as the paper's 84%, and pooled)
#   known test flows whose vector occurs in training only under another class
#   known test flows whose vector occurs in training under any class
#   every held-out unknown flow (no subsampling) whose vector occurs among the known training flows, per family
# Writes results/round2/overlap_audit.json.
#
# usage: python -m round2.overlap_audit [--datasets ctuk cicr ton ctug ctug2]
#        python -m round2.overlap_audit --datasets ctup_jul18 ctup_sep18 ctup_dec18 ctud_h198 ctud_h111 \
#            ctud_h108 tond_a30 tond_a31 --out overlap_audit_groups.json     (period and source-IP splits)
import argparse

import numpy as np
import pandas as pd

from dsets import data_dir, load_vocab
from round2.common import dump, known_df, known_ids


def keys(df, cols, decimals=None):
    X = df[cols].astype(np.float64)
    if decimals is not None:
        X = X.round(decimals)
    return pd.util.hash_pandas_object(X, index=False).values


def known(tr, te, cols, decimals=None):
    ktr, kte = keys(tr, cols, decimals), keys(te, cols, decimals)
    pairs = pd.DataFrame({"k": ktr, "y": tr.y.values}).drop_duplicates()
    same = set(zip(pairs.k, pairs.y))
    anyk = set(pairs.k)
    s = np.array([(k, y) in same for k, y in zip(kte, te.y.values)])
    a = np.array([k in anyk for k in kte])
    per = {int(c): float(s[te.y.values == c].mean()) for c in np.unique(te.y.values)}
    return {"same_class_mean_over_classes": float(np.mean(list(per.values()))), "same_class_pooled": float(s.mean()),
            "other_class_only": float((a & ~s).mean()), "any_class": float(a.mean()), "per_class": per}


def run(ds):
    v = load_vocab(ds)
    i2l = {int(i): l for l, i in v["label_to_id"].items()}
    names = [i2l[i] for i in sorted(known_ids(ds))]      # y indexes the sorted known label ids (known_df)
    tr, te = known_df(ds, "train"), known_df(ds, "test_known")
    u = pd.read_parquet(data_dir(ds) / "test_unknown.parquet")
    out = {"n_train": len(tr), "n_test_known": len(te), "n_unknown": len(u)}
    for tag, cols in (("model_inputs", v["feature_cols"]), ("nesy_inputs", v.get("nesy_feature_cols", v["feature_cols"]))):
        o = {"n_columns": len(cols), "exact": known(tr, te, cols), "rounded4": known(tr, te, cols, 4)}
        o["exact"]["per_class"] = {names[c]: x for c, x in o["exact"]["per_class"].items()}
        o["rounded4"]["per_class"] = {names[c]: x for c, x in o["rounded4"]["per_class"].items()}
        ktr = set(keys(tr, cols))
        hit = np.array([k in ktr for k in keys(u, cols)])
        fam = u.label_id.values
        o["unknown_in_known_train"] = {"all": float(hit.mean()),
                                       "equal_family": float(np.mean([hit[fam == f].mean() for f in np.unique(fam)])),
                                       "per_family": {i2l[int(f)]: {"n": int((fam == f).sum()), "share": float(hit[fam == f].mean())}
                                                      for f in np.unique(fam)}}
        out[tag] = o
    m = out["model_inputs"]
    print(f"[{ds}] test same-class train duplicate: exact {m['exact']['same_class_mean_over_classes']:.3f} "
          f"(4 dp {m['rounded4']['same_class_mean_over_classes']:.3f}); other class only {m['exact']['other_class_only']:.3f}; "
          f"unknown in known train {m['unknown_in_known_train']['all']:.3f} "
          f"(equal-family {m['unknown_in_known_train']['equal_family']:.3f}) | per family "
          + ", ".join(f"{k} {x['share']:.2f} (n={x['n']})" for k, x in m["unknown_in_known_train"]["per_family"].items()),
          flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["ctuk", "cicr", "ton", "ctug", "ctug2"])
    ap.add_argument("--out", default="overlap_audit.json", help="file name under results/round2/")
    args = ap.parse_args()
    dump(args.out, {ds: run(ds) for ds in args.datasets})


if __name__ == "__main__":
    main()
