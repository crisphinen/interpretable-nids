#!/usr/bin/env python3
# Round-2 analysis G (reviewer 1 comment 5): capture-period holdout on CTU-IoT-23.
# The merged CTU table has no capture name; each IoT-23 recording period is a contiguous block of
# timestamps with its own infected devices, and three periods hold all four known classes (jul18,
# sep18, dec18; 06_make_kfs_splits.py --split period). Each fold tests on one period's known flows and
# trains on all flows outside it, so no capture of the test period contributes training flows. These include
# recordings outside the three periods, for dec18 mostly from the same devices; --strict scores the folds
# ctup_s_<p>, trained on the two other periods only (06_make_kfs_splits.py --strict-periods).
#
# Per fold (ctup_<p>: features re-selected on the fold's training rows; ctup_o_<p>: the main split's
# 31-feature list), from results/round2/openset_all_<ds>.json (round2/run_resamples.sh post):
#   closed-set weighted and per-class F1, known rejection at tau (tau from validation flows of the
#   training periods), equal-family AUROC and recall against the main unknown pool.
# Added here:
#   period unknowns  the held-out period's own unknown-family flows (dec18: 6,805, mostly C&C),
#                    scored against its known test flows: AUROC and recall at tau, every model and seed
#   overlap          share of known test flows whose feature vector (model inputs, 4 decimals) also
#                    occurs among the same class's training flows, for the main split, the source-IP
#                    holdouts and the period folds
# Rates at tau are tie-aware (round2/common.py tie_threshold), as in round2/openset_all.py.
# Writes results/round2/period_holdout.json.
#
# usage: python -m round2.period_holdout --device cpu
import argparse
import json

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from cbm.evaluate import mahalanobis_scores
from dsets import data_dir, load_vocab
from round2.common import OUT, frames, known_df, dump, tie_threshold, reject_weight
from round2.openset_all import MODELS, adapter

PERIODS = ["jul18", "sep18", "dec18"]
MIN_PERIOD_UNKNOWN = 100


def overlap(ds):
    cols = load_vocab(ds)["feature_cols"]
    tr, te = known_df(ds, "train"), known_df(ds, "test_known")
    out = {}
    for y, g in te.groupby("y"):
        seen = set(map(tuple, tr.loc[tr.y == y, cols].round(4).values))
        v = list(map(tuple, g[cols].round(4).values))
        out[int(y)] = {"share_seen": float(np.mean([x in seen for x in v])), "distinct_test": len(set(v)), "n": len(v)}
    out["all"] = float(np.average([o["share_seen"] for o in out.values()], weights=[o["n"] for o in out.values()]))
    return out


def period_unknown(ds, device):
    pu = pd.read_parquet(data_dir(ds) / "test_unknown_period.parquet")
    if len(pu) < MIN_PERIOD_UNKNOWN:
        return {"n": len(pu)}
    fr, classes, i2l = frames(ds)
    fam = pu.label_id.values
    res = {"n": len(pu), "families": {i2l[int(l)]: int((fam == l).sum()) for l in np.unique(fam)}, "models": {}}
    for name in MODELS:
        rows = []
        for s in ([0] if name == "DT" else range(5)):
            ad = adapter(ds, name, s, device)
            if ad is None:
                break
            if "emb" in ad:
                Etr = ad["emb"](fr["train"])
                sc = {k: mahalanobis_scores(Etr, ad["emb"](d), train_labels=fr["train"].y.values)
                      for k, d in (("val", fr["val"]), ("known", fr["test_known"]), ("unk", pu))}
            else:
                sc = {k: ad["score"](d) for k, d in (("val", fr["val"]), ("known", fr["test_known"]), ("unk", pu))}
            tau, q = tie_threshold(sc["val"])   # tie-aware (round2/common.py)
            wu, wk = reject_weight(sc["unk"], tau, q), reject_weight(sc["known"], tau, q)
            r = {"seed": s, "auroc": float(roc_auc_score(np.r_[np.zeros(len(sc["known"])), np.ones(len(sc["unk"]))],
                                                         np.r_[sc["known"], sc["unk"]])),
                 "recall": float(wu.mean()), "known_rej": float(wk.mean())}
            for l in np.unique(fam):
                if (fam == l).sum() >= MIN_PERIOD_UNKNOWN:
                    r[f"recall_{i2l[int(l)]}"] = float(wu[fam == l].mean())
            rows.append(r)
        if rows:
            res["models"][name] = {"rows": rows, **{k: float(np.mean([r[k] for r in rows]))
                                                    for k in rows[0] if k != "seed"}}
            m = res["models"][name]
            print(f"[{ds}] period unknowns {name:14s} AUROC {m['auroc']:.3f}  recall@tau {m['recall']:.3f}  "
                  f"known rej {100 * m['known_rej']:.1f}%", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--strict", action="store_true", help="folds ctup_s_<p>, ctup_o_s_<p>; writes period_holdout_strict.json")
    args = ap.parse_args()
    st = "_s" if args.strict else ""
    device = torch.device(args.device)
    out = {"overlap": {}, "folds": {}}
    for ds in ["ctuk", "ctud_h108", "ctud_h111", "ctud_h198"] + [f"ctup{o}{st}_{p}" for o in ("", "_o") for p in PERIODS]:
        if not (data_dir(ds) / "vocab.json").exists():
            continue
        out["overlap"][ds] = overlap(ds)
        print(f"[{ds}] known test flows whose vector occurs in same-class training: {out['overlap'][ds]['all']:.3f}")
    for ds in [f"ctup{o}{st}_{p}" for o in ("", "_o") for p in PERIODS]:
        f = OUT / f"openset_all_{ds}.json"
        if not f.exists():
            print(f"  missing {f.name}"); continue
        d = json.loads(f.read_text())
        fold = {"classes": d["classes"], "models": {}}
        for m, o in d["models"].items():
            fold["models"][m] = {k: o[k] for k in ("w_f1", "m_f1", "known_rej", "eqfam_auroc", "eqfam_recall",
                                                   "pooled_recall", "macro_f1")}
            fold["models"][m]["f1_per_class"] = o["per_class"]["f1"]
        fold["period_unknown"] = period_unknown(ds, device)
        out["folds"][ds] = fold
    main_d = json.loads((OUT / "openset_all_ctuk.json").read_text())["models"]
    print(f"\n{'model':14s} {'main':>6s} " + " ".join(f"{p:>22s}" for p in PERIODS) + "   (wF1 | known rej at tau | eqfam AUROC)")
    for m in MODELS:
        if m not in main_d:
            continue
        cells = []
        for p in PERIODS:
            o = out["folds"].get(f"ctup{st}_{p}", {}).get("models", {}).get(m)
            cells.append(f"{o['w_f1'][0]:.3f} {100 * o['known_rej'][0]:5.1f}% {o['eqfam_auroc'][0]:.3f}" if o else "-")
        print(f"{m:14s} {main_d[m]['w_f1'][0]:6.3f} " + " ".join(f"{c:>22s}" for c in cells))
    dump(f"period_holdout{'_strict' * args.strict}.json", out)


if __name__ == "__main__":
    main()
