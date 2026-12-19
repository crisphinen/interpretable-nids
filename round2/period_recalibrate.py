#!/usr/bin/env python3
# Round-2 analysis G2 (reviewer 2 question 8, reviewer 1 comment 5): does re-setting the rejection
# threshold on a little known traffic from the new collection period restore the operating point?
# Checkpoints of the capture-period folds ctup_<p> (round2/period_holdout.py): trained and validated on
# flows from outside the period. The original tau is the 95th percentile of known-validation scores from the training
# periods. The recalibrated tau' is the 95th percentile of scores on a calibration slice of the held-out
# period's known flows (labels not needed: only "no unknown attack in the slice" is assumed):
#   random  a random 2% / 10% of the period's known test flows (five draws; every class represented).
#           A time-ordered slice is not used: the period's known test flows are a class-balanced sample, so
#           their order is not the period's traffic stream (the earliest flows of jul18 and dec18 hold no DDoS).
# Thresholds are tie-aware (round2/common.py tie_threshold): many CTU flows share a score, and "> tau" vs
# ">= tau" changed the rejection rate after recalibration by up to 55 points; tied flows are rejected with
# the probability that makes the calibration flows hit exactly 5%, and all rates are expected values.
# Evaluated on the remaining known flows of the period (rejection rate, target 5%), the main unknown pool of
# the open-set frames (pooled and equal-family recall) and, on dec18, the period's own unknown flows.
# Scores and models as round2/openset_all.py (Mahalanobis on the model representation; RF 1 - max p, whose
# tied scores make its rejection rate coarse). Writes results/round2/period_recalibrate.json.
#
# usage: OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -m round2.period_recalibrate --device cpu
import argparse

import numpy as np
import pandas as pd
import torch

from cbm.evaluate import mahalanobis_scores
from dsets import data_dir
from round2.common import frames, known_df, dump, tie_threshold, reject_weight
from round2.openset_all import MODELS, adapter

PERIODS = ["jul18", "sep18", "dec18"]
FRACS = [0.02, 0.10]
N_RANDOM = 5
PREFIX = "ctup"     # --strict: ctup_s, the folds trained on the two other named periods only


def scores(ad, fr, parts):
    if "emb" in ad:
        Etr = ad["emb"](fr["train"])
        return {k: mahalanobis_scores(Etr, ad["emb"](d), train_labels=fr["train"].y.values) for k, d in parts.items()}
    return {k: ad["score"](d) for k, d in parts.items()}


def evaluate(sc, cal, keep, fam):
    tau, q = tie_threshold(cal)
    wk, wu = reject_weight(sc["known"][keep], tau, q), reject_weight(sc["unk"], tau, q)
    o = {"tau": tau, "q": q, "known_rej": float(wk.mean()), "pooled_recall": float(wu.mean()),
         "eqfam_recall": float(np.mean([wu[fam == f].mean() for f in np.unique(fam)]))}
    if "punk" in sc:
        o["period_recall"] = float(reject_weight(sc["punk"], tau, q).mean())
    return o


def run_fold(p, device):
    ds = f"{PREFIX}_{p}"
    fr, _, _ = frames(ds)
    te = known_df(ds, "test_known").reset_index(drop=True)
    parts = {"val": fr["val"], "known": te, "unk": fr["unknown"]}
    pu_f = data_dir(ds) / "test_unknown_period.parquet"
    if pu_f.exists():
        pu = pd.read_parquet(pu_f)
        if len(pu) >= 100:
            parts["punk"] = pu
    fam = fr["unknown"].label_id.values
    n = len(te)
    cal = {f"random_{f}": [np.random.default_rng(r).choice(n, int(round(f * n)), replace=False) for r in range(N_RANDOM)]
           for f in FRACS}
    out = {"n_known": n, "n_period_unknown": int(len(parts["punk"])) if "punk" in parts else 0, "models": {}}
    for name in MODELS:
        rows = []
        for s in ([0] if name == "DT" else range(5)):
            ad = adapter(ds, name, s, device)
            if ad is None:
                break
            sc = scores(ad, fr, parts)
            row = {"seed": s, "original": evaluate(sc, sc["val"], np.ones(n, bool), fam)}
            for key, draws in cal.items():
                ev = []
                for idx in draws:
                    keep = np.ones(n, bool); keep[idx] = False
                    ev.append(evaluate(sc, sc["known"][idx], keep, fam))
                row[key] = {m: float(np.mean([e[m] for e in ev])) for m in ev[0]}
            rows.append(row)
        if not rows:
            continue
        agg = {key: {m: float(np.mean([r[key][m] for r in rows])) for m in rows[0][key]}
               for key in rows[0] if key != "seed"}
        out["models"][name] = {"rows": rows, **agg}
        cell = lambda a: (f"rej {100 * a['known_rej']:5.1f}% rec {a['pooled_recall']:.2f}/{a['eqfam_recall']:.2f}"
                          + (f" per {a['period_recall']:.2f}" if "period_recall" in a else ""))
        print(f"[{ds}] {name:14s} orig {cell(agg['original'])} | rand10 {cell(agg['random_0.1'])} | "
              f"rand2 {cell(agg['random_0.02'])}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--strict", action="store_true", help="folds ctup_s_<p>; writes period_recalibrate_strict.json")
    args = ap.parse_args()
    global PREFIX
    PREFIX = "ctup_s" if args.strict else "ctup"
    torch.set_grad_enabled(False)
    out = {}
    for p in PERIODS:
        out[f"{PREFIX}_{p}"] = run_fold(p, torch.device(args.device))
    dump(f"period_recalibrate{'_strict' * args.strict}.json", out)


if __name__ == "__main__":
    main()
