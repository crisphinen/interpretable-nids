#!/usr/bin/env python3
# Rejection by traffic type and a 1% budget at the open-set threshold.
# Table V reports known-class rejection at the tie-aware validation threshold for a 5% target. Known traffic
# contains benign flows and known attack classes, so 5% is not a benign false-alarm rate. For both targets
# (5% and 1% of known validation flows) this reports, on the deployed frames of round2/openset_all.py:
#   known_rej      share of known test flows rejected
#   benign_rej     share of benign known test flows rejected (the false-alarm rate on benign traffic)
#   attack_rej     share of known-attack test flows rejected
#   pooled_recall  recall over the evaluated unknown flows (at most 3,000 per family)
#   eqfam_recall   unknown recall averaged over families with equal weight
# Scores are read from results/round2/scores/{ds}_{model}_s{seed}.npz when present (openset_all --save-scores),
# otherwise recomputed with the same adapters and scorer; the 5% rates are checked against openset_all_{ds}.json.
# Writes results/round2/budget_rates.json.
#
# usage: python -m round2.budget_rates --datasets ctuk cicr ton --device cpu
import argparse
import json

import numpy as np
import torch

from cbm.evaluate import mahalanobis_scores
from round2.common import OUT, ROOT, dump, frames, tie_threshold, reject_weight
from round2.openset_all import adapter, MODELS

SCORES = ROOT / "results" / "round2" / "scores"


def scores(ds, name, s, fr, device):
    f = SCORES / f"{ds}_{name}_s{s}.npz"
    if f.exists():
        z = np.load(f)
        return z["val"], z["known"], z["unknown"], "saved"
    ad = adapter(ds, name, s, device)
    if ad is None:
        return None
    if "emb" in ad:
        Etr = ad["emb"](fr["train"])
        sc = [mahalanobis_scores(Etr, ad["emb"](fr[k]), train_labels=fr["train"].y.values)
              for k in ("val", "test_known", "unknown")]
    else:
        sc = [ad["score"](fr[k]) for k in ("val", "test_known", "unknown")]
    return (*[np.asarray(x, np.float64) for x in sc], "recomputed")


def rates(sv, sk, su, y, benign, fam, target):
    tau, q = tie_threshold(sv, target)
    wk, wu = reject_weight(sk, tau, q), reject_weight(su, tau, q)
    return {"known_rej": float(wk.mean()), "benign_rej": float(wk[y == benign].mean()),
            "attack_rej": float(wk[y != benign].mean()), "pooled_recall": float(wu.mean()),
            "eqfam_recall": float(np.mean([wu[fam == f].mean() for f in np.unique(fam)]))}


def run(ds, device, models):
    fr, classes, _ = frames(ds)
    benign = next(i for i, c in enumerate(classes) if "enign" in c or c.lower() == "normal")
    y, fam = fr["test_known"].y.values, fr["unknown"].label_id.values
    ref_f = OUT / f"openset_all_{ds}.json"
    ref = json.loads(ref_f.read_text())["models"] if ref_f.exists() else {}
    out = {}
    for name in models:
        rows = []
        for s in ([0] if name == "DT" else range(5)):
            r = scores(ds, name, s, fr, device)
            if r is None:
                break
            sv, sk, su, src = r
            row = {"seed": s, "source": src, "5pct": rates(sv, sk, su, y, benign, fam, 0.05),
                   "1pct": rates(sv, sk, su, y, benign, fam, 0.01)}
            old = next((x for x in ref.get(name, {}).get("rows", []) if x["seed"] == s), None)
            if old is not None:
                row["check_5pct_known_rej"] = abs(old["known_rej"] - row["5pct"]["known_rej"])
                row["check_5pct_eqfam_recall"] = abs(old["eqfam_recall"] - row["5pct"]["eqfam_recall"])
            rows.append(row)
        if not rows:
            continue
        agg = {b: {k: [float(np.mean([r[b][k] for r in rows])), float(np.std([r[b][k] for r in rows]))]
                   for k in rows[0][b]} for b in ("5pct", "1pct")}
        chk = max((r.get("check_5pct_known_rej", 0) for r in rows), default=0)
        out[name] = {"rows": rows, **agg, "max_check_diff": chk}
        a5, a1 = agg["5pct"], agg["1pct"]
        print(f"[{ds}] {name:14s} 5%: rej {100*a5['known_rej'][0]:.1f} benign {100*a5['benign_rej'][0]:.1f} "
              f"attack {100*a5['attack_rej'][0]:.1f} pooled {a5['pooled_recall'][0]:.2f} eq {a5['eqfam_recall'][0]:.2f} | "
              f"1%: rej {100*a1['known_rej'][0]:.1f} benign {100*a1['benign_rej'][0]:.1f} attack {100*a1['attack_rej'][0]:.1f} "
              f"pooled {a1['pooled_recall'][0]:.2f} eq {a1['eqfam_recall'][0]:.2f} | check {chk:.1e} ({rows[0]['source']})",
              flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["ctuk", "cicr", "ton"])
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    f = OUT / "budget_rates.json"
    for ds in args.datasets:
        res = json.loads(f.read_text()) if f.exists() else {}
        res[ds] = run(ds, torch.device(args.device), args.models)
        dump("budget_rates.json", res)


if __name__ == "__main__":
    main()
