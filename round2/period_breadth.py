#!/usr/bin/env python3
# Round-3 analysis H2 (reviewer 2 question 8): does training on more than one capture period transfer better?
# For each held-out CTU-IoT-23 period p, three training sets with the same number of flows per class
# (06_make_kfs_splits.py --split period --train-periods ... --class-n N; the documented 31-feature list, _o):
#   one period   either other period alone (two training sets)
#   both         both other periods, half of the flows from each
# The test flows of p, the validation threshold protocol and the unknown pool are those of the period folds.
# Models: MLP, JointCBM (gamma=0), SequentialCBM, HybridCBM, NeSy-NIDS (lambda_alpha=0), DT and RF; seeds 0-4.
# Per model: weighted F1 on p, known rejection at tau, equal-family AUROC and recall, and on dec18 the
# period's own unknown flows (AUROC and recall at tau). Contrast: both minus the mean of the two one-period
# sets, per seed; and both minus the better one-period set.
# Inputs: results/round2/openset_all_ctup_o_b_<p>_<t>.json (written here by round2/openset_all.run).
# Writes results/round2/period_breadth.json.
#
# usage: python -m round2.period_breadth --device cpu [--skip-score]
import argparse
import json

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from cbm.evaluate import mahalanobis_scores
from dsets import data_dir
from round2.common import OUT, frames, dump, tie_threshold, reject_weight
from round2.openset_all import run as openset_run, adapter

PB = {"jul18": ("sep18", "dec18"), "sep18": ("jul18", "dec18"), "dec18": ("jul18", "sep18")}
MODELS = ["MLPBaseline", "JointCBM_g0", "SequentialCBM", "HybridCBM", "NeSy", "DT", "RF"]
KEYS = ["w_f1", "known_rej", "eqfam_auroc", "eqfam_recall"]


@torch.no_grad()
def period_unknown(ds, device):
    """AUROC and recall at tau of the held-out period's own unknown flows (dec18 only has >= 100)"""
    pu = pd.read_parquet(data_dir(ds) / "test_unknown_period.parquet")
    if len(pu) < 100:
        return None
    fr, _, _ = frames(ds)
    out = {}
    for name in MODELS:
        rows = []
        for s in ([0] if name == "DT" else range(5)):
            ad = adapter(ds, name, s, device)
            if "emb" in ad:
                Etr = ad["emb"](fr["train"])
                sc = {k: mahalanobis_scores(Etr, ad["emb"](d), train_labels=fr["train"].y.values)
                      for k, d in (("val", fr["val"]), ("known", fr["test_known"]), ("punk", pu))}
            else:
                sc = {k: ad["score"](d) for k, d in (("val", fr["val"]), ("known", fr["test_known"]), ("punk", pu))}
            tau, q = tie_threshold(sc["val"])
            rows.append({"seed": s, "period_auroc": float(roc_auc_score(
                np.r_[np.zeros(len(sc["known"])), np.ones(len(sc["punk"]))], np.r_[sc["known"], sc["punk"]])),
                "period_recall": float(reject_weight(sc["punk"], tau, q).mean())})
        out[name] = rows
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--skip-score", action="store_true")
    args = ap.parse_args()
    device = torch.device(args.device)
    torch.set_grad_enabled(False)
    res = {}
    for p, qs in PB.items():
        sets = {}
        for t in (*qs, "both"):
            ds = f"ctup_o_b_{p}_{t}"
            if not args.skip_score:
                openset_run(ds, device, MODELS)
            m = json.loads((OUT / f"openset_all_{ds}.json").read_text())["models"]
            sets[t] = {name: {k: [r[k] for r in m[name]["rows"]] for k in KEYS} for name in MODELS if name in m}
            pu = period_unknown(ds, device)
            if pu:
                for name, rows in pu.items():
                    for k in ("period_auroc", "period_recall"):
                        sets[t][name][k] = [r[k] for r in rows]
        fold = {"sets": sets, "contrast": {}}
        for name in MODELS:
            keys = [k for k in sets["both"][name]]
            c = {}
            for k in keys:
                b = np.array(sets["both"][name][k]); a1 = np.array(sets[qs[0]][name][k]); a2 = np.array(sets[qs[1]][name][k])
                d_mean = b - (a1 + a2) / 2
                better = a1 if (a1.mean() > a2.mean()) == (k != "known_rej") else a2
                c[k] = {"both": float(b.mean()), qs[0]: float(a1.mean()), qs[1]: float(a2.mean()),
                        "both_minus_mean_single": float(d_mean.mean()), "sd": float(d_mean.std()),
                        "both_minus_better_single": float((b - better).mean())}
            fold["contrast"][name] = c
            print(f"[{p}] {name:14s} " + " | ".join(
                f"{k} {c[k][qs[0]]:.3f}/{c[k][qs[1]]:.3f} -> both {c[k]['both']:.3f} "
                f"(vs mean {c[k]['both_minus_mean_single']:+.3f}, vs better {c[k]['both_minus_better_single']:+.3f})"
                for k in keys), flush=True)
        res[p] = fold
    dump("period_breadth.json", res)


if __name__ == "__main__":
    main()
