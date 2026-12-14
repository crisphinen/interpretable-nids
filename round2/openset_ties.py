#!/usr/bin/env python3
# Round-2 check: how much do the open-set results at tau depend on how scores tied with tau are counted?
# The paper (cbm/run_openset.py, round2/openset_all.py) rejects s > tau. On CTU many flows share a score
# (duplicate feature vectors; NeSy and rule-only score a binary rule vector; RF's 1 - max p), so tau can sit
# on a block of tied flows. Each result is recomputed with the tie-aware threshold of round2/common.py
# (tied flows rejected with the probability that makes the validation flows hit exactly 5%) and set next to
# the paper's convention.
#   main splits (ctuk, cicr, ton): scores recomputed from the checkpoints; the paper's convention must
#     reproduce results/round2/openset_all_{ds}.json (RF: AUROC-level only, its tied scores move with the
#     parallel tree sum); macro-F1 under the tie-aware rule uses the expected confusion matrix
#   other splits with saved scores (resamples, period folds, ctuk_zv): from results/round2/scores/
# Writes results/round2/openset_ties.json (merged per dataset).
#
# usage: OMP_NUM_THREADS=4 python -m round2.openset_ties --main ctuk ton --device cpu
#        python -m round2.openset_ties --main cicr --device cpu          (default threads, see unknown_redraw.py)
#        python -m round2.openset_ties --saved
import argparse
import glob
import json
import re

import numpy as np
import torch
from sklearn.metrics import f1_score

from cbm.evaluate import mahalanobis_scores
from round2.common import OUT, ROOT, frames, known_df, dump, tie_threshold, reject_weight
from round2.openset_all import MODELS, adapter

PAPER_TABLE = ["MLPBaseline", "JointCBM_g0", "SequentialCBM", "HybridCBM", "NeSy"]
KEYS = ["known_rej", "eqfam_recall", "pooled_recall", "unknown_precision"]


def rates(val, known, unk, fam, tie):
    if tie:
        tau, q = tie_threshold(val)
        wk, wu = reject_weight(known, tau, q), reject_weight(unk, tau, q)
    else:
        tau, q = float(np.percentile(val, 95)), 0.0
        wk, wu = (known > tau).astype(float), (unk > tau).astype(float)
    return {"q": q, "known_rej": float(wk.mean()), "pooled_recall": float(wu.mean()),
            "eqfam_recall": float(np.mean([wu[fam == f].mean() for f in np.unique(fam)])),
            "unknown_precision": float(wu.sum() / max(wu.sum() + wk.sum(), 1e-12))}, wk, wu


def expected_macro_f1(y, pk, pu, wk, wu, nk):
    """macro-F1 over C+1 classes from the expected confusion matrix (rejected -> class nk)"""
    C = np.zeros((nk + 1, nk + 1))
    np.add.at(C, (y, pk), 1 - wk); np.add.at(C, (y, np.full_like(y, nk)), wk)
    np.add.at(C, (np.full_like(pu, nk), pu), 1 - wu); C[nk, nk] += wu.sum()
    tp = np.diag(C); p = tp / np.maximum(C.sum(0), 1e-12); r = tp / np.maximum(C.sum(1), 1e-12)
    return float(np.mean(np.where(p + r > 0, 2 * p * r / np.maximum(p + r, 1e-12), 0)))


def summarise(rows):
    return {conv: {k: float(np.mean([r[conv][k] for r in rows])) for k in rows[0][conv]} for conv in ("paper", "tie")}


def main_split(ds, device):
    fr, classes, _ = frames(ds)
    nk, fam = len(classes), fr["unknown"].label_id.values
    ref = json.loads((OUT / f"openset_all_{ds}.json").read_text())["models"]
    out = {}
    for name in MODELS:
        rows = []
        for s in ([0] if name == "DT" else range(5)):
            ad = adapter(ds, name, s, device)
            if ad is None:
                break
            if "emb" in ad:
                Etr = ad["emb"](fr["train"])
                sc = {k: mahalanobis_scores(Etr, ad["emb"](fr[k]), train_labels=fr["train"].y.values)
                      for k in ("val", "test_known", "unknown")}
            else:
                sc = {k: ad["score"](fr[k]) for k in ("val", "test_known", "unknown")}
            pk, pu = np.asarray(ad["pred"](fr["test_known"])), np.asarray(ad["pred"](fr["unknown"]))
            y = fr["test_known"].y.values
            row = {"seed": s}
            for conv, tie in (("paper", False), ("tie", True)):
                r, wk, wu = rates(sc["val"], sc["test_known"], sc["unknown"], fam, tie)
                r["macro_f1"] = expected_macro_f1(y, pk, pu, wk, wu, nk)
                row[conv] = r
            ref0 = next(r for r in ref[name]["rows"] if r["seed"] == s)
            rs = "_paper" if "known_rej_paper" in ref0 else ""
            if name != "RF":
                for k in ("known_rej", "eqfam_recall", "pooled_recall", "unknown_precision", "macro_f1"):
                    assert abs(row["paper"][k] - ref0[k + rs]) < 1e-9, (ds, name, s, k, row["paper"][k], ref0[k + rs])
            rows.append(row)
        if rows:
            out[name] = {"rows": rows, **summarise(rows)}
            show(ds, name, out[name])
    return out


def saved_splits():
    res = {}
    by = {}
    for f in sorted(glob.glob(str(ROOT / "results" / "round2" / "scores" / "*.npz"))):
        m = re.match(r".*/(.+?)_(" + "|".join(re.escape(x) for x in sorted(MODELS, key=len, reverse=True)) + r")_s(\d)\.npz", f)
        by.setdefault((m.group(1), m.group(2)), []).append((int(m.group(3)), f))
    for (tag, name), files in sorted(by.items()):
        ref = json.loads((OUT / f"openset_all_{tag}.json").read_text())["models"][name]["rows"]
        rows = []
        for s, f in sorted(files):
            z = np.load(f)
            row = {"seed": s, "paper": rates(z["val"], z["known"], z["unknown"], z["family"], False)[0],
                   "tie": rates(z["val"], z["known"], z["unknown"], z["family"], True)[0]}
            ref0 = next(r for r in ref if r["seed"] == s)
            rs = "_paper" if "known_rej_paper" in ref0 else ""
            if name != "RF":
                for k in KEYS:
                    assert abs(row["paper"][k] - ref0[k + rs]) < 1e-9, (tag, name, s, k, row["paper"][k], ref0[k + rs])
            rows.append(row)
        res.setdefault(tag, {})[name] = {"rows": rows, **summarise(rows)}
    for tag, models in res.items():
        for name, o in models.items():
            show(tag, name, o)
    return res


def show(tag, name, o):
    p, t = o["paper"], o["tie"]
    flag = "  <==" if max(abs(p[k] - t[k]) for k in ("known_rej", "eqfam_recall", "pooled_recall")) > 0.01 else ""
    print(f"[{tag}] {name:14s} known rej {100 * p['known_rej']:5.1f} -> {100 * t['known_rej']:5.1f}% | "
          f"recall pooled {p['pooled_recall']:.3f} -> {t['pooled_recall']:.3f}, eq-fam {p['eqfam_recall']:.3f} -> "
          f"{t['eqfam_recall']:.3f}" + (f" | macro-F1 {p['macro_f1']:.3f} -> {t['macro_f1']:.3f}" if "macro_f1" in p else "")
          + f" | q {t['q']:.2f}{flag}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", nargs="*", default=[])
    ap.add_argument("--saved", action="store_true")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    f = OUT / "openset_ties.json"
    out = json.loads(f.read_text()) if f.exists() else {}
    for ds in args.main:
        out[ds] = main_split(ds, torch.device(args.device))
        dump("openset_ties.json", out)
    if args.saved:
        out.update(saved_splits())
        dump("openset_ties.json", out)


if __name__ == "__main__":
    main()
