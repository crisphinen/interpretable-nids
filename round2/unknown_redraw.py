#!/usr/bin/env python3
# Round-2 analysis F2 (reviewer 1 comment 7, "fixed unknown draws"): variation from the draw of unknown
# evaluation flows, with the trained models, known flows and Mahalanobis fit held fixed.
# Two protocols, each with the paper's draw (draw 0) and nine new draws:
#   open-set  (cbm/run_openset.py frames) at most 3,000 flows per held-out family, 5,000 known test flows;
#             draw 0 is the paper's draw and must reproduce results/round2/openset_all_{ds}.json exactly
#   Table I   (cbm/evaluate.load_test_data) CTU: 10,000 unknown flows drawn at random from all families
#             (pandas sample, random_state 42, then 1..9); CIC: at most 2,000 per family (rng 42, then 1..9);
#             all known test flows; AUROC and TPR at 5% FPR (threshold: 95th percentile of known scores)
# Every draw uses the open-set Mahalanobis fit (the 20,000-flow training subsample of run_openset.py).
# Table I fitted on a subsample drawn from the global NumPy state, so draw 0 of the Table I protocol
# is close to, not identical with, the stored Table I values; the printed gap shows how close.
# The union of all draws is scored once per model and seed; each unknown flow's AUROC contribution is its
# win share against the known scores (ties 1/2), so any draw's AUROC is a mean over its flows (exact).
# Post-hoc CBM's concept probes stop at their iteration cap, so their solution depends on the BLAS thread
# count (CTU seed 0 eqfam AUROC 0.686-0.740, CIC 0.667-0.669). The stored results reproduce with at most 4
# threads on CTU and with the default (all 20 cores) on CIC, so each corpus runs in its own process; the
# output file is updated per corpus.
# Open-set rates at tau are tie-aware (round2/common.py), as in round2/openset_all.py; draw 0 reproduces its
# tie-aware keys. t1_tpr5 keeps Table I's definition (s > 95th percentile of known scores); t1_tpr5_tie is its
# tie-aware version, to show how much ties move it.
# Writes results/round2/unknown_redraw.json.
#
# --draws 1 --out tpr_resamples.json on the resampled splits gives Table I's AUROC and TPR at 5% FPR per
# sample with the tie-aware TPR (used by round2/resample_summary.py; run with the resamples' thread settings).
# usage: OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -m round2.unknown_redraw --datasets ctuk --device cpu
#        python -m round2.unknown_redraw --datasets cicr --device cpu        (default threads)
import argparse
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

import cbm.run_openset as ro
from cbm.evaluate import mahalanobis_scores
from round2.common import OUT, dump, tie_threshold, reject_weight
from round2.openset_all import MODELS, adapter

CONTRASTS = [(m, "MLPBaseline") for m in MODELS if m != "MLPBaseline"] + [("NeSy", "JointCBM_g0")]


def frames(ds, D):
    """fixed frames (as run_openset.load_frames) and the unknown draws of both protocols"""
    v, d = ro.load_vocab(ds), ro.data_dir(ds)
    known_ids = v["known_ids"] if ro.is_ctu(ds) else [v["label_to_id"][c] for c in v["known_classes"]]
    remap = {o: i for i, o in enumerate(sorted(known_ids))}
    rng = np.random.default_rng(42)
    fr = {}
    for s in ("train", "val", "test_known"):
        df = pd.read_parquet(d / f"{s}.parquet")
        df = df[df.label_id.isin(known_ids)].reset_index(drop=True)
        if s == "test_known":
            fr["test_full"] = df.copy()
        if s == "train" and len(df) > ro.FIT_CAP:
            df = df.iloc[np.sort(rng.choice(len(df), ro.FIT_CAP, replace=False))].reset_index(drop=True)
        if s == "test_known" and len(df) > ro.N_KNOWN:
            df = df.iloc[np.sort(rng.choice(len(df), ro.N_KNOWN, replace=False))].reset_index(drop=True)
        fr[s] = df
    for k in ("train", "val", "test_known", "test_full"):
        fr[k]["y"] = fr[k].label_id.map(remap)
    ids = pq.read_table(d / "test_unknown.parquet", columns=["label_id"])["label_id"].to_numpy()
    fams = np.unique(ids)
    by_fam = {lid: np.where(ids == lid)[0] for lid in fams}

    def capped(r, cap, order):
        return np.sort(np.concatenate([r.choice(by_fam[l], cap, replace=False) if len(by_fam[l]) > cap else by_fam[l]
                                       for l in order]))
    osd = [capped(rng, ro.UNK_CAP, fams)] + [capped(np.random.default_rng(u), ro.UNK_CAP, fams) for u in range(1, D)]
    if ro.is_ctu(ds):
        idx = pd.RangeIndex(len(ids))
        t1d = [np.sort(pd.Series(0, index=idx).sample(n=10000, random_state=u).index.to_numpy())
               for u in [42] + list(range(1, D))]
    else:
        order = pd.unique(ids)
        t1d = [capped(np.random.default_rng(u), 2000, order) for u in [42] + list(range(1, D))]
    union = np.unique(np.concatenate(osd + t1d))
    tab = pq.read_table(d / "test_unknown.parquet").take(union).to_pandas()
    pos = lambda sel: np.searchsorted(union, sel)
    return fr, tab, [pos(s) for s in osd], [pos(s) for s in t1d], fams


def win_share(known, unk):
    k = np.sort(known)
    return (np.searchsorted(k, unk, "left") + np.searchsorted(k, unk, "right")) / (2 * len(k))


def score_all(fr, U, ad):
    if "emb" in ad:
        Etr, ytr = ad["emb"](fr["train"]), fr["train"].y.values
        return {k: mahalanobis_scores(Etr, ad["emb"](x), train_labels=ytr)
                for k, x in (("val", fr["val"]), ("known", fr["test_known"]), ("full", fr["test_full"]), ("unk", U))}
    return {k: ad["score"](x) for k, x in (("val", fr["val"]), ("known", fr["test_known"]),
                                           ("full", fr["test_full"]), ("unk", U))}


def draw_metrics(sc, lab, osd, t1d):
    tau, q = tie_threshold(sc["val"])                       # tie-aware rejection threshold (round2/common.py)
    w5, wf = win_share(sc["known"], sc["unk"]), win_share(sc["full"], sc["unk"])
    thr = np.percentile(sc["full"], 95)                      # Table I's TPR at 5% FPR: s > 95th pct of known scores
    thr_t, q_t = tie_threshold(sc["full"])                   # ... and its tie-aware version
    rk = reject_weight(sc["known"], tau, q).sum()
    out = {"open": [], "t1": []}
    for sel in osd:
        l, w, r = lab[sel], w5[sel], reject_weight(sc["unk"][sel], tau, q)
        fam = {int(f): (float(w[l == f].mean()), float(r[l == f].mean())) for f in np.unique(l)}
        out["open"].append({"pooled_auroc": float(w.mean()), "eqfam_auroc": float(np.mean([a for a, _ in fam.values()])),
                            "pooled_recall": float(r.mean()), "eqfam_recall": float(np.mean([b for _, b in fam.values()])),
                            "unknown_precision": float(r.sum() / max(r.sum() + rk, 1)), "families": fam})
    for sel in t1d:
        out["t1"].append({"t1_auroc": float(wf[sel].mean()), "t1_tpr5": float((sc["unk"][sel] > thr).mean()),
                          "t1_tpr5_tie": float(reject_weight(sc["unk"][sel], thr_t, q_t).mean())})
    return out


def summarise(rows, metric, proto):
    """rows: [{seed, draws}] -> per-draw seed means, SD over draws, pooled within-draw SD over seeds"""
    M = np.array([[d[metric] for d in r[proto]] for r in rows])          # seeds x draws
    dm = M.mean(0)
    return {"mean": float(dm.mean()), "draw0": float(dm[0]), "per_draw": dm.tolist(),
            "sd_draw": float(dm.std(ddof=1)) if len(dm) > 1 else float("nan"), "sd_seed": float(np.sqrt(M.var(0, ddof=1).mean())) if len(M) > 1 else float("nan")}


def run(ds, D, device, models=MODELS):
    fr, U, osd, t1d, fams = frames(ds, D)
    lab = U.label_id.values
    print(f"[{ds}] scored union {len(U):,} unknown flows; open-set draws {[len(s) for s in osd][:3]}..., "
          f"Table I draws {[len(s) for s in t1d][:3]}...", flush=True)
    ref = json.loads((OUT / f"openset_all_{ds}.json").read_text())["models"]
    t1ref = {}
    from round2.resample_summary import table1
    t1ref = table1(ds)
    res = {"n_draws": D, "models": {}, "contrasts": {}}
    for name in models:
        rows = []
        for s in ([0] if name == "DT" else range(5)):
            ad = adapter(ds, name, s, device)
            if ad is None:
                break
            m = draw_metrics(score_all(fr, U, ad), lab, osd, t1d)
            r0, ref0 = m["open"][0], next(r for r in ref[name]["rows"] if r["seed"] == s)
            # RF: parallel tree averaging (n_jobs=-1) moves its scores by ~1e-16; 1 - max p has large blocks
            # of tied values, so its metrics at tau are not reproducible and its AUROC only to ~1e-4 (checked to 1e-3)
            for k in (("eqfam_auroc",) if name == "RF" else ("eqfam_auroc", "eqfam_recall", "pooled_recall",
                                                              "unknown_precision")):
                # rates must match exactly; AUROC is summed differently here (win shares) than by roc_auc_score
                tol = 1e-3 if name == "RF" else (1e-6 if k == "eqfam_auroc" else 1e-9)
                assert abs(r0[k] - ref0[k]) < tol, (ds, name, s, k, r0[k], ref0[k])   # tie-aware keys
            rows.append({"seed": s, **m, "t1_stored": t1ref[name][s]})
        if not rows:
            continue
        o = {k: summarise(rows, k, "open") for k in ("pooled_auroc", "eqfam_auroc", "pooled_recall", "eqfam_recall",
                                                       "unknown_precision")}
        o.update({k: summarise(rows, k, "t1") for k in ("t1_auroc", "t1_tpr5", "t1_tpr5_tie")})
        o["t1_stored"] = float(np.mean([r["t1_stored"][0] for r in rows]))
        o["t1_draw0_gap"] = float(np.max([abs(r["t1"][0]["t1_auroc"] - r["t1_stored"][0]) for r in rows]))
        o["rows"] = [{"seed": r["seed"], "open": [{k: v for k, v in d.items() if k != "families"} for d in r["open"]],
                      "t1": r["t1"]} for r in rows]
        res["models"][name] = o
        print(f"[{ds}] {name:14s} open-set draw 0 reproduced | "
              f"T1 AUROC {o['t1_auroc']['mean']:.3f} sd_draw {o['t1_auroc']['sd_draw']:.4f} sd_seed {o['t1_auroc']['sd_seed']:.4f} "
              f"(stored {o['t1_stored']:.3f}, max seed gap at draw 0 {o['t1_draw0_gap']:.4f}) | "
              f"TPR5 {o['t1_tpr5']['mean']:.3f} sd_draw {o['t1_tpr5']['sd_draw']:.4f} | "
              f"pooled AUROC {o['pooled_auroc']['mean']:.3f} sd_draw {o['pooled_auroc']['sd_draw']:.4f} | "
              f"eqfam AUROC {o['eqfam_auroc']['mean']:.3f} sd_draw {o['eqfam_auroc']['sd_draw']:.4f}", flush=True)
    for a, b in CONTRASTS:
        if a not in res["models"] or b not in res["models"]:
            continue
        o = {}
        for k in ("t1_auroc", "t1_tpr5", "pooled_auroc", "eqfam_auroc", "pooled_recall", "eqfam_recall"):
            d = np.array(res["models"][a][k]["per_draw"]) - np.array(res["models"][b][k]["per_draw"])
            o[k] = {"mean": float(d.mean()), "draw0": float(d[0]), "min": float(d.min()), "max": float(d.max()),
                    "sd_draw": float(d.std(ddof=1)) if len(d) > 1 else float("nan"), "same_sign": int(max((d > 0).sum(), (d < 0).sum())), "n": len(d)}
        res["contrasts"][f"{a} - {b}"] = o
        print(f"  {a + ' - ' + b:28s} " + " | ".join(
            f"{k} {x['mean']:+.3f} [{x['min']:+.3f},{x['max']:+.3f}] ({x['same_sign']}/{x['n']})"
            for k, x in o.items() if k in ("t1_auroc", "t1_tpr5", "pooled_auroc", "eqfam_auroc")), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["ctuk", "cicr"])
    ap.add_argument("--draws", type=int, default=10)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--out", default="unknown_redraw.json")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    f = OUT / args.out
    out = json.loads(f.read_text()) if f.exists() else {}   # one corpus per run (thread settings differ)
    for ds in args.datasets:
        out[ds] = run(ds, args.draws, torch.device(args.device), args.models)
        dump(args.out, out)


if __name__ == "__main__":
    main()
