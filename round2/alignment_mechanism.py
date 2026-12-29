#!/usr/bin/env python3
# Direct test of why stronger concept alignment does not
# consistently improve unknown-attack detection.
# Hypothesis: alignment pulls flows towards the declared concept patterns; unknown flows
# whose declared pattern is common in known traffic then land closer to a known class and are rejected
# less often, while unknown flows on rare patterns are pushed further away. Predictions, as the concept
# supervision weight lambda rises (JointCBM, lambda in {0.1, 0.5, 1.0} x gamma in {0, 0.5, 1.0}, 5 seeds,
# checkpoints of cbm/run_lambda_grid.py; lambda=0.5 is Table III):
#   P1  predicted concepts of unknown flows match their declared pattern more often (pattern agreement)
#   P2  recall at tau (tie-aware, validation threshold) on common-pattern unknown flows falls, or rises
#       less, than recall on rare-pattern unknown flows; the same for per-group AUROC against known test
#   P3  across unknown families, the AUROC change from lambda 0.1 to 1.0 falls as the family's share of
#       common-pattern flows rises (Spearman; CIC-IoT-2023 has 29 families, CTU-IoT-23 nine)
# Common pattern: the declared binary concept pattern holds >= 1% of known training flows
# (round2/concept_fidelity.py seen_patterns). Frames, scorer and threshold as round2/openset_all.py.
# Runs whose known-class F1 collapses (more than 0.05 below the best run of the corpus; two CTU runs at
# lambda 1.0) are reported and excluded from the averages; including them is also reported.
# AUROC: pooled over the unknown draw (as Table III and the lambda grid) and equal-family.
# P4 (per flow): among unknown flows on common patterns, is a flow whose predicted concept pattern equals
# its declared pattern rejected less often than one whose prediction differs?
# Writes results/round2/alignment_mechanism_{ds}.json.
#
# usage: python -m round2.alignment_mechanism --datasets ctuk cicr --device cuda:0
import argparse

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, f1_score

import cbm.run_openset as ro
from cbm.evaluate import mahalanobis_scores
from round2.common import (frames, known_df, concept_labels, codes, batched, tens, dump,
                           tie_threshold, reject_weight)

LAMBDAS, GAMMAS, SEEDS = [0.1, 0.5, 1.0], [0.0, 0.5, 1.0], range(5)
COLLAPSE_GAP = 0.05
gname = lambda g: "0" if g == 0 else str(g)


def model_name(la, g):
    return f"JointCBM_g{gname(g)}" if la == 0.5 else f"JointCBM_l{la}_g{gname(g)}"


def auroc(neg, pos):
    return float(roc_auc_score(np.r_[np.zeros(len(neg)), np.ones(len(pos))], np.r_[neg, pos]))


@torch.no_grad()
def run(ds, device):
    fr, classes, i2l = frames(ds)
    tr = known_df(ds, "train")
    ktr = codes(concept_labels(ds, tr))
    vals, cnts = np.unique(ktr, return_counts=True)
    common_set = vals[cnts / len(ktr) >= 0.01]
    Cu = concept_labels(ds, fr["unknown"])
    Ck = concept_labels(ds, fr["test_known"])
    common = np.isin(codes(Cu), common_set)
    fam = fr["unknown"].label_id.values
    fams = np.unique(fam)
    share = {int(f): float(common[fam == f].mean()) for f in fams}
    print(f"[{ds}] unknown flows on common patterns: {common.mean():.2f} ({len(common_set)} patterns)", flush=True)
    yk = fr["test_known"].y.values
    rows = []
    for la in LAMBDAS:
        for g in GAMMAS:
            name = model_name(la, g)
            for s in SEEDS:
                emb, logit, cols = ro.model_fns(ds, name, s, device)
                E = {k: batched(emb, tens(fr[k], cols, device)) for k in ("train", "val", "test_known", "unknown")}
                f1 = float(f1_score(yk, batched(logit, tens(fr["test_known"], cols, device)).argmax(1),
                                    average="weighted", zero_division=0))
                sc = {k: mahalanobis_scores(E["train"], E[k], train_labels=fr["train"].y.values)
                      for k in ("val", "test_known", "unknown")}
                tau, q = tie_threshold(sc["val"])
                wu = reject_weight(sc["unknown"], tau, q)
                hu, hk = E["unknown"] > 0.5, E["test_known"] > 0.5
                agree_u = (hu == Cu).all(1)
                ca, cd = common & agree_u, common & ~agree_u
                r = {"lambda": la, "gamma": g, "seed": s, "f1": f1,
                     # P1: per-concept accuracy and whole-pattern agreement with the declared labels
                     "concept_acc_known": float((hk == Ck).mean()), "concept_acc_unknown": float((hu == Cu).mean()),
                     "pattern_agree_known": float((hk == Ck).all(1).mean()),
                     "pattern_agree_unknown_common": float((hu == Cu).all(1)[common].mean()),
                     "pattern_agree_unknown_rare": float((hu == Cu).all(1)[~common].mean()),
                     # P2: recall at tau and AUROC for common- and rare-pattern unknown flows
                     "recall_all": float(wu.mean()), "recall_common": float(wu[common].mean()),
                     "recall_rare": float(wu[~common].mean()),
                     "auroc_common": auroc(sc["test_known"], sc["unknown"][common]),
                     "auroc_rare": auroc(sc["test_known"], sc["unknown"][~common]),
                     # distance of unknown flows relative to the known test flows (median ratio)
                     "dist_ratio_common": float(np.median(sc["unknown"][common]) / np.median(sc["test_known"])),
                     "dist_ratio_rare": float(np.median(sc["unknown"][~common]) / np.median(sc["test_known"])),
                     "auroc_pooled": auroc(sc["test_known"], sc["unknown"]),
                     # P4: rejection of common-pattern unknown flows by whether the predicted pattern matches
                     "share_common_agree": float(ca.sum() / max(common.sum(), 1)),
                     "recall_common_agree": float(wu[ca].mean()) if ca.sum() >= 20 else None,
                     "recall_common_disagree": float(wu[cd].mean()) if cd.sum() >= 20 else None,
                     "family_auroc": {int(f): auroc(sc["test_known"], sc["unknown"][fam == f]) for f in fams}}
                r["eqfam_auroc"] = float(np.mean(list(r["family_auroc"].values())))
                rows.append(r)
                print(f"[{ds}] l={la} g={g} s={s} F1={f1:.3f} pooled={r['auroc_pooled']:.3f} "
                      f"common agree {r['share_common_agree']:.2f}: recall agree/disagree "
                      f"{r['recall_common_agree']}/{r['recall_common_disagree']} "
                      f"acc_unk={r['concept_acc_unknown']:.3f} agree common/rare="
                      f"{r['pattern_agree_unknown_common']:.2f}/{r['pattern_agree_unknown_rare']:.2f} "
                      f"recall common/rare={r['recall_common']:.3f}/{r['recall_rare']:.3f} "
                      f"AUROC common/rare={r['auroc_common']:.3f}/{r['auroc_rare']:.3f} eqfam={r['eqfam_auroc']:.3f}",
                      flush=True)
    best = max(r["f1"] for r in rows)
    for r in rows:
        r["collapsed"] = r["f1"] < best - COLLAPSE_GAP
    keys = ["auroc_pooled", "share_common_agree", "f1", "concept_acc_known", "concept_acc_unknown", "pattern_agree_known", "pattern_agree_unknown_common",
            "pattern_agree_unknown_rare", "recall_all", "recall_common", "recall_rare", "auroc_common", "auroc_rare",
            "dist_ratio_common", "dist_ratio_rare", "eqfam_auroc"]

    def agg(sel):
        o = {k: [float(np.mean([r[k] for r in sel])), float(np.std([r[k] for r in sel]))] for k in keys} | {"n": len(sel)}
        both = [r for r in sel if r["recall_common_agree"] is not None and r["recall_common_disagree"] is not None]
        if both:
            dd = [r["recall_common_agree"] - r["recall_common_disagree"] for r in both]
            o["p4_recall_agree_minus_disagree"] = [float(np.mean(dd)), float(np.std(dd))]
            o["p4_share_runs_agree_lower"] = float(np.mean(np.array(dd) < 0))
            o["p4_n_runs"] = len(both)
        return o

    out = {"share_common": float(common.mean()), "n_common_patterns": int(len(common_set)),
           "family_share_common": {i2l[f]: v for f, v in share.items()}, "rows": rows, "by_lambda": {}, "by_cell": {}}
    for incl in ("excl_collapsed", "all_runs"):
        ok = [r for r in rows if incl == "all_runs" or not r["collapsed"]]
        out["by_lambda"][incl] = {str(la): agg([r for r in ok if r["lambda"] == la]) for la in LAMBDAS}
        out["by_cell"][incl] = {f"{la}_{g}": agg([r for r in ok if r["lambda"] == la and r["gamma"] == g])
                                for la in LAMBDAS for g in GAMMAS}
        # P2 paired: change from lambda 0.1 to 1.0 within (gamma, seed), common vs rare
        pairs = [(a, b) for a in ok if a["lambda"] == 0.1 for b in ok
                 if b["lambda"] == 1.0 and b["gamma"] == a["gamma"] and b["seed"] == a["seed"]]
        d = {k: [b[k] - a[k] for a, b in pairs] for k in ("recall_common", "recall_rare", "auroc_common", "auroc_rare",
                                                           "eqfam_auroc", "auroc_pooled", "concept_acc_unknown",
                                                           "share_common_agree")}
        diff_rec = [x - y for x, y in zip(d["recall_common"], d["recall_rare"])]
        diff_auc = [x - y for x, y in zip(d["auroc_common"], d["auroc_rare"])]
        # P3: per-family AUROC change (mean over paired runs) vs share of common-pattern flows
        dfam = {int(f): float(np.mean([b["family_auroc"][int(f)] - a["family_auroc"][int(f)] for a, b in pairs]))
                for f in fams}
        rho, p = spearmanr([share[f] for f in dfam], [dfam[f] for f in dfam])
        out[f"lambda_0.1_to_1.0_{incl}"] = {
            "n_pairs": len(pairs), **{f"delta_{k}": [float(np.mean(v)), float(np.std(v))] for k, v in d.items()},
            "delta_recall_common_minus_rare": [float(np.mean(diff_rec)), float(np.std(diff_rec))],
            "share_pairs_common_below_rare_recall": float(np.mean(np.array(diff_rec) < 0)),
            "delta_auroc_common_minus_rare": [float(np.mean(diff_auc)), float(np.std(diff_auc))],
            "share_pairs_common_below_rare_auroc": float(np.mean(np.array(diff_auc) < 0)),
            "family_delta_auroc": {i2l[f]: v for f, v in dfam.items()},
            "spearman_family_share_common_vs_delta_auroc": {"rho": float(rho), "p": float(p), "n": len(dfam)}}
        o = out[f"lambda_0.1_to_1.0_{incl}"]
        rng = np.random.default_rng(0)
        for k, v in (("recall", diff_rec), ("auroc", diff_auc)):
            bs = [np.mean(rng.choice(v, len(v))) for _ in range(10000)]
            o[f"delta_{k}_common_minus_rare_ci95"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        for k in ("auroc_pooled", "eqfam_auroc"):
            bs = [np.mean(rng.choice(d[k], len(d[k]))) for _ in range(10000)]
            o[f"delta_{k}_ci95"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
            o[f"share_pairs_{k}_falls"] = float(np.mean(np.array(d[k]) < 0))
        print(f"[{ds}] {incl}: lambda 0.1->1.0 ({len(pairs)} pairs): dAUROC pooled {o['delta_auroc_pooled'][0]:+.3f} "
              f"CI {o['delta_auroc_pooled_ci95']} eqfam {o['delta_eqfam_auroc'][0]:+.3f} CI {o['delta_eqfam_auroc_ci95']}; common-pattern agreement {o['delta_share_common_agree'][0]:+.3f}; "
              f"CI recall c-r {o['delta_recall_common_minus_rare_ci95']} AUROC c-r {o['delta_auroc_common_minus_rare_ci95']}; "
              f"recall common {o['delta_recall_common'][0]:+.3f} rare {o['delta_recall_rare'][0]:+.3f} "
              f"(common-rare {o['delta_recall_common_minus_rare'][0]:+.3f}, "
              f"{o['share_pairs_common_below_rare_recall']:.0%} of pairs <0); AUROC common "
              f"{o['delta_auroc_common'][0]:+.3f} rare {o['delta_auroc_rare'][0]:+.3f}; "
              f"({o['share_pairs_common_below_rare_auroc']:.0%} <0); family rho={rho:+.2f} p={p:.3f} n={len(dfam)}", flush=True)
        for la in LAMBDAS:
            b = out["by_lambda"][incl][str(la)]
            if "p4_recall_agree_minus_disagree" in b:
                print(f"[{ds}] {incl}: P4 lambda={la}: common-pattern unknowns, recall(agree) - recall(disagree) "
                      f"{b['p4_recall_agree_minus_disagree'][0]:+.3f} (lower in {b['p4_share_runs_agree_lower']:.0%} "
                      f"of {b['p4_n_runs']} runs); agreement share {b['share_common_agree'][0]:.2f}", flush=True)
    dump(f"alignment_mechanism_{ds}.json", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["ctuk", "cicr"])
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    for ds in args.datasets:
        run(ds, torch.device(args.device))


if __name__ == "__main__":
    main()
