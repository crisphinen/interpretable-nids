#!/usr/bin/env python3
# Round-2 analyses A and A' (reviewer 1 comment 2, reviewer 2 questions 2, 5, 6), plus the concept
# interventions of the CBM fidelity question.
#
# A  Completeness of the declared predicates. The 8 binary concept labels give at most 256 patterns.
#    lookup:   each training pattern predicts its majority training class (unseen patterns: the
#              overall majority class), scored on the full known test split.
#    optimum:  the majority class of each pattern computed on the test split itself, the highest
#              accuracy any function of the 8 predicates can reach on that split (an upper bound).
# I  Interventions on the CBM concept layer (known test split, five seeds per configuration), each
#    passed through the model's own classifier:
#    pred      the soft predicted concepts (normal inference)
#    hard      the predicted concepts thresholded at 0.5
#    correct   only the concepts whose thresholded prediction disagrees with the declared predicate
#              are set to the declared value; agreeing concepts keep their soft value
#    declared  every concept replaced by its declared value (the paper's replacement test)
#    single    one concept at a time replaced by its declared value (F1, share of predictions changed)
#    curve     k = 1..K concepts replaced in random order (20 orders), mean F1
# A' Unknown flows that the declared predicates cannot separate. For every held-out flow of the
#    deployed open-set frames: whether its predicate pattern occurs among known training flows.
#    Then recall at the deployed tau (tie-aware, round2/common.py) on held-out flows with a seen vs. an unseen pattern, per model,
#    and the same for NeSy-NIDS hard rule patterns.
# Writes results/round2/concept_fidelity_{ds}.json.
#
# usage: python -m round2.concept_fidelity --datasets ctuk cicr ton --device cuda:0
import argparse
import json

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import f1_score, accuracy_score

import cbm.run_openset as ro
from cbm.evaluate import rebuild_model, mahalanobis_scores
from dsets import load_vocab, is_ctu, nesy_feature_cols
from nesy.evaluate import load_model as load_nesy, K_EVAL
from round2.common import (OUT, concept_labels, known_df, frames, codes, batched, tens,
                           mean_std, dump, ROOT, tie_threshold, reject_weight)

CBM_RES = ROOT / "results" / "cbm"
NESY_RES = ROOT / "results" / "nesy"
INTERVENE = ["JointCBM_g0", "JointCBM_g0.1", "JointCBM_g0.5", "JointCBM_g1.0", "SequentialCBM", "HybridCBM"]
SEEN_MODELS = ["MLPBaseline", "JointCBM_g0", "SequentialCBM", "HybridCBM"]


def wf1(y, p): return float(f1_score(y, p, average="weighted", zero_division=0))
def mf1(y, p): return float(f1_score(y, p, average="macro", zero_division=0))


def completeness(ds):
    tr, te = known_df(ds, "train"), known_df(ds, "test_known")
    ktr, kte = codes(concept_labels(ds, tr)), codes(concept_labels(ds, te))
    ytr, yte = tr.y.values, te.y.values
    tab = pd.crosstab(ktr, ytr)
    maj = tab.idxmax(axis=1).to_dict()
    purity = (tab.max(axis=1) / tab.sum(axis=1)).to_dict()
    default = int(np.bincount(ytr).argmax())
    pred = np.array([maj.get(k, default) for k in kte])
    tabte = pd.crosstab(kte, yte)
    majte = tabte.idxmax(axis=1).to_dict()
    opt = np.array([majte[k] for k in kte])
    pur_te = np.array([purity.get(k, np.nan) for k in kte])
    fid = CBM_RES / f"fidelity_{ds}.json"
    out = {"n_patterns_train": int(len(maj)), "n_patterns_test": int(len(majte)),
           "test_share_unseen_pattern": float(np.mean([k not in maj for k in kte])),
           "test_share_pattern_purity_below_0.9": float(np.nanmean(pur_te < 0.9)),
           "lookup": {"weighted_f1": wf1(yte, pred), "macro_f1": mf1(yte, pred), "accuracy": float(accuracy_score(yte, pred))},
           "optimum": {"weighted_f1": wf1(yte, opt), "macro_f1": mf1(yte, opt), "accuracy": float(accuracy_score(yte, opt))},
           "f1_lr_paper": json.loads(fid.read_text())["f1_lr"] if fid.exists() else None}
    print(f"[{ds}] A: {out['n_patterns_train']} train patterns; lookup wF1={out['lookup']['weighted_f1']:.3f} "
          f"optimum wF1={out['optimum']['weighted_f1']:.3f} acc={out['optimum']['accuracy']:.3f}; "
          f"LR (paper) {out['f1_lr_paper']}; test flows in impure patterns (<0.9) "
          f"{out['test_share_pattern_purity_below_0.9']:.2f}")
    return out


def load_cbm(ds, name, seed, device):
    ck = torch.load(CBM_RES / "ms" / f"{ds}_{name}_s{seed}.pt", map_location=device, weights_only=False)
    base = "JointCBM" if name.startswith("JointCBM") else name
    m = rebuild_model(base, ck["n_features"], ck["n_classes"], ck["n_concepts"]).to(device)
    m.load_state_dict(ck["model_state_dict"]); m.eval()
    return m


@torch.no_grad()
def interventions(ds, device, n_orders=20):
    te = known_df(ds, "test_known")
    X = tens(te, load_vocab(ds)["feature_cols"], device)
    C = torch.tensor(concept_labels(ds, te), dtype=torch.float32, device=device)
    y = te.y.values
    K = C.shape[1]
    rng = np.random.default_rng(0)
    orders = [rng.permutation(K) for _ in range(n_orders)]
    out = {}
    for name in INTERVENE:
        rows = []
        for s in range(5):
            m = load_cbm(ds, name, s, device)
            emb = m.encoder(X)
            cp = torch.sigmoid(m.concept_heads(emb))
            head = (lambda c: m.classifier(torch.cat([c, emb], 1))) if name == "HybridCBM" else m.classifier
            P = lambda c: head(c).argmax(1).cpu().numpy()
            p0 = P(cp)
            hard = (cp > 0.5).float()
            agree = hard == C
            r = {"seed": s, "pred": wf1(y, p0), "hard": wf1(y, P(hard)),
                 "correct": wf1(y, P(torch.where(agree, cp, C))), "declared": wf1(y, P(C)),
                 "concept_acc": agree.float().mean(0).cpu().tolist(),
                 "share_flows_all_concepts_agree": float(agree.all(1).float().mean()),
                 "changed_correct": float((P(torch.where(agree, cp, C)) != p0).mean()),
                 "changed_declared": float((P(C) != p0).mean())}
            single_f1, single_chg = [], []
            for j in range(K):
                c = cp.clone(); c[:, j] = C[:, j]
                pj = P(c)
                single_f1.append(wf1(y, pj)); single_chg.append(float((pj != p0).mean()))
            r["single_f1"], r["single_changed"] = single_f1, single_chg
            curve = np.zeros(K + 1)
            curve[0] = r["pred"]
            for o in orders:
                c = cp.clone()
                for k, j in enumerate(o, 1):
                    c[:, j] = C[:, j]
                    curve[k] += wf1(y, P(c)) / n_orders
            r["curve"] = curve.tolist()
            rows.append(r)
        agg = {k: mean_std([r[k] for r in rows]) for k in
               ("pred", "hard", "correct", "declared", "share_flows_all_concepts_agree", "changed_correct", "changed_declared")}
        agg["single_f1"] = np.mean([r["single_f1"] for r in rows], 0).tolist()
        agg["single_changed"] = np.mean([r["single_changed"] for r in rows], 0).tolist()
        agg["concept_acc"] = np.mean([r["concept_acc"] for r in rows], 0).tolist()
        agg["curve"] = np.mean([r["curve"] for r in rows], 0).tolist()
        out[name] = {"rows": rows, **agg}
        print(f"[{ds}] I: {name:14s} pred={agg['pred'][0]:.3f} hard={agg['hard'][0]:.3f} "
              f"correct-wrong-only={agg['correct'][0]:.3f} declared={agg['declared'][0]:.3f} "
              f"(changed {agg['changed_declared'][0]:.2f}); all 8 concepts agree on "
              f"{agg['share_flows_all_concepts_agree'][0]:.2f} of flows")
    return out


def tau_scores(E, fr, key):
    return mahalanobis_scores(E["train"], E[key], train_labels=fr["train"].y.values)


@torch.no_grad()
def seen_patterns(ds, device):
    fr, classes, i2l = frames(ds)
    tr = known_df(ds, "train")
    ktr = codes(concept_labels(ds, tr))
    seen_set = np.unique(ktr)
    ku = codes(concept_labels(ds, fr["unknown"]))
    seen = np.isin(ku, seen_set)
    # common: the pattern holds at least 1% of known training flows
    vals, cnts = np.unique(ktr, return_counts=True)
    common_set = vals[cnts / len(ktr) >= 0.01]
    common = np.isin(ku, common_set)
    fam = fr["unknown"].label_id.values
    fams = np.unique(fam)
    per_fam = {i2l[int(f)]: {"n": int((fam == f).sum()), "share_seen": float(seen[fam == f].mean()),
                             "share_common": float(common[fam == f].mean())} for f in fams}
    out = {"pooled_share_seen": float(seen.mean()), "pooled_share_common": float(common.mean()),
           "n_common_patterns": int(len(common_set)),
           "eqfam_share_common": float(np.mean([common[fam == f].mean() for f in fams])),
           "eqfam_share_seen": float(np.mean([v["share_seen"] for v in per_fam.values()])),
           "known_test_share_seen": float(np.isin(codes(concept_labels(ds, fr["test_known"])), seen_set).mean()),
           "families": per_fam, "models": {}}
    print(f"[{ds}] A': held-out flows whose declared pattern occurs in known training: pooled "
          f"{out['pooled_share_seen']:.2f}, equal-family {out['eqfam_share_seen']:.2f}; in a common pattern "
          f"(>=1% of known training, {len(common_set)} patterns): pooled {out['pooled_share_common']:.2f}, "
          f"equal-family {out['eqfam_share_common']:.2f}")

    def recall_split(rej):
        fam_seen = [rej[(fam == f) & seen].mean() for f in fams if ((fam == f) & seen).sum() >= 10]
        fam_unseen = [rej[(fam == f) & ~seen].mean() for f in fams if ((fam == f) & ~seen).sum() >= 10]
        return {"recall_common": float(rej[common].mean()) if common.any() else None,
                "recall_rare": float(rej[~common].mean()) if (~common).any() else None,
                "recall_seen": float(rej[seen].mean()) if seen.any() else None,
                "recall_unseen": float(rej[~seen].mean()) if (~seen).any() else None,
                "eqfam_recall_seen": float(np.mean(fam_seen)) if fam_seen else None,
                "eqfam_recall_unseen": float(np.mean(fam_unseen)) if fam_unseen else None}

    models = SEEN_MODELS + (["NeSy"] if (NESY_RES / f"{ds}_nesy_s0.pt").exists() else [])
    for name in models:
        rows = []
        for s in range(5):
            emb, _, cols = ro.model_fns(ds, name, s, device)
            E = {k: batched(emb, tens(fr[k], cols, device)) for k in ("train", "val", "unknown")}
            tau, q = tie_threshold(tau_scores(E, fr, "val"))   # tie-aware: rej is each flow's rejection probability
            rej = reject_weight(tau_scores(E, fr, "unknown"), tau, q)
            row = {"seed": s, "recall_all": float(rej.mean()), **recall_split(rej)}
            if name == "NeSy":   # the model's own binary space: hard rule patterns
                m, _ = load_nesy(NESY_RES / f"{ds}_nesy_s{s}.pt", device)
                trn = tens(tr, nesy_feature_cols(ds), device)
                rtr = codes(batched(lambda X: m.rule_bank.get_rule_activations(X, K_EVAL), trn))
                ru = codes(E["unknown"])
                rseen = np.isin(ru, np.unique(rtr))
                row["rule_pattern_share_seen"] = float(rseen.mean())
                row["rule_recall_seen"] = float(rej[rseen].mean()) if rseen.any() else None
                row["rule_recall_unseen"] = float(rej[~rseen].mean()) if (~rseen).any() else None
            rows.append(row)
        keys = [k for k in rows[0] if k != "seed"]
        agg = {k: mean_std([r[k] for r in rows if r[k] is not None]) for k in keys
               if any(r[k] is not None for r in rows)}
        out["models"][name] = {"rows": rows, **agg}
        extra = (f"; own rule patterns seen {agg['rule_pattern_share_seen'][0]:.2f}, recall seen "
                 f"{agg['rule_recall_seen'][0]:.3f} / unseen {agg['rule_recall_unseen'][0]:.3f}") if name == "NeSy" else ""
        g = lambda k: f"{agg[k][0]:.3f}" if k in agg else "n/a"
        print(f"[{ds}] A': {name:14s} recall at tau: common pattern {g('recall_common')}, rare {g('recall_rare')}; "
              f"seen {g('recall_seen')}, unseen {g('recall_unseen')} (all {g('recall_all')}){extra}")
    # family-level association with the per-family recall at the tie-aware tau (round2/openset_all.py)
    osj = OUT / f"openset_all_{ds}.json"
    if osj.exists():
        pf = json.loads(osj.read_text())["models"]
        out["spearman_share_common_vs_family_recall"] = {}
        for name in ("JointCBM_g0", "SequentialCBM", "NeSy", "MLPBaseline"):
            if name in pf:
                names = [n for n in per_fam if n in pf[name]["per_family"]]
                rho, p = spearmanr([per_fam[n]["share_common"] for n in names],
                                   [pf[name]["per_family"][n]["recall"] for n in names])
                out["spearman_share_common_vs_family_recall"][name] = {"rho": float(rho), "p": float(p), "n_families": len(names)}
                print(f"[{ds}] A': families, share in common patterns vs {name} recall: Spearman {rho:+.2f} (p={p:.3f}, n={len(names)})")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["ctuk", "cicr", "ton"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--parts", nargs="+", default=["completeness", "interventions", "seen_patterns"])
    args = ap.parse_args()
    device = torch.device(args.device)
    for ds in args.datasets:
        f = OUT / f"concept_fidelity_{ds}.json"
        res = json.loads(f.read_text()) if f.exists() else {"dataset": ds}
        if "completeness" in args.parts:
            res["completeness"] = completeness(ds)
        if "interventions" in args.parts:
            res["interventions"] = interventions(ds, device)
        if "seen_patterns" in args.parts:
            res["seen_patterns"] = seen_patterns(ds, device)
        dump(f"concept_fidelity_{ds}.json", res)


if __name__ == "__main__":
    main()
