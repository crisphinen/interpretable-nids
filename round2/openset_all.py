#!/usr/bin/env python3
# Round-2 analyses D and E.
# D (reviewer 1 comment 4): the deployed open-set decision at tau for every Table I model, on the frames
#   and protocol of cbm/run_openset.py (tau = 95th percentile of known-validation scores). Added to the
#   paper's measures: unknown recall over all held-out flows (pooled), the precision of the "unknown"
#   output, and recall at the 99th-percentile threshold (1% known-validation rejection).
#   OOD score per model as in Table I: per-class Mahalanobis on the model's representation (CBM concepts,
#   NeSy hard rules, MLP embedding, Post-hoc probe outputs, DT raw features); RF uses 1 - max p.
# E (reviewer 2 question 3): accuracy, precision, recall and F1 (weighted and macro, and per class) on the
#   full known test split for every Table I model, five seeds (DT has one).
# Rates at tau use the tie-aware threshold of round2/common.py (CTU flows often share a score, so "> tau" and
#   ">= tau" can differ by several points); the paper's rule (s > tau) is kept in the keys ending in _paper.
# Check: under the paper's rule the five models of results/cbm/openset_{ds}.json and this split's earlier output
#   are reproduced exactly (RF excluded); weighted F1 equals Table I.
# Writes results/round2/openset_all_{ds}.json.
#
# --save-scores also writes the per-flow scores of every model and seed to results/round2/scores/ (for the
# family-level bootstrap of round2/resample_summary.py).
#
# usage: python -m round2.openset_all --datasets ctuk cicr ton --device cuda:1
#        python -m round2.openset_all --datasets ctuk_r3 --device cpu --save-scores
import argparse
import json

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_recall_fscore_support, roc_auc_score,
                             confusion_matrix)
from sklearn.tree import DecisionTreeClassifier

import cbm.run_openset as ro
from cbm.evaluate import mahalanobis_scores
from cbm.model import MLPBaseline
from cbm.train import EMBED_DIM
from dsets import load_vocab, nesy_feature_cols
from nesy.evaluate import load_model as load_nesy, K_EVAL
from round2.common import (ROOT, OUT, known_df, frames, concept_labels, batched, tens, mean_std, dump,
                           tie_threshold, reject_weight)

CBM_RES, NESY_RES = ROOT / "results" / "cbm", ROOT / "results" / "nesy"
MODELS = ["MLPBaseline", "JointCBM_g0", "JointCBM_g0.1", "JointCBM_g0.5", "JointCBM_g1.0", "SequentialCBM",
          "HybridCBM", "PostHocCBM", "NeSy", "NeSy_a0.1", "RuleOnly", "DT", "RF"]
_TRAIN = {}


def full_train(ds):
    if ds not in _TRAIN:
        _TRAIN[ds] = known_df(ds, "train")
    return _TRAIN[ds]


def torch_adapter(m_emb, m_logit, cols, device):
    T = lambda df: tens(df, cols, device)
    return {"emb": lambda df: batched(m_emb, T(df)), "pred": lambda df: batched(m_logit, T(df)).argmax(1)}


def adapter(ds, name, seed, device):
    """Representation for the Mahalanobis score ('emb') or a direct score ('score'), and class predictions."""
    if name in ("NeSy_a0.1", "RuleOnly"):
        path = NESY_RES / (f"{ds}_nesy_s{seed}_a0.1.pt" if name == "NeSy_a0.1" else f"{ds}_rule_only_s{seed}.pt")
        if not path.exists():
            return None
        m, _ = load_nesy(path, device)
        return torch_adapter(lambda X: m.get_embedding(X, k=K_EVAL), lambda X: m(X, k=K_EVAL)[0],
                             nesy_feature_cols(ds), device)
    if name == "NeSy" and not (NESY_RES / f"{ds}_nesy_s{seed}.pt").exists():
        return None
    if name in ro.MODELS or name.startswith("JointCBM"):
        emb, logit, cols = ro.model_fns(ds, name, seed, device)
        return torch_adapter(emb, logit, cols, device)
    cols = load_vocab(ds)["feature_cols"]
    tr = full_train(ds)
    if name == "PostHocCBM":   # as cbm/run_baselines.py posthoc(): probes and head fit on the training split
        ck = torch.load(CBM_RES / "ms" / f"{ds}_MLPBaseline_s{seed}.pt", map_location=device, weights_only=False)
        mlp = MLPBaseline(ck["n_features"], ck["n_classes"], EMBED_DIM).to(device)
        mlp.load_state_dict(ck["model_state_dict"]); mlp.eval()
        E = lambda df: batched(mlp.get_embedding, tens(df, cols, device), 8192)
        Ctr, Etr = concept_labels(ds, tr), E(tr)
        probes = [float(Ctr[0, j]) if len(np.unique(Ctr[:, j])) < 2 else
                  LogisticRegression(max_iter=200, random_state=42).fit(Etr, Ctr[:, j]) for j in range(Ctr.shape[1])]

        def concepts(df):
            Ed = E(df)
            return np.stack([np.full(len(Ed), p, np.float32) if isinstance(p, float) else p.predict_proba(Ed)[:, 1]
                             for p in probes], 1).astype(np.float32)
        head = LogisticRegression(max_iter=500, random_state=42).fit(concepts(tr), tr.y.values)
        return {"emb": concepts, "pred": lambda df: head.predict(concepts(df))}
    if name == "DT":
        va = known_df(ds, "val")
        best = max((DecisionTreeClassifier(max_depth=d, random_state=42).fit(tr[cols].values, tr.y.values)
                    for d in (5, 10, 15, None)),
                   key=lambda t: f1_score(va.y.values, t.predict(va[cols].values), average="weighted", zero_division=0))
        return {"emb": lambda df: df[cols].values.astype(np.float64), "pred": lambda df: best.predict(df[cols].values)}
    if name == "RF":
        rf = RandomForestClassifier(n_estimators=100, max_depth=10, n_jobs=-1, random_state=seed).fit(
            tr[cols].values, tr.y.values)
        return {"score": lambda df: 1 - rf.predict_proba(df[cols].values).max(1), "pred": lambda df: rf.predict(df[cols].values)}
    raise ValueError(name)


def _confusion(y, pk, pu, wk, wu, n_known):
    """(C+1)-class confusion with rejection weights (0/1, or tie-aware probabilities: expected counts)"""
    C = np.zeros((n_known + 1, n_known + 1))
    np.add.at(C, (y, pk), 1 - wk); np.add.at(C, (y, np.full_like(y, n_known)), wk)
    np.add.at(C, (np.full_like(pu, n_known), pu), 1 - wu); C[n_known, n_known] += wu.sum()
    return C


def _macro_f1(C):
    tp = np.diag(C); p = tp / np.maximum(C.sum(0), 1e-12); r = tp / np.maximum(C.sum(1), 1e-12)
    return float(np.mean(np.where(p + r > 0, 2 * p * r / np.maximum(p + r, 1e-12), 0)))


def openset(fr, ad, n_known, save=None):
    """Open-set decision at tau. Primary keys use the tie-aware threshold (round2/common.py: flows tied with tau
    are rejected with the probability that makes the validation flows hit the target exactly; expected values).
    Keys ending in _paper use the paper's rule (reject s > tau) and reproduce cbm/run_openset.py."""
    if "emb" in ad:
        Etr = ad["emb"](fr["train"])
        sc = {k: mahalanobis_scores(Etr, ad["emb"](fr[k]), train_labels=fr["train"].y.values)
              for k in ("val", "test_known", "unknown")}
    else:
        sc = {k: ad["score"](fr[k]) for k in ("val", "test_known", "unknown")}
    tau = float(np.percentile(sc["val"], 95))
    if save is not None:
        save.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(save, known=sc["test_known"].astype(np.float64), unknown=sc["unknown"].astype(np.float64),
                            family=fr["unknown"].label_id.values, val=sc["val"].astype(np.float64), tau=tau)
    tau99 = float(np.percentile(sc["val"], 99))
    t5, q5 = tie_threshold(sc["val"], 0.05)
    t1, q1 = tie_threshold(sc["val"], 0.01)
    pk, pu = np.asarray(ad["pred"](fr["test_known"])), np.asarray(ad["pred"](fr["unknown"]))
    y = fr["test_known"].y.values
    W = {"paper": ((sc["test_known"] > tau).astype(float), (sc["unknown"] > tau).astype(float),
                   (sc["unknown"] > tau99).astype(float)),
         "tie": (reject_weight(sc["test_known"], t5, q5), reject_weight(sc["unknown"], t5, q5),
                 reject_weight(sc["unknown"], t1, q1))}
    lab = fr["unknown"].label_id.values
    fams = np.unique(lab)
    out = {"tau": tau, "tie_q": q5}
    fam = {int(l): {"auroc": float(roc_auc_score(np.r_[np.zeros(len(sc["test_known"])), np.ones((lab == l).sum())],
                                                 np.r_[sc["test_known"], sc["unknown"][lab == l]])),
                    "n": int((lab == l).sum())} for l in fams}
    for conv, (wk, wu, wu1) in W.items():
        sfx = "_paper" if conv == "paper" else ""
        for l in fams:
            fam[int(l)]["recall" + sfx] = float(wu[lab == l].mean())
            fam[int(l)]["recall_1pct" + sfx] = float(wu1[lab == l].mean())
        C = _confusion(y, pk, pu, wk, wu, n_known)
        out.update({"known_rej" + sfx: float(wk.mean()), "macro_f1" + sfx: _macro_f1(C),
                    "eqfam_recall" + sfx: float(np.mean([fam[int(l)]["recall" + sfx] for l in fams])),
                    "eqfam_recall_1pct" + sfx: float(np.mean([fam[int(l)]["recall_1pct" + sfx] for l in fams])),
                    "pooled_recall" + sfx: float(wu.mean()),
                    "unknown_precision" + sfx: float(wu.sum() / max(wu.sum() + wk.sum(), 1e-12)),
                    "confusion" + sfx: C.tolist()})
    out["eqfam_auroc"] = float(np.mean([f["auroc"] for f in fam.values()]))
    out["families"] = fam
    return out


def closed_set(y, p, n_known):
    P, R, F, _ = precision_recall_fscore_support(y, p, labels=list(range(n_known)), zero_division=0)
    w = {k: v for k, v in zip(("precision", "recall", "f1"),
                              precision_recall_fscore_support(y, p, average="weighted", zero_division=0)[:3])}
    mac = {k: v for k, v in zip(("precision", "recall", "f1"),
                                precision_recall_fscore_support(y, p, average="macro", zero_division=0)[:3])}
    return {"accuracy": float(accuracy_score(y, p)), **{f"w_{k}": float(v) for k, v in w.items()},
            **{f"m_{k}": float(v) for k, v in mac.items()},
            "per_class": {"precision": P.tolist(), "recall": R.tolist(), "f1": F.tolist()}}


def run(ds, device, models=MODELS, save_scores=False):
    fr, classes, i2l = frames(ds)
    te = known_df(ds, "test_known")
    nk = len(classes)
    paper = json.loads((CBM_RES / f"openset_{ds}.json").read_text())["models"] if (CBM_RES / f"openset_{ds}.json").exists() else {}
    prev_f = OUT / f"openset_all_{ds}.json"
    prev = json.loads(prev_f.read_text())["models"] if prev_f.exists() else {}
    out = {"classes": classes, "families": {int(l): i2l[int(l)] for l in np.unique(fr["unknown"].label_id)}, "models": {}}
    for name in models:
        rows = []
        for s in ([0] if name == "DT" else range(5)):
            ad = adapter(ds, name, s, device)
            if ad is None:
                break
            save = (ROOT / "results" / "round2" / "scores" / f"{ds}_{name}_s{s}.npz") if save_scores else None
            row = {"seed": s, **openset(fr, ad, nk, save), **closed_set(te.y.values, ad["pred"](te), nk)}
            # reproduction checks under the paper's rule: the paper's file, and this split's earlier output
            # (RF excluded: its tied 1 - max p scores move with the parallel tree sum)
            refs = [(paper[name]["rows"][s], "")] if name in paper else []
            old = next((r for r in prev.get(name, {}).get("rows", []) if r["seed"] == s), None)
            if old is not None:
                refs.append((old, "_paper" if "known_rej_paper" in old else ""))
            for ref, rs in refs:
                for k in ("known_rej", "macro_f1", "eqfam_recall", "pooled_recall", "unknown_precision"):
                    if name != "RF" and k + rs in ref:
                        assert abs(ref[k + rs] - row[k + "_paper"]) < 1e-9, (ds, name, s, k, ref[k + rs], row[k + "_paper"])
                # AUROC: GPU and CPU scores differ in the last float bits, which moves AUROC by < 1e-4 (TON MLP: 6e-5)
                if name != "RF":
                    assert abs(ref["eqfam_auroc"] - row["eqfam_auroc"]) < 1e-4, (ds, name, s, ref["eqfam_auroc"], row["eqfam_auroc"])
            rows.append(row)
        if not rows:
            continue
        keys = ["known_rej", "macro_f1", "eqfam_auroc", "eqfam_recall", "eqfam_recall_1pct", "pooled_recall",
                "unknown_precision", "accuracy", "w_precision", "w_recall", "w_f1", "m_precision", "m_recall", "m_f1"]
        keys += [k + "_paper" for k in ("known_rej", "macro_f1", "eqfam_recall", "eqfam_recall_1pct", "pooled_recall",
                                        "unknown_precision")]
        agg = {k: mean_std([r[k] for r in rows]) for k in keys}
        agg["per_class"] = {k: np.mean([r["per_class"][k] for r in rows], 0).tolist() for k in ("precision", "recall", "f1")}
        agg["per_family"] = {i2l[f]: {k: float(np.mean([r["families"][f][k] for r in rows]))
                                      for k in ("auroc", "recall", "recall_1pct", "recall_paper", "recall_1pct_paper")}
                             for f in rows[0]["families"]}
        out["models"][name] = {"rows": rows, **agg}
        print(f"[{ds}] {name:14s} n={len(rows)} | wF1={agg['w_f1'][0]:.4f} mP={agg['m_precision'][0]:.3f} "
              f"mR={agg['m_recall'][0]:.3f} mF1={agg['m_f1'][0]:.3f} acc={agg['accuracy'][0]:.3f} | "
              f"rej={100 * agg['known_rej'][0]:.1f}% unk recall pooled={agg['pooled_recall'][0]:.3f} "
              f"eqfam={agg['eqfam_recall'][0]:.3f} (1%: {agg['eqfam_recall_1pct'][0]:.3f}) "
              f"unk prec={agg['unknown_precision'][0]:.3f} macroF1(C+1)={agg['macro_f1'][0]:.3f} "
              f"eqfam AUROC={agg['eqfam_auroc'][0]:.3f} | paper rule: rej={100 * agg['known_rej_paper'][0]:.1f}% "
              f"pooled={agg['pooled_recall_paper'][0]:.3f} eqfam={agg['eqfam_recall_paper'][0]:.3f}"
              + ("  [paper rows reproduced]" if name in paper else ""), flush=True)
    dump(f"openset_all_{ds}.json", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["ctuk", "cicr", "ton"])
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--save-scores", action="store_true")
    args = ap.parse_args()
    for ds in args.datasets:
        run(ds, torch.device(args.device), args.models, args.save_scores)


if __name__ == "__main__":
    main()
