#!/usr/bin/env python3
# Round-3 analysis E2 (reviewer 2 question 3): conventional deep intrusion-detection baselines.
# A 1D-CNN and an LSTM flow classifier (cbm/model.py CNN1DBaseline, LSTMBaseline; 64-d embedding as the MLP)
# are trained with the MLP's protocol (cbm/train.py train_joint without concept loss: Adam 1e-3, batch 512,
# up to 50 epochs, patience 10 on validation F1), seeds 0-4, on ctuk, cicr and ton.
# Checkpoints: results/cbm/ms/{ds}_{CNN1D,LSTM}_s{seed}.pt.
# Evaluated as every Table III model:
#   closed set   accuracy, weighted and macro precision / recall / F1 on the full known test split
#   Table III    AUROC (Mahalanobis on the embedding; 20,000 fit, 5,000 known, 5,000 unknown) and TPR at
#                exactly 5% FPR (tie-aware; threshold over all known test flows, whole unknown draw), with
#                the flows and fits of nesy/run_shared_eval.py, replayed as round2/table1_tie.py
#   open set     the deployed decision at the validation threshold tau (round2/openset_all.py openset)
# Check: the same code applied to the MLP reproduces Table III's stored AUROC and the tie-aware TPR of
# round2/table1_tie.py (CTU exactly; CIC within GPU rounding).
# Writes results/round2/conventional_{ds}.json.
#
# usage: python -m round2.conventional_nids --datasets ctuk cicr ton --device cuda:0
import argparse
import json

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, roc_auc_score

from cbm.evaluate import mahalanobis_scores, rebuild_model
from torch.utils.data import DataLoader, TensorDataset

from cbm.train import load_dataset, train_joint, make_tensors, make_loader, compute_val_f1, BATCH_SIZE
from dsets import load_vocab
from nesy.run_shared_eval import rows as shared_rows, subsets
from round2.common import ROOT, OUT, frames, known_df, dump, tie_threshold, reject_weight, batched, tens
from round2.openset_all import closed_set, openset, torch_adapter
from round2.resample_summary import table1

CK = ROOT / "results" / "cbm" / "ms"
NEW = ["CNN1D", "LSTM"]


def load(ds, name, seed, device):
    ck = torch.load(CK / f"{ds}_{name}_s{seed}.pt", map_location=device, weights_only=False)
    m = rebuild_model(name, ck["n_features"], ck["n_classes"], ck.get("n_concepts", 0)).to(device)
    m.load_state_dict(ck["model_state_dict"]); m.eval()
    return m


def train(ds, device, seeds):
    (Xtr, ytr, Ctr), (Xva, yva, Cva), nf, nk, nc, _ = load_dataset(ds)
    a, b, c = make_tensors(Xtr, ytr, Ctr, device); d, e, f = make_tensors(Xva, yva, Cva, device)
    # drop_last: a one-flow final batch would break the input batch normalisation
    ltr = DataLoader(TensorDataset(a, b, c), batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    lva = make_loader(d, e, f, shuffle=False)
    for name in NEW:
        for s in seeds:
            path = CK / f"{ds}_{name}_s{s}.pt"
            if path.exists():
                print(f"[{ds}] skip {path.name}", flush=True); continue
            torch.manual_seed(s); np.random.seed(s)
            m = rebuild_model(name, nf, nk, nc).to(device)
            m = train_joint(m, ltr, lva, device, label=f"{ds}-{name}-s{s}", lambda_concept=0.0)
            m.eval()
            torch.save({"model_state_dict": m.state_dict(), "variant": name, "seed": s, "n_features": nf,
                        "n_classes": nk, "n_concepts": nc, "val_f1": float(compute_val_f1(m, lva, device))}, path)
            print(f"[{ds}] trained {name} s{s}", flush=True)


def table3(ds, emb, cols):
    """AUROC and TPR at 5% FPR on Table III's flows and fits"""
    Xtr, ytr, Xk, _, Xu = shared_rows(ds, cols)
    it, ik, iu, it2 = subsets(len(Xtr), len(Xk), len(Xu))
    E = lambda X: emb(pd.DataFrame(X, columns=cols)).astype(np.float64)
    hk, hu = E(Xk), E(Xu)
    sk = mahalanobis_scores(E(Xtr[it]), hk[ik], train_labels=ytr[it])
    su = mahalanobis_scores(E(Xtr[it]), hu[iu], train_labels=ytr[it])
    auroc = float(roc_auc_score(np.r_[np.zeros(len(sk)), np.ones(len(su))], np.r_[sk, su]))
    htr2 = E(Xtr[it2])
    sk2 = mahalanobis_scores(htr2, hk, train_labels=ytr[it2]).astype(np.float64)
    su2 = mahalanobis_scores(htr2, hu, train_labels=ytr[it2]).astype(np.float64)
    tau, q = tie_threshold(sk2)
    return auroc, float(reject_weight(su2, tau, q).mean()), float((su2 > np.percentile(sk2, 95)).mean())


@torch.no_grad()
def evaluate(ds, device, seeds):
    fr, classes, i2l = frames(ds)
    te = known_df(ds, "test_known")
    nk = len(classes)
    cols = load_vocab(ds)["feature_cols"]
    try:
        stored = table1(ds)
    except FileNotFoundError:   # TON_IoT has no NeSy shared evaluation; no stored Table III row to check
        stored = {}
    tie_f = OUT / "table1_tie.json"
    tie = json.loads(tie_f.read_text()).get(ds, {}) if tie_f.exists() else {}
    out = {"classes": classes, "models": {}}
    for name in ["MLPBaseline"] + NEW:
        res = []
        for s in seeds:
            m = load(ds, name, s, device)
            if name == "MLPBaseline":   # one batch, as Table III scored it
                ad = torch_adapter(m.get_embedding, lambda X, m=m: m(X)[0], cols, device)
            else:                       # the LSTM does not fit one batch of every flow on an 11 GB GPU
                T = lambda df: tens(df, cols, device)
                ad = {"emb": lambda df, m=m: batched(m.get_embedding, T(df), 1 << 15),
                      "pred": lambda df, m=m: batched(lambda X: m(X)[0], T(df), 1 << 15).argmax(1)}
            auroc, tpr_tie, tpr_paper = table3(ds, ad["emb"], cols)
            r = {"seed": s, "auroc": auroc, "tpr5_tie": tpr_tie, "tpr5_paper": tpr_paper,
                 **closed_set(te.y.values, ad["pred"](te), nk), **openset(fr, ad, nk)}
            if name == "MLPBaseline" and "MLPBaseline" in stored:   # reproduction check against Table III
                r["check_auroc_stored"] = stored["MLPBaseline"][s][0]
                r["check_tpr_paper_stored"] = stored["MLPBaseline"][s][1]
                if "MLPBaseline" in tie:
                    r["check_tpr_tie_stored"] = next(x["tpr5_tie"] for x in tie["MLPBaseline"]["rows"] if x["seed"] == s)
            for k in ("confusion", "confusion_paper"):
                r.pop(k, None)
            res.append(r)
            chk = (f" | stored AUROC {r['check_auroc_stored']:.4f} TPR {r['check_tpr_paper_stored']:.4f}"
                   if "check_auroc_stored" in r else "")
            print(f"[{ds}] {name:11s} s{s}: wF1 {r['w_f1']:.4f} acc {r['accuracy']:.4f} mP {r['m_precision']:.3f} "
                  f"mR {r['m_recall']:.3f} mF1 {r['m_f1']:.3f} | AUROC {auroc:.4f} TPR tie {tpr_tie:.4f} "
                  f"(paper rule {tpr_paper:.4f}) | at tau: rej {r['known_rej']:.3f} eqfam recall "
                  f"{r['eqfam_recall']:.3f}{chk}", flush=True)
        keys = ["auroc", "tpr5_tie", "tpr5_paper", "accuracy", "w_precision", "w_recall", "w_f1", "m_precision",
                "m_recall", "m_f1", "known_rej", "eqfam_recall", "pooled_recall", "unknown_precision", "macro_f1",
                "eqfam_auroc"]
        agg = {k: [float(np.mean([r[k] for r in res])), float(np.std([r[k] for r in res]))] for k in keys}
        if name != "MLPBaseline":   # paired per-seed difference from the MLP
            mlp = out["models"]["MLPBaseline"]["rows"]
            for k in ("auroc", "tpr5_tie", "w_f1", "eqfam_recall"):
                d = [r[k] - mr[k] for r, mr in zip(res, mlp)]
                agg[f"diff_mlp_{k}"] = [float(np.mean(d)), float(np.std(d))]
        out["models"][name] = {"rows": res, **agg}
        print(f"[{ds}] {name}: " + " ".join(f"{k}={agg[k][0]:.3f}±{agg[k][1]:.3f}" for k in keys), flush=True)
    dump(f"conventional_{ds}.json", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["ctuk", "cicr", "ton"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--skip-train", action="store_true")
    args = ap.parse_args()
    device = torch.device(args.device)
    seeds = list(range(args.seeds))
    for ds in args.datasets:
        if not args.skip_train:
            train(ds, device, seeds)
        evaluate(ds, device, seeds)


if __name__ == "__main__":
    main()
