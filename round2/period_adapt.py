#!/usr/bin/env python3
# Round-3 analysis H (reviewer 2 question 8): remedies beyond re-setting the threshold on the CTU-IoT-23
# capture-period folds (ctup_<p>, round2/period_holdout.py; trained and validated on flows outside the period).
# An operator labels a small random slice of the new period's known traffic (10%, or 2%; five draws, every
# class represented). Half of the slice fits, the other half sets tau; all rates are measured on the
# period's remaining known flows, the main unknown pool of the open-set frames and, on dec18, the period's
# own unknown flows. Remedies, each on the deployed model of every seed:
#   T   threshold only: tau = 95th percentile of the slice's scores (round2/period_recalibrate.py)
#   S   scorer refit: Mahalanobis class means and shared covariance re-estimated on the fit half of the
#       slice (S_lab: true labels; S_pred: the model's own predictions, no labels needed), tau on the other half
#   H   head retraining: the last layer (MLP classifier; CBM concept-to-class head, so the bottleneck is
#       kept; HybridCBM classifier; NeSy neural-branch output layer, rules and alpha frozen) retrained on
#       the fit half plus an equal number of the original training flows (replay), then S_lab and tau
#   RF  random forest refit on its training flows plus the fit half (score 1 - max p), tau on the other half
# F1 is also reported on the evaluation flows whose model-input vector (4 decimals) is absent from the fit
# half (share_novel, f1_novel), since many CTU flows repeat within a capture.
# Thresholds are tie-aware (round2/common.py). Writes results/round2/period_adapt.json.
#
# usage: python -m round2.period_adapt --device cuda:1
import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

from cbm.evaluate import mahalanobis_scores, rebuild_model
from dsets import data_dir, load_vocab, nesy_feature_cols
from nesy.evaluate import load_model as load_nesy, K_EVAL
from round2.common import ROOT, frames, known_df, dump, tie_threshold, reject_weight, tens, batched
from round2.openset_all import full_train

PERIODS = ["jul18", "sep18", "dec18"]
FRACS = [0.10, 0.02]
N_DRAWS = 5
PREFIX = "ctup"     # --strict: ctup_s, the folds trained on the two other named periods only
NEURAL = ["MLPBaseline", "JointCBM_g0", "SequentialCBM", "HybridCBM", "NeSy"]
CBM_MS, NESY_RES = ROOT / "results" / "cbm" / "ms", ROOT / "results" / "nesy"


def load(ds, name, seed, device):
    """model, embedding fn (rejection representation), logits fn, feature columns, last layer"""
    if name == "NeSy":
        m, _ = load_nesy(NESY_RES / f"{ds}_nesy_s{seed}.pt", device)
        m.eval()
        return (m, lambda X: m.get_embedding(X, k=K_EVAL), lambda X: m(X, k=K_EVAL)[0], nesy_feature_cols(ds),
                m.neural_fallback.net[-1])
    ck = torch.load(CBM_MS / f"{ds}_{name}_s{seed}.pt", map_location=device, weights_only=False)
    base = "JointCBM" if name.startswith("JointCBM") else name
    m = rebuild_model(base, ck["n_features"], ck["n_classes"], ck["n_concepts"]).to(device)
    m.load_state_dict(ck["model_state_dict"]); m.eval()
    return m, m.get_embedding, (lambda X: m(X)[0]), load_vocab(ds)["feature_cols"], m.classifier


def retrain_head(m, logit, layer, X, y, steps=300, lr=1e-3, seed=0):
    torch.manual_seed(seed)
    for p in m.parameters():
        p.requires_grad_(False)
    for p in layer.parameters():
        p.requires_grad_(True)
    opt = torch.optim.Adam(layer.parameters(), lr=lr)
    yt = torch.tensor(y, device=X.device)
    with torch.enable_grad():
        for _ in range(steps):
            opt.zero_grad()
            F.cross_entropy(logit(X), yt).backward()
            opt.step()
    for p in layer.parameters():
        p.requires_grad_(False)


def rates(s_eval, s_unk, s_punk, s_tau, fam):
    tau, q = tie_threshold(s_tau)
    wk, wu = reject_weight(s_eval, tau, q), reject_weight(s_unk, tau, q)
    o = {"known_rej": float(wk.mean()), "pooled_recall": float(wu.mean()),
         "eqfam_recall": float(np.mean([wu[fam == f].mean() for f in np.unique(fam)]))}
    if s_punk is not None:
        o["period_recall"] = float(reject_weight(s_punk, tau, q).mean())
    return o


def novel_mask(keys, fit, ev):
    seen = set(keys[i] for i in fit)
    return np.array([keys[i] not in seen for i in ev])


def f1_pair(y, pred, ev, nov):
    o = {"f1": float(f1_score(y[ev], pred[ev], average="weighted")), "share_novel": float(nov.mean())}
    o["f1_novel"] = float(f1_score(y[ev][nov], pred[ev][nov], average="weighted")) if nov.sum() >= 50 else float("nan")
    return o


def mean_dicts(ds_):
    return {k: float(np.nanmean([d[k] for d in ds_])) for k in ds_[0]}


@torch.no_grad()
def run_fold(p, device):
    ds = f"{PREFIX}_{p}"
    fr, _, _ = frames(ds)
    te = known_df(ds, "test_known").reset_index(drop=True)
    pu_f = data_dir(ds) / "test_unknown_period.parquet"
    pu = pd.read_parquet(pu_f) if pu_f.exists() else None
    pu = pu if pu is not None and len(pu) >= 100 else None
    fam = fr["unknown"].label_id.values
    y = te.y.values
    n = len(te)
    draws = {}
    for frac in FRACS:
        draws[frac] = []
        for r in range(N_DRAWS):
            rng = np.random.default_rng(r)
            idx = rng.choice(n, int(round(frac * n)), replace=False)
            fit, tau_ = idx[: len(idx) // 2], idx[len(idx) // 2:]
            keep = np.ones(n, bool); keep[idx] = False
            draws[frac].append((fit, tau_, np.where(keep)[0]))
    out = {"n_known": n, "n_period_unknown": 0 if pu is None else len(pu), "models": {}}
    tr = full_train(ds)
    for name in NEURAL + ["RF"]:
        rows = []
        for s in range(5):
            row = {"seed": s}
            if name == "RF":
                cols = load_vocab(ds)["feature_cols"]
                rf0 = RandomForestClassifier(n_estimators=100, max_depth=10, n_jobs=-1, random_state=s).fit(
                    tr[cols].values, tr.y.values)
                sc = lambda m_, d: 1 - m_.predict_proba(d[cols].values).max(1)
                keys = list(map(tuple, te[cols].round(4).values))
                row["f1_original"] = float(f1_score(y, rf0.predict(te[cols].values), average="weighted"))
                for frac in FRACS:
                    res = []
                    for fit, tau_, ev in draws[frac]:
                        rf = RandomForestClassifier(n_estimators=100, max_depth=10, n_jobs=-1, random_state=s).fit(
                            np.r_[tr[cols].values, te.iloc[fit][cols].values], np.r_[tr.y.values, y[fit]])
                        s_te = sc(rf, te)
                        nov = novel_mask(keys, fit, ev)
                        res.append({**f1_pair(y, rf.predict(te[cols].values), ev, nov),
                                    **rates(s_te[ev], sc(rf, fr["unknown"]), None if pu is None else sc(rf, pu),
                                            s_te[tau_], fam)})
                    row[f"RF_refit_{frac}"] = mean_dicts(res)
                rows.append(row)
                print(f"[{ds}] RF s={s} F1 {row['f1_original']:.3f} -> refit10 {row['RF_refit_0.1']['f1']:.3f} "
                      f"(novel {row['RF_refit_0.1']['share_novel']:.2f}: {row['RF_refit_0.1']['f1_novel']:.3f}) "
                      f"rej {row['RF_refit_0.1']['known_rej']:.3f} eqfam {row['RF_refit_0.1']['eqfam_recall']:.3f}", flush=True)
                continue
            m, emb, logit, cols, layer = load(ds, name, s, device)
            T = lambda d: tens(d, cols, device)
            Xte = T(te)
            keys = list(map(tuple, te[cols].round(4).values))
            E = {"train": batched(emb, T(fr["train"])), "val": batched(emb, T(fr["val"])), "te": batched(emb, Xte),
                 "unk": batched(emb, T(fr["unknown"]))}
            if pu is not None:
                E["punk"] = batched(emb, T(pu))
            pred0 = batched(logit, Xte).argmax(1)
            row["f1_original"] = float(f1_score(y, pred0, average="weighted"))
            maha = lambda Efit, yfit, key: mahalanobis_scores(Efit, E[key], train_labels=yfit)
            base = {k: maha(E["train"], fr["train"].y.values, k) for k in ("val", "te", "unk") + (("punk",) if pu is not None else ())}
            row["original"] = rates(base["te"], base["unk"], base.get("punk"), base["val"], fam)
            state = {k: v.clone() for k, v in layer.state_dict().items()}
            Xtr = T(fr["train"])
            for frac in FRACS:
                acc = {k: [] for k in ("T", "S_lab", "S_pred", "H")}
                for d_i, (fit, tau_, ev) in enumerate(draws[frac]):
                    nov = novel_mask(keys, fit, ev)
                    acc["T"].append({**f1_pair(y, pred0, ev, nov),
                                     **rates(base["te"][ev], base["unk"], base.get("punk"), base["te"][tau_], fam)})
                    for key, yfit in (("S_lab", y[fit]), ("S_pred", pred0[fit])):
                        sc = {k: maha(E["te"][fit], yfit, k) for k in ("te", "unk") + (("punk",) if pu is not None else ())}
                        acc[key].append({**f1_pair(y, pred0, ev, nov),
                                         **rates(sc["te"][ev], sc["unk"], sc.get("punk"), sc["te"][tau_], fam)})
                    # H: last layer on the fit half plus replayed original training flows
                    rep = np.random.default_rng(100 + d_i).choice(len(fr["train"]), len(fit), replace=False)
                    Xh = torch.cat([Xte[torch.as_tensor(fit, device=device)], Xtr[torch.as_tensor(rep, device=device)]])
                    yh = np.r_[y[fit], fr["train"].y.values[rep]]
                    retrain_head(m, logit, layer, Xh, yh, seed=d_i)
                    pred = batched(logit, Xte).argmax(1)
                    sc = {k: maha(E["te"][fit], y[fit], k) for k in ("te", "unk") + (("punk",) if pu is not None else ())}
                    acc["H"].append({**f1_pair(y, pred, ev, nov),
                                     **rates(sc["te"][ev], sc["unk"], sc.get("punk"), sc["te"][tau_], fam)})
                    layer.load_state_dict(state)
                for k, v in acc.items():
                    row[f"{k}_{frac}"] = mean_dicts(v)
            rows.append(row)
            c = lambda k: f"F1 {row[k]['f1']:.3f} (novel {row[k]['share_novel']:.2f}: {row[k]['f1_novel']:.3f}) rej {row[k]['known_rej']:.3f} eqfam {row[k]['eqfam_recall']:.3f}"
            print(f"[{ds}] {name} s={s} orig F1 {row['f1_original']:.3f} rej {row['original']['known_rej']:.3f} eqfam "
                  f"{row['original']['eqfam_recall']:.3f} | T {c('T_0.1')} | S_lab {c('S_lab_0.1')} | "
                  f"S_pred {c('S_pred_0.1')} | H {c('H_0.1')}", flush=True)
        keys = [k for k in rows[0] if k != "seed"]
        agg = {k: (float(np.mean([r[k] for r in rows])) if not isinstance(rows[0][k], dict)
                   else mean_dicts([r[k] for r in rows])) for k in keys}
        out["models"][name] = {"rows": rows, **agg}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--periods", nargs="+", default=PERIODS)
    ap.add_argument("--strict", action="store_true", help="folds ctup_s_<p>; writes period_adapt_strict.json")
    args = ap.parse_args()
    global PREFIX
    PREFIX = "ctup_s" if args.strict else "ctup"
    torch.set_grad_enabled(False)
    out = {f"{PREFIX}_{p}": run_fold(p, torch.device(args.device)) for p in args.periods}
    dump(f"period_adapt{'_strict' * args.strict}.json", out)


if __name__ == "__main__":
    main()
