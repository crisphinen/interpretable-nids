#!/usr/bin/env python3
# MLP-kNN at the deployed operating point. Table VI gives kNN on the MLP embedding the
# best AUROC on CTU and CIC; Table V evaluates the open-set decision at tau with Mahalanobis. Here the MLP seeds of
# Table V are scored with the kNN rule of cbm/run_ood_baselines.py (distance to the 50th nearest training
# embedding after L2 normalisation, fit on the open-set training frame) and evaluated exactly as Table V
# (round2/openset_all.openset: tie-aware validation threshold), with the benign, known-attack and 1% rates of
# round2/budget_rates.py. Writes results/round2/knn_operating.json.
#
# usage: python -m round2.knn_operating --datasets ctuk cicr ton --device cuda:0
import argparse
import json

import numpy as np
import torch

from round2.budget_rates import rates
from round2.common import OUT, dump, frames, mean_std
from round2.openset_all import adapter, openset

K = 50


def knn_score(Etr, device):
    T = torch.tensor(Etr / np.maximum(np.linalg.norm(Etr, axis=1, keepdims=True), 1e-8), dtype=torch.float32,
                     device=device)

    def f(E):
        E = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-8)
        out = []
        for i in range(0, len(E), 2048):
            d = torch.cdist(torch.tensor(E[i:i + 2048], dtype=torch.float32, device=device), T)
            out.append(torch.topk(d, K, dim=1, largest=False).values[:, -1].cpu().numpy())
        return np.concatenate(out).astype(np.float64)
    return f


def run(ds, device):
    fr, classes, _ = frames(ds)
    nk = len(classes)
    benign = next(i for i, c in enumerate(classes) if "enign" in c or c.lower() == "normal")
    y, fam = fr["test_known"].y.values, fr["unknown"].label_id.values
    rows = []
    for s in range(5):
        ad = adapter(ds, "MLPBaseline", s, device)
        f = knn_score(ad["emb"](fr["train"]), device)
        kad = {"score": lambda df, f=f, e=ad["emb"]: f(e(df)), "pred": ad["pred"]}
        row = {"seed": s, **openset(fr, kad, nk)}
        sv, sk, su = (kad["score"](fr[k]) for k in ("val", "test_known", "unknown"))
        row["5pct"] = rates(sv, sk, su, y, benign, fam, 0.05)
        row["1pct"] = rates(sv, sk, su, y, benign, fam, 0.01)
        rows.append(row)
    keys = ["known_rej", "eqfam_auroc", "eqfam_recall", "eqfam_recall_1pct", "pooled_recall", "macro_f1"]
    agg = {k: mean_std([r[k] for r in rows]) for k in keys}
    for b in ("5pct", "1pct"):
        for k in rows[0][b]:
            agg[f"{k}_{b}"] = mean_std([r[b][k] for r in rows])
    ref = json.loads((OUT / f"openset_all_{ds}.json").read_text())["models"]["MLPBaseline"]
    print(f"[{ds}] MLP-kNN at tau: rej {100 * agg['known_rej'][0]:.1f}% (benign {100 * agg['benign_rej_5pct'][0]:.1f}, "
          f"attack {100 * agg['attack_rej_5pct'][0]:.1f}) pooled {agg['pooled_recall'][0]:.2f} eq {agg['eqfam_recall'][0]:.2f}"
          f"±{agg['eqfam_recall'][1]:.2f} eqAUROC {agg['eqfam_auroc'][0]:.3f} | 1%: rej {100 * agg['known_rej_1pct'][0]:.1f} "
          f"benign {100 * agg['benign_rej_1pct'][0]:.1f} eq {agg['eqfam_recall_1pct'][0]:.2f} | MLP-Mahalanobis: rej "
          f"{100 * ref['known_rej'][0]:.1f}% pooled {ref['pooled_recall'][0]:.2f} eq {ref['eqfam_recall'][0]:.2f} "
          f"eqAUROC {ref['eqfam_auroc'][0]:.3f}", flush=True)
    return {"rows": rows, **agg}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["ctuk", "cicr", "ton"])
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    dump("knn_operating.json", {ds: run(ds, torch.device(args.device)) for ds in args.datasets})


if __name__ == "__main__":
    main()
