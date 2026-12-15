#!/usr/bin/env python3
# Within-class rule-activation variance vs OOD AUROC for the NeSy-NIDS models (Section "Known-class
# geometry", first paragraph). Variance: mean over known classes of the per-rule variance of the binary
# rule vector on the validation split (as in nesy.scorer_ablation). AUROC: per-seed Mahalanobis AUROC of
# Table III (results/nesy/shared_eval_{ds}.json). Prints r over CTU+CIC and over all three corpora.
#
# usage: python -m round2.nesy_wcv --device cuda:0
import argparse, json
import numpy as np
import torch
from scipy.stats import pearsonr

from nesy.evaluate import load_known_split, load_model, K_EVAL, RESULTS_DIR
from round2.common import OUT, dump


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--datasets", nargs="+", default=["ctuk", "cicr", "ton"])
    args = ap.parse_args()
    device = torch.device(args.device)
    pts = []
    for ds in args.datasets:
        ev = json.loads((RESULTS_DIR / f"shared_eval_{ds}.json").read_text())
        auroc = {r["seed"]: r["auroc_mahal"] for r in ev
                 if r["model"] == "nesy" and r.get("variant", "main") == "main"}
        X_va, y_va, _ = load_known_split(ds, device, "val")
        yva = y_va.cpu().numpy()
        for s in range(5):
            model, _ = load_model(RESULTS_DIR / f"{ds}_nesy_s{s}.pt", device)
            with torch.no_grad():
                e = model.get_embedding(X_va, k=K_EVAL).cpu().numpy()
            wcv = float(np.mean([e[yva == c].var(0).mean() for c in np.unique(yva)]))
            pts.append({"ds": ds, "seed": s, "wcv": wcv, "auroc": float(auroc[s])})
            print(f"{ds} s{s}: wcv={wcv:.4f} AUROC={auroc[s]:.4f}")
    out = {"points": pts}
    for name, keep in (("ctuk_cicr", {"ctuk", "cicr"}), ("all", set(args.datasets))):
        q = [p for p in pts if p["ds"] in keep]
        r, p = pearsonr([x["wcv"] for x in q], [x["auroc"] for x in q])
        out[name] = {"n": len(q), "r": float(r), "p": float(p)}
        print(f"{name}: n={len(q)} r={r:.3f} p={p:.2e}")
    for ds in args.datasets:
        q = [p for p in pts if p["ds"] == ds]
        out[f"mean_{ds}"] = {"wcv": float(np.mean([x["wcv"] for x in q])), "auroc": float(np.mean([x["auroc"] for x in q]))}
        print(f"{ds}: mean wcv={out[f'mean_{ds}']['wcv']:.4f} mean AUROC={out[f'mean_{ds}']['auroc']:.3f}")
    dump("nesy_wcv.json", out)


if __name__ == "__main__":
    main()
