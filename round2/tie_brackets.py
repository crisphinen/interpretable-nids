#!/usr/bin/env python3
# Deterministic brackets around the tie-aware TPR at 5% FPR. Table III's TPR splits
# the flows tied at the 95th-percentile score with probability q (round2/table1_tie.py), an expected value.
# A deployable detector uses a fixed threshold, so for each model and seed this also gives the two nearest
# deterministic operating points: reject only scores strictly above tau (FPR <= 5%) and reject scores >= tau
# (FPR >= 5%), each with its realised FPR and TPR. Protocol of Table III (second 20,000-flow fit, threshold over
# all known test flows, TPR over the whole unknown draw). Writes results/round2/tie_brackets.json.
#
# usage: python -m round2.tie_brackets --datasets ctuk cicr ton --device cuda:0
import argparse
import json

import numpy as np
import torch

from cbm.evaluate import mahalanobis_scores
from nesy.run_shared_eval import subsets
from round2.common import OUT, dump, tie_threshold, reject_weight
from round2.fixed_controls import CONTROLS, table3_frames
from round2.openset_all import adapter

MODELS = ["MLPBaseline", "JointCBM_g0", "SequentialCBM", "HybridCBM", "PostHocCBM", "NeSy", "NeSy_a0.1", "RuleOnly"]


def brackets(sk, su):
    tau, q = tie_threshold(sk)
    return {"tpr_tie": float(reject_weight(su, tau, q).mean()), "fpr_tie": float(reject_weight(sk, tau, q).mean()),
            "fpr_strict": float((sk > tau).mean()), "tpr_strict": float((su > tau).mean()),
            "fpr_incl": float((sk >= tau).mean()), "tpr_incl": float((su >= tau).mean()),
            "n_tied_known": int((sk == tau).sum()), "n_distinct_known": int(len(np.unique(sk)))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["ctuk", "cicr", "ton"])
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    dev = torch.device(args.device)
    tt = json.loads((OUT / "table1_tie.json").read_text())
    res = {}
    for ds in args.datasets:
        tr, te, u = table3_frames(ds)
        _, _, _, it2 = subsets(len(tr), len(te), len(u))
        res[ds] = {}
        for m in MODELS + list(CONTROLS):
            rows = []
            for s in ([0] if m in CONTROLS else range(5)):
                if m in CONTROLS:
                    E = lambda df, fn=CONTROLS[m]: fn(ds, df)
                else:
                    ad = adapter(ds, m, s, dev)
                    if ad is None or "emb" not in ad:
                        break
                    E = lambda df, e=ad["emb"]: np.asarray(e(df), np.float64)
                Etr = E(tr)[it2]
                sk = mahalanobis_scores(Etr, E(te), train_labels=tr.y.values[it2])
                su = mahalanobis_scores(Etr, E(u), train_labels=tr.y.values[it2])
                r = {"seed": s, **brackets(sk, su)}
                ref = next((x for x in tt.get(ds, {}).get(m, {}).get("rows", []) if x["seed"] == s), None)
                if ref is not None:
                    r["check_tie_vs_table1_tie"] = abs(ref["tpr5_tie"] - r["tpr_tie"])
                rows.append(r)
            if not rows:
                continue
            agg = {k: float(np.mean([r[k] for r in rows])) for k in ("tpr_tie", "fpr_strict", "tpr_strict", "fpr_incl", "tpr_incl")}
            chk = max((r.get("check_tie_vs_table1_tie", 0) for r in rows), default=float("nan"))
            res[ds][m] = {"rows": rows, **agg, "max_check": chk}
            print(f"[{ds}] {m:16s} tie-aware TPR {agg['tpr_tie']:.3f} | strict: FPR {100 * agg['fpr_strict']:.1f}% TPR "
                  f"{agg['tpr_strict']:.3f} | inclusive: FPR {100 * agg['fpr_incl']:.1f}% TPR {agg['tpr_incl']:.3f} "
                  f"| check {chk:.1e}", flush=True)
        dump("tie_brackets.json", res)


if __name__ == "__main__":
    main()
