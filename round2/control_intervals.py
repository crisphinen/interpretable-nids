#!/usr/bin/env python3
# Intervals for the two controls of round2/fixed_controls.py against the learned models,
# with the statistics of round2/resample_summary.py: mean difference over samples, the number of
# samples with the same sign, a t-interval over samples, and the hierarchical bootstrap over samples, then seeds,
# and (for family metrics) unknown families. The controls are deterministic, so they contribute one run per sample.
# Corpora: ctu (main split + four resampled training sets), cic (same), hosts (six source-IP holdouts), periods
# (three capture-period holdouts), grouped (the two duplicate-group-disjoint splits, 09_make_group_splits.py).
# Family metrics are also given over the families with at least 100 evaluated flows (sensitivity check).
# Writes results/round2/control_intervals.json.
#
# usage: python -m round2.control_intervals [--boot 10000]
import argparse
import json

import numpy as np

import round2.resample_summary as rs
from round2.common import OUT, dump

CORPORA = {"ctu": rs.CORPORA["ctu"], "cic": rs.CORPORA["cic"],
           "hosts": [f"ctud_h{h}" for h in (108, 111, 195, 196, 197, 198)],
           "periods": [f"ctup_{p}" for p in ("jul18", "sep18", "dec18")],
           "grouped": ["ctug", "ctug2"]}
CONTROLS = ("FixedRules", "DirectPredicates")
CONTRASTS = [("FixedRules", m) for m in ("NeSy", "NeSy_a0.1", "RuleOnly", "MLPBaseline", "SequentialCBM")] + \
            [("DirectPredicates", m) for m in ("SequentialCBM", "PostHocCBM", "JointCBM_g0", "HybridCBM", "MLPBaseline")] + \
            [("NeSy", "MLPBaseline")]
METRICS = ["t1_auroc", "t1_tpr5_tie", "t1_tpr5", "pooled_auroc", "eqfam_auroc", "eqfam_recall", "pooled_recall"]


def add_controls(data):
    fc = json.loads((OUT / "fixed_controls.json").read_text())
    for tag, models in data.items():
        for c in CONTROLS:
            x = fc[tag][c]
            fam = x["openset"]["families"]
            row = {"seed": 0, "t1_auroc": x["auroc"], "t1_tpr5_tie": x["tpr5_tie"], "t1_tpr5": x["tpr5_strict"],
                   "eqfam_auroc": x["openset"]["eqfam_auroc"], "eqfam_recall": x["openset"]["eqfam_recall"],
                   "pooled_recall": x["openset"]["pooled_recall"], "families": fam,
                   "pooled_auroc": sum(v["n"] * v["auroc"] for v in fam.values()) / sum(v["n"] for v in fam.values())}
            models[c] = {"rows": [row]}
    return data


def contrast(data, a, b, families, B, key, metrics):
    Ra, Rb = rs.runs(data, a), rs.runs(data, b)
    common = [t for t in Ra if t in Rb]
    out = {}
    for k in metrics:
        if k in rs.FAMILY_METRICS:
            d = np.array([np.mean([np.mean([r["families"][f][rs.FAMILY_METRICS[k]] for f in families]) for r in Ra[t]])
                          - np.mean([np.mean([r["families"][f][rs.FAMILY_METRICS[k]] for f in families]) for r in Rb[t]])
                          for t in common])
        else:
            d = np.array([np.mean([r[k] for r in Ra[t]]) - np.mean([r[k] for r in Rb[t]]) for t in common])
        out[k] = {"mean": float(d.mean()), "per_sample": d.tolist(), "same_sign": int(max((d > 0).sum(), (d < 0).sum())),
                  "n": len(d), "ci_sample": rs.t_ci(d),
                  "ci_hier": rs.hier_boot({t: Ra[t] for t in common}, {t: Rb[t] for t in common}, k, families, B,
                                          rs.stream(key, a, b, k))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=10000)
    args = ap.parse_args()
    res = {}
    for corpus, tags in CORPORA.items():
        rs.CORPORA = {corpus: tags}
        data = add_controls(rs.load(corpus))
        fams = list(next(iter(data.values()))["MLPBaseline"]["rows"][0]["families"].keys())
        n = next(iter(data.values()))["MLPBaseline"]["rows"][0]["families"]
        big = [f for f in fams if n[f]["n"] >= 100]
        o = {"samples": list(data), "families": fams, "families_n100": big, "contrasts": {}, "contrasts_n100": {}}
        print(f"\n=== {corpus}: {list(data)}; {len(fams)} families, {len(big)} with n>=100")
        for a, b in CONTRASTS:
            if not all(m in d for d in data.values() for m in (a, b)):
                continue
            c = contrast(data, a, b, fams, args.boot, corpus, METRICS)
            o["contrasts"][f"{a} - {b}"] = c
            line = " | ".join(f"{k} {x['mean']:+.3f} ({x['same_sign']}/{x['n']}) [{x['ci_hier'][0]:+.3f},{x['ci_hier'][1]:+.3f}]"
                              for k, x in c.items() if k in ("t1_auroc", "t1_tpr5_tie", "eqfam_auroc", "eqfam_recall"))
            if len(big) < len(fams):
                c100 = contrast(data, a, b, big, args.boot, corpus + "_n100", ["eqfam_auroc", "eqfam_recall"])
                o["contrasts_n100"][f"{a} - {b}"] = c100
                line += " || n>=100 " + " | ".join(
                    f"{k} {x['mean']:+.3f} ({x['same_sign']}/{x['n']}) [{x['ci_hier'][0]:+.3f},{x['ci_hier'][1]:+.3f}]"
                    for k, x in c100.items())
            print(f"  {a + ' - ' + b:34s} {line}", flush=True)
        res[corpus] = o
    dump("control_intervals.json", res)


if __name__ == "__main__":
    main()
