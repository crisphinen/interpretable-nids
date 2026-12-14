#!/usr/bin/env python3
# Round-2 analysis F (reviewer 1 comment 7): uncertainty that includes dataset-sampling variation.
# Inputs: results/round2/openset_all_{tag}.json for the main sample (ctuk, cicr) and the resamples
# (ctuk_r1..r4, cicr_r1..r4; round2/run_resamples.sh). Each resample redraws the known-class flows
# (train, validation and known test); the unknown flows are the same in every sample.
#
# Per model and metric:
#   mean          over samples of the seed means
#   sd_seed       pooled within-sample SD over training seeds (the paper's reported spread)
#   sd_sample     SD of the per-sample seed means (sampling variation)
#   ci_sample     95% t-interval of the mean over samples
#   ci_hier       95% hierarchical bootstrap: samples, then seeds within a sample, then held-out
#                 families (equal-family metrics are re-averaged over the drawn families, pooled
#                 metrics are re-weighted by the drawn families' flow counts); the Table I metrics
#                 have no per-family breakdown, so their bootstrap stops at seeds
# Two pooled AUROCs (all unknown flows against the known test flows in one ranking):
#   t1_auroc      Table I protocol (cbm/run_multiseed.py, baselines, nesy shared_eval): all known test
#                 flows against 10,000 unknown flows drawn at random, so families enter in proportion
#                 to their size; t1_tpr5 is Table I's TPR at 5% FPR on the same flows (s > 95th percentile of
#                 known scores, as the paper), t1_tpr5_tie the same at exactly 5% FPR (flows tied with the
#                 threshold counted with the tie-aware probability of round2/common.py; NeSy's 22-24 distinct
#                 scores make the paper's rule realise 4.2-4.9% FPR), on Table I's own fits and flows
#                 (round2/table1_tie.py)
#   pooled_auroc  open-set protocol (the frame of every other metric here: 5,000 known test flows, at
#                 most 3,000 flows per family); exact as the flow-weighted mean of the per-family AUROCs,
#                 since every family is ranked against the same known flows
# Paired contrasts against MLP (and NeSy against JointCBM gamma=0): per-sample difference of seed
# means, the number of samples where it keeps its sign, the t-interval, and the hierarchical bootstrap
# interval with one draw shared by both models. Each interval has its own random stream (seeded from
# corpus, model and metric), so adding a metric or model leaves the other intervals unchanged.
# Writes results/round2/resample_summary.json.
#
# usage: python -m round2.resample_summary [--boot 10000]   (about 7 min on CPU)
import argparse
import json
import zlib

import numpy as np
from scipy import stats

from round2.common import OUT, dump

ROOT = OUT.parent.parent
CORPORA = {"ctu": ["ctuk", "ctuk_r1", "ctuk_r2", "ctuk_r3", "ctuk_r4"],
           "cic": ["cicr", "cicr_r1", "cicr_r2", "cicr_r3", "cicr_r4"]}
METRICS = ["w_f1", "m_f1", "t1_auroc", "t1_tpr5", "t1_tpr5_tie", "pooled_auroc", "eqfam_auroc", "eqfam_recall",
           "pooled_recall", "known_rej", "macro_f1", "unknown_precision"]
FAMILY_METRICS = {"eqfam_auroc": "auroc", "eqfam_recall": "recall"}
POOLED = {"pooled_auroc": "auroc", "pooled_recall": "recall"}
CONTRAST_METRICS = ["w_f1", "t1_auroc", "t1_tpr5", "t1_tpr5_tie", "pooled_auroc", "eqfam_auroc", "eqfam_recall",
                    "pooled_recall", "macro_f1"]
CONTRASTS = [(m, "MLPBaseline") for m in ("JointCBM_g0", "SequentialCBM", "HybridCBM", "PostHocCBM",
                                          "NeSy", "NeSy_a0.1", "RuleOnly", "DT", "RF")] + [("NeSy", "JointCBM_g0")]
NESY = {"NeSy": ("nesy", "main"), "NeSy_a0.1": ("nesy", "a0.1"), "RuleOnly": ("rule_only", "main")}


def table1(tag):
    """{model: {seed: (auroc, tpr5)}} under the Table I protocol"""
    rd = lambda p: json.loads((ROOT / "results" / p).read_text())
    out = {}
    for r in rd(f"cbm/multiseed_{tag}_v2_seeds.json"):
        out.setdefault(r["variant"], {})[r["seed"]] = (r["auroc"], r["tpr5"])
    for m, rows in rd(f"cbm/baselines_{tag}.json")["rows"].items():   # rows are in seed order 0..4
        out[m] = {s: (r["auroc"], r["tpr5"]) for s, r in enumerate(rows)}
    shared = rd(f"nesy/shared_eval_{tag}.json")
    for m, (model, var) in NESY.items():
        out[m] = {r["seed"]: (r["auroc_mahal"], r["tpr5"]) for r in shared
                  if r["model"] == model and r["variant"] == var}
    return out


def tpr_tie():
    """{tag: {model: {seed: TPR at exactly 5% FPR}}}: Table I protocol with the tie-aware threshold
    (round2/table1_tie.py, every sample)"""
    out = {}
    f = OUT / "table1_tie.json"     # Table I's own fits and flows, replayed exactly (round2/table1_tie.py)
    for tag, d in (json.loads(f.read_text()).items() if f.exists() else []):
        out[tag] = {m: {r["seed"]: r["tpr5_tie"] for r in o["rows"]} for m, o in d.items()}
    return out


def load(corpus):
    out = {}
    tt = tpr_tie()
    for tag in CORPORA[corpus]:
        f = OUT / f"openset_all_{tag}.json"
        if not f.exists():
            print(f"  missing {f.name}"); continue
        models, t1 = json.loads(f.read_text())["models"], table1(tag)
        for m, d in models.items():
            for r in d["rows"]:
                fam = r["families"].values()
                r["pooled_auroc"] = sum(v["n"] * v["auroc"] for v in fam) / sum(v["n"] for v in fam)
                r["t1_auroc"], r["t1_tpr5"] = t1[m][r["seed"]]
                r["t1_tpr5_tie"] = tt[tag][m][r["seed"]]
        out[tag] = models
    return out


def stream(*key):
    return np.random.default_rng(zlib.crc32("|".join(key).encode()))


def runs(data, model):
    """{sample: [rows]} for the samples where the model ran"""
    return {t: d[model]["rows"] for t, d in data.items() if model in d}


def sample_means(R, metric):
    return np.array([np.mean([r[metric] for r in rows]) for rows in R.values()])


def t_ci(x):
    if len(x) < 2:
        return [float("nan")] * 2
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return [float(x.mean() - h), float(x.mean() + h)]


def arrays(rows, metric, families):
    """per-run values (seeds,) or per-run, per-family values (seeds, F) plus family sizes"""
    if metric in FAMILY_METRICS:
        return np.array([[r["families"][f][FAMILY_METRICS[metric]] for f in families] for r in rows])
    if metric in POOLED:
        return np.array([[r["families"][f][POOLED[metric]] for f in families] for r in rows])
    return np.array([r[metric] for r in rows])


def hier_boot(Ra, Rb, metric, families, B, rng):
    """bootstrap of mean(a) (or mean(a) - mean(b) when Rb is given) over samples, seeds and families"""
    tags = [t for t in Ra if Rb is None or t in Rb]
    fam_level = metric in FAMILY_METRICS or metric in POOLED
    n = np.array([Ra[tags[0]][0]["families"][f]["n"] for f in families], float)
    A = {t: arrays(Ra[t], metric, families) for t in tags}
    Bm = {t: arrays(Rb[t], metric, families) for t in tags} if Rb is not None else None

    def one(X, fi):
        X = X[rng.integers(0, len(X), len(X))]
        if not fam_level:
            return X.mean()
        if metric in POOLED:
            w = n[fi]; return float((X[:, fi] * w).sum(1).mean() / w.sum())
        return X[:, fi].mean()

    out = np.empty(B)
    for b in range(B):
        ts = rng.choice(len(tags), len(tags))
        fi = rng.integers(0, len(families), len(families)) if fam_level else None
        out[b] = np.mean([one(A[tags[i]], fi) - (one(Bm[tags[i]], fi) if Bm is not None else 0.0) for i in ts])
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def summarise(corpus, B):
    data = load(corpus)
    if not data:
        return None
    models = list(next(iter(data.values())).keys())
    families = list(next(iter(next(iter(data.values())).values()))["rows"][0]["families"].keys())
    res = {"samples": list(data), "n_families": len(families), "models": {}, "contrasts": {}}
    for m in models:
        R = runs(data, m)
        o = {"n_samples": len(R), "n_runs": int(sum(len(v) for v in R.values()))}
        for k in METRICS:
            sm = sample_means(R, k)
            within = [np.var([r[k] for r in rows], ddof=1) for rows in R.values() if len(rows) > 1]
            o[k] = {"mean": float(sm.mean()), "per_sample": sm.tolist(),
                    "sd_seed": float(np.sqrt(np.mean(within))) if within else float("nan"),
                    "sd_sample": float(sm.std(ddof=1)) if len(sm) > 1 else float("nan"),
                    "ci_sample": t_ci(sm),
                    "ci_hier": hier_boot(R, None, k, families, B, stream(corpus, m, k)) if len(R) > 1 else None}
        res["models"][m] = o
    for a, b in CONTRASTS:
        if a not in models or b not in models:
            continue
        Ra, Rb = runs(data, a), runs(data, b)
        common = [t for t in Ra if t in Rb]
        o = {}
        for k in CONTRAST_METRICS:
            d = np.array([np.mean([r[k] for r in Ra[t]]) - np.mean([r[k] for r in Rb[t]]) for t in common])
            o[k] = {"mean": float(d.mean()), "per_sample": d.tolist(), "same_sign": int(max((d > 0).sum(), (d < 0).sum())),
                    "n": len(d), "ci_sample": t_ci(d),
                    "ci_hier": hier_boot({t: Ra[t] for t in common}, {t: Rb[t] for t in common}, k, families, B,
                                         stream(corpus, a, b, k))}
        res["contrasts"][f"{a} - {b}"] = o
    return res


def show(corpus, res):
    print(f"\n=== {corpus}: samples {res['samples']}, {res['n_families']} families")
    cols = ("w_f1", "t1_auroc", "t1_tpr5", "t1_tpr5_tie", "pooled_auroc", "eqfam_auroc", "eqfam_recall", "pooled_recall")
    print(f"{'model':14s} " + " ".join(f"{k:>34s}" for k in cols))
    for m, o in res["models"].items():
        cells = []
        for k in cols:
            x = o[k]; ci = x["ci_hier"] or [np.nan, np.nan]
            cells.append(f"{x['mean']:.3f} s{x['sd_seed']:.3f} S{x['sd_sample']:.3f} [{ci[0]:.3f},{ci[1]:.3f}]")
        print(f"{m:14s} " + " ".join(f"{c:>34s}" for c in cells))
    print("contrasts: mean diff, samples with the same sign, t-interval over samples, hierarchical bootstrap")
    for c, o in res["contrasts"].items():
        print(f"  {c:28s} " + " | ".join(
            f"{k} {x['mean']:+.3f} ({x['same_sign']}/{x['n']}) t[{x['ci_sample'][0]:+.3f},{x['ci_sample'][1]:+.3f}] "
            f"b[{x['ci_hier'][0]:+.3f},{x['ci_hier'][1]:+.3f}]" for k, x in o.items()
            if k in ("t1_auroc", "t1_tpr5", "t1_tpr5_tie", "pooled_auroc", "eqfam_auroc", "eqfam_recall")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=10000)
    args = ap.parse_args()
    out = {}
    for corpus in CORPORA:
        res = summarise(corpus, args.boot)
        if res:
            out[corpus] = res; show(corpus, res)
    dump("resample_summary.json", out)


if __name__ == "__main__":
    main()
