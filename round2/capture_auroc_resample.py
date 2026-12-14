#!/usr/bin/env python3
# Round-2 pre-submission check: the shared-capture AUROC of round2/capture_auroc.py over the main sample and
# the four resampled training sets (ctuk, ctuk_r1..r4; the unknown flows are the same in every sample).
# Per sample and seed: AUROC of the known test flows against unknown flows from recording blocks that also
# hold >=1,000 known-sample flows (Dec 2018, Jan 2019; "shared") and against the other unknown flows,
# each an equal-size draw of <=5,000 flows (one draw per sample, shared by all models).
# Interval of the NeSy-minus-MLP difference: hierarchical bootstrap over samples, then seeds within a sample
# (paired: one draw serves both models). Shared-capture unknowns are almost all C&C, so families are not
# resampled.
# Writes results/round2/capture_auroc_resample.json.
# usage: python round2/capture_auroc_resample.py [device]
import json
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, '.')
from round2.common import frames
from round2.openset_all import adapter
from cbm.evaluate import mahalanobis_scores
from dsets import data_dir

dev = sys.argv[1] if len(sys.argv) > 1 else 'cpu'
SAMPLES = ['ctuk', 'ctuk_r1', 'ctuk_r2', 'ctuk_r3', 'ctuk_r4']
MODELS = ['MLPBaseline', 'NeSy', 'NeSy_a0.1', 'RuleOnly', 'SequentialCBM', 'JointCBM_g0']
MAJOR = {9, 11}
B = pd.read_parquet('results/round2/unk_blocks.parquet').reset_index(drop=True)
res = {}   # res[sample][model][group] = list over seeds
for ds in SAMPLES:
    fr, _, _ = frames(ds)
    U = pd.read_parquet(data_dir(ds) / 'test_unknown.parquet')
    assert (B.detailed_label.values == U.detailed_label.values).all()
    shared = B.blk.isin(MAJOR).values
    rng = np.random.default_rng(0)
    draws = {g: rng.choice(np.flatnonzero(m), min(5000, m.sum()), replace=False)
             for g, m in [('shared', shared), ('other', ~shared)]}
    kt, tr = fr['test_known'], fr['train']
    res[ds] = {}
    for name in MODELS:
        out = {'shared': [], 'other': []}
        for s in range(5):
            ad = adapter(ds, name, s, dev)
            if ad is None:
                break
            Etr = ad['emb'](tr)
            sk = mahalanobis_scores(Etr, ad['emb'](kt), tr.y.values)
            su = mahalanobis_scores(Etr, ad['emb'](U), tr.y.values)
            for g, idx in draws.items():
                y = np.r_[np.zeros(len(sk)), np.ones(len(idx))]
                out[g].append(float(roc_auc_score(y, np.r_[sk, su[idx]])))
        res[ds][name] = out
        print(ds, name, {g: round(float(np.mean(v)), 3) for g, v in out.items()}, flush=True)


def boot_diff(a, b, group, n=10000, seed=0):
    """hierarchical bootstrap of mean(a - b): samples, then seeds within a sample (paired)."""
    rng = np.random.default_rng(seed)
    D = [np.array(res[ds][a][group]) - np.array(res[ds][b][group]) for ds in SAMPLES]
    est = float(np.mean([d.mean() for d in D]))
    bs = np.empty(n)
    for i in range(n):
        pick = rng.integers(0, len(D), len(D))
        bs[i] = np.mean([D[j][rng.integers(0, len(D[j]), len(D[j]))].mean() for j in pick])
    return {'diff': est, 'ci': [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            'per_sample': [float(d.mean()) for d in D], 'positive_samples': int(sum(d.mean() > 0 for d in D))}


summary = {'means': {m: {g: float(np.mean([np.mean(res[ds][m][g]) for ds in SAMPLES])) for g in ('shared', 'other')}
                     for m in MODELS},
           'contrasts': {f'{a}-MLPBaseline': {g: boot_diff(a, 'MLPBaseline', g) for g in ('shared', 'other')}
                         for a in MODELS if a != 'MLPBaseline'},
           'raw': res}
json.dump(summary, open('results/round2/capture_auroc_resample.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in summary.items() if k != 'raw'}, indent=1))
