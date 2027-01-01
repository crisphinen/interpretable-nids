#!/usr/bin/env python3
# The shared-capture AUROC of round2/capture_auroc.py over the main sample and
# the four resampled training sets (ctuk, ctuk_r1..r4). Every sample holds the same unknown flows, but in a
# different row order, so the block labels are rebuilt per sample from its own query order and checked
# against the saved rows.
# Per sample and seed: AUROC of the known test flows against unknown flows from the recording blocks that
# begin 20 December 2018 and 10 January 2019 (blocks 9 and 11; "shared": both hold many known and many
# unknown flows) and against the other unknown flows, and the same two groups within C&C only. Each group
# is a draw of <=5,000 flows (one draw per sample, shared by all models).
# Interval of the NeSy-minus-MLP difference: hierarchical bootstrap over samples, then seeds within a sample
# (paired: one draw serves both models). Shared-capture unknowns are almost all C&C, so families are not
# resampled.
# Writes results/round2/capture_auroc_resample.json.
# usage: python round2/capture_auroc_resample.py [device]
import json
import sys
from multiprocessing import get_context

import duckdb
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, '.')
from round2.common import frames
from round2.openset_all import adapter
from cbm.evaluate import mahalanobis_scores
from config import DB_PATH, UNKNOWN_PRIMARY, UNKNOWN_RARE
from dsets import data_dir, load_vocab

dev = sys.argv[1] if len(sys.argv) > 1 else 'cpu'
SAMPLES = ['ctuk', 'ctuk_r1', 'ctuk_r2', 'ctuk_r3', 'ctuk_r4']
MODELS = ['MLPBaseline', 'NeSy', 'NeSy_a0.1', 'RuleOnly', 'SequentialCBM', 'JointCBM_g0']
MAJOR = {9, 11}
GROUPS = ('shared', 'other', 'cc_shared', 'cc_other')
CHECK = ['duration', 'Rate', 'orig_ip_bytes', 'IAT', 'Header_Length']


def blocks(ds, U):
    """recording block of each unknown row of this sample, in the row order of its test_unknown.parquet"""
    seed = load_vocab(ds)['sample_seed']
    con = duckdb.connect(DB_PATH, read_only=True)
    con.execute('set threads=4')
    P = pd.concat([con.execute(
        f"select ts, {', '.join(CHECK)}, detailed_label from preprocessed_sorted where detailed_label=? "
        f"order by hash(rowid,{seed})", [c]).df() for c in UNKNOWN_PRIMARY + UNKNOWN_RARE], ignore_index=True)
    assert (P.detailed_label.values == U.detailed_label.values).all(), ds
    for c in CHECK:
        x = pd.to_numeric(P[c], errors='coerce').fillna(-1).astype(np.float32).values
        assert (x == U[c].values).all(), (ds, c, 'rows do not match the saved unknown flows')
    B = pd.read_parquet('results/round2/unk_blocks.parquet')
    assert B.groupby('ts').blk.nunique().max() == 1
    blk = P.ts.map(B.drop_duplicates('ts').set_index('ts').blk)
    assert blk.notna().all(), ds
    return blk.values


def run_sample(ds):
    torch.set_num_threads(4)
    fr, _, _ = frames(ds)
    U = pd.read_parquet(data_dir(ds) / 'test_unknown.parquet')
    shared = np.isin(blocks(ds, U), list(MAJOR))
    cc = U.detailed_label.values == 'C&C'
    rng = np.random.default_rng(0)
    masks = (shared, ~shared, shared & cc, ~shared & cc)
    draws = {g: rng.choice(np.flatnonzero(m), min(5000, m.sum()), replace=False) for g, m in zip(GROUPS, masks)}
    kt, tr = fr['test_known'], fr['train']
    res = {}
    for name in MODELS:
        out = {g: [] for g in GROUPS}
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
        res[name] = out
        print(ds, name, {g: round(float(np.mean(v)), 3) for g, v in out.items()}, flush=True)
    return res


def boot_diff(res, a, b, group, n=10000, seed=0):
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


if __name__ == '__main__':
    with get_context('spawn').Pool(len(SAMPLES)) as pool:
        res = dict(zip(SAMPLES, pool.map(run_sample, SAMPLES, chunksize=1)))
    summary = {'means': {m: {g: float(np.mean([np.mean(res[ds][m][g]) for ds in SAMPLES])) for g in GROUPS}
                         for m in MODELS},
               'contrasts': {f'{a}-MLPBaseline': {g: boot_diff(res, a, 'MLPBaseline', g) for g in GROUPS}
                             for a in MODELS if a != 'MLPBaseline'},
               'raw': res}
    json.dump(summary, open('results/round2/capture_auroc_resample.json', 'w'), indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != 'raw'}, indent=1))
