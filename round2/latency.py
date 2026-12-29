#!/usr/bin/env python3
# Per-flow (batch-1) inference latency and parameter counts on one CPU thread, for the Discussion's
# computational-cost paragraph. Times the class prediction of the deployed models (seed 0) on single known
# test flows: median over 3,000 calls after 300 warm-up calls. Runs on the main split (ctuk, the 31-feature
# list; NeSy-NIDS reads 33 columns) and on ctuko (the submitted 37-feature list) for comparison.
# usage: python -m round2.latency
import json
import time

import numpy as np
import torch

import cbm.run_openset as ro
from dsets import nesy_feature_cols
from nesy.evaluate import load_model as load_nesy, K_EVAL
from round2.common import ROOT, known_df, tens

torch.set_num_threads(1)
N_WARM, N = 300, 3000


def time_fn(fn, X):
    with torch.no_grad():
        for i in range(N_WARM):
            fn(X[i % len(X)][None])
        t = []
        for i in range(N):
            x = X[i % len(X)][None]
            t0 = time.perf_counter(); fn(x); t.append(time.perf_counter() - t0)
    return float(np.median(t) * 1e6)


out = {}
for ds in ("ctuk", "ctuko"):
    df = known_df(ds, "test_known").sample(2000, random_state=0)
    res = {}
    for name in ("MLPBaseline", "JointCBM_g0"):
        _, logit, cols = ro.model_fns(ds, name, 0, "cpu")
        X = tens(df, cols, "cpu")
        res[name] = {"us": time_fn(logit, X), "n_features": len(cols)}
    m, _ = load_nesy(ROOT / "results" / "nesy" / f"{ds}_nesy_s0.pt", torch.device("cpu"))
    cols = nesy_feature_cols(ds)
    X = tens(df, cols, "cpu")
    res["NeSy"] = {"us": time_fn(lambda x: m(x, k=K_EVAL)[0], X), "n_features": len(cols),
                   "params": sum(p.numel() for p in m.parameters())}
    out[ds] = res
    print(ds, json.dumps(res), flush=True)
json.dump(out, open(ROOT / "results" / "round2" / "latency.json", "w"), indent=1)
