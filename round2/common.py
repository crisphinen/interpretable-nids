# Shared helpers for the round-2 reviewer analyses (results/round2/).
# Frames and scorer are the deployed open-set protocol of cbm/run_openset.py, imported unchanged.
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import cbm.run_openset as ro
from cbm.concepts import concept_labels_for
from dsets import is_ctu, is_ton, load_vocab, data_dir

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "round2"
OUT.mkdir(parents=True, exist_ok=True)
_FRAMES = {}


def concept_labels(ds, df):
    return concept_labels_for(ds, df)


def known_ids(ds):
    v = load_vocab(ds)
    return v["known_ids"] if is_ctu(ds) else [v["label_to_id"][c] for c in v["known_classes"]]


def known_df(ds, split):
    """Every known-class flow of one split, with y remapped to 0..C-1 (the training order)."""
    ids = known_ids(ds)
    remap = {o: i for i, o in enumerate(sorted(ids))}
    df = pd.read_parquet(data_dir(ds) / f"{split}.parquet")
    df = df[df.label_id.isin(ids)].reset_index(drop=True)
    df["y"] = df.label_id.map(remap)
    return df


def frames(ds):
    """The deployed open-set frames (train <=20k, val, 5,000 known test, <=3,000 per held-out family)."""
    if ds not in _FRAMES:
        _FRAMES[ds] = ro.load_frames(ds)
    return _FRAMES[ds]


def codes(C):
    """Binary matrix (N, K) -> integer pattern code per row."""
    B = (np.asarray(C) > 0.5).astype(np.int64)
    return B @ (1 << np.arange(B.shape[1], dtype=np.int64))


@torch.no_grad()
def batched(fn, X, bs=1 << 20):  # one batch, as the paper scripts (GPU results depend on batch size)
    out = [fn(X[i:i + bs]) for i in range(0, len(X), bs)]
    return torch.cat(out).cpu().numpy() if isinstance(out[0], torch.Tensor) else np.concatenate(out)


def tens(df, cols, device):
    return torch.tensor(df[cols].values.astype(np.float32), device=device)


def mean_std(vals):
    vals = np.asarray(vals, dtype=float)
    return float(vals.mean()), float(vals.std())


def dump(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2, default=float))
    print(f"wrote {OUT / name}")


# Tie-aware rejection threshold. tau is the 95th percentile of the calibration scores, as in the paper.
# When many flows share the score at tau (duplicate CTU feature vectors, NeSy's binary rule vectors, RF's
# 1 - max p), "> tau" and ">= tau" can reject very different shares. The randomised threshold rejects a flow
# at tau with probability q, chosen so that the calibration flows are rejected at exactly the target rate;
# every rate below is the expected value under that rule, so no random draw is involved. Scores within a
# relative 1e-6 of tau count as tied (identical inputs can differ in the last bits across batches).
TIE_RTOL = 1e-6


def tie_threshold(cal, target=0.05):
    """(tau, q): reject s > tau, and s tied with tau with probability q"""
    cal = np.asarray(cal, np.float64)
    tau = float(np.percentile(cal, 100 * (1 - target)))
    at = np.isclose(cal, tau, rtol=TIE_RTOL, atol=0)
    above = (cal > tau) & ~at
    q = float(np.clip((target - above.mean()) / at.mean(), 0, 1)) if at.any() else 0.0
    return tau, q


def reject_weight(s, tau, q):
    """per-flow probability of rejection under the tie-aware threshold"""
    s = np.asarray(s, np.float64)
    at = np.isclose(s, tau, rtol=TIE_RTOL, atol=0)
    return np.where(at, q, (s > tau).astype(np.float64))
