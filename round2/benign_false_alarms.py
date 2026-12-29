#!/usr/bin/env python3
# Total benign false alarms at the open-set threshold (5% target, tie-aware), on the frames of round2/openset_all.py.
# A benign known test flow raises an alarm if it is rejected as unknown OR passed and classified as a known attack:
#   rejected    share of benign flows rejected as unknown (the benign_rej of round2/budget_rates.py)
#   as_attack   share passed by the threshold and given a known-attack label
#   total       rejected + as_attack
# The 13 models of openset_all use its stored (C+1) confusions (expected counts); the 1D-CNN and LSTM are scored
# here with the adapter of round2/conventional_nids.py and checked against its stored known rejection.
# Writes results/round2/benign_false_alarms.json.
#
# usage: python -m round2.benign_false_alarms --device cuda:0
import argparse
import json

import numpy as np
import torch

from dsets import load_vocab
from round2.common import OUT, batched, dump, frames, tens
from round2.conventional_nids import load
from round2.openset_all import openset


def split(C, b):
    row = np.asarray(C)[b]
    n = row.sum()
    return {"rejected": float(row[-1] / n), "as_attack": float((n - row[-1] - row[b]) / n),
            "total": float((n - row[b]) / n), "n_benign": float(n)}


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    device = torch.device(ap.parse_args().device)
    budget = json.loads((OUT / "budget_rates.json").read_text())
    out = {}
    for ds in ("ctuk", "cicr", "ton"):
        fr, classes, _ = frames(ds)
        b = next(i for i, c in enumerate(classes) if "enign" in c or c.lower() == "normal")
        stored = json.loads((OUT / f"openset_all_{ds}.json").read_text())["models"]
        rows = {m: [split(r["confusion"], b) for r in v["rows"]] for m, v in stored.items()}
        cols = load_vocab(ds)["feature_cols"]
        T = lambda df: tens(df, cols, device)
        conv = json.loads((OUT / f"conventional_{ds}.json").read_text())["models"]
        for name in ("CNN1D", "LSTM"):
            rows[name] = []
            for s in range(5):
                m = load(ds, name, s, device)
                ad = {"emb": lambda df: batched(m.get_embedding, T(df), 1 << 15),
                      "pred": lambda df: batched(lambda X: m(X)[0], T(df), 1 << 15).argmax(1)}
                r = openset(fr, ad, len(classes))
                d = abs(r["known_rej"] - conv[name]["rows"][s]["known_rej"])
                assert d < 1e-3, (ds, name, s, d)
                rows[name].append(split(r["confusion"], b))
        out[ds] = {}
        for m, rs in rows.items():
            a = {k: [float(np.mean([r[k] for r in rs])), float(np.std([r[k] for r in rs]))] for k in rs[0]}
            if m in budget[ds]:
                assert abs(a["rejected"][0] - budget[ds][m]["5pct"]["benign_rej"][0]) < 1e-2, (ds, m)
            out[ds][m] = {"rows": rs, **a}
            print(f"[{ds}] {m:14s} n={int(a['n_benign'][0])} rejected {100*a['rejected'][0]:5.1f}  "
                  f"as attack {100*a['as_attack'][0]:5.1f}  total {100*a['total'][0]:5.1f} (sd {100*a['total'][1]:.1f})", flush=True)
    dump("benign_false_alarms.json", out)


if __name__ == "__main__":
    main()
