#!/usr/bin/env python3
# TON_IoT concept is_incomplete_handshake: its conn_state set {S0,S1,REJ,RSTOS0,RSTRH,SH,SHR} includes S1,
# which Zeek defines as "Connection established, not terminated". Reported on the known test split:
#   s1_share_of_positive       share of the concept's positive flows whose state is S1
#   by class                   share of flows on which the concept is true, share in state S1, and their ratio
#   vocabulary ceiling         accuracy of the majority-class lookup on the eight declared concepts, with the
#                              concept as defined and with S1 taken out of it (labels only, nothing retrained)
# Writes results/round2/ton_s1_share.json.
#
# usage: python -m round2.ton_s1_share
import numpy as np
import pandas as pd

from cbm.concepts import TON_CONCEPTS, ton_concept_labels
from dsets import data_dir, load_vocab
from round2.common import dump


def ceiling(C, y):
    key = C.dot(1 << np.arange(C.shape[1]))
    return float(sum(np.bincount(y[key == k]).max() for k in np.unique(key)) / len(y))


def main():
    names = {i: l for l, i in load_vocab("ton")["label_to_id"].items()}
    df = pd.read_parquet(data_dir("ton") / "test_known.parquet")
    y = df.label_id.values
    C = ton_concept_labels(df).astype(int)
    j = TON_CONCEPTS.index("is_incomplete_handshake")
    s1 = df.raw_conn_state.eq("S1").values
    pos = C[:, j] == 1
    C_no_s1 = C.copy()
    C_no_s1[s1, j] = 0
    by_class = {}
    for k in np.unique(y):
        m = y == k
        by_class[names[k]] = {"concept_true": float(pos[m].mean()), "s1": float(s1[m].mean()),
                              "s1_share_of_positive": float(s1[m & pos].mean()) if (m & pos).any() else None}
    out = {"n": int(len(df)), "concept_true": float(pos.mean()), "s1_share_of_positive": float(s1[pos].mean()),
           "by_class": by_class, "ceiling": ceiling(C, y), "ceiling_without_s1": ceiling(C_no_s1, y)}
    print(f"concept true on {out['concept_true']:.3f} of known test flows, {out['s1_share_of_positive']:.3f} of these in S1")
    for c, r in by_class.items():
        print(f"  {c:10s} concept true {r['concept_true']:.3f}  S1 {r['s1']:.3f}  S1 share of positive {r['s1_share_of_positive']:.3f}")
    print(f"vocabulary ceiling {out['ceiling']:.4f}, without S1 {out['ceiling_without_s1']:.4f}")
    dump("ton_s1_share.json", out)


if __name__ == "__main__":
    main()
