#!/usr/bin/env python3
# Duplicate-group-disjoint CTU-IoT-23 split: data/ctug/.
#
# The main split (ctuk) is random at the flow level, and most known test flows repeat a training vector.
# Here no model-input vector occurs in more than one of train, validation and test:
# 1. draw up to POOL_PER_CLASS flows per known class (C&C-HeartBeat: all of them) in the deterministic
#    order of 06_make_kfs_splits.py, and every flow of the nine held-out families (the main unknown pool).
# 2. duplicate group = identical vector over the grouping columns (numeric features exactly as stored, and
#    the raw conn_state/history/service strings). Groups are formed WITHOUT labels, so flows with conflicting
#    labels share a group.
# 3. each group goes wholly to train, validation or test with probability 0.70/0.15/0.15, from a hash of the
#    group key and the split seed (label-blind, independent of group size).
# 4. within each partition, draw the main split's class sizes (16,100 / 3,450 / 3,450 per class) at random.
# 5. categorical vocabularies and the random-forest feature selection (06_make_kfs_splits.py, 99% cumulative
#    importance) use the grouped training rows only.
# 6. the key uses every candidate column. On this pool the selected columns alone give exactly the same
#    groups (the dropped columns never separate two flows), so no model input (MLP/CBM list, or the NeSy-NIDS
#    list, which adds columns) crosses partitions. The audit checks this on the saved parquets.
# Writes data/ctug/ (same layout as data/ctuk/) and results/round2/grouped_split.json (partition sizes, class
# support, distinct vectors and groups, multi-class groups, residual overlap, unknown/known-train overlap).
#
# usage: python 09_make_group_splits.py [--split-seed 42] [--pool 1000000]
import argparse
import importlib
import json
import os
import sys
import warnings

import duckdb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from config import DB_PATH, KNOWN_CLASSES, UNKNOWN_PRIMARY, UNKNOWN_RARE, CAT_FEATURES, SAMPLES_PER_CLASS, \
    VAL_FRAC, TEST_FRAC, RANDOM_SEED

kfs = importlib.import_module("06_make_kfs_splits")
N_TEST = int(TEST_FRAC * SAMPLES_PER_CLASS)                     # 3,450
N_VAL = int(VAL_FRAC * SAMPLES_PER_CLASS)                       # 3,450
N_TRAIN = SAMPLES_PER_CLASS - N_TEST - N_VAL                    # 16,100
FRACS = (0.70, 0.85)                                            # train below 0.70, val below 0.85, else test


def group_keys(df, num_cols):
    """label-blind duplicate-group key: exact numeric values and raw categorical strings"""
    g = df[num_cols].copy()
    for c in CAT_FEATURES:
        g[c] = df[c].astype(str)
    return pd.util.hash_pandas_object(g, index=False).values.astype(np.uint64)


def unit_hash(keys, seed):
    """splitmix64 of (key + seed) mapped to [0, 1): the partition draw of each group"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        z = keys + np.uint64(seed) * np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    return (z >> np.uint64(11)).astype(np.float64) / float(1 << 53)


def partition(known, num_cols, seed):
    k = group_keys(known, num_cols)
    u = unit_hash(k, seed)
    part = np.where(u < FRACS[0], "train", np.where(u < FRACS[1], "val", "test"))
    rng = np.random.default_rng(seed)
    out = {}
    for p, n in (("train", N_TRAIN), ("val", N_VAL), ("test", N_TEST)):
        idx = []
        for lid in sorted(known.label_id.unique()):
            cand = np.where((part == p) & (known.label_id.values == lid))[0]
            if len(cand) < n:
                print(f"    WARNING: {p} class {lid}: only {len(cand)} flows (< {n})")
            idx.append(np.sort(rng.choice(cand, min(n, len(cand)), replace=False)))
        out[p] = known.iloc[np.concatenate(idx)].reset_index(drop=True)
    return out, k, part


def select(train, cands, rf_seed, n_trees):
    rf = RandomForestClassifier(n_estimators=n_trees, class_weight="balanced", n_jobs=-1, random_state=rf_seed)
    rf.fit(train[cands].values, train["label_id"].values)
    imp = pd.Series(rf.feature_importances_, index=cands).sort_values(ascending=False)
    cum = imp.cumsum() / imp.sum()
    return imp.index[:int((cum < kfs.CUM_IMPORTANCE).sum()) + 1].tolist(), imp


def vec_keys(df, cols):
    return pd.util.hash_pandas_object(df[cols], index=False).values


def audit(parts, unknown, feature_cols, nesy_cols, labels):
    """partition statistics on the saved rows; residual overlap on the final model inputs"""
    a = {"partition_sizes": {p: int(len(d)) for p, d in parts.items()}, "unknown_flows": int(len(unknown))}
    allk = pd.concat([d.assign(_p=p) for p, d in parts.items()], ignore_index=True)
    key = vec_keys(allk, feature_cols)
    ncls = pd.Series(allk.label_id.values).groupby(key).nunique()
    a["per_partition"] = {}
    for p, d in parts.items():
        kp = vec_keys(d, feature_cols)
        row = {}
        for lid in sorted(d.label_id.unique()):
            m = d.label_id.values == lid
            vc = pd.Series(kp[m]).value_counts()
            row[labels[lid]] = {"flows": int(m.sum()), "distinct_vectors": int(len(vc)),
                                "largest_vector_share": float(vc.iloc[0] / m.sum()),
                                "share_in_multiclass_vectors": float(pd.Series(kp[m]).map(ncls).gt(1).mean())}
        row["_all"] = {"distinct_vectors": int(len(np.unique(kp))),
                       "share_in_multiclass_vectors": float(pd.Series(kp).map(ncls).gt(1).mean())}
        a["per_partition"][p] = row
    a["residual_overlap"] = {}
    for tag, cols in (("model_inputs", feature_cols), ("nesy_inputs", nesy_cols)):
        tr = set(vec_keys(parts["train"], cols))
        a["residual_overlap"][tag] = {p: float(np.mean([x in tr for x in vec_keys(parts[p], cols)]))
                                      for p in ("val", "test")}
        a["residual_overlap"][tag]["val_test"] = float(np.mean(
            [x in set(vec_keys(parts["val"], cols)) for x in vec_keys(parts["test"], cols)]))
    tr = set(vec_keys(parts["train"], feature_cols))
    hit = np.array([x in tr for x in vec_keys(unknown, feature_cols)])
    a["unknown_overlap_with_known_train"] = {
        "all": float(hit.mean()),
        "per_family": {labels[l]: {"n": int((unknown.label_id.values == l).sum()),
                                   "share": float(hit[unknown.label_id.values == l].mean())}
                       for l in sorted(unknown.label_id.unique())}}
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-seed", type=int, default=RANDOM_SEED)
    ap.add_argument("--sample-seed", type=int, default=RANDOM_SEED)
    ap.add_argument("--rf-seed", type=int, default=RANDOM_SEED)
    ap.add_argument("--n-trees", type=int, default=300)
    ap.add_argument("--pool", type=int, default=1_000_000, help="known flows drawn per class before grouping")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    con = duckdb.connect(DB_PATH, read_only=True)
    cands = kfs.candidate_columns(con)
    known = pd.concat([kfs.pull(con, cands, c, args.pool, args.sample_seed) for c in KNOWN_CLASSES],
                      ignore_index=True)
    unknown = pd.concat([kfs.pull(con, cands, c, None, args.sample_seed) for c in UNKNOWN_PRIMARY + UNKNOWN_RARE],
                        ignore_index=True)
    labels = KNOWN_CLASSES + UNKNOWN_PRIMARY + UNKNOWN_RARE
    label_to_id = {l: i for i, l in enumerate(labels)}
    for df in (known, unknown):
        df["label_id"] = df["detailed_label"].map(label_to_id)
        df[cands] = df[cands].apply(pd.to_numeric, errors="coerce").fillna(-1).astype(np.float32)
    print(f"pool: {len(known):,} known ({known.detailed_label.value_counts().to_dict()}), {len(unknown):,} unknown")

    # one pass on every candidate column: a coarser key (the selected list) gives the same groups on this
    # pool (checked: 118,370 groups for 57, 33, 32 and 31 columns), and the audit verifies zero residual overlap
    parts, keys, part = partition(known, list(cands), args.split_seed)
    sel, imp = select(parts["train"], cands, args.rf_seed, args.n_trees)
    n_groups = len(np.unique(keys))
    fl = {p: float((part == p).mean()) for p in ("train", "val", "test")}
    for lid in sorted(known.label_id.unique()):
        m = known.label_id.values == lid
        vc = pd.Series(keys[m]).value_counts()
        top = vc.index[0]
        print(f"  {labels[lid]:14s} pool {m.sum():>9,} flows, {len(vc):>8,} groups, largest group {vc.iloc[0] / m.sum():.1%} "
              f"of the class -> {part[np.where(keys == top)[0][0]]}")
    history = [{"grouping_columns": len(cands), "groups_in_pool": int(n_groups), "pool_flow_share": fl,
                "selected": sel}]
    print(f"grouped on {len(cands)} numeric + 3 categorical: {n_groups:,} groups, pool flows train/val/test "
          f"{fl['train']:.2f}/{fl['val']:.2f}/{fl['test']:.2f}; selected {len(sel)} numeric features")
    train, val, test_known = parts["train"], parts["val"], parts["test"]

    cat_vocabs = {}
    for col in CAT_FEATURES:
        vals = sorted(train[col].dropna().unique().tolist())
        cat_vocabs[col] = {v: i + 1 for i, v in enumerate(vals)}
        for df in (train, val, test_known, unknown):
            df[col + "_id"] = df[col].map(cat_vocabs[col]).fillna(0).astype(np.float32)
    cat_ids = [c + "_id" for c in CAT_FEATURES]
    nesy_restore = [f for f in kfs.NESY_RULE_FEATURES if f not in sel]
    feature_cols, nesy_cols = sel + cat_ids, sel + nesy_restore + cat_ids

    name = "ctug" + args.tag
    out = os.path.join(ROOT, "data", name)
    os.makedirs(out, exist_ok=True)
    keep = cands + cat_ids + ["label_id", "detailed_label"]
    for split, df in (("train", train), ("val", val), ("test_known", test_known), ("test_unknown", unknown)):
        df[keep].to_parquet(os.path.join(out, f"{split}.parquet"), index=False)
    vocab = {"cat_vocabs": cat_vocabs, "label_to_id": label_to_id,
             "id_to_label": {str(i): l for l, i in label_to_id.items()},
             "known_classes": KNOWN_CLASSES, "unknown_primary": UNKNOWN_PRIMARY, "unknown_rare": UNKNOWN_RARE,
             "known_ids": [label_to_id[l] for l in KNOWN_CLASSES], "samples_per_class": SAMPLES_PER_CLASS,
             "sample_seed": args.sample_seed, "split_seed": args.split_seed, "pool_per_class": args.pool,
             "feature_cols": feature_cols, "nesy_feature_cols": nesy_cols, "n_features": len(feature_cols),
             "selection": {"method": "class-weighted RF on grouped known-class training rows",
                           "cum_importance": kfs.CUM_IMPORTANCE, "n_trees": args.n_trees, "rf_seed": args.rf_seed,
                           "importance": {k: float(v) for k, v in imp.items()}, "nesy_restored": nesy_restore},
             "grouping": {"key": "exact selected numeric features + raw conn_state/history/service, label-blind",
                          "fractions": [0.70, 0.15, 0.15], "iterations": history}}
    with open(os.path.join(out, "vocab.json"), "w") as f:
        json.dump(vocab, f, indent=2)
    print(f"saved data/{name}/ ({len(feature_cols)} features; NeSy restores {nesy_restore})")

    saved = {p: pd.read_parquet(os.path.join(out, f"{s}.parquet"))
             for p, s in (("train", "train"), ("val", "val"), ("test", "test_known"))}
    a = audit(saved, pd.read_parquet(os.path.join(out, "test_unknown.parquet")), feature_cols, nesy_cols, labels)
    a.update({"dataset": name, "pool_per_class": args.pool, "pool_class_flows": known.detailed_label.value_counts().to_dict(),
              "iterations": history})
    os.makedirs(os.path.join(ROOT, "results", "round2"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "round2", f"grouped_split{args.tag}.json"), "w") as f:
        json.dump(a, f, indent=2)
    print(json.dumps({k: a[k] for k in ("partition_sizes", "residual_overlap")}, indent=1))
    for p, row in a["per_partition"].items():
        print(p, {c: (v.get("flows"), v["distinct_vectors"], round(v.get("largest_vector_share", 0), 3),
                      round(v["share_in_multiclass_vectors"], 3)) for c, v in row.items()})
    print("unknown overlap with known train:", round(a["unknown_overlap_with_known_train"]["all"], 4))


if __name__ == "__main__":
    main()
