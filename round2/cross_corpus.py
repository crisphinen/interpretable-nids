#!/usr/bin/env python3
# Round-2 analysis (reviewer 2 question 8): cross-corpus transfer between CTU-IoT-23 and TON_IoT.
# Both corpora are Zeek conn records, so a model can be trained on one and applied to the other if it
# reads only the fields both carry. Classes: the two each corpus shares, benign (CTU Benign, TON normal)
# and DDoS (CTU DDoS, TON ddos), from the main splits (ctuk, ton).
# Input (identical on both corpora): log1p of duration, bytes, packets and IP bytes each way and missed
# bytes (Zeek "-" = 0), one-hot protocol, connection state and service (http, ssl, dns, other).
# Concepts: the shared Zeek vocabulary (cbm/concepts.py, TON_CONCEPTS), computed from the raw fields.
# Each model is trained and early-stopped on the source corpus (train/val) and evaluated on the source
# test flows (in-corpus) and on the target corpus test flows (cross-corpus). Models: MLP, JointCBM,
# SequentialCBM, HybridCBM (cbm/model.py, same training as cbm/train.py), DT and RF on the same input,
# and the concept-pattern lookup (majority class of each 8-concept pattern on the source training flows,
# the vocabulary-ceiling classifier; unseen patterns get the source majority class).
# Adaptation: last-layer retraining (round2/period_adapt.py) on N labelled target flows per class
# (from the target train split) plus an equal number of source flows (replay), five draws.
# Writes results/round2/cross_corpus.json.
#
# usage: python -m round2.cross_corpus --device cuda:0
import argparse
import json

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.tree import DecisionTreeClassifier

import cbm.train as T
from cbm.concepts import TON_CONCEPTS, zeek_concepts
from cbm.model import MLPBaseline, JointCBM, SequentialCBM, HybridCBM
from dsets import data_dir, load_vocab
from round2.common import ROOT, dump
from round2.period_adapt import retrain_head

NUM = ["duration", "bytes_o", "bytes_r", "missed", "pkts_o", "ipb_o", "pkts_r", "ipb_r"]
PROTOS = ["tcp", "udp", "icmp"]
STATES = ["OTH", "REJ", "RSTO", "RSTOS0", "RSTR", "RSTRH", "S0", "S1", "S2", "S3", "SF", "SH", "SHR"]
SERVICES = ["http", "ssl", "dns"]
CLASSES = ["benign", "ddos"]
SEEDS = [0, 1, 2]
ADAPT_N = [50, 500]
N_DRAWS = 5


def ctu_raw(split):
    v = load_vocab("ctuk")
    df = pd.read_parquet(data_dir("ctuk") / f"{split}.parquet")
    df = df[df.label_id.isin([0, 2])].reset_index(drop=True)
    dec = {c: {i: s for s, i in v["cat_vocabs"][c].items()} for c in ("conn_state", "service")}
    pos = lambda c: np.maximum(df[c].values.astype(np.float64), 0.0)
    return pd.DataFrame({
        "duration": pos("duration"), "bytes_o": pos("orig_bytes"), "bytes_r": pos("resp_bytes"),
        "missed": pos("missed_bytes"), "pkts_o": pos("orig_pkts"), "ipb_o": pos("orig_ip_bytes"),
        "pkts_r": pos("resp_pkts"), "ipb_r": pos("resp_ip_bytes"),
        "proto": df.Protocol_Type.map({6.0: "tcp", 17.0: "udp", 0.0: "icmp"}).fillna("").values,
        "state": df.conn_state_id.map(dec["conn_state"]).fillna("").values,
        "service": df.service_id.map(dec["service"]).fillna("").values,
        "y": (df.label_id.values == 2).astype(np.int64)})


def ton_raw(split):
    v = load_vocab("ton")
    df = pd.read_parquet(data_dir("ton") / f"{split}.parquet")
    df = df[df.label_id.isin([0, 2])].reset_index(drop=True)
    zi = {c: i for i, c in enumerate(v["numeric_zscored"])}
    inv = lambda c: np.maximum(np.round(df[c].values.astype(np.float64) * v["scaler_scale"][zi[c]]
                                        + v["scaler_mean"][zi[c]]), 0.0)
    dec = {c: {i: s for s, i in v["cat_vocabs"][c].items()} for c in ("proto",)}
    return pd.DataFrame({
        "duration": df.raw_duration.values.astype(np.float64), "bytes_o": inv("src_bytes"),
        "bytes_r": inv("dst_bytes"), "missed": inv("missed_bytes"),
        "pkts_o": df.raw_src_pkts.values.astype(np.float64), "ipb_o": inv("src_ip_bytes"),
        "pkts_r": df.raw_dst_pkts.values.astype(np.float64), "ipb_r": inv("dst_ip_bytes"),
        "proto": df.proto_id.map(dec["proto"]).fillna("").values,
        "state": df.raw_conn_state.values, "service": df.raw_service.values,
        "y": (df.label_id.values == 2).astype(np.int64)})


def encode(r):
    X = [np.log1p(r[c].values)[:, None] for c in NUM]
    X += [(r.proto.values == p)[:, None] for p in PROTOS]
    X += [(r.state.values == s)[:, None] for s in STATES]
    svc = r.service.values
    X += [(svc == s)[:, None] for s in SERVICES]
    X += [(~pd.Series(svc).isin(SERVICES + ["", "-"]).values)[:, None]]
    X = np.hstack(X).astype(np.float32)
    C = zeek_concepts(r.duration.values, r.pkts_o.values, r.pkts_r.values, r.state.values, svc)
    return X, r.y.values, C


def load(corpus):
    f = ctu_raw if corpus == "ctu" else ton_raw
    return {s: encode(f(s)) for s in ("train", "val", "test_known")}


def mf1(y, p):
    return float(f1_score(y, p, average="macro"))


def recall(y, p):
    return {c: float((p[y == k] == k).mean()) for k, c in enumerate(CLASSES)}


def train_neural(name, data, seed, device):
    torch.manual_seed(seed); np.random.seed(seed)
    (Xtr, ytr, Ctr), (Xva, yva, Cva) = data["train"], data["val"]
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    norm = lambda X: (X - mu) / sd
    tr = T.make_loader(*T.make_tensors(norm(Xtr), ytr, Ctr, device))
    va = T.make_loader(*T.make_tensors(norm(Xva), yva, Cva, device), shuffle=False)
    d, k, n = Xtr.shape[1], len(TON_CONCEPTS), len(CLASSES)
    if name == "MLPBaseline":
        m = T.train_joint(MLPBaseline(d, n).to(device), tr, va, device, name)
    elif name == "SequentialCBM":
        m = SequentialCBM(d, k, n).to(device)
        m = T.train_joint(m, tr, va, device, name, concept_only=True)
        m = T.train_classifier_stage2(m, tr, va, device, name)
    else:
        cls = {"JointCBM": JointCBM, "HybridCBM": HybridCBM}[name]
        m = T.train_joint(cls(d, k, n).to(device), tr, va, device, name)
    m.eval()
    return m, norm


@torch.no_grad()
def predict(m, norm, X, device):
    logits, c = m(torch.tensor(norm(X), device=device))
    return logits.argmax(1).cpu().numpy(), (None if c is None else c.cpu().numpy())


def pattern_lookup(Ctr, ytr):
    codes = lambda C: (C > 0.5).astype(np.int64) @ (1 << np.arange(C.shape[1]))
    tab = pd.Series(ytr).groupby(codes(Ctr)).agg(lambda s: s.value_counts().idxmax())
    major = int(pd.Series(ytr).value_counts().idxmax())
    return lambda C: pd.Series(codes(C)).map(tab).fillna(major).astype(int).values


def evaluate(pred, Xs, ys, Xt, yt):
    ps, pt = pred(Xs), pred(Xt)
    return {"f1_in": mf1(ys, ps), "f1_cross": mf1(yt, pt), "recall_in": recall(ys, ps),
            "recall_cross": recall(yt, pt)}


def adapt(m, norm, src, tgt, n, device, seed):
    """last-layer retraining on n target flows per class plus n source flows per class (replay)"""
    rng = np.random.default_rng(seed)
    (Xs, ys, _), (Xt, yt, _) = src["train"], tgt["train"]
    pick = lambda y: np.concatenate([rng.choice(np.flatnonzero(y == k), n, replace=False) for k in (0, 1)])
    it, is_ = pick(yt), pick(ys)
    X = np.vstack([Xt[it], Xs[is_]]); y = np.concatenate([yt[it], ys[is_]])
    state = {k: v.clone() for k, v in m.state_dict().items()}
    xt = torch.tensor(norm(X), device=device)
    retrain_head(m, lambda Z: m(Z)[0], m.classifier, xt, y, seed=seed)
    m.eval()
    Xe, ye, _ = tgt["test_known"]
    p, _ = predict(m, norm, Xe, device)
    out = {"f1_cross": mf1(ye, p), "recall_cross": recall(ye, p)}
    m.load_state_dict(state)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    device = torch.device(a.device if torch.cuda.is_available() else "cpu")
    data = {c: load(c) for c in ("ctu", "ton")}
    out = {"classes": CLASSES, "concepts": TON_CONCEPTS, "n": {}, "concept_prevalence": {}, "runs": {}}
    for c, d in data.items():
        out["n"][c] = {s: {k: int((v[1] == i).sum()) for i, k in enumerate(CLASSES)} for s, v in d.items()}
        Xt, yt, Ct = d["test_known"]
        out["concept_prevalence"][c] = {k: {nm: float(Ct[yt == i, j].mean()) for j, nm in enumerate(TON_CONCEPTS)}
                                        for i, k in enumerate(CLASSES)}
    for src, tgt in (("ctu", "ton"), ("ton", "ctu")):
        S, G = data[src], data[tgt]
        (Xs, ys, Cs), (Xt, yt, Ct) = S["test_known"], G["test_known"]
        res = {}
        look = pattern_lookup(S["train"][2], S["train"][1])
        res["PatternLookup"] = evaluate(look, Cs, ys, Ct, yt)
        # true-pattern lookup fitted on the target itself: the ceiling of the shared vocabulary there
        look_t = pattern_lookup(G["train"][2], G["train"][1])
        res["PatternLookup"]["f1_cross_target_fitted"] = mf1(yt, look_t(Ct))
        for nm, cls in (("DT", DecisionTreeClassifier), ("RF", RandomForestClassifier)):
            runs = []
            for s in SEEDS:
                kw = {"n_estimators": 300, "n_jobs": -1} if nm == "RF" else {}
                f = cls(random_state=s, **kw).fit(S["train"][0], S["train"][1])
                runs.append(evaluate(f.predict, Xs, ys, Xt, yt))
            res[nm] = runs
        for nm in ("MLPBaseline", "JointCBM", "SequentialCBM", "HybridCBM"):
            runs = []
            for s in SEEDS:
                print(f"== {src}->{tgt} {nm} seed {s}", flush=True)
                m, norm = train_neural(nm, S, s, device)
                r = evaluate(lambda X: predict(m, norm, X, device)[0], Xs, ys, Xt, yt)
                ps, cs = predict(m, norm, Xs, device)
                pt, ct = predict(m, norm, Xt, device)
                if cs is not None:
                    r["concept_acc_in"] = float(((cs > 0.5) == (Cs > 0.5)).mean())
                    r["concept_acc_cross"] = float(((ct > 0.5) == (Ct > 0.5)).mean())
                    r["concept_acc_cross_each"] = {k: float(((ct[:, j] > 0.5) == (Ct[:, j] > 0.5)).mean())
                                                   for j, k in enumerate(TON_CONCEPTS)}
                    # concept replacement on the target: true concepts into the concept-to-class head
                    if nm in ("JointCBM", "SequentialCBM"):
                        with torch.no_grad():
                            pr = m.classifier(torch.tensor(Ct, device=device)).argmax(1).cpu().numpy()
                        r["f1_cross_true_concepts"] = mf1(yt, pr)
                r["adapt"] = {str(n): [adapt(m, norm, S, G, n, device, 100 * s + k) for k in range(N_DRAWS)]
                              for n in ADAPT_N}
                runs.append(r)
            res[nm] = runs
        out["runs"][f"{src}->{tgt}"] = res
    dump("cross_corpus.json", out)


if __name__ == "__main__":
    main()
