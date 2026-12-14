#!/usr/bin/env python3
# Round-2 analysis C (reviewer 2 questions 5 and 7): explanations of individual decisions, and whether
# they state causes of the model's behaviour or correlations.
#
# 1. Exact decompositions (every flow of the deployed open-set frames, five seeds)
#    SequentialCBM   class margin (predicted minus runner-up logit) = bias term + one term per concept
#                    ((w_p - w_q) * c_j; the classifier is linear in the 8 concepts). Reported: whether the
#                    thresholded concepts give the same class, whether the top concept of the explanation
#                    is true of the flow (predicted = declared value), the smallest number of concept
#                    flips that changes the class (exhaustive over the 256 binary patterns).
#    NeSy-NIDS       margin = rule terms (alpha * W[:, j] * s_j * sigmoid(importance_j)) + rule bias +
#                    neural term; whether the rule terms alone decide the class.
#    Rejection       the open-set score is a squared Mahalanobis distance d = delta' P delta to the
#                    nearest class mean (shared covariance), so d = sum_j delta_j (P delta)_j: one term
#                    per concept (CBM) or per hard rule (NeSy). Reported for flows rejected at tau (tie-aware,
#                    round2/common.py; flows tied with tau weighted by their rejection probability): the
#                    share of d carried by the top term and the number of terms needed for 80% of d.
# 2. Feature-transplant test (CBMs with concept outputs: SequentialCBM, JointCBM gamma=0, HybridCBM)
#    A concept is a statement about raw features (cbm/concepts.py). For concept j and a known test flow,
#    take a training flow with the opposite declared value of j (donor) and either
#      (a) copy the features that define j: the declared concept flips, or
#      (b) copy every model input that defines NO concept: no declared concept changes.
#    A concept output that reads its definition follows (a) and ignores (b); one that reads correlates
#    of the class ignores (a) and follows (b).
#    Also: does the concept-level what-if (classifier on the predicted concepts with c_j set to its new
#    declared value) predict the class the model actually outputs for the edited flow?
#    Concepts whose defining features are not all model inputs are flagged (the model can only infer them
#    from correlates).
# 3. Worked examples: seed 0, one flow per outcome (known correct, known wrong, held-out rejected,
#    held-out accepted) for SequentialCBM and NeSy-NIDS, written as text to results/round2/explain_examples_{ds}.md.
# Writes results/round2/explain_flows_{ds}.json.
#
# usage: python -m round2.explain_flows --datasets ctuk cicr ton --device cpu
import argparse
from itertools import product

import numpy as np
import pandas as pd
import torch

from cbm.concepts import concept_names_for
from dsets import load_vocab, is_ctu, is_ton, nesy_feature_cols
from nesy.evaluate import load_model as load_nesy, K_EVAL
from round2.common import OUT, ROOT, frames, known_df, concept_labels, tens, mean_std, dump, tie_threshold, reject_weight
from round2.concept_fidelity import load_cbm
from round2.nesy_influence import branches

NESY_RES = ROOT / "results" / "nesy"
CONCEPT_MODELS = ["SequentialCBM", "JointCBM_g0", "HybridCBM"]
SEEDS = range(5)
# raw columns each declared concept reads (cbm/concepts.py); TON concepts read the raw_* columns, whose
# model-input counterparts are transplanted with them
CONCEPT_FEATURES = {
    "ctu": {"is_beaconing": ["IAT", "Rate"], "is_high_rate": ["Rate"], "is_syn_heavy": ["syn_count"],
            "is_short_connection": ["duration"], "is_persistent": ["duration"],
            "is_asymmetric": ["resp_pkts", "orig_pkts"], "is_single_packet_probe": ["orig_pkts"],
            "is_incomplete_handshake": ["syn_count", "fin_count"]},
    "cic": {"is_high_rate": ["rate"], "is_syn_flood": ["syn_count"], "is_udp_dominant": ["tcp"],
            "is_short_connection": ["iat"], "is_large_payload": ["avg"], "is_port_scan": ["rst_count"],
            "is_high_variance": ["variance"], "is_persistent": ["fin_count"]},
    "ton": {"is_high_rate": ["raw_duration", "raw_src_pkts", "raw_dst_pkts"],
            "is_short_connection": ["raw_duration"], "is_persistent": ["raw_duration"],
            "is_asymmetric": ["raw_dst_pkts", "raw_src_pkts"], "is_single_packet_probe": ["raw_src_pkts"],
            "is_incomplete_handshake": ["raw_conn_state"], "is_responsive": ["raw_dst_pkts"],
            "is_web_service": ["raw_service"]},
}
TON_MIRROR = {"raw_duration": "duration", "raw_src_pkts": "src_pkts", "raw_dst_pkts": "dst_pkts",
              "raw_conn_state": "conn_state_id", "raw_service": "service_id"}


def corpus(ds):
    return "ton" if is_ton(ds) else "ctu" if is_ctu(ds) else "cic"


def concept_cols(ds, name):
    cols = CONCEPT_FEATURES[corpus(ds)][name]
    return cols + [TON_MIRROR[c] for c in cols if c in TON_MIRROR] if is_ton(ds) else cols


def mahal_parts(Etr, ytr, E, eps=1e-4):
    """per-term decomposition of the per-class Mahalanobis score of cbm.evaluate.mahalanobis_scores:
    returns score (min over classes), nearest class, and the (N, K) terms summing to the score"""
    classes = np.unique(ytr)
    res = np.concatenate([Etr[ytr == c] - Etr[ytr == c].mean(0) for c in classes])
    P = np.linalg.pinv(np.cov(res.T) + eps * np.eye(res.shape[1]))
    mus = np.stack([Etr[ytr == c].mean(0) for c in classes])
    D = np.stack([np.sum((E - mu) @ P * (E - mu), 1) for mu in mus], 1)
    k = D.argmin(1)
    delta = E - mus[k]
    terms = delta * (delta @ P)
    return D.min(1), classes[k], terms, mus


def term_stats(terms, score):
    """share of the distance carried by the largest term, and terms needed to reach 80% (positive terms)"""
    pos = np.clip(terms, 0, None)
    srt = -np.sort(-pos, 1)
    cum = np.cumsum(srt, 1) / np.clip(score[:, None], 1e-12, None)
    return srt[:, 0] / np.clip(score, 1e-12, None), (cum < 0.8).sum(1) + 1


# ---------------------------------------------------------------- SequentialCBM decomposition
@torch.no_grad()
def seq_decompose(m, X):
    c = m.get_embedding(X)
    L = m.classifier(c)
    top2 = L.topk(2, 1).indices
    p, q = top2[:, 0], top2[:, 1]
    W, b = m.classifier.weight, m.classifier.bias
    contrib = (W[p] - W[q]) * c
    base = b[p] - b[q]
    margin = L.gather(1, p[:, None]).squeeze(1) - L.gather(1, q[:, None]).squeeze(1)
    assert torch.allclose(contrib.sum(1) + base, margin, atol=1e-4)
    return c.cpu().numpy(), L.cpu().numpy(), p.cpu().numpy(), q.cpu().numpy(), contrib.cpu().numpy(), base.cpu().numpy()


@torch.no_grad()
def pattern_classes(m, K, device):
    pats = torch.tensor(list(product([0.0, 1.0], repeat=K)), device=device)
    return pats.cpu().numpy().astype(int), m.classifier(pats).argmax(1).cpu().numpy()


def min_flips(hard, pats, pcls, cls):
    """smallest Hamming distance from each flow's binary pattern to a pattern of another class"""
    ham = (hard[:, None, :] != pats[None, :, :]).sum(2)
    ham = np.where(pcls[None, :] != cls[:, None], ham, 99)
    return ham.min(1), ham.argmin(1)


@torch.no_grad()
def seq_analysis(ds, device):
    fr, classes, _ = frames(ds)
    cols = load_vocab(ds)["feature_cols"]
    names = concept_names_for(ds)
    rows = []
    for s in SEEDS:
        m = load_cbm(ds, "SequentialCBM", s, device)
        Xk = tens(fr["test_known"], cols, device)
        c, L, p, q, contrib, base = seq_decompose(m, Xk)
        hard = (c > 0.5).astype(int)
        D = concept_labels(ds, fr["test_known"]).astype(int)
        with torch.no_grad():
            hard_cls = m.classifier(torch.tensor(hard, dtype=torch.float32, device=device)).argmax(1).cpu().numpy()
        top = contrib.argmax(1)
        pats, pcls = pattern_classes(m, len(names), device)
        flips, _ = min_flips(hard, pats, pcls, hard_cls)
        # rejection in concept space
        Etr = m.get_embedding(tens(fr["train"], cols, device)).cpu().numpy()
        Ev = m.get_embedding(tens(fr["val"], cols, device)).cpu().numpy()
        Eu = m.get_embedding(tens(fr["unknown"], cols, device)).cpu().numpy()
        ytr = fr["train"].y.values
        tau, q = tie_threshold(mahal_parts(Etr, ytr, Ev)[0])
        su, ku, tu, _ = mahal_parts(Etr, ytr, Eu)
        w = reject_weight(su, tau, q)          # tie-aware rejection probability; statistics over rejected flows are
        rej = w > 0                            # weighted by it (expected values)
        wr = w[rej]
        share, n80 = term_stats(tu[rej], su[rej])
        Du = concept_labels(ds, fr["unknown"]).astype(int)
        topu = tu[rej].argmax(1)
        hu = (Eu[rej] > 0.5).astype(int)
        # class explanations of held-out flows: is the top concept true of the flow?
        cU, _, pU, qU, contribU, _ = seq_decompose(m, tens(fr["unknown"], cols, device))
        hU, topU = (cU > 0.5).astype(int), contribU.argmax(1)
        ar = np.arange(len(topU))
        rows.append({
            "seed": s,
            "hard_same_class": float((hard_cls == p).mean()),
            "top_concept_true": float((hard[np.arange(len(top)), top] == D[np.arange(len(top)), top]).mean()),
            "all_concepts_true": float((hard == D).all(1).mean()),
            "unknown_top_concept_true": float((hU[ar, topU] == Du[ar, topU]).mean()),
            "unknown_all_concepts_true": float((hU == Du).all(1).mean()),
            "explained_by_bias_only": float((contrib.max(1) <= 0).mean()),
            "min_flips_hist": np.bincount(np.minimum(flips, 9), minlength=10).tolist(),
            "min_flips_mean": float(np.mean(flips[flips < 99])),
            "top_concept_counts": {names[j]: int((top == j).sum()) for j in range(len(names))},
            "reject_share_top_term": float(np.average(share, weights=wr)) if rej.any() else None,
            "reject_terms_for_80pct": float(np.average(n80, weights=wr)) if rej.any() else None,
            "reject_top_term_true": float(np.average(hu[np.arange(len(topu)), topu] == Du[rej][np.arange(len(topu)), topu],
                                                     weights=wr)) if rej.any() else None,
            "reject_top_term_counts": {names[j]: float(wr[topu == j].sum()) for j in range(len(names))},
            "n_rejected": float(w.sum()), "n_unknown": int(len(su)),
        })
    agg = {k: mean_std([r[k] for r in rows]) for k in ("hard_same_class", "top_concept_true", "all_concepts_true",
                                                         "unknown_top_concept_true", "unknown_all_concepts_true",
                                                         "explained_by_bias_only", "min_flips_mean",
                                                         "reject_share_top_term", "reject_terms_for_80pct",
                                                         "reject_top_term_true") if rows[0][k] is not None}
    print(f"[{ds}] SequentialCBM: thresholded concepts give the same class {agg['hard_same_class'][0]:.3f}; "
          f"top concept true of the flow {agg['top_concept_true'][0]:.3f} (held-out {agg['unknown_top_concept_true'][0]:.3f}); "
          f"all 8 true {agg['all_concepts_true'][0]:.3f} (held-out {agg['unknown_all_concepts_true'][0]:.3f}); "
          f"min flips to change class {agg['min_flips_mean'][0]:.2f}; rejected: top term carries "
          f"{agg.get('reject_share_top_term', (np.nan,))[0]:.2f} of d, {agg.get('reject_terms_for_80pct', (np.nan,))[0]:.1f} terms for 80%, "
          f"top term true {agg.get('reject_top_term_true', (np.nan,))[0]:.3f}", flush=True)
    return {"rows": rows, **agg}


# ---------------------------------------------------------------- transplant test
@torch.no_grad()
def transplant(ds, device, n_max=3000, rng_seed=0):
    fr, classes, _ = frames(ds)
    cols = load_vocab(ds)["feature_cols"]
    names = concept_names_for(ds)
    tr = known_df(ds, "train")
    te = fr["test_known"].iloc[:n_max].reset_index(drop=True)
    Dtr = concept_labels(ds, tr).astype(int)
    Dte = concept_labels(ds, te).astype(int)
    code_tr = Dtr @ (1 << np.arange(len(names)))
    code_te = Dte @ (1 << np.arange(len(names)))
    defining = sorted({c for n in names for c in concept_cols(ds, n)})
    free = [c for c in cols if c not in defining]
    by_code = {k: np.where(code_tr == k)[0] for k in np.unique(code_tr)}
    rng = np.random.default_rng(rng_seed)
    in_inputs = {n: all((TON_MIRROR.get(c, c) if is_ton(ds) else c) in cols for c in CONCEPT_FEATURES[corpus(ds)][n])
                 for n in names}
    # edited frames are model-independent: build once
    edits = {}
    for j, n in enumerate(names):
        opp = [np.where(Dtr[:, j] != v)[0] for v in (0, 1)]
        donors = np.array([rng.choice(opp[v]) if len(opp[v]) else -1 for v in Dte[:, j]])
        ok = donors >= 0
        e = te.copy()
        fc = concept_cols(ds, n)
        e.loc[ok, fc] = tr.loc[donors[ok], fc].values
        De = concept_labels(ds, e).astype(int)
        ef = te.copy()
        ef.loc[ok, free] = tr.loc[donors[ok], free].values
        assert (concept_labels(ds, ef).astype(int)[ok] == Dte[ok]).all()
        edits[n] = (ok & (De[:, j] != Dte[:, j]), e, De, ok, ef)
    out = {"concept_in_model_inputs": in_inputs, "n_flows": len(te), "n_free_features": len(free), "models": {}}
    for name in CONCEPT_MODELS:
        rows = []
        for s in SEEDS:
            m = load_cbm(ds, name, s, device)
            run = lambda df: [t.cpu().numpy() for t in m(tens(df, cols, device))]
            L0, c0 = run(te)
            h0 = (c0 > 0.5).astype(int)
            r = {"seed": s}
            for j, n in enumerate(names):
                flipped, e, De, ok, ef = edits[n]
                Le, ce = run(e)
                he = (ce > 0.5).astype(int)
                Lf, cf = run(ef)
                hf = (cf > 0.5).astype(int)
                right0 = flipped & (h0[:, j] == Dte[:, j])
                rightf = ok & (h0[:, j] == Dte[:, j])
                r[n] = {"n": int(flipped.sum()),
                        "follows": float((he[right0, j] == De[right0, j]).mean()) if right0.any() else None,
                        "changes_with_definition": float((he[flipped, j] != h0[flipped, j]).mean()) if flipped.any() else None,
                        "changes_without_definition": float((hf[rightf, j] != h0[rightf, j]).mean()) if rightf.any() else None,
                        "class_changes": float((Le[flipped].argmax(1) != L0[flipped].argmax(1)).mean()) if flipped.any() else None,
                        "class_changes_without_definition": float((Lf[ok].argmax(1) != L0[ok].argmax(1)).mean())}
                if name == "SequentialCBM" and flipped.any():   # concept-level what-if vs the model's actual output
                    cw = torch.tensor(c0[flipped], dtype=torch.float32, device=device)
                    cw[:, j] = torch.tensor(De[flipped, j], dtype=torch.float32, device=device)
                    whatif = m.classifier(cw).argmax(1).cpu().numpy()
                    r[n]["whatif_predicts_model"] = float((whatif == Le[flipped].argmax(1)).mean())
            rows.append(r)
        agg = {}
        for n in names:
            agg[n] = {k: (mean_std([r[n][k] for r in rows]) if rows[0][n].get(k) is not None else None)
                      for k in ("follows", "changes_with_definition", "changes_without_definition", "class_changes",
                                "class_changes_without_definition", "whatif_predicts_model") if k in rows[0][n]}
            agg[n]["n"] = rows[0][n]["n"]
        out["models"][name] = {"rows": rows, "concepts": agg}
        print(f"[{ds}] transplant {name}: concept | in inputs | (a) follows definition | (a) changes | (b) changes | class changes (a) | (b)"
              + (" | what-if predicts model" if name == "SequentialCBM" else ""), flush=True)
        for n in names:
            a = agg[n]; f = lambda k: f"{a[k][0]:.3f}" if a.get(k) else "  -  "
            print(f"   {n:24s} {str(in_inputs[n]):5s} {f('follows')} {f('changes_with_definition')} "
                  f"{f('changes_without_definition')} {f('class_changes')} {f('class_changes_without_definition')}"
                  + (f" {f('whatif_predicts_model')}" if name == "SequentialCBM" else "") + f"  (n={a['n']})", flush=True)
    return out


# ---------------------------------------------------------------- NeSy-NIDS
def rule_text(rule, fcols, scale=None):
    parts = []
    for fi, ct, th in zip(rule.feature_indices, rule.condition_types, rule.thresholds.detach().cpu().numpy()):
        f = fcols[fi]
        v = th if scale is None or f not in scale else th * scale[f][1] + scale[f][0]
        parts.append(f"{f} {'>' if ct == 'gt' else '<'} {v:.4g}")
    return " and ".join(parts)


@torch.no_grad()
def nesy_analysis(ds, device):
    if not (NESY_RES / f"{ds}_nesy_s0.pt").exists():
        return None
    fr, classes, _ = frames(ds)
    cols = nesy_feature_cols(ds)
    rows = []
    for s in SEEDS:
        m, _ = load_nesy(NESY_RES / f"{ds}_nesy_s{s}.pt", device)
        X = tens(fr["test_known"], cols, device)
        R, N, S, a = branches(m, X)
        L = R + N
        top2 = L.topk(2, 1).indices
        p, q = top2[:, 0], top2[:, 1]
        g = lambda T, c: T.gather(1, c[:, None]).squeeze(1)
        r_m, n_m = (g(R, p) - g(R, q)).cpu().numpy(), (g(N, p) - g(N, q)).cpu().numpy()
        rb = m.rule_bank
        w = torch.sigmoid(rb.rule_importance)
        per_rule = (a * (rb.W.weight[p] - rb.W.weight[q]) * S * w).cpu().numpy()
        bias = (a * (rb.W.bias[p] - rb.W.bias[q])).cpu().numpy()
        assert np.allclose(per_rule.sum(1) + bias, r_m, atol=1e-4)
        # rejection on hard rule activations
        emb = lambda df: m.get_embedding(tens(df, cols, device), k=K_EVAL).cpu().numpy()
        Etr, ytr = emb(fr["train"]), fr["train"].y.values
        tau, q = tie_threshold(mahal_parts(Etr, ytr, emb(fr["val"]))[0])
        su, ku, tu, _ = mahal_parts(Etr, ytr, emb(fr["unknown"]))
        w = reject_weight(su, tau, q)
        rej = w > 0
        wr = w[rej]
        share, n80 = term_stats(tu[rej], su[rej])
        rows.append({"seed": s, "alpha": float(a),
                     "rules_decide": float(((np.sign(r_m) == 1) & (np.abs(r_m) > np.abs(n_m))).mean()),
                     "rules_alone_same_class": float((R.argmax(1) == L.argmax(1)).float().mean()),
                     "neural_alone_same_class": float((N.argmax(1) == L.argmax(1)).float().mean()),
                     "rule_share_of_margin": float(np.mean(np.abs(r_m) / (np.abs(r_m) + np.abs(n_m) + 1e-12))),
                     "reject_share_top_term": float(np.average(share, weights=wr)) if rej.any() else None,
                     "reject_terms_for_80pct": float(np.average(n80, weights=wr)) if rej.any() else None,
                     "n_rejected": float(w.sum()), "n_unknown": int(len(su))})
    agg = {k: mean_std([r[k] for r in rows]) for k in rows[0] if k not in ("seed", "n_rejected", "n_unknown")
           and rows[0][k] is not None}
    print(f"[{ds}] NeSy: rule terms decide the class {agg['rules_decide'][0]:.3f}; rule branch alone gives the class "
          f"{agg['rules_alone_same_class'][0]:.3f}, neural alone {agg['neural_alone_same_class'][0]:.3f}; rejected: top rule "
          f"carries {agg.get('reject_share_top_term', (np.nan,))[0]:.2f} of d, {agg.get('reject_terms_for_80pct', (np.nan,))[0]:.1f} "
          f"rules for 80%", flush=True)
    return {"rows": rows, **agg}


# ---------------------------------------------------------------- worked examples
def pick(mask, rng):
    idx = np.where(mask)[0]
    return int(rng.choice(idx)) if len(idx) else None


@torch.no_grad()
def examples(ds, device):
    fr, classes, i2l = frames(ds)
    names = concept_names_for(ds)
    rng = np.random.default_rng(7)
    lines = [f"# Worked explanations, {ds} (seed-0 models; deployed open-set frames)\n"]
    v = load_vocab(ds)
    scale = ({c: (mu, sd) for c, mu, sd in zip(v["feature_cols"], v["scaler_mean"], v["scaler_scale"])}
             if "scaler_mean" in v and not is_ton(ds) else None)
    # SequentialCBM
    cols = v["feature_cols"]
    m = load_cbm(ds, "SequentialCBM", 0, device)
    Etr = m.get_embedding(tens(fr["train"], cols, device)).cpu().numpy(); ytr = fr["train"].y.values
    tau, tq = tie_threshold(mahal_parts(Etr, ytr, m.get_embedding(tens(fr["val"], cols, device)).cpu().numpy())[0])
    pats, pcls = pattern_classes(m, len(names), device)
    lines.append(f"## SequentialCBM\n\nRejection threshold tau = {tau:.3g} (95th percentile of known validation scores; "
                 f"flows tied with tau are rejected with probability {tq:.2f}, so examples are drawn from untied flows).\n")
    for part, title in (("test_known", "known"), ("unknown", "held-out")):
        df = fr[part]
        c, L, p, q, contrib, base = seq_decompose(m, tens(df, cols, device))
        D = concept_labels(ds, df).astype(int)
        sc, kc, terms, mus = mahal_parts(Etr, ytr, c)
        hard = (c > 0.5).astype(int)
        flips, best = min_flips(hard, pats, pcls, m.classifier(torch.tensor(hard, dtype=torch.float32, device=device)).argmax(1).cpu().numpy())
        rw = reject_weight(sc, tau, tq)
        if part == "test_known":
            cases = [("known flow, classified correctly", pick((p == df.y.values) & (rw == 0), rng)),
                     ("known flow, misclassified", pick((p != df.y.values) & (rw == 0), rng))]
        else:
            cases = [("held-out flow, rejected as unknown", pick(rw == 1, rng)),
                     ("held-out flow, accepted as a known class", pick(rw == 0, rng))]
        for title2, i in cases:
            if i is None:
                continue
            truth = classes[df.y.values[i]] if part == "test_known" else i2l[int(df.label_id.values[i])]
            order = np.argsort(-np.abs(contrib[i]))
            lines.append(f"### {title2}\n\nTrue label: {truth}. Predicted: **{classes[p[i]]}**, margin "
                         f"{L[i, p[i]] - L[i, q[i]]:.2f} over {classes[q[i]]} (bias {base[i]:+.2f}).\n")
            lines.append("| concept | predicted | declared (from features) | contribution to margin |\n|---|---|---|---|")
            for j in order:
                lines.append(f"| {names[j]} | {c[i, j]:.2f} | {D[i, j]} | {contrib[i, j]:+.2f} |")
            alt = pats[best[i]]
            chg = [f"{names[j]}={alt[j]}" for j in range(len(names)) if alt[j] != hard[i, j]]
            lines.append(f"\nSmallest concept change that alters the class: {', '.join(chg)} -> {classes[pcls[best[i]]]} "
                         f"({flips[i]} flip{'s' if flips[i] != 1 else ''}).")
            ot = np.argsort(-terms[i])[:3]
            dec = "rejected" if rw[i] == 1 else "accepted"
            lines.append(f"Open-set: distance {sc[i]:.3g} to the nearest class mean ({classes[kc[i]]}) vs tau {tau:.3g}: "
                         f"**{dec}**. Largest terms: " + "; ".join(
                             f"{names[j]} {terms[i, j] / sc[i]:.0%} (flow {c[i, j]:.2f}, class mean {mus[kc[i]][j]:.2f})"
                             for j in ot) + ".\n")
    # NeSy-NIDS
    if (NESY_RES / f"{ds}_nesy_s0.pt").exists():
        cols = nesy_feature_cols(ds)
        m, _ = load_nesy(NESY_RES / f"{ds}_nesy_s0.pt", device)
        rb = m.rule_bank
        emb = lambda df: m.get_embedding(tens(df, cols, device), k=K_EVAL).cpu().numpy()
        Etr = emb(fr["train"])
        tau, tq = tie_threshold(mahal_parts(Etr, ytr, emb(fr["val"]))[0])
        lines.append(f"## NeSy-NIDS\n\nGate alpha = {float(torch.sigmoid(m.gate)):.3f}; rejection threshold tau = {tau:.3g} "
                     f"(flows tied with tau are rejected with probability {tq:.2f}; examples are drawn from untied flows). "
                     "Rules (learned thresholds" + (", raw units" if scale else "") + "):\n")
        for r in rb.rules:
            lines.append(f"- `{r.name}`: {rule_text(r, cols, scale)}")
        lines.append("")
        for part in ("test_known", "unknown"):
            df = fr[part]
            X = tens(df, cols, device)
            R, N, S, a = branches(m, X)
            L = (R + N)
            p = L.argmax(1).cpu().numpy(); q = L.topk(2, 1).indices[:, 1].cpu().numpy()
            Rn, Nn, Sn = R.cpu().numpy(), N.cpu().numpy(), S.cpu().numpy()
            W = rb.W.weight.cpu().numpy(); w = torch.sigmoid(rb.rule_importance).cpu().numpy(); A = float(a)
            H = emb(df)
            sc, kc, terms, mus = mahal_parts(Etr, ytr, H)
            rw = reject_weight(sc, tau, tq)
            if part == "test_known":
                cases = [("known flow, classified correctly", pick((p == df.y.values) & (rw == 0), rng)),
                         ("known flow, misclassified", pick((p != df.y.values) & (rw == 0), rng))]
            else:
                cases = [("held-out flow, rejected as unknown", pick(rw == 1, rng)),
                         ("held-out flow, accepted as a known class", pick(rw == 0, rng))]
            for title2, i in cases:
                if i is None:
                    continue
                truth = classes[df.y.values[i]] if part == "test_known" else i2l[int(df.label_id.values[i])]
                rm, nm = Rn[i, p[i]] - Rn[i, q[i]], Nn[i, p[i]] - Nn[i, q[i]]
                pr = A * (W[p[i]] - W[q[i]]) * Sn[i] * w
                lines.append(f"### NeSy-NIDS: {title2}\n\nTrue label: {truth}. Predicted: **{classes[p[i]]}** over "
                             f"{classes[q[i]]}: margin {rm + nm:+.2f} = rules {rm:+.2f} + neural {nm:+.2f}.\n")
                lines.append("| rule | fires (hard) | contribution to margin |\n|---|---|---|")
                for j in np.argsort(-np.abs(pr)):
                    lines.append(f"| {rb.rules[j].name} | {int(H[i, j])} | {pr[j]:+.3f} |")
                fired = [rb.rules[j].name for j in range(len(rb.rules)) if H[i, j] > 0.5]
                ot = np.argsort(-terms[i])[:3]
                dec = "rejected" if rw[i] == 1 else "accepted"
                lines.append(f"\nRules fired: {', '.join(fired) or 'none'}. Open-set: distance {sc[i]:.3g} to "
                             f"{classes[kc[i]]} vs tau {tau:.3g}: **{dec}**. Largest terms: " + "; ".join(
                                 f"{rb.rules[j].name} {terms[i, j] / max(sc[i], 1e-12):.0%} (flow {int(H[i, j])}, "
                                 f"class rate {mus[kc[i]][j]:.2f})" for j in ot) + ".\n")
    (OUT / f"explain_examples_{ds}.md").write_text("\n".join(lines))
    print(f"wrote {OUT / f'explain_examples_{ds}.md'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["ctuk", "cicr", "ton"])
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    dev = torch.device(args.device)
    for ds in args.datasets:
        res = {"sequential": seq_analysis(ds, dev), "nesy": nesy_analysis(ds, dev), "transplant": transplant(ds, dev)}
        dump(f"explain_flows_{ds}.json", res)
        examples(ds, dev)


if __name__ == "__main__":
    main()
