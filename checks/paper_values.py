"""Print every number the manuscript and supplement tables take from results/.

Values are printed table by table as mean and seed std, under the LaTeX label of the table. CTU = ctuk (known-class-only features),
CTU ablation = ctuko (submitted feature list, same rows), CIC = cicr, TON = ton.

usage: python checks/paper_values.py
"""
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
CBM, NESY, DATA = ROOT / "results" / "cbm", ROOT / "results" / "nesy", ROOT / "data"
R2 = ROOT / "results" / "round2"
LOAD = lambda p: json.loads(Path(p).read_text())
GAMMAS = ["JointCBM_g0", "JointCBM_g0.1", "JointCBM_g0.5", "JointCBM_g1.0"]
COH3 = [0, 1, 3]  # Benign, C&C-HeartBeat, Okiru (the temporally coherent families; DDoS excluded)


def with_baselines(ds):
    """(F1, AUROC, AUROC std, TPR, TPR std, n) per model of Table III on dataset ds."""
    out = {}
    agg = CBM / f"multiseed_{ds}_v2.json"
    if agg.exists():
        for m, v in LOAD(agg)["results"].items():
            out[m] = (v["test_f1_mean"], v["auroc_mean"], v["auroc_std"],
                      v["tpr5_mean"], v["tpr5_std"], len(v["seeds"]))
    sh = NESY / f"shared_eval_{ds}.json"                 # main-table flows (nesy/run_shared_eval.py)
    shared = LOAD(sh) if sh.exists() else []
    for key, model, tag, var in (("NeSy", "nesy", "", "main"), ("NeSy_a0.1", "nesy", "_a0.1", "a0.1"),
                                 ("RuleOnly", "rule_only", "", "main")):
        rows = [LOAD(f) for f in (NESY / f"{ds}_{model}_s{s}{tag}_eval.json" for s in range(5)) if f.exists()]
        if rows:
            f1 = np.array([r["test_f1"] for r in rows])
            sr = [r for r in shared if r["model"] == model and r["variant"] == var]
            au = np.array([r["auroc_mahal"] for r in sr]) if sr else np.array([r["ood_auroc_mahal"] for r in rows])
            tp = np.array([r["tpr5"] for r in sr]) if sr else np.array([r["tpr_at_5fpr_mahal"] for r in rows])
            out[key] = (f1.mean(), au.mean(), au.std(), tp.mean(), tp.std(), len(rows))
    f = CBM / f"baselines_{ds}.json"
    if f.exists():
        d = LOAD(f)
        for m, v in d["summary"].items():
            out[m] = (v["test_f1"][0], v["auroc"][0], v["auroc"][1], v["tpr5"][0], v["tpr5"][1], len(d["rows"][m]))
    return out


def split_rows(ds):
    """model -> per-seed dicts with f1, per (per-class F1 list) and auroc, for a robustness split."""
    out = {}
    f = CBM / f"multiseed_{ds}_v2_seeds.json"
    if f.exists():
        for r in LOAD(f):
            out.setdefault(r["variant"], []).append(
                {"f1": r["test_f1"], "per": r.get("test_f1_per_class"), "auroc": r["auroc"]})
    for key, tag in (("NeSy", ""), ("NeSy_a0.1", "_a0.1")):
        for s in range(5):
            p = NESY / f"{ds}_nesy_s{s}{tag}_eval.json"
            if p.exists():
                d = LOAD(p)
                out.setdefault(key, []).append({"f1": d["test_f1"], "per": d.get("test_f1_per_class"),
                                                "auroc": d["ood_auroc_mahal"]})
    return out


MAIN_ROWS = ["MLPBaseline", "JointCBM_g0", "JointCBM_g0.1", "JointCBM_g0.5", "JointCBM_g1.0", "SequentialCBM",
             "HybridCBM", "PostHocCBM", "NeSy", "NeSy_a0.1", "RuleOnly", "DT", "RF"]
ARCH = ["MLPBaseline", "JointCBM_g0", "JointCBM_g0.1", "JointCBM_g0.5", "JointCBM_g1.0", "SequentialCBM", "HybridCBM"]
CONV = ["CNN1D", "LSTM"]
LA = ["0", "0.05", "0.1", "0.2", "0.5", "1.0"]
ms = lambda a: f"{np.mean(a):.3f} ({np.std(a):.3f})"


def head(t):
    print(f"\n== {t}")


def protocol():
    head("tab:protocol (rows per split; unknown pool)")
    for ds in ("ctuk", "cicr", "ton"):
        if not (DATA / ds / "train.parquet").exists():
            print(f"   {ds:5s} splits not generated (see README, Data)"); continue
        n = {s: pq.ParquetFile(DATA / ds / f"{s}.parquet").metadata.num_rows
             for s in ("train", "val", "test_known", "test_unknown")}
        print(f"   {ds:5s} " + "  ".join(f"{k} {v:,}" for k, v in n.items()))


def table_main():
    head("tab:main: F1  Acc  P | AUROC mean±std | TPR at exactly 5% FPR mean±std   (CTU ctuk, CIC cicr)")
    res = {ds: with_baselines(ds) for ds in ("ctuk", "cicr")}
    tie = LOAD(R2 / "table1_tie.json")
    conv = {ds: LOAD(R2 / f"conventional_{ds}.json")["models"] for ds in ("ctuk", "cicr")}
    full = {ds: LOAD(R2 / f"openset_all_{ds}.json")["models"] for ds in ("ctuk", "cicr")}
    for m in MAIN_ROWS[:1] + CONV + MAIN_ROWS[1:]:
        cells = []
        for ds in ("ctuk", "cicr"):
            if m in CONV:
                c = conv[ds][m]
                f1, au, tp, q = c["w_f1"][0], c["auroc"], c["tpr5_tie"], c
            else:
                r = res[ds][m]
                f1, au, tp, q = r[0], r[1:3], tie[ds][m]["tpr5_tie"], full[ds][m]
            cells.append(f"{f1:.3f}  {q['accuracy'][0]:.3f}  {q['m_precision'][0]:.3f}  {au[0]:.3f}±{au[1]:.3f}  "
                         f"{tp[0]:.3f}±{tp[1]:.3f}")
        print(f"   {m:14s} " + "   |   ".join(cells))
    head("tab:main, AUROC of the submitted feature list: F1 | AUROC mean±std, ctuko then ctuk")
    res["ctuko"] = with_baselines("ctuko")
    for m in MAIN_ROWS:
        if m in res["ctuko"]:
            print(f"   {m:14s} " + "   |   ".join(f"{res[d][m][0]:.3f}  {res[d][m][1]:.3f}±{res[d][m][2]:.3f}"
                                                  for d in ("ctuko", "ctuk")))


def splits():
    head("tab:gamma_splits: JointCBM AUROC per gamma, delta = g1.0 - g0")
    for ds in ("ctuk", "ctualt", "ctualt_o", "ctut", "ctut_o", "cicr", "cicr_alt"):
        r = split_rows(ds)
        m = [np.mean([x["auroc"] for x in r[g]]) for g in GAMMAS]
        print(f"   {ds:9s} " + "  ".join(f"{v:.3f}" for v in m) + f"  delta {m[3] - m[0]:+.3f}")
    for ds in ("ctualt", "cicr_alt"):
        r = split_rows(ds)
        print(f"   known F1 {ds}: " + "  ".join(f"{g} {np.mean([x['f1'] for x in r[g]]):.4f} "
                                               f"(min seed {min(x['f1'] for x in r[g]):.3f})"
                                               for g in ["MLPBaseline"] + GAMMAS))
    head("tab:temporal (ctut): Benign C&C-HB DDoS Okiru | F1_4 (std) | Coh-3 (std) | AUROC")
    r = split_rows("ctut")
    for m in ["MLPBaseline"] + GAMMAS + ["SequentialCBM", "HybridCBM", "NeSy", "NeSy_a0.1"]:
        rs = r[m]
        au = [x["auroc"] for x in rs]
        if all(x["per"] for x in rs):
            per = np.mean([x["per"] for x in rs], axis=0)
            f4 = [x["f1"] for x in rs]; coh = [np.mean([x["per"][i] for i in COH3]) for x in rs]
            print(f"   {m:14s} " + " ".join(f"{v:.3f}" for v in per) + f" | {ms(f4)} | {ms(coh)} | "
                  f"{np.mean(au):.3f}±{np.std(au):.3f}  DDoS F1 per seed "
                  + " ".join(f"{x['per'][2]:.2f}" for x in rs))
        else:
            print(f"   {m:14s} AUROC {np.mean(au):.3f}±{np.std(au):.3f}")


def scorers():
    head("tab:scorer: NeSy AUROC by scorer on the main-table flows, mean (std); combined uses validation normalisation")
    for ds in ("ctuk", "cicr", "ton"):
        rs = [r for r in LOAD(NESY / f"shared_eval_{ds}.json") if r["model"] == "nesy" and r["variant"] == "main"]
        print(f"   {ds:5s} " + "  ".join(f"{k[6:]} {ms([r[k] for r in rs])}" for k in
              ("auroc_mahal", "auroc_hamming", "auroc_jaccard", "auroc_energy", "auroc_comb")))
    head("tab:scorer_arch / tab:kfs_scorer: Mahal | Energy | Comb, mean (std)")
    for ds, f in (("ctuk", "scorer_factorial_ctuk_ctuko.json"), ("ctuko", "scorer_factorial_ctuk_ctuko.json"),
                  ("cicr", "scorer_factorial_cicr.json"), ("ton", "scorer_factorial_ton.json")):
        rows = [r for r in LOAD(CBM / f) if r["dataset"] == ds]
        for v in ARCH:
            rs = [r for r in rows if r["variant"] == v]
            print(f"   {ds:5s} {v:14s} " + "  ".join(ms([r[k] for r in rs]) for k in ("auroc_mahal", "auroc_energy", "auroc_comb")))
    head("tab:ood_baselines: five MLP seeds on the main-table flows")
    for ds in ("ctuk", "cicr"):
        p = CBM / f"ood_baselines_{ds}_seeds.json"
        print(f"   {ds:5s} " + ("missing" if not p.exists() else
              "  ".join(f"{k} {v['mean']:.3f}±{v['std']:.3f}" for k, v in LOAD(p)["summary"].items())))
    head("tab:lofo")
    for k, v in LOAD(CBM / "lofo.json").items():
        print(f"   {k:22s} {v['held_out']:20s} Mahal {v['mahal']:.2f}  Energy {v['energy']:.2f}  M/E {v['winner_M']}/{v['winner_E']}")


def openset():
    alarms = LOAD(R2 / "benign_false_alarms.json")
    for ds in ("ctuk", "cicr", "ton"):
        models = dict(LOAD(R2 / f"openset_all_{ds}.json")["models"])
        models.update({m: LOAD(R2 / f"conventional_{ds}.json")["models"][m] for m in CONV})
        head(f"tab:openset_agg / tab:openset_all {ds} (tie-aware): known rej % (std) | macro-F1 (std) | eq-fam AUROC | "
             "pooled recall | eq-fam recall | benign alarms %")
        for m, r in models.items():
            print(f"   {m:14s} {100 * r['known_rej'][0]:.1f} ({100 * r['known_rej'][1]:.1f}) | {r['macro_f1'][0]:.3f} "
                  f"({r['macro_f1'][1]:.3f}) | {r['eqfam_auroc'][0]:.3f} | {r['pooled_recall'][0]:.2f} | "
                  f"{r['eqfam_recall'][0]:.2f} | {100 * alarms[ds][m]['total'][0]:.1f}")
        if ds == "ton":
            continue
        head(f"tab:openset_perfam {ds} (tie-aware): JointCBM AUROC rec | NeSy AUROC rec")
        j, n = models["JointCBM_g0"]["per_family"], models["NeSy"]["per_family"]
        for fam in j:
            print(f"   {fam:28s} {j[fam]['auroc']:.3f} {j[fam]['recall']:.3f} | {n[fam]['auroc']:.3f} {n[fam]['recall']:.3f}")
        d = LOAD(CBM / f"openset_{ds}.json")             # strict rule s > tau, as the confusion matrix
        if ds == "cicr":
            c = np.array(d["models"]["NeSy"]["rows"][0]["confusion"])
            head("tab:confusion (NeSy cicr seed 0, strict rule), rows true; last row unknown")
            for name, row in zip(d["classes"], c):
                print(f"   {name[:16]:16s} " + " ".join(f"{x:6d}" for x in row))
            u = c[-1]
            print(f"   unknown total {u.sum():,}; rejected {u[-1]:,} ({u[-1] / u.sum():.3f}); "
                  f"unknown:known {u.sum() / c[:-1].sum():.1f}")
            tp = np.diag(c).astype(float); prec = tp / c.sum(0); rec = tp / c.sum(1)
            f1 = 2 * prec * rec / (prec + rec)
            print("   per-class precision " + " ".join(f"{x:.2f}" for x in prec) + " | F1 " + " ".join(f"{x:.2f}" for x in f1)
                  + f" | macro {f1.mean():.3f}")
            w = c.astype(float).copy(); w[-1] *= c[:-1].sum() / u.sum()
            tp = np.diag(w); prec = tp / w.sum(0); rec = tp / w.sum(1)
            print(f"   reweighted to equal known/unknown totals: macro-F1 {np.mean(2 * prec * rec / (prec + rec)):.3f}")


def rule_quality(ds, n):
    init = LOAD(NESY / f"rule_init_{ds}.json")
    head(f"tab:rulequality {ds}: cov | dominant | prec | target | target prec (std) | init | thr rel std")
    for name, r in n["rule_quality"].items():
        print(f"   {name:24s} {r['coverage']:.2f} | {r['dominant'][:14]:14s} | {r['precision']:.2f} | {r['target'][:14]:14s} | "
              f"{r['target_precision']:.2f} ({r['target_precision_std']:.2f}) | {init[name]['target_precision']:.2f} | "
              f"{r['threshold_rel_std']:.2f}")


def fidelity():
    rule_quality("ton", LOAD(NESY / "fidelity_ton.json"))
    head("tab:cbm_concepts: concept accuracy on the known test split (%), CTU | CIC")
    acc = {ds: LOAD(CBM / f"multiseed_{ds}_v2_seeds.json") for ds in ("ctuk", "cicr")}
    for m in ARCH[1:]:
        print(f"   {m:14s} " + " | ".join(f"{100 * np.mean([r['concept_acc'] for r in acc[ds] if r['variant'] == m]):.1f}"
                                         for ds in ("ctuk", "cicr")))
    for ds in ("ctuk", "cicr"):
        d = LOAD(CBM / f"fidelity_{ds}.json")
        head(f"tab:fidelity, CBM rows {ds}: F1_pred (std) | F1_gt (std) | gap (std) | probe gap (std); LR {d['f1_lr']:.3f}")
        for g, r in d["gamma"].items():
            gap = [x["f1_pred"] - x["f1_gt"] for x in r["rows"]]
            print(f"   {g:14s} {r['f1_pred'][0]:.3f} ({r['f1_pred'][1]:.3f}) | {r['f1_gt'][0]:.3f} ({r['f1_gt'][1]:.3f}) | "
                  f"{ms(gap)} | {r['probe_gap'][0]:.3f} ({r['probe_gap'][1]:.3f})")
        n = LOAD(NESY / f"fidelity_{ds}.json")
        head(f"alpha-gate sweep {ds} (values in the text): lambda_a: alpha (std) | dep_neural | dep_rule (std) | hard_soft | crisp | AUROC (std, main-table flows)")
        sw = LOAD(NESY / "alpha_sweep_main.json")[{"ctuk": "ctu", "cicr": "cic"}[ds]]
        for la in LA:
            s = n["sweep"][la]; rs = s["rows"]; a = sw[la if la in sw else f"{float(la):.1f}"]
            print(f"   {la:5s} {s['alpha']:.2f} ({np.std([r['alpha'] for r in rs]):.2f}) | {s['dep_neural']:.3f} | "
                  f"{s['dep_rule']:.2f} ({np.std([r['dep_rule'] for r in rs]):.2f}) | {s['hard_soft']:.4f} | "
                  f"{s['crisp']:.3f} | {a['auroc']:.3f} ({a['auroc_std']:.3f})")
        rule_quality(ds, n)
        td = n["threshold_drift"]
        drift0 = np.array(td["drift_per_seed"][0])
        i = int(np.argmin(drift0))
        print(f"   threshold drift mean pairwise r {td['mean_pairwise_r']:.2f}; seed-0 largest negative drift "
              f"{drift0[i]:+.2f} ({td['labels'][i]})")


def selectivity():
    for ds in ("ctuk", "cicr"):
        d = LOAD(NESY / f"{ds}_nesy_s0_selectivity.json")
        classes = list(next(iter(d.values())))
        head(f"rule selectivity {ds} seed 0 (mean binarised activation per known class, validation split)")
        print("   " + " " * 24 + " ".join(f"{c[:12]:>12s}" for c in classes))
        for rule, row in d.items():
            print(f"   {rule:24s}" + " ".join(f"{row[c]:12.2f}" for c in classes))


def geometry():
    g = LOAD(CBM / "geometry.json")
    head("tab:signflip / tab:loco: r30 | r6 | LOCO | r without SequentialCBM")
    for ds in ("ctuk", "cicr", "ton"):
        print(f"   [{ds}] mean within-var {g['cbm'][ds]['mean_within_var']:.3f}, mean AUROC {g['cbm'][ds]['mean_auroc']:.3f}")
        for k, c in g["cbm"][ds]["corr"].items():
            print(f"   {ds:5s} {k:12s} {c['r30']:+.2f} | {c['r6']:+.2f} | [{c['loco'][0]:+.2f},{c['loco'][1]:+.2f}] | "
                  f"{c['r_no_seq']:+.2f}{'  (sign flips w/o Seq)' if c['sign_flips_without_seq'] else ''}")
        rows = g["cbm"][ds]["rows"]
        for v in ARCH:
            rs = [r for r in rows if r["config"] == v]
            if rs:
                print(f"      {v:14s} within_var {np.mean([r['within_var'] for r in rs]):.4f}  AUROC {np.mean([r['auroc'] for r in rs]):.3f}")
    print(f"   dataset-means r(within_var, AUROC) {g['cbm']['dataset_means_r']:+.2f}; NeSy ten-model r {g['nesy']['ten_model_r']:.3f}")
    for ds, k in g["nesy"]["kt"].items():
        print(f"   k_T sweep {ds}: {json.dumps(k)[:400]}")


def transfer_and_selection():
    head("tab:transfer (supplement): held-out corpus, statistic: slope | MAE (baseline) | spearman | best config")
    for o in LOAD(CBM / "geometry_transfer.json"):
        print(f"   {o['held_out']:5s} {o['statistic']:11s} {o['slope']:+.3f} | {o['mae']:.3f} ({o['mae_baseline']:.3f}) | "
              f"{o['spearman']:+.2f} | {'yes' if o['top_correct'] else 'no'}")
    head("tab:selection (supplement) and TON scorer column: true mahal/energy | perm mahal/energy | correct perm, mix")
    rows = LOAD(CBM / "scorer_selection_ctuk_cicr_ton.json")
    truth = lambda r: r["true_mahal"] >= r["true_energy"]
    for ds in ("ctuk", "cicr", "ton"):
        for v in ARCH:
            rs = [r for r in rows if r["dataset"] == ds and r["variant"] == v]
            ok = lambda k: sum(truth(r) == (r[f"{k}_mahal"] >= r[f"{k}_energy"]) for r in rs)
            print(f"   {ds:5s} {v:14s} " + " ".join(f"{np.mean([r[k] for r in rs]):.3f}" for k in
                  ("true_mahal", "true_energy", "perm_mahal", "perm_energy")) + f" | {ok('perm')}/5 {ok('mix')}/5")


def revision_controls():
    head("NeSy scorer ablation on main-table flows: mean (std)")
    for ds in ("ctuk", "cicr"):
        rs = [r for r in LOAD(NESY / f"shared_eval_{ds}.json") if r["model"] == "nesy" and r["variant"] == "main"]
        print(f"   {ds:5s} " + "  ".join(f"{k[6:]} {ms([r[k] for r in rs])}" for k in
              ("auroc_mahal", "auroc_hamming", "auroc_jaccard", "auroc_energy", "auroc_comb")))
    head("post-hoc detectors, five MLP seeds on main-table flows")
    for ds in ("ctuk", "cicr"):
        f = CBM / f"ood_baselines_{ds}_seeds.json"
        if f.exists():
            print(f"   {ds:5s} " + "  ".join(f"{k} {v['mean']:.3f}±{v['std']:.3f}" for k, v in LOAD(f)["summary"].items()))
    head("tab:lambdagamma: lambda x gamma grid on the main splits, AUROC mean (std)")
    for ds in ("ctuk", "cicr"):
        f = CBM / f"lambdagrid_{ds}_seeds.json"
        if not f.exists():
            continue
        rows = LOAD(f)
        for la in (0.1, 0.5, 1.0):
            z = [r for r in rows if r["lambda"] == la and r["gamma"] == 0.0]
            print(f"   {ds:5s} lambda={la}: " + "  ".join(ms([r["auroc"] for r in rows if r["lambda"] == la and r["gamma"] == g])
                  for g in (0.0, 0.5, 1.0)) + f" | F1 {np.mean([r['test_f1'] for r in z]):.4f} "
                  f"concept {np.mean([r['concept_acc'] for r in z]):.3f}")
    head("rule target precision at initial thresholds (vs learned in tab:rulequality)")
    for ds in ("ctuk", "cicr"):
        f = NESY / f"rule_init_{ds}.json"
        if f.exists():
            print(f"   {ds:5s} " + "  ".join(f"{k} {v['target_precision']:.2f}" for k, v in LOAD(f).items()))
    head("tab:shared_vocab, bottleneck row: 8-unit control (JointCBM architecture, no concept labels)")
    for ds in ("ctuk", "cicr", "ton"):
        f = CBM / f"bottleneck8_{ds}.json"
        if f.exists():
            rs = LOAD(f)
            print(f"   {ds:5s} n={len(rs)} F1 {np.mean([r['test_f1'] for r in rs]):.4f} AUROC {ms([r['auroc'] for r in rs])} "
                  f"TPR {ms([r['tpr5'] for r in rs])}")
    head("restored-features control (ctuk rows, NeSy-NIDS's 33 columns): AUROC")
    res = with_baselines("ctuk_n")
    print("   ctuk_n " + "  ".join(f"{m} {v[1]:.3f}±{v[2]:.3f}" for m, v in res.items()))
    head("tab:device / tab:device2: source-IP holdouts on CTU and TON_IoT, F1 | AUROC per model")
    for ds in ("ctud_h198", "ctud_o_h198", "ctud_h111", "ctud_o_h111", "ctud_h108", "ctud_o_h108",
               "tond_a30", "tond_a31"):
        res = with_baselines(ds)
        if res:
            print(f"   {ds:12s} " + "  ".join(f"{m} {v[0]:.3f}/{v[1]:.3f}±{v[2]:.3f}" for m, v in res.items()))


def device_followup():
    head("train/test overlap: share of known test flows with an exact same-class training duplicate")
    f = CBM / "split_overlap.json"
    if f.exists():
        for ds, v in LOAD(f).items():
            print(f"   {ds:10s} mean {v['mean_share']:.2f}  " + "  ".join(
                f"{k} {c['share_with_same_class_train_duplicate']:.2f} ({c['distinct_test_vectors']}/{c['n_test']})"
                for k, c in v["per_class"].items()))
    head("tab:ctu_labels: retained flows and flows without a DPKT match")
    f = CBM / "ctu_label_counts.json"
    if f.exists():
        for k, v in LOAD(f)["per_label"].items():
            print(f"   {k:28s} {v['retained']:>12,}  no match {v['no_packet_match']:>10,}")
    head("tab:devopen / tab:devtau: unknown flows of the held-out address, AUROC / diagnostic TPR, tau: known rejected / recall")
    f = CBM / "device_openset.json"
    if f.exists():
        for ds, v in LOAD(f).items():
            print(f"   {ds:14s} n={v['n_unknown']} " + "  ".join(
                f"{m} {x['auroc'][0]:.3f}/{x['tpr5'][0]:.3f} tau:{x['val_tau_known_reject'][0]:.3f}/{x['val_tau_recall'][0]:.3f}"
                for m, x in v["summary"].items()))
    head("tab:ci: 95% bootstrap confidence intervals (seeds x evaluation flows)")
    f = CBM / "bootstrap_ci.json"
    if f.exists():
        for c in LOAD(f):
            print(f"   {c['comparison']:44s} {c['diff']:+.3f}  [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}]")


PERIODS = ("jul18", "sep18", "dec18")


def resamples():
    d = LOAD(R2 / "resample_summary.json")
    ci = lambda c: f"[{c['ci_hier'][0]:+.3f},{c['ci_hier'][1]:+.3f}]"
    for ds in ("ctu", "cic"):
        head(f"tab:resample {ds}: AUROC (seed std / sample std) [95% interval] | TPR at exactly 5% FPR")
        for m, r in d[ds]["models"].items():
            a = r["t1_auroc"]
            print(f"   {m:14s} {a['mean']:.3f} ({a['sd_seed']:.3f}/{a['sd_sample']:.3f}) {ci(a)} | {r['t1_tpr5_tie']['mean']:.3f}")
        head(f"tab:resample_ci {ds}: difference (samples of the same sign) [95% interval]: AUROC | TPR | eq-fam recall")
        for k, r in d[ds]["contrasts"].items():
            print(f"   {k:28s} " + " | ".join(f"{r[q]['mean']:+.3f} ({r[q]['same_sign']}) {ci(r[q])}"
                                             for q in ("t1_auroc", "t1_tpr5_tie", "eqfam_recall")))


def groups():
    d = LOAD(R2 / "group_summary.json")
    host, per = d["ctu_device"], d["ctu_period"]
    head("tab:groups: AUROC per host " + " ".join(x[6:] for x in host["samples"]) + " | per period "
         + " ".join(x[5:] for x in per["samples"]) + " | host mean | difference from the MLP [95% CI] | hosts above the MLP")
    for m, r in host["models"].items():
        c = host["contrasts"].get(f"{m} - MLPBaseline")
        c = c and c["t1_auroc"]
        print(f"   {m:14s} " + " ".join(f"{v:.2f}" for v in r["t1_auroc"]["per_sample"]) + " | "
              + " ".join(f"{v:.2f}" for v in per["models"][m]["t1_auroc"]["per_sample"]) + f" | {r['t1_auroc']['mean']:.2f}"
              + (f" | {c['mean']:+.3f} [{c['ci_hier'][0]:+.3f},{c['ci_hier'][1]:+.3f}] | {sum(v > 0 for v in c['per_sample'])}"
                 if c else ""))


def period():
    for strict in ("", "_strict"):
        pre = "ctup_s_" if strict else "ctup_"
        fold = LOAD(R2 / f"period_holdout{strict}.json")["folds"]
        reset, refit = LOAD(R2 / f"period_recalibrate{strict}.json"), LOAD(R2 / f"period_adapt{strict}.json")
        note = ", trained on the two other periods only" if strict else ""
        head(f"tab:period / tab:period_full (Jul | Sep | Dec 2018{note}): F1, known rej %, eq-fam AUROC, eq-fam recall; "
             "reset recall; refit recall | Own (in-period unknown flows, Dec)")
        for m in fold[pre + PERIODS[0]]["models"]:
            main = [fold[pre + p]["models"][m] for p in PERIODS]
            line = " | ".join(f"{r['w_f1'][0]:.2f} {100 * r['known_rej'][0]:.0f} {r['eqfam_auroc'][0]:.2f} {r['eqfam_recall'][0]:.2f}"
                              for r in main)
            rs = [reset[pre + p]["models"].get(m) for p in PERIODS]
            if all(rs):
                line += " ; reset " + " ".join(f"{r['random_0.1']['eqfam_recall']:.2f}" for r in rs)
            ad = [refit[pre + p]["models"].get(m, {}).get("S_pred_0.1") for p in PERIODS]
            if all(ad):
                line += " ; refit " + " ".join(f"{r['eqfam_recall']:.2f}" for r in ad) + f" | {ad[2]['period_recall']:.2f}"
            hr = [refit[pre + p]["models"].get(m, {}).get("RF_refit_0.1" if m == "RF" else "H_0.1") for p in PERIODS]
            if all(hr):                                  # final layer retrained (RF: forest refitted)
                line += f" ; retrain mean F1 {np.mean([r['f1'] for r in hr]):.2f} | {hr[2]['period_recall']:.2f}"
            print(f"   {m:14s} {line}")
    pool = LOAD(R2 / "period_pool_share.json")
    print("   evaluated unknown pool from other captures: " + " ".join(f"{p} {100 * pool[p]['outside_share']:.0f}%" for p in PERIODS))


def patterns():
    head("tab:patterns: unknown recall on common | rare declared-predicate patterns, CTU, CIC, TON")
    d = {ds: LOAD(R2 / f"concept_fidelity_{ds}.json")["seen_patterns"] for ds in ("ctuk", "cicr", "ton")}
    for m in d["ctuk"]["models"]:
        print(f"   {m:14s} " + "   ".join(" | ".join(f"{np.mean([r[k] for r in d[ds]['models'][m]['rows']]):.2f}"
              for k in ("recall_common", "recall_rare")) for ds in d))
    print("   share common   " + "   ".join(f"{v['pooled_share_common']:.2f}" for v in d.values()))


def concept_replacement():
    head("tab:fidelity / tab:shared_vocab, CBM rows: F1 predicted | declared predicates | only wrong corrected | "
         "% changed by declared predicates (ctuk_zv: CTU with the shared vocabulary)")
    for ds in ("ctuk", "ctuk_zv", "cicr", "ton"):
        d = LOAD(R2 / f"concept_fidelity_{ds}.json")
        opt = d["completeness"]["optimum"]
        print(f"   {ds}: vocabulary ceiling accuracy {opt['accuracy']:.3f}, F1 {opt['weighted_f1']:.3f}")
        for m, r in d["interventions"].items():
            print(f"      {m:14s} {r['pred'][0]:.3f} | {r['declared'][0]:.3f} | {r['correct'][0]:.3f} | "
                  f"{100 * r['changed_declared'][0]:.1f}")


def influence():
    head("tab:influence / tab:fidelity, NeSy-NIDS rows: alpha | rule share % | rule part larger % | neural/rule scale | "
         "% changed: rules zero, rules mean, no neural branch, one rule flipped")
    for ds in ("ctuk", "cicr", "ton"):
        for la, r in LOAD(R2 / f"nesy_influence_{ds}.json")["lambda_alpha"].items():
            pc = lambda k: 100 * r[k][0]
            print(f"   {ds:5s} {la:5s} {r['alpha'][0]:.2f} | {pc('rule_share_of_margin'):.1f} | {pc('rule_part_larger'):.1f} | "
                  f"{r['scale_neural'][0] / r['scale_rule'][0]:.0f} | {pc('rule_zero_changed'):.2f} "
                  f"{pc('rule_mean_changed'):.2f} {pc('neural_zero_changed'):.1f} {pc('any_single_flip_changed'):.2f}")


def shared_vocabulary():
    head("tab:shared_vocab: F1 | eq-fam AUROC | eq-fam recall at tau, per corpus")
    for ds in ("ctuk", "ctuk_zv", "ton"):
        d = LOAD(R2 / f"openset_all_{ds}.json")["models"]
        print(f"   {ds:8s}" + "  ".join(f"{m} {d[m]['w_f1'][0]:.3f}/{d[m]['eqfam_auroc'][0]:.3f}/{d[m]['eqfam_recall'][0]:.2f}"
              for m in ("MLPBaseline", "JointCBM_g0", "HybridCBM", "SequentialCBM", "PostHocCBM") if m in d))
    jc = [r["auroc"] for r in LOAD(CBM / "multiseed_ctuk_zv_v2_seeds.json") if r["variant"] == "JointCBM_g0"]
    print(f"   ctuk_zv JointCBM AUROC, main-table flows {np.mean(jc):.3f}")
    head("tab:shared_vocab, cross-corpus rows: F1 in-corpus | on the other corpus | after 50 local labels per class")
    for k, runs in LOAD(R2 / "cross_corpus.json")["runs"].items():
        for m, rs in runs.items():
            if isinstance(rs, dict):
                print(f"   {k:9s} {m:14s} {rs['f1_in']:.2f} | {rs['f1_cross']:.2f}"); continue
            f = lambda q: np.mean([r[q] for r in rs])
            ad = f" | {np.mean([x['f1_cross'] for r in rs for x in r['adapt']['50']]):.2f}" if "adapt" in rs[0] else ""
            print(f"   {k:9s} {m:14s} {f('f1_in'):.2f} | {f('f1_cross'):.2f}{ad}")


def untrained_controls():
    head("tab:main, untrained rules and declared concepts (deterministic): F1  Acc  P | AUROC | TPR at exactly 5% FPR")
    fc = LOAD(R2 / "fixed_controls.json")
    for ds in ("ctuk", "cicr"):
        for m, name in (("FixedRules", "Untrained rules"), ("DirectPredicates", "Declared concepts")):
            v = fc[ds][m]
            c = v["closed_set"]
            print(f"   {ds:5s} {name:18s} {c['w_f1']:.3f} {c['accuracy']:.3f} {c['m_precision']:.3f} | "
                  f"{v['auroc']:.3f} | {v['tpr5_tie']:.3f}")


def grouped_splits():
    head("tab:grouped: F1 main, G1, G2 | AUROC pooled, equal-family G1; G2 | known rej % G1, G2 | pooled recall G1, G2")
    g = LOAD(R2 / "grouped_summary.json")                # round2/grouped_summary.py
    tags, models = ("ctuk", "ctug", "ctug2"), ("MLPBaseline", "JointCBM_g0", "HybridCBM", "SequentialCBM", "NeSy",
                                               "RuleOnly", "FixedRules")
    f1 = lambda m: [g[t][m]["F1"][0] for t in tags]
    au = lambda m: [g[t][m][k][0] for t in tags[1:] for k in ("AUROC", "eqfam_auroc")]
    for m in models:
        rej = [100 * g[t][m]["known_rej_5pct"][0] for t in tags[1:]]
        rec = [g[t][m]["pooled_recall_5pct"][0] for t in tags[1:]]
        print(f"   {m:14s}" + " ".join(f"{x:.3f}" for x in f1(m)) + " | " + " ".join(f"{x:.3f}" for x in au(m))
              + " | " + " ".join(f"{x:.1f}" for x in rej) + " | " + " ".join(f"{x:.2f}" for x in rec))
    for a, b in (("NeSy", "MLPBaseline"), ("FixedRules", "NeSy")):
        print(f"   {a} - {b}: " + " ".join(f"{x - y:+.3f}" for x, y in zip(f1(a), f1(b))) + " | "
              + " ".join(f"{x - y:+.3f}" for x, y in zip(au(a), au(b))))


def table_ton():
    head("tab:ton: F1 | pooled AUROC | equal-family AUROC | known rej % | equal-family recall")
    os_ = LOAD(R2 / "openset_all_ton.json")["models"]
    conv = LOAD(R2 / "conventional_ton.json")["models"]
    fixed = LOAD(R2 / "fixed_controls.json")["ton"]["FixedRules"]
    base = with_baselines("ton")
    shared = LOAD(NESY / "shared_eval_ton.json")
    pooled = {m: v[1] for m, v in base.items()}
    for key, model in (("NeSy", "nesy"), ("RuleOnly", "rule_only")):
        pooled[key] = np.mean([r["auroc_mahal"] for r in shared if r["model"] == model])
    for m in ("MLPBaseline", "CNN1D", "LSTM", "JointCBM_g0", "SequentialCBM", "HybridCBM", "NeSy", "RuleOnly", "DT", "RF"):
        rows = (conv if m in CONV else os_)[m]["rows"]
        mean = lambda k: np.mean([r[k] for r in rows])
        au = mean("auroc") if m in CONV else pooled[m]
        print(f"   {m:14s} {mean('w_f1'):.3f} | {au:.3f} | {mean('eqfam_auroc'):.3f} | {100 * mean('known_rej'):.1f} | {mean('eqfam_recall'):.2f}")
    o = fixed["openset"]
    print(f"   {'UntrainedRules':14s} {fixed['closed_set']['w_f1']:.3f} | {fixed['auroc']:.3f} | {o['eqfam_auroc']:.3f} | {100 * o['known_rej']:.1f} | {o['eqfam_recall']:.2f}")


if __name__ == "__main__":
    for f in (protocol, table_main, untrained_controls, grouped_splits, table_ton, splits, scorers, openset, fidelity,
              selectivity, geometry, transfer_and_selection, revision_controls, device_followup, resamples,
              groups, period, patterns, concept_replacement, influence, shared_vocabulary):
        f()
