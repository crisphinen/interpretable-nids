#!/usr/bin/env python3
# Coverage of each TON_IoT rule (share of known test flows on which its hard activation fires)
# at the expert initial thresholds and after training, for NeSy-NIDS and the rule-only model
# (five seeds each). Supports the TON_IoT paragraph of main Section IV-B: the initial rules fire
# mostly on their target class, while the learned thresholds fire on almost no flow (NeSy-NIDS)
# or on most flows (rule-only model). Writes results/round2/ton_rule_coverage.json.
#
# usage: python -m round2.ton_rule_coverage --device cuda:0
import argparse, json
from pathlib import Path

import numpy as np
import torch

from nesy.evaluate import load_known_split, load_model, K_EVAL, RESULTS_DIR
from nesy.model import rules_for
from nesy.run_fidelity import TARGETS

OUT = Path("results/round2/ton_rule_coverage.json")


@torch.no_grad()
def stats(model, X, y, id_to_label):
    acts = model.rule_bank.get_rule_activations(X, K_EVAL).cpu().numpy() > 0.5
    out = {}
    for j, rule in enumerate(model.rule_bank.rules):
        on = acts[:, j]
        tgt = [i for i, l in id_to_label.items() if l == TARGETS[rule.name]][0]
        out[rule.name] = {"coverage": float(on.mean()), "n_fire": int(on.sum()),
                          "target_precision": float((y[on] == tgt).mean()) if on.any() else None}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    X, y, id_to_label = load_known_split("ton", dev, "test_known")
    y = y.cpu().numpy()
    res = {}
    m, _ = load_model(RESULTS_DIR / "ton_nesy_s0.pt", dev)
    with torch.no_grad():
        for r, t in zip(m.rule_bank.rules, rules_for("ton")):
            r.thresholds.copy_(torch.tensor(t.init_thresholds, dtype=r.thresholds.dtype, device=dev))
    res["initial"] = stats(m, X, y, id_to_label)
    for kind in ("nesy", "rule_only"):
        per = [stats(load_model(RESULTS_DIR / f"ton_{kind}_s{s}.pt", dev)[0], X, y, id_to_label)
               for s in range(5)]
        res[kind] = {n: {"coverage_mean": float(np.mean([p[n]["coverage"] for p in per])),
                         "coverage_per_seed": [p[n]["coverage"] for p in per]} for n in per[0]}
    for kind in ("nesy", "rule_only"):
        cov = {n: v["coverage_mean"] for n, v in res[kind].items()}
        res[kind + "_summary"] = {"rules_at_most_0.2pct": sum(c <= 0.002 for c in cov.values()),
                                  "rules_at_least_80pct": sum(c >= 0.80 for c in cov.values())}
        print(kind, {n: round(c, 3) for n, c in cov.items()}, res[kind + "_summary"])
    tp = [v["target_precision"] for v in res["initial"].values()]
    print("initial target precision", round(min(tp), 2), "-", round(max(tp), 2))
    OUT.write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
