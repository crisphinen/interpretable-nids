#!/usr/bin/env python3
# Round-2 analysis B (reviewer 1 comment 3, reviewer 2 question 4): do the rules materially influence
# NeSy-NIDS class decisions? Known test split, k = K_EVAL, five seeds at each lambda_alpha of the sweep.
#
# The deployed logits are l = R + N with R = alpha * l_rule and N = (1 - alpha) * l_neural, so R and N are
# each branch's contribution in the units of the decision itself (no reliance on alpha alone).
#   margin    for the predicted class c1 and the runner-up c2: rule part R[c1] - R[c2], neural part
#             N[c1] - N[c2]. Reported: mean share of the rule part |r| / (|r| + |n|), share of flows where
#             the rule part is larger, share where the rule part favours the runner-up.
#   scale     standard deviation over flows of each branch's contribution (mean over classes).
#   interventions, each scored as the share of predictions that change and the weighted F1:
#     rule_zero    every rule activation set to 0 (R = alpha * bias)
#     rule_mean    R replaced by its mean over training flows (a flow-independent rule branch)
#     neural_mean  N replaced by its mean over training flows
#     neural_zero  N = 0 (the rule-only head of the deployed model)
#     rule_j off / on   one rule's activation set to 0 or 1, the others unchanged
#     any_flip     share of flows whose prediction changes when some single rule's activation is
#                  flipped (a -> 1 - a)
# Writes results/round2/nesy_influence_{ds}.json.
#
# usage: python -m round2.nesy_influence --datasets ctuk cicr --device cuda:0
import argparse

import numpy as np
import torch
from sklearn.metrics import f1_score

from nesy.evaluate import load_known_split, load_model, K_EVAL, RESULTS_DIR
from round2.common import mean_std, dump

LAMBDAS = ["0", "0.05", "0.1", "0.2", "0.5", "1.0"]


def ckpt(ds, s, la):
    return RESULTS_DIR / (f"{ds}_nesy_s{s}.pt" if la == "0" else f"{ds}_nesy_s{s}_a{la}.pt")


@torch.no_grad()
def branches(m, X, S=None):
    rb = m.rule_bank
    if S is None:
        S = torch.stack([r(X, K_EVAL) for r in rb.rules], 1)
    a = torch.sigmoid(m.gate)
    R = a * rb.W(S * torch.sigmoid(rb.rule_importance))
    N = (1 - a) * m.neural_fallback(X)
    return R, N, S, a


@torch.no_grad()
def analyse(m, X, y, Xtr):
    R, N, S, a = branches(m, X)
    full = m(X, k=K_EVAL)[0]
    assert torch.allclose(R + N, full, atol=1e-4), "decomposition does not reproduce the deployed logits"
    L = R + N
    p0 = L.argmax(1)
    y_np = y.cpu().numpy()
    f1 = lambda p: float(f1_score(y_np, p.cpu().numpy(), average="weighted", zero_division=0))
    chg = lambda p: float((p != p0).float().mean())
    top2 = L.topk(2, dim=1).indices
    c1, c2 = top2[:, 0], top2[:, 1]
    g = lambda T, c: T.gather(1, c[:, None]).squeeze(1)
    r, n = g(R, c1) - g(R, c2), g(N, c1) - g(N, c2)
    share = r.abs() / (r.abs() + n.abs()).clamp_min(1e-12)
    Rtr, Ntr, _, _ = branches(m, Xtr)
    out = {"alpha": float(a), "f1": f1(p0),
           "rule_share_of_margin": float(share.mean()), "rule_share_median": float(share.median()),
           "rule_part_larger": float((r.abs() > n.abs()).float().mean()),
           "rule_part_favours_runner_up": float((r < 0).float().mean()),
           "neural_part_favours_runner_up": float((n < 0).float().mean()),
           "scale_rule": float(R.std(0).mean()), "scale_neural": float(N.std(0).mean())}
    iv = {"rule_zero": branches(m, X, torch.zeros_like(S))[0] + N,
          "rule_mean": Rtr.mean(0, keepdim=True).expand_as(R) + N,
          "neural_mean": R + Ntr.mean(0, keepdim=True).expand_as(N),
          "neural_zero": R}
    for k, Lk in iv.items():
        pk = Lk.argmax(1)
        out[f"{k}_changed"], out[f"{k}_f1"] = chg(pk), f1(pk)
    per_rule, any_flip = [], torch.zeros_like(p0, dtype=torch.bool)
    for j in range(S.shape[1]):
        row = {}
        for tag, val in (("off", 0.0), ("on", 1.0), ("flip", None)):
            Sj = S.clone()
            Sj[:, j] = (1 - S[:, j]) if val is None else val
            pj = (branches(m, X, Sj)[0] + N).argmax(1)
            row[f"{tag}_changed"] = chg(pj)
            if tag == "flip":
                any_flip |= pj != p0
        per_rule.append(row)
    out["per_rule"] = per_rule
    out["max_single_rule_off_changed"] = max(r["off_changed"] for r in per_rule)
    out["any_single_flip_changed"] = float(any_flip.float().mean())
    return out


def run(ds, device, lambdas=None):
    X, y, _ = load_known_split(ds, device, "test_known")
    Xtr, _, _ = load_known_split(ds, device, "train")
    g = torch.Generator(device="cpu").manual_seed(42)
    Xtr = Xtr[torch.randperm(len(Xtr), generator=g)[:20000].to(device)]
    names = None
    res = {}
    for la in (lambdas or LAMBDAS):
        rows = []
        for s in range(5):
            m, _ = load_model(ckpt(ds, s, la), device)
            names = [r.name for r in m.rule_bank.rules]
            rows.append({"seed": s, **analyse(m, X, y, Xtr)})
        scal = [k for k, v in rows[0].items() if k not in ("seed", "per_rule")]
        agg = {k: mean_std([r[k] for r in rows]) for k in scal}
        agg["per_rule"] = {nm: {t: float(np.mean([r["per_rule"][j][t] for r in rows]))
                                for t in ("off_changed", "on_changed", "flip_changed")} for j, nm in enumerate(names)}
        res[la] = {"rows": rows, **agg}
        print(f"[{ds}] la={la:4s} alpha={agg['alpha'][0]:.2f} rule share of margin={agg['rule_share_of_margin'][0]:.2f} "
              f"rule part larger on {agg['rule_part_larger'][0]:.2f} | scale R/N={agg['scale_rule'][0]:.2f}/{agg['scale_neural'][0]:.2f} | "
              f"changed: rule mean-ablated {agg['rule_mean_changed'][0]:.3f} (F1 {agg['rule_mean_f1'][0]:.3f}), "
              f"rules zero {agg['rule_zero_changed'][0]:.3f}, neural mean-ablated {agg['neural_mean_changed'][0]:.3f} "
              f"(F1 {agg['neural_mean_f1'][0]:.3f}), max one rule off {agg['max_single_rule_off_changed'][0]:.3f}, "
              f"any single flip {agg['any_single_flip_changed'][0]:.3f}", flush=True)
    dump(f"nesy_influence_{ds}.json", {"dataset": ds, "rules": names, "lambda_alpha": res})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["ctuk", "cicr"])
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--lambdas", nargs="+", default=None, help="subset of the lambda_alpha sweep (TON: 0 only)")
    args = ap.parse_args()
    for ds in args.datasets:
        run(ds, torch.device(args.device), args.lambdas)


if __name__ == "__main__":
    main()
