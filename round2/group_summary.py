#!/usr/bin/env python3
# Round-3 analysis F2 (reviewer 1 comment 7): uncertainty over capture and device groups.
# The resampled training sets of round 2 redraw flows from one pool. Here each "sample" is a group split
# of CTU-IoT-23 instead, so the intervals include variation across source devices and capture periods:
#   ctu_device   source-IP holdouts: every known-class flow of one infected host is test-only, the model is
#                trained on the other hosts (06_make_kfs_splits.py --split device; hosts 192.168.100.108,
#                .100.111, .1.195, .1.196, .1.197, .1.198, the six hosts with known-class attack traffic)
#   ctu_period   capture-period holdouts (jul18, sep18, dec18; round2/period_holdout.py)
#   ctu_groups   all nine group splits
# Statistics, contrasts and the hierarchical bootstrap (groups, then seeds, then unknown families) are those
# of round2/resample_summary.py, applied to these groups. Each split uses its own re-selected feature list.
# Inputs: results/round2/openset_all_<split>.json (--save-scores) and the Table III files of every split
# (cbm/multiseed, cbm/baselines, nesy/shared_eval, round2/table1_tie.json).
# Writes results/round2/group_summary.json.
#
# usage: python -m round2.group_summary [--boot 10000]
import argparse

import round2.resample_summary as rs
from round2.common import dump

DEVICE = [f"ctud_h{h}" for h in (108, 111, 195, 196, 197, 198)]
PERIOD = [f"ctup_{p}" for p in ("jul18", "sep18", "dec18")]
GROUPS = {"ctu_device": DEVICE, "ctu_period": PERIOD, "ctu_groups": DEVICE + PERIOD}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--strict", action="store_true", help="periods ctup_s_<p>; writes group_summary_strict.json")
    args = ap.parse_args()
    if args.strict:
        GROUPS["ctu_period"] = [f"ctup_s_{p}" for p in ("jul18", "sep18", "dec18")]
        GROUPS["ctu_groups"] = DEVICE + GROUPS["ctu_period"]
    rs.CORPORA = GROUPS
    out = {}
    for g in GROUPS:
        res = rs.summarise(g, args.boot)
        if res:
            out[g] = res
            rs.show(g, res)
    dump(f"group_summary{'_strict' * args.strict}.json", out)


if __name__ == "__main__":
    main()
