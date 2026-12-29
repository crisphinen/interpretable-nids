# Share of each capture-period fold's evaluated unknown pool that was recorded outside the held-out
# period (Section IV-D, local adaptation). The pool is the one every model is scored on: at most 3,000
# flows per held-out family (round2/common.py frames), not the full unknown archive. A pool flow is
# in-period if its (ts, detailed_label) occurs in the fold's test_unknown_period.parquet.
# Writes results/round2/period_pool_share.json.
#
# usage: python -m round2.period_pool_share
import pandas as pd

from dsets import data_dir
from round2.common import dump, frames

KEY = ["ts", "detailed_label"]


def share(ds):
    pool = frames(ds)[0]["unknown"]
    archive = pd.read_parquet(data_dir(ds) / "test_unknown.parquet", columns=KEY)
    period = pd.read_parquet(data_dir(ds) / "test_unknown_period.parquet", columns=KEY)
    keys = set(map(tuple, period[KEY].values.tolist()))
    inside = pd.Series([tuple(k) in keys for k in pool[KEY].values.tolist()], index=pool.index)
    fam = {f: {"n": len(g), "in_period": int(g.sum())} for f, g in inside.groupby(pool.detailed_label)}
    return {"n_pool": len(pool), "n_in_period": int(inside.sum()), "outside_share": float(1 - inside.mean()),
            "n_archive": len(archive), "archive_outside_share": 1 - len(period) / len(archive), "families": fam}


if __name__ == "__main__":
    out = {}
    for p in ("jul18", "sep18", "dec18"):
        r = out[p] = share(f"ctup_{p}")
        print(f"{p}: {r['n_in_period']} of {r['n_pool']} pool flows in period, outside {r['outside_share']:.3f} "
              f"(archive {r['archive_outside_share']:.3f})")
    dump("period_pool_share.json", out)
