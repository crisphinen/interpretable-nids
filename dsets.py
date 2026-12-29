# dataset registry shared by cbm/ and nesy/.
# ctu   - the split of the first submission (data/), 37 features selected on all CTU labels
# ctuk  - main CTU split (data/ctuk/), features selected on known-class training rows only
# ctuko - the same rows as ctuk with the submitted 37-feature list (paired control)
# cic   - CIC-IoT-2023 (data/cic/)
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CTU_DIRS = {"ctu": "data", "ctuk": "data/ctuk", "ctuko": "data/ctuko"}
# resample-sensitivity splits: 06_make_kfs_splits.py --sample-seed N --tag _rN
CTU_DIRS.update({f"{b}_r{n}": f"data/{b}_r{n}" for n in (1, 2) for b in ("ctuk", "ctuko")})
CTU_DIRS.update({f"ctuk_r{n}": f"data/ctuk_r{n}" for n in (3, 4)})
# ctuk rows with alternative CBM inputs: NeSy columns (_n), rebuilt forest selection (_rr)
CTU_DIRS.update({"ctuk_n": "data/ctuk_n", "ctuk_rr": "data/ctuk_rr"})
# from-scratch reproducibility rerun: 06_make_kfs_splits.py --tag _v
CTU_DIRS.update({"ctuk_v": "data/ctuk_v", "ctuko_v": "data/ctuko_v"})
# robustness splits (06_make_kfs_splits.py --split alt|temporal): own re-selection, and _o = the
# main split's 31-feature list (ctuk) on the same rows
CTU_DIRS.update({n: f"data/{n}" for n in ("ctualt", "ctualt_o", "ctut", "ctut_o")})
# device-disjoint splits (06_make_kfs_splits.py --split device): every known-class flow of the held-out
# host is test-only; _o = the main split's 31-feature list on the same rows
CTU_DIRS.update({n: f"data/{n}" for n in ("ctud_h198", "ctud_o_h198", "ctud_h111", "ctud_o_h111",
                                         "ctud_h108", "ctud_o_h108")})
# the other infected hosts with known-class traffic
CTU_DIRS.update({f"ctud{o}_h{h}": f"data/ctud{o}_h{h}" for h in (195, 196, 197) for o in ("", "_o")})
# ctup_<period> - capture-period holdout, 06_make_kfs_splits.py --split period --holdout-period <period>
CTU_DIRS.update({f"ctup{o}_{p}": f"data/ctup{o}_{p}" for p in ("jul18", "sep18", "dec18") for o in ("", "_o")})
# ctup{o}_s_<period> - the same holdout with train/val only from the two other named periods (--strict-periods)
CTU_DIRS.update({f"ctup{o}_s_{p}": f"data/ctup{o}_s_{p}" for p in ("jul18", "sep18", "dec18") for o in ("", "_o")})
# ctup{o}_b_<held-out>_<training> - training breadth: test on one period,
# train on one other period or on both (equal flows per class in all three; 06_make_kfs_splits.py
# --split period --train-periods ... --class-n N)
_PB = {"jul18": ("sep18", "dec18"), "sep18": ("jul18", "dec18"), "dec18": ("jul18", "sep18")}
CTU_DIRS.update({f"ctup{o}_b_{p}_{t}": f"data/ctup{o}_b_{p}_{t}" for p, qs in _PB.items()
                 for t in (*qs, "both") for o in ("", "_o")})
# leave-family-out folds (cbm/run_lofo.py --make-folds): vocab variants over the base split's rows
CTU_DIRS.update({f"ctuk_lofo_{s}": f"data/ctuk_lofo_{s}" for s in ("cchb", "ddos", "okiru")})
# ctug, ctug2 - duplicate-group-disjoint splits (09_make_group_splits.py, split seeds 42 and 1): no model-input
# vector occurs in more than one of train, validation and test
CTU_DIRS.update({"ctug": "data/ctug", "ctug2": "data/ctug2"})
# ctug2_n - ctug2 rows with the MLP reading the NeSy-NIDS columns (matched-feature control, as ctuk_n)
CTU_DIRS.update({"ctug2_n": "data/ctug2_n"})
# cic  - an earlier CIC split used by the lambda ablation (vocab.json and results only)
# cicr - main CIC split, 04_make_splits_ciciot23.py --name cicr --order-by-rowid
CIC_DIRS = {"cic": "data/cic", "cicr": "data/cicr", "cicr_alt": "data/cicr_alt"}
# ton - TON_IoT network subset (07_make_splits_ton.py); z-scored like CIC, so it shares the CIC
# loader branch with its own concept rules
TON_DIRS = {"ton": "data/ton"}
# tond_* - TON_IoT device-disjoint splits (07_make_splits_ton.py --holdout-attacker/--holdout-normal)
TON_DIRS.update({n: f"data/{n}" for n in ("tond_a30", "tond_a31")})
CIC_DIRS.update(TON_DIRS)
# cicr_rN - resamples of cicr (04_make_splits_ciciot23.py --sample-seed N --name cicr_rN)
CIC_DIRS.update({f"cicr_r{n}": f"data/cicr_r{n}" for n in (1, 2, 3, 4)})
CIC_DIRS.update({f"cicr_lofo_{s}": f"data/cicr_lofo_{s}" for s in ("ddossyn", "mirai", "recon", "vuln")})
# <tag>_zv - the same flows with the shared Zeek concept vocabulary (cbm/concepts.py, TON_CONCEPTS)
CTU_DIRS.update({"ctuk_zv": "data/ctuk"})
DATASETS = [*CTU_DIRS, *CIC_DIRS]


def is_ton(dataset: str) -> bool:
    return dataset in TON_DIRS


def is_ctu(dataset: str) -> bool:
    return dataset in CTU_DIRS


def is_cic(dataset: str) -> bool:
    return dataset in CIC_DIRS


def data_dir(dataset: str) -> Path:
    if dataset in CTU_DIRS:
        return ROOT / CTU_DIRS[dataset]
    if dataset in CIC_DIRS:
        return ROOT / CIC_DIRS[dataset]
    raise ValueError(f"Unknown dataset: {dataset}")


def load_vocab(dataset: str) -> dict:
    return json.loads((data_dir(dataset) / "vocab.json").read_text())


def nesy_feature_cols(dataset: str) -> list:
    """NeSy-NIDS input columns: the dataset's list plus any expert-rule features it dropped."""
    vocab = load_vocab(dataset)
    return vocab.get("nesy_feature_cols", vocab["feature_cols"])
