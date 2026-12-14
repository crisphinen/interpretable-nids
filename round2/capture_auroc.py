#!/usr/bin/env python3
# Round-2 capture check, part 2: OOD AUROC of the main-split models (Table III fits and known test flows)
# against unknown flows from recording blocks that also hold >=1,000 known-sample flows (Dec 2018,
# Jan 2019) versus unknown flows from other captures; equal-size draws of <=5,000 unknown flows.
# usage: python round2/capture_overlap.py && python round2/capture_auroc.py cpu
import sys, numpy as np, pandas as pd
sys.path.insert(0,'.')
from sklearn.metrics import roc_auc_score
from round2.common import frames, known_df
from round2.openset_all import adapter
from cbm.evaluate import mahalanobis_scores
from dsets import data_dir
ds='ctuk'; dev=sys.argv[1] if len(sys.argv)>1 else 'cpu'
fr, classes, i2l = frames(ds)
print({k:(len(v) if hasattr(v,'__len__') else v) for k,v in fr.items()})
U=pd.read_parquet(data_dir(ds)/'test_unknown.parquet')
B=pd.read_parquet('results/round2/unk_blocks.parquet').reset_index(drop=True)
assert (B.detailed_label.values==U.detailed_label.values).all()
MAJOR={9,11}  # blocks with >=1,000 known-sample flows that also hold unknowns (Dec 2018, Jan 2019)
shared=B.blk.isin(MAJOR).values; blk=shared
kt=fr['test_known']
rng=np.random.default_rng(0)
out={}
for name in ['MLPBaseline','JointCBM_g0','SequentialCBM','NeSy','RuleOnly']:
    res=[]
    for s in range(5):
        ad=adapter(ds,name,s,dev)
        if ad is None: break
        tr=fr['train']
        Etr=ad['emb'](tr); sk=mahalanobis_scores(Etr, ad['emb'](kt), tr.y.values); su=mahalanobis_scores(Etr, ad['emb'](U), tr.y.values)
        r={}
        for lab,m in [('all',np.ones(len(U),bool)),('shared capture',shared),('other capture',~shared)]:
            # equal-size draw per group to keep AUROC comparable
            idx=np.flatnonzero(m); idx=rng.choice(idx,min(5000,len(idx)),replace=False)
            y=np.r_[np.zeros(len(sk)),np.ones(len(idx))]; r[lab]=roc_auc_score(y,np.r_[sk,su[idx]])
        # C&C only (the family split across both groups)
        cc=(U.detailed_label.values=='C&C')
        for lab,m in [('C&C shared',cc&shared),('C&C other',cc&~shared)]:
            idx=np.flatnonzero(m); y=np.r_[np.zeros(len(sk)),np.ones(len(idx))]; r[lab]=roc_auc_score(y,np.r_[sk,su[idx]])
        res.append(r)
    df=pd.DataFrame(res); out[name]=df.mean()
    print(name, df.mean().round(3).to_dict(), flush=True)
print(pd.DataFrame(out).T.round(3))
print('n: same', shared.sum(), 'other block', (~blk).sum(), 'C&C shared', (cc&shared).sum(), 'C&C other', (cc&~shared).sum())
