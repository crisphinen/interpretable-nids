#!/usr/bin/env python3
# Round-2 capture-overlap check on the main CTU-IoT-23 split (pre-submission review, 2026-12-14).
# Rebuilds the main known sample and unknown pool with timestamps and source addresses (same
# deterministic query as 06_make_kfs_splits.py), splits the merged table into recording blocks at
# timestamp gaps over 3 h, and tabulates known and unknown flows per block.
# Writes scratch block labels for round2/capture_auroc.py.
# usage: python round2/capture_overlap.py
import duckdb, numpy as np, pandas as pd, sys
sys.path.insert(0,'.')
from config import DB_PATH, KNOWN_CLASSES, UNKNOWN_PRIMARY, UNKNOWN_RARE, SAMPLES_PER_CLASS, RANDOM_SEED
con=duckdb.connect(DB_PATH, read_only=True)
# blocks over the whole table
ts=con.execute("select distinct ts from preprocessed_sorted where ts is not null order by ts").df().ts.values
gaps=np.where(np.diff(ts)>3*3600)[0]
edges=np.concatenate([[ts[0]], ts[gaps+1]])
def block(t): return np.searchsorted(edges, t, side='right')-1
def pull(cls, limit):
    lim=f"limit {limit}" if limit else ""
    return con.execute(f"select ts, src_ip, detailed_label from preprocessed_sorted where detailed_label=? order by hash(rowid,{RANDOM_SEED}) {lim}",[cls]).df()
K=pd.concat([pull(c,SAMPLES_PER_CLASS) for c in KNOWN_CLASSES]); U=pd.concat([pull(c,None) for c in UNKNOWN_PRIMARY+UNKNOWN_RARE])
print('known',len(K),'unknown',len(U),'ts null known %.3f unknown %.3f'%(K.ts.isna().mean(),U.ts.isna().mean()), 'blocks',len(edges))
for D in (K,U): D['blk']=np.where(D.ts.isna(),-1,block(D.ts.fillna(0).values))
kb=set(K.blk); kip=set(K.src_ip)
U['blk_known']=U.blk.isin(kb); U['ip_known']=U.src_ip.isin(kip)
print('\nunknown share in a block that has known-sample flows: %.3f'%U.blk_known.mean())
print('unknown share whose src_ip appears in known sample: %.3f'%U.ip_known.mean())
print('unknown share sharing block AND src_ip: %.3f'%(U.blk_known&U.ip_known).mean())
print(U.groupby('detailed_label')[['blk_known','ip_known']].mean().join(U.detailed_label.value_counts()).round(3))
K['grp']='known'; U['grp']='unknown'
A=pd.concat([K[['blk','grp','detailed_label']],U[['blk','grp','detailed_label']]])
t=pd.crosstab(A.blk,A.grp)
t['start']=[pd.to_datetime(edges[b],unit='s').strftime('%Y-%m-%d') for b in t.index]
t['known_classes']=[','.join(sorted(K[K.blk==b].detailed_label.unique())) for b in t.index]
t['unknown_families']=[','.join(sorted(U[U.blk==b].detailed_label.unique())) for b in t.index]
print(t.to_string())
U.to_parquet('results/round2/unk_blocks.parquet')
