"""Test how well a budgeted four-donor pseudobulk reproduces an independent four-donor contrast."""
from itertools import combinations
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import rankdata
from paths import DATA, RESULTS
from core import raw_ladder,row_sum
from paired_de import logcpm

DEPTHS=(16,64,256,1024,4096)

def rankunit(x):
    r=rankdata(x).astype(float);r-=r.mean()
    return r/max(1e-12,np.linalg.norm(r))

def run():
    m=pd.read_csv(DATA/"visit_cells.csv");x=sparse.load_npz(DATA/"visit_counts.npz")
    full=np.load(DATA/"visit_pseudobulk.npz")["counts"]
    samples=pd.read_csv(DATA/"visit_samples.csv")
    groups=np.unique(m.donor);n_genes=x.shape[1]
    assert np.array_equal(row_sum(x),m.nCount_RNA)
    full=full.reshape((8,3,n_genes))
    assert np.array_equal(samples.donor,np.repeat(groups,3)) and np.array_equal(samples.time,np.tile([0,2,7],8))
    pool={(i,t):np.flatnonzero(m.donor.eq(h)&m.time.eq(day)) for i,h in enumerate(groups) for t,day in enumerate([0,2,7])}
    # Full-depth matched-eligibility reference uses all 256 selected cells in each visit.
    panel=np.stack([row_sum(x[idx].T) for idx in pool.values()]).reshape(8,3,n_genes)
    contrasts={}
    def differences(arr,t):
        return logcpm(arr[:,t,:])-logcpm(arr[:,0,:])
    for t in (1,2):
        dif=differences(full,t)
        for train_set in combinations(range(8),4):
            train=np.array(train_set);reference=np.setdiff1d(np.arange(8),train)
            assert not set(groups[reference])&set(groups[train])
            refcounts=full[reference][:,[0,t],:].reshape(8,n_genes)
            mask=np.flatnonzero((refcounts/refcounts.sum(1,keepdims=True)*1e6>=10).sum(0)>=4)
            ref=dif[reference].mean(0)[mask];top=np.argsort(-np.abs(ref),kind="stable")[:50]
            contrasts[t,train_set]=(mask,rankunit(ref),top,np.sign(ref[top])," ".join(groups[reference]))
    rows=[]
    def compare(arr,rep,n,d,label):
        for t,visit in [(1,"early"),(2,"late7")]:
            dif=differences(arr,t)
            for train_set in combinations(range(8),4):
                ix=np.array(train_set);mask,ref,top,sign,test=contrasts[t,train_set]
                estimate=dif[ix].mean(0)[mask]
                rho=rankunit(estimate)@ref;agree=np.mean(np.sign(estimate[top])==sign)
                rows.append((visit,rep,label,n,d,n*d if n and d else np.nan," ".join(groups[ix]),test,len(mask),rho,agree))
    compare(full,0,None,None,"all_cells_full_depth");compare(panel,0,256,None,"eligible_panel_full_depth")
    for rep in range(8):
        rng=np.random.default_rng([52919,rep])
        sel=np.stack([rng.permutation(a)[:160] for a in pool.values()])
        position=np.arange(sel.size).reshape(sel.shape)
        ladder=raw_ladder(x,m.nCount_RNA.to_numpy(),sel.ravel(),DEPTHS,29,rep,seed=52919)
        for n,factor in [(160,1),(40,4)]:
            for sd in (16,64,256,1024):
                d=sd*factor
                agg=np.stack([row_sum(ladder[d][a[:n]].T) for a in position]).reshape(8,3,n_genes)
                assert np.all(agg.sum(2)==n*d)
                compare(agg,rep+1,n,d,"budgeted")
        print("Paired recovery draw",rep+1,flush=True)
    out=pd.DataFrame(rows,columns=["visit","draw","arm","cells_per_donor_visit","umi_per_cell","umi_per_donor_visit",
                                  "discovery_donors","reference_donors","reference_genes","effect_spearman","top50_direction_agreement"])
    out.to_csv(RESULTS/"paired_recovery_draws.csv.gz",index=False)
    out.groupby(["visit","arm","cells_per_donor_visit","umi_per_cell","umi_per_donor_visit"],dropna=False,as_index=False).agg(
        mean_effect_spearman=("effect_spearman","mean"),mean_top50_direction=("top50_direction_agreement","mean"),
        evaluations=("effect_spearman","size")).to_csv(RESULTS/"paired_recovery_summary.csv",index=False)

if __name__=="__main__": run()
