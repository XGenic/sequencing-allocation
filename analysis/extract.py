"""Recover the two new training panels and full donor pseudobulks in one pass through GEO."""
import gzip
import json
import numpy as np
import pandas as pd
from scipy import sparse
from paths import DATA, RESULTS, geo_source
from blood import TYPES
from core import row_sum

def run():
    source=geo_source()
    stem="GSM5008737_RNA_3P-"
    bar=pd.read_csv(source/(stem+"barcodes.tsv.gz"),header=None)[0]
    genes=pd.read_csv(source/(stem+"features.tsv.gz"),sep="\t",header=None)
    m=pd.read_csv(source/"hao_original_metadata.csv.gz",index_col=0).loc[bar].copy()
    assert len(m)==161764 and m.index.is_unique and genes[2].eq("Gene Expression").all()
    assert set(m.time.unique()) == {0,2,7}
    t=m.time.eq(0) & m["celltype.l2"].isin(TYPES)
    mon=m["celltype.l2"].eq("CD14 Mono")
    rng=np.random.default_rng(119057)
    priority=rng.random(len(m))
    eligible=[]
    for threshold in [0,2048,4096,6144,7500,8192]:
        name=f"pool_{threshold}"
        m[name]=False
        groups=m[t & m.nCount_RNA.ge(threshold)].groupby(["donor","celltype.l2"]).size()
        eligible.extend((threshold,*k,int(v)) for k,v in groups.items())
        if threshold in [4096,7500,8192]:
            for donor in sorted(m.donor.unique()):
                ix=np.flatnonzero(t & m.nCount_RNA.ge(threshold) & m.donor.eq(donor))
                chosen=ix[np.argsort(priority[ix])[:400]]
                m.iloc[chosen,m.columns.get_loc(name)]=True
    pd.DataFrame(eligible,columns=["min_umi","donor","subtype","n"]).to_csv(RESULTS/"tcell_eligibility.csv",index=False)
    high=m[["pool_4096","pool_7500","pool_8192"]].any(axis=1)
    m["visit_panel"]=False
    samples=[];sid=np.full(len(m),-1,dtype=np.int16)
    for i,((donor,visit),g) in enumerate(m[mon].groupby(["donor","time"],sort=True)):
        ix=m.index.get_indexer(g.index);sid[ix]=i
        pool=ix[m.nCount_RNA.to_numpy()[ix]>=4096]
        sel=pool[np.argsort(priority[pool])[:256]]
        assert len(sel)==256
        m.iloc[sel,m.columns.get_loc("visit_panel")]=True
        samples.append((donor,visit,len(ix),len(pool),len(sel)))
    use=high | m.visit_panel
    lookup=np.full(len(m),-1,np.int32)
    lookup[use]=np.arange(use.sum(),dtype=np.int32)
    vs=[];rows=[];cols=[];totals=np.zeros(len(m),np.int64)
    pb=np.zeros((len(samples),len(genes)),np.int64);seen=0
    with gzip.open(source/(stem+"matrix.mtx.gz"),"rb") as handle:
        assert b"coordinate integer" in handle.readline()
        line=handle.readline()
        while line.startswith(b"%"): line=handle.readline()
        ng,nc,nnz=map(int,line.split())
        assert (ng,nc)==(len(genes),len(m))
        for chunk in pd.read_csv(handle,sep=" ",header=None,dtype=np.int32,chunksize=1000000):
            g=chunk[0].to_numpy()-1;c=chunk[1].to_numpy()-1;v=chunk[2].to_numpy()
            assert v.min()>0
            seen+=len(c);totals+=np.bincount(c,weights=v,minlength=nc).astype(np.int64)
            r=lookup[c];keep=r>=0
            rows.append(r[keep]);cols.append(g[keep]);vs.append(v[keep])
            s=sid[c];ok=s>=0
            if np.any(ok):
                np.add.at(pb,(s[ok],g[ok]),v[ok])
    assert seen==nnz and np.array_equal(totals,m.nCount_RNA)
    x=sparse.csr_matrix((np.concatenate(vs),(np.concatenate(rows),np.concatenate(cols))),shape=(use.sum(),ng))
    assert np.array_equal(row_sum(x),totals[use])
    for label,mask,fields in [("high_t",high,["pool_4096","pool_7500","pool_8192"]),("visit",m.visit_panel,[])]:
        subset=m.loc[mask,["donor","time","celltype.l2","nCount_RNA","Batch",*fields]].copy()
        subset.index.name="cell"
        subset.to_csv(DATA/f"{label}_cells.csv")
        sparse.save_npz(DATA/f"{label}_counts.npz",x[lookup[mask]])
    samples=pd.DataFrame(samples,columns=["donor","time","n_cells","n_eligible_4096","sampled_cells"])
    samples["total_umis"]=pb.sum(1)
    assert np.array_equal(samples.total_umis,m[mon].groupby(["donor","time"]).nCount_RNA.sum())
    samples.to_csv(DATA/"visit_samples.csv",index=False)
    np.savez_compressed(DATA/"visit_pseudobulk.npz",counts=pb)
    genes.columns=["id","symbol","type"]
    genes.to_csv(DATA/"geo_genes.csv",index=False)
    info=dict(cells_checked=int(len(m)),max_umi_error=int(abs(totals-m.nCount_RNA).max()),
              monocyte_cells=int(mon.sum()),cells_by_visit={int(k):int(v) for k,v in m[mon].time.value_counts().items()},
              counts_stored=int(nnz),cost_training_cells=int(high.sum()),budget_monocyte_cells=int(m.visit_panel.sum()),
              seed=119057,geo_accession="GSM5008737")
    (DATA/"extraction.json").write_text(json.dumps(info,indent=2))
    print(info,flush=True)

if __name__=="__main__": run()
