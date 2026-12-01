"""Donor-paired transcriptome tests on full CD14 monocyte pseudobulks."""
import argparse
from itertools import product
import numpy as np
import pandas as pd
from scipy.stats import rankdata,ttest_1samp,false_discovery_control
from paths import DATA, RESULTS

def logcpm(raw):
    return np.log2(1e6*raw/raw.sum(axis=-1,keepdims=True)+0.5)

def bh(p):
    p=np.asarray(p);out=np.full(len(p),np.nan);ok=np.isfinite(p)
    out[ok]=false_discovery_control(p[ok]);return out

def run(group,workers):
    from pydeseq2.dds import DeseqDataSet
    from pydeseq2.ds import DeseqStats
    from pydeseq2.default_inference import DefaultInference
    m=pd.read_csv(DATA/"visit_samples.csv");raw=np.load(DATA/"visit_pseudobulk.npz")["counts"]
    genes=pd.read_csv(DATA/"geo_genes.csv")
    use=np.ones(len(m),bool) if group=="all8" else m.donor.ne("P6").to_numpy()
    m=m[use].reset_index(drop=True);raw=raw[use]
    donors=sorted(m.donor.unique());k=len(donors)
    assert set(m.time)=={0,2,7} and len(m)==3*k
    mask=(1e6*raw/raw.sum(1,keepdims=True)>=10).sum(0)>=k
    info=m[["donor"]].copy();info["visit"]=m.time.map({0:"baseline",2:"early",7:"late7"})
    info.index=m.donor+"_"+info.visit
    counts=pd.DataFrame(raw[:,mask],index=info.index,columns=genes.id.to_numpy()[mask])
    infer=DefaultInference(n_cpus=workers,backend="loky")
    dds=DeseqDataSet(counts=counts,metadata=info,design_factors=["donor","visit"],ref_level=["visit","baseline"],
                     refit_cooks=False,quiet=True,inference=infer)
    dds.deseq2()
    donor_vectors=[];global_results=[];de_tables=[]
    signs=np.array(list(product((-1.,1.),repeat=k)));upper=np.triu_indices(k,1)
    for code,label in [(2,"early"),(7,"late7")]:
        model=DeseqStats(dds,contrast=["visit",label,"baseline"],alpha=.05,cooks_filter=True,
                         independent_filter=False,inference=infer,quiet=True)
        model.summary()
        fitted=model.results_df.copy().reindex(counts.columns)
        assert np.array_equal(m[m.time.eq(0)].donor,m[m.time.eq(code)].donor)
        difference=(logcpm(raw[m.time.eq(code)])-logcpm(raw[m.time.eq(0)]))[:,mask]
        loc=genes.loc[mask,["id","symbol"]].reset_index(drop=True)
        average=difference.mean(0)
        exact=(np.abs(signs@difference/k) >= (np.abs(average)[None,:]-1e-12)).mean(0)
        pa=ttest_1samp(difference,0,axis=0).pvalue
        loc["visit"]=label;loc["n_paired_donors"]=k
        for c in fitted:loc["deseq_"+c]=fitted[c].to_numpy()
        loc["mean_paired_log2CPM_difference"]=average
        loc["paired_t_p"]=pa;loc["paired_t_BH"]=bh(pa);loc["paired_exact_p"]=exact;loc["paired_exact_BH"]=bh(exact)
        de_tables.append(loc)
        rank=rankdata(difference,axis=1);cor=np.corrcoef(rank)
        val=cor[upper].mean()
        null=(signs[:,upper[0]]*signs[:,upper[1]]*cor[upper]).mean(1)
        p_global=float((null>=val-1e-12).mean())
        global_results.append((group,label,k,mask.sum(),val,p_global,len(signs)))
        for i,h in enumerate(donors):
            for j in range(i+1,k):donor_vectors.append((group,label,h,donors[j],cor[i,j]))
    out=pd.concat(de_tables,ignore_index=True)
    out["BH_both_visits"]=bh(out.deseq_pvalue)
    out.to_csv(RESULTS/f"paired_de_{group}.csv.gz",index=False)
    pd.DataFrame(global_results,columns=["group","visit","n_donors","genes","mean_between_donor_spearman","exact_global_p","sign_patterns"]).to_csv(RESULTS/f"paired_global_{group}.csv",index=False)
    pd.DataFrame(donor_vectors,columns=["group","visit","donor_a","donor_b","effect_spearman"]).to_csv(RESULTS/f"donor_effect_agreement_{group}.csv",index=False)
    print(group,len(out),out.groupby("visit").deseq_padj.apply(lambda x:int(x.lt(.05).sum())).to_dict(),flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--group",choices=["all8","without_P6","both"],default="both")
    a=parser.parse_args()
    for group in (["all8","without_P6"] if a.group=="both" else [a.group]):run(group,a.workers)
