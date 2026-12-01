"""Paired 20-draw normalization, marker masking, PCA, and query-depth experiments."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import time
import numpy as np
import pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits
from core import HERE, PANCREAS_DATA, OUT, SCRATCH, SEED, PAN_TYPES, DEPTHS, MASK
from core import raw_ladder, Query, features_for, classifier, scores

LADDER=sorted(set(DEPTHS)|{4*d for d in DEPTHS})
FIXED=[1000,10000,50000]
VARIANTS=[("log10k","log",False),("sqrt","sqrt",False),("log100","log100",False),
          ("adaptive","adaptive",False),("pearson","pearson",False),
          ("l2_log","log_l2",False),("masked_log10k","log",True),("masked_sqrt","sqrt",True)]


@lru_cache(maxsize=1)
def cohort():
    folder=PANCREAS_DATA
    m=pd.read_csv(folder/"cells.csv")
    g=pd.read_csv(folder/"genes.csv").gene.to_numpy()
    x=sparse.load_npz(folder/"counts.npz")
    assert set(MASK)<=set(g)
    return m,g,x


def prepare():
    folder=SCRATCH/"query_pancreas"
    folder.mkdir(parents=True,exist_ok=True)
    m,g,x=cohort()
    for name,depths in [("fixed",FIXED),("common",LADDER)]:
        if all((folder/f"{name}_{d}.npz").is_file() for d in depths):
            continue
        q=raw_ladder(x,m.raw_reads.to_numpy(),np.arange(len(m)),depths,1,0)
        for d,z in q.items():
            sparse.save_npz(folder/f"{name}_{d}.npz",z,compressed=False)
    (OUT/"pan_draws").mkdir(parents=True,exist_ok=True)


@lru_cache(maxsize=1)
def queries():
    m,genes,x=cohort()
    keep=np.flatnonzero(~np.isin(genes,MASK))
    bank={}
    for policy,depths in [("fixed",FIXED),("common",LADDER)]:
        for d in depths:
            z=sparse.load_npz(SCRATCH/"query_pancreas"/f"{policy}_{d}.npz")
            for donor,idx in m.groupby("donor").indices.items():
                part=z[idx]
                bank[policy,d,donor,False]=Query(part)
                bank[policy,d,donor,True]=Query(part[:,keep])
    return bank


def run(repeat):
    dest=OUT/"pan_draws"/f"draw_{repeat+1:02d}.csv.gz"
    if dest.is_file(): return str(dest.name)
    with threadpool_limits(1):
        m,g,x=cohort()
        donors=m.donor.to_numpy()
        labels=pd.Categorical(m.cell_type,categories=PAN_TYPES).codes.astype(np.int64)
        donor_ids=sorted(set(donors))
        rng=np.random.default_rng([SEED,2,repeat])
        chosen=np.concatenate([rng.choice(np.flatnonzero(donors==h),60,replace=False) for h in donor_ids])
        rank=np.tile(np.arange(60),len(donor_ids))
        training=raw_ladder(x,m.raw_reads.to_numpy(),chosen,LADDER,3,repeat)
        bank=queries()
        keep=np.flatnonzero(~np.isin(g,MASK))
        rows=[]
        diagnostics=[]
        for h in donor_ids:
            iq=np.flatnonzero(donors==h)
            yq=labels[iq]
            for arm,per,mult in [("shallow",60,1),("deep",15,4)]:
                it=np.flatnonzero((donors[chosen]!=h)&(rank<per))
                assert not len(np.intersect1d(iq,chosen[it]))
                yt=labels[chosen[it]]
                trcounts=np.bincount(yt,minlength=len(PAN_TYPES))
                for shallow in DEPTHS:
                    d=shallow*mult
                    B=shallow*300
                    assert len(it)*d==B
                    full=training[d][it]
                    masked=full[:,keep]
                    for name,mode,mask in VARIANTS:
                        train=masked if mask else full
                        xt,feat,fit,median_var=features_for(train,mode)
                        models=[(name,*classifier(xt,yt))]
                        if name=="log10k": models.append(("no_pca",*classifier(xt,yt,False)))
                        for query,qdepth,which in [("fixed_1k",1000,"fixed"),("fixed_10k",10000,"fixed"),
                              ("fixed_50k",50000,"fixed"),("common_shallow",shallow,"common"),
                              ("common_deep",4*shallow,"common")]:
                            xq=bank[which,qdepth,h,mask].project_features(feat,fit)
                            for variant,pca,lr,pcs in models:
                                projected=pca.transform(xq) if pca is not None else xq
                                pred=lr.predict(projected)
                                f1,rec,cm=scores(yq,pred,len(PAN_TYPES))
                                rows.append((repeat+1,h,arm,len(it),d,B,variant,query,qdepth,f1,rec,
                                             " ".join(map(str,trcounts))," ".join(map(str,cm.ravel()))))
                                if query=="fixed_10k" and variant=="log10k":
                                    ppy=np.flatnonzero(g[feat]=="PPY")
                                    loading=float(np.linalg.norm(pca.components_[:,ppy[0]])) if len(ppy) else 0.
                                    gamma=PAN_TYPES.index("gamma")
                                    cos=np.nan
                                    if (yt==gamma).any():
                                        a,b=pcs[yt==gamma].mean(0),projected[yq==gamma].mean(0)
                                        cos=float(a@b/max(1e-15,np.linalg.norm(a)*np.linalg.norm(b)))
                                    diagnostics.append((repeat+1,h,arm,d,B,median_var,loading,cos,
                                                        float(np.linalg.norm(projected.mean(0)-pcs.mean(0)))))
        keys=["draw","donor","arm","n","depth","budget","variant","query","query_depth",
              "macro_f1","balanced_accuracy","training_class_counts","confusion"]
        out=pd.DataFrame(rows,columns=keys)
        assert len(out)==6*2*11*9*5
        pd.DataFrame(diagnostics,columns=["draw","donor","arm","depth","budget","top1000_median_variance",
            "PPY_loading_norm","gamma_centroid_cosine","pc_mean_shift"]).to_csv(
            dest.with_name(f"diagnostics_{repeat+1:02d}.csv"),index=False)
        temp=dest.with_suffix(".tmp")
        out.to_csv(temp,index=False,compression="gzip")
        temp.replace(dest)
    return dest.name


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--repeats",type=int,default=20)
    args=p.parse_args()
    prepare()
    start=time.monotonic()
    if args.workers==1:
        for i in range(args.repeats): print(run(i),round(time.monotonic()-start),flush=True)
    else:
        with ProcessPoolExecutor(args.workers) as pool:
            for name in pool.map(run,range(args.repeats)):
                print(name,round(time.monotonic()-start),flush=True)
