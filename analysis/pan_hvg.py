"""Fit published Scanpy HVG selectors on training donors, and isolate Pearson query scaling."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import warnings
import numpy as np
import pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits
from paths import ALLOCATION, ALLOCATION_CACHE, RESULTS, CACHE
from core import PAN_TYPES, SEED, DEPTHS, raw_ladder, transform, row_sum, classifier, scores, features_for, Query
from pancreas import cohort, LADDER, FIXED

@lru_cache(maxsize=1)
def fixed_queries():
    m,g,x=cohort()
    folder=ALLOCATION_CACHE/"query_pancreas"
    if all((folder/f"fixed_{d}.npz").exists() for d in FIXED):
        qs={d:sparse.load_npz(folder/f"fixed_{d}.npz") for d in FIXED}
    else:
        qs=raw_ladder(x,m.raw_reads.to_numpy(),np.arange(len(m)),FIXED,1,0)
    return {(h,d):Query(z[idx]) for h,idx in m.groupby("donor").indices.items() for d,z in qs.items()}

def select_features(counts,norm,method):
    import anndata as ad
    import scanpy as sc
    n=counts.shape[0]
    sums=np.asarray(counts.sum(axis=0,dtype=np.float64)).ravel()
    sq=np.asarray(counts.astype(np.float64).power(2).sum(axis=0)).ravel()
    active=(sq*n>sums*sums)
    top=min(1000,int(active.sum()))
    obj=ad.AnnData(norm if method=="seurat" else counts)
    errors=[]
    for span in ([0.3] if method=="seurat" else [0.3,0.5,0.75,1.0]):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore",UserWarning)
                warnings.simplefilter("ignore",RuntimeWarning)
                result=sc.pp.highly_variable_genes(obj,n_top_genes=top,flavor=method,n_bins=20,
                                                  span=span,inplace=False)
            feat=np.flatnonzero(result.highly_variable.to_numpy() & active)
            if len(feat)<20: raise ValueError("fewer than 20 variable genes selected")
            return feat,span," | ".join(errors)
        except (ValueError, FloatingPointError, IndexError) as ex:
            errors.append(str(ex).replace("\n"," ")[:160])
    return None,None," | ".join(errors)

def train_draw(rep):
    m,genes,x=cohort();donors=m.donor.to_numpy()
    groups=np.unique(donors)
    rng=np.random.default_rng([SEED,2,rep])
    chosen=np.concatenate([rng.choice(np.flatnonzero(donors==h),60,replace=False) for h in groups])
    tr=raw_ladder(x,m.raw_reads.to_numpy(),chosen,LADDER,3,rep)
    labels=pd.Categorical(m.cell_type,categories=PAN_TYPES).codes.astype(np.int64)
    return donors,groups,chosen,tr,labels

def run(job):
    study,rep=job
    folder=RESULTS/(study+"_draws");folder.mkdir(exist_ok=True)
    dest=folder/f"draw_{rep+1:02d}.csv.gz"
    if dest.exists():return dest.name
    with threadpool_limits(1):
        donor,groups,chosen,tr,labels=train_draw(rep)
        bank=fixed_queries();ranks=np.tile(np.arange(60),len(groups));out=[]
        for h in groups:
            truth=labels[donor==h]
            for arm,per,mult in [("shallow",60,1),("deep",15,4)]:
                take=np.flatnonzero((donor[chosen]!=h)&(ranks<per))
                y=labels[chosen[take]]
                for sd in DEPTHS:
                    d=sd*mult; b=sd*300
                    if study=="pearson" and (arm!="deep" or d not in [512,1024,50000]):continue
                    z=tr[d][take]; tot=row_sum(z)
                    assert len(y)*d==b and not np.any(donor[chosen[take]]==h)
                    if study=="hvg":
                        norm=transform(z,tot,"log",10000.)
                        for sel in ("seurat","seurat_v3"):
                            feat,span,error=select_features(z,norm,sel)
                            if feat is None:
                                for q in FIXED:out.append((rep+1,h,arm,d,b,sel,span,0,q,np.nan,np.nan,"",error))
                                continue
                            pca,lr,_=classifier(norm[:,feat].toarray().astype(np.float64),y)
                            for q in FIXED:
                                xq=bank[h,q].project_features(feat,dict(mode="log",scale=10000.))
                                f1,ba,cm=scores(truth,lr.predict(pca.transform(xq)),len(PAN_TYPES))
                                out.append((rep+1,h,arm,d,b,sel,span,len(feat),q,f1,ba," ".join(map(str,cm.ravel())),error))
                    else:
                        xt,feat,fitted,_=features_for(z,"pearson");pca,lr,_=classifier(xt,y)
                        target=float(np.median(tot[tot>0]))
                        mu=target*fitted["rates"];sigma=np.sqrt(mu+mu**2/100)
                        for q in FIXED:
                            query=bank[h,q]
                            matched=query.matrix[:,feat].toarray()*(target/np.maximum(query.total,1))[:,None]
                            common=np.clip((matched-mu)/sigma,-fitted["cap"],fitted["cap"])
                            usual=query.project_features(feat,fitted)
                            for variant,xq in [("per_query_library",usual),("training_median_library",common)]:
                                f1,ba,cm=scores(truth,lr.predict(pca.transform(xq)),len(PAN_TYPES))
                                out.append((rep+1,h,arm,d,b,variant,np.nan,len(feat),q,f1,ba," ".join(map(str,cm.ravel())),""))
        tmp=dest.with_suffix(".part")
        pd.DataFrame(out,columns=["draw","donor","arm","depth","budget","method","span","features","query_depth",
                                  "macro_f1","balanced_accuracy","confusion","loess_messages"]).to_csv(tmp,index=False,compression="gzip")
        tmp.replace(dest)
    return f"{study} draw {rep+1}"

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("study",choices=["hvg","pearson"]);p.add_argument("--workers",type=int,default=1)
    p.add_argument("--draws",type=int,default=20);args=p.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        for msg in pool.map(run,[(args.study,r) for r in range(args.draws)]): print(msg,flush=True)
