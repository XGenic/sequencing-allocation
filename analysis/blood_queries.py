"""Score paired training allocations on nested held-out T-cell queries at three depths."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits
from paths import ALLOCATION, ALLOCATION_CACHE, RESULTS, CACHE
from blood import cohort, NS, TYPES
from core import row_sum, raw_ladder, transform, features_for, classifier, scores
from tcell_designs import reference_folds

QS=(256,1024,2048)

def make_queries():
    if all((CACHE/f"tquery_{d}.npz").is_file() for d in QS): return
    m,x,y=cohort(); total=m.umi.to_numpy(); idx=np.arange(len(m))
    old=ALLOCATION_CACHE/"blood_queries_GSM5008737.npz"
    center=sparse.load_npz(old) if old.is_file() else raw_ladder(x,total,idx,[1024],1,0,seed=67081)[1024]
    remain=x-center
    assert remain.data.min()>=0
    low=raw_ladder(center,np.full(len(m),1024),idx,[256],11,0,seed=63581)[256]
    more=raw_ladder(remain,total-1024,idx,[1024],12,0,seed=63581)[1024]
    for d,z in zip(QS,[low,center,center+more]):
        z=z.tocsr();z.sort_indices()
        assert np.all(row_sum(z)==d)
        sparse.save_npz(CACHE/f"tquery_{d}.npz",z,compressed=False)

@lru_cache(maxsize=1)
def queries():
    m,_,_=cohort(); out={}
    for d in QS:
        q=sparse.load_npz(CACHE/f"tquery_{d}.npz")
        norm=transform(q,row_sum(q),"sqrt",10000)
        for h,idx in m.groupby("donor").indices.items(): out[d,h]=norm[idx].tocsc()
    return out

def fit_predict(train,y,held,truth,bank,depths,check=False):
    xt,features,_,_=features_for(train,"sqrt")
    pca,lr,_=classifier(xt,y)
    weights=(pca.components_.T / np.sqrt(pca.explained_variance_)) @ lr.coef_.T
    bias=lr.intercept_ - pca.mean_ @ weights
    result=[]
    for q in depths:
        query=bank[q,held][:,features]
        prediction=lr.classes_[np.asarray(query@weights+bias).argmax(1)]
        if check:
            original=lr.predict(pca.transform(query.toarray().astype(np.float64)))
            assert np.array_equal(original,prediction)
        f1,rec,cm=scores(truth,prediction,len(TYPES))
        result.append((q,f1,rec," ".join(map(str,cm.ravel()))))
    return result

def run(rep):
    folder=RESULTS/"query_draws";folder.mkdir(exist_ok=True)
    dest=folder/f"draw_{rep+1:02d}.csv.gz"
    if dest.exists():return dest.name
    with threadpool_limits(1):
        bank=queries()
        old=pd.read_csv(ALLOCATION/"blood_draws"/dest.name)
        old=old[old.training_donors.eq(7)].set_index(["donor","n","depth_umi"])
        rows=[]
        for fold in reference_folds(rep,NS):
            n,d,donor=fold.n,fold.depth,fold.held
            check=n==100 and d==256 and donor=="P1"
            for q,f1,rec,cm in fit_predict(fold.counts,fold.labels,donor,fold.truth,bank,QS,check):
                if q==1024:
                    ref=old.loc[(donor,n,d)]
                    assert cm==ref.confusion and abs(f1-ref.macro_f1)<1e-12
                rows.append((rep+1,donor,n,d,n*d,q,f1,rec,cm))
        tmp=dest.with_suffix(".part")
        pd.DataFrame(rows,columns=["draw","donor","n","depth_umi","budget_umi","query_umi","macro_f1","balanced_accuracy","confusion"]).to_csv(tmp,index=False,compression="gzip")
        tmp.replace(dest)
        return dest.name

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--workers",type=int,default=1);p.add_argument("--draws",type=int,default=8)
    args=p.parse_args();make_queries()
    with ProcessPoolExecutor(args.workers) as pool:
        for result in pool.map(run,range(args.draws)): print(result,flush=True)
