"""Compare a fixed nonlinear kNN rule with the original linear readout on identical folds."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
from paths import ROOT, RESULTS
from blood import TYPES
from blood_queries import QS, make_queries, queries
from core import classifier, features_for, scores
from extended_cost import calibration, design
from tcell_designs import reference_folds, priced_folds

OUT=ROOT/"results/models"
K=15
BUDGETS=(6400,12800,25600,51200,102400,204800)

def neighbor_rules(train,y,test):
    distance=cdist(test,train,metric="sqeuclidean")
    ix=np.argsort(distance,axis=1,kind="stable")[:,:K]
    near=np.take_along_axis(distance,ix,axis=1)
    exact=near==0
    weights=np.divide(1,np.sqrt(near),out=np.zeros_like(near),where=near>0)
    has_exact=exact.any(1)
    weights[has_exact]=exact[has_exact]
    counts=np.bincount(y,minlength=len(TYPES))
    votes=np.zeros((len(test),len(TYPES)),dtype=float)
    np.add.at(votes,(np.arange(len(test))[:,None],y[ix]),weights)
    adjusted=votes/np.maximum(counts,1)
    return votes.argmax(1),adjusted.argmax(1)

def run(rep,output):
    outfile=Path(output)/f"draw_{rep+1:02d}.csv.gz"
    if outfile.exists():return outfile.name
    with threadpool_limits(1):
        qold=pd.read_csv(RESULTS/"query_draws"/outfile.name).set_index(["donor","n","depth_umi","query_umi"])
        cold=pd.read_csv(RESULTS/"cost_draws"/outfile.name)
        cold=cold[cold.dollar_cap.eq(100)].set_index(["donor","min_eligible_umi","depth","query_umi"])
        bank=queries();cal=calibration()
        cases={pool:[v for v in design(pool,cal) if v[2]==100] for pool in (4096,7500)}
        rows=[]
        for study,folds,levels in [("molecules",reference_folds(rep,[100,400],BUDGETS),QS),
                                   ("dollars",priced_folds(rep,cases),(1024,2048))]:
            for fold in folds:
                xt,feat,_,_=features_for(fold.counts,"sqrt")
                pca,lr,train=classifier(xt,fold.labels)
                for depth in levels:
                    if study=="molecules":
                        prior=qold.loc[(fold.held,fold.n,fold.depth,depth)]
                    else:
                        prior=cold.loc[(fold.held,fold.eligibility,fold.depth,depth)]
                        assert prior.n==fold.n and abs(prior.modeled_cost-fold.cost)<1e-8
                        assert tuple(map(int,prior.train_cells_P1_to_P8.split()))==fold.donor_counts
                    test=pca.transform(bank[depth,fold.held][:,feat].toarray().astype(float))
                    plain,balanced=neighbor_rules(train,fold.labels,test)
                    for model,pred in [("logistic",lr.predict(test)),("knn",plain),("knn_balanced",balanced)]:
                        f1,ba,cm=scores(fold.truth,pred,len(TYPES))
                        conf=" ".join(map(str,cm.ravel()))
                        if model=="logistic": assert conf==prior.confusion and abs(f1-prior.macro_f1)<1e-12
                        rows.append((rep+1,fold.held,study,model,fold.eligibility,fold.cap,fold.cost,fold.n,
                                     fold.depth,fold.n*fold.depth,depth,len(fold.truth),
                                     " ".join(map(str,fold.donor_counts)),f1,ba,conf))
        assert len(rows)==1728
        frame=pd.DataFrame(rows,columns=["draw","donor","study","model","eligibility","dollar_cap","modeled_cost",
            "n","depth","budget_umi","query_umi","test_cells","training_cells_P1_to_P8","macro_f1","balanced_accuracy","confusion"])
        temp=outfile.with_suffix(f".{os.getpid()}.part")
        frame.to_csv(temp,index=False,compression={"method":"gzip","mtime":0});temp.replace(outfile)
    return outfile.name

def main():
    p=argparse.ArgumentParser();p.add_argument("--workers",type=int,default=2)
    p.add_argument("--output",type=Path,default=OUT/"draws")
    p.add_argument("--draw",type=int,choices=range(1,9),help="single repeat for an independent replay")
    a=p.parse_args();make_queries();a.output.mkdir(parents=True,exist_ok=True)
    reps=list(range(8)) if a.draw is None else [a.draw-1]
    if a.workers==1:
        for r in reps:print(run(r,a.output),flush=True)
    else:
        with ProcessPoolExecutor(a.workers) as pool:
            for f in pool.map(run,reps,[a.output]*len(reps)):print(f,flush=True)

if __name__=="__main__":main()
