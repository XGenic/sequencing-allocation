"""Post hoc kNN implementation check and fixed-neighborhood-fraction sensitivity."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from threadpoolctl import threadpool_limits
from blood_queries import make_queries, queries
from core import classifier,features_for,scores
from model_family import OUT,neighbor_rules
from tcell_designs import reference_folds

def run(rep):
    path=OUT/"diagnostic_draws"/f"draw_{rep+1:02d}.csv.gz"
    if path.exists(): return path.name
    source=pd.read_csv(OUT/"draws"/path.name)
    source=source[source.study.eq("molecules")&source.model.eq("knn")&source.query_umi.eq(1024)].set_index(["donor","budget_umi","n"])
    rows=[]
    with threadpool_limits(1):
        bank=queries()
        for f in reference_folds(rep,[100,400],(6400,25600,204800)):
            xt,feat,_,_=features_for(f.counts,"sqrt");pca,_,train=classifier(xt,f.labels)
            xq=pca.transform(bank[1024,f.held][:,feat].toarray().astype(float))
            direct,_=neighbor_rules(train,f.labels,xq)
            cm=scores(f.truth,direct,8)[2]
            assert " ".join(map(str,cm.ravel()))==source.loc[(f.held,f.n*f.depth,f.n)].confusion
            for k,kind in [(15,"library_k15"),(f.n//20,"library_five_percent")]:
                model=KNeighborsClassifier(n_neighbors=k,weights="distance",algorithm="brute",n_jobs=1)
                yhat=model.fit(train,f.labels).predict(xq)
                f1,ba,conf=scores(f.truth,yhat,8)
                rows.append((rep+1,f.held,f.n,f.depth,f.n*f.depth,1024,kind,k,int((direct==yhat).sum()),len(direct),
                             f1,ba," ".join(map(str,conf.ravel()))))
    temp=path.with_suffix(".part")
    pd.DataFrame(rows,columns=["draw","donor","n","depth","budget_umi","query_umi","method","k","matching_primary_predictions",
        "test_cells","macro_f1","balanced_accuracy","confusion"]).to_csv(temp,index=False,compression={"method":"gzip","mtime":0})
    temp.replace(path);return path.name

def summarize():
    from summarize_models import paired_stats,STATS
    paths=sorted((OUT/"diagnostic_draws").glob("draw_*.csv.gz"));assert len(paths)==8
    z=pd.concat([pd.read_csv(p) for p in paths],ignore_index=True)
    assert len(z)==768
    blocks=[]
    for (m,b),g in z.groupby(["method","budget_umi"]):
        p=g.pivot(index=["donor","draw"],columns="n",values="macro_f1")
        blocks.append([m,b,p[100].mean(),p[400].mean(),*paired_stats(p[400]-p[100])])
    pd.DataFrame(blocks,columns=["method","budget_umi","f1_100","f1_400",*STATS]).to_csv(OUT/"neighbor_fraction.csv",index=False)
    check=z[z.method.eq("library_k15")]
    agrees=int(check.matching_primary_predictions.sum());total=int(check.test_cells.sum())
    print(f"Independent sklearn kNN agreement {agrees:,}/{total:,}.",flush=True)
    assert agrees==total

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--workers",type=int,default=2);a=p.parse_args()
    make_queries();(OUT/"diagnostic_draws").mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(a.workers) as pool:
        for item in pool.map(run,range(8)):print(item,flush=True)
    summarize()
