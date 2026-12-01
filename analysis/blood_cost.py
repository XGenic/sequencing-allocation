"""Fit new near-equal-dollar allocations and a second-cohort log-normalization control."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from core import OUT,raw_ladder,features_for,classifier,scores,row_sum
from blood import cohort,query_bank,prepare,DS,TYPES

PER_CELL=2000/10000
PER_PAIR=4392/725000000
CAPS=(50.,100.,250.)


def run(rep):
    dest=OUT/"blood_price_draws"/f"draw_{rep+1:02d}.csv.gz"
    if dest.exists():return
    m,x,y=cohort(); donors=m.donor.to_numpy();names=np.unique(donors); queries=query_bank()
    estimate=pd.read_csv(OUT/"blood_read_calibration.csv").set_index("target_mean_umi_per_cell").estimated_raw_pairs_per_cell
    designs=[]
    for budget in CAPS:
        for depth in (32,128,512,1024,2048):
            cost_per_cell=PER_CELL+PER_PAIR*estimate[depth]
            n=int(np.floor(budget/cost_per_cell))
            assert 0 <= budget-n*cost_per_cell < cost_per_cell
            designs.append(("pooled_dollars","sqrt",n,depth,budget))
    for n in (100,400):
        designs.extend(("normalization","log",n,depth,np.nan) for depth in DS)
    rng=np.random.default_rng([67081,2,rep])
    chosen=np.stack([rng.choice(np.flatnonzero(donors==h),400,replace=False) for h in names])
    pos=np.arange(chosen.size).reshape(chosen.shape)
    ladder=raw_ladder(x,m.umi.to_numpy(),chosen.ravel(),DS,3,rep,seed=67081)
    rows=[]
    for h,donor in enumerate(names):
        q=queries[donor]; yq=y[donors==donor]
        order=rng.permutation(np.delete(np.arange(8),h))
        balanced=pos[order].T.ravel()
        for study,mode,n,d,cap in designs:
            idx=balanced[:n];yy=y[chosen.ravel()[idx]];train=ladder[d][idx]
            assert len(idx)==n and not (donors[chosen.ravel()[idx]]==donor).any() and row_sum(train).sum()==n*d
            xt,feat,fit,_=features_for(train,mode);pca,lr,_=classifier(xt,yy)
            f1,rec,cm=scores(yq,lr.predict(pca.transform(q.project_features(feat,fit))),len(TYPES))
            rows.append((study,mode,rep+1,donor,n,d,n*d,cap,n*(PER_CELL+PER_PAIR*estimate[d]),
                         f1,rec," ".join(map(str,cm.ravel()))))
    columns=["study","transform","draw","donor","n","depth_umi","budget_umi","dollar_cap",
             "modeled_cost_USD","macro_f1","balanced_accuracy","confusion"]
    tmp=dest.with_suffix(".tmp");pd.DataFrame(rows,columns=columns).to_csv(tmp,index=False,compression="gzip");tmp.replace(dest)


if __name__=="__main__":
    with threadpool_limits(1):
        prepare();(OUT/"blood_price_draws").mkdir(exist_ok=True)
        for r in range(8):
            run(r); print("Completed cost and log control draw",r+1,flush=True)
