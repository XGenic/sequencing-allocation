"""Molecule-budget and training-donor sweeps on baseline Hao T cells."""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import hypergeom
from threadpoolctl import threadpool_limits
from core import HERE,OUT,SCRATCH,Query,raw_ladder,features_for,classifier,scores,row_sum

TYPES=("CD4 Naive","CD4 TCM","CD4 TEM","CD8 Naive","CD8 TCM","CD8 TEM","Treg","MAIT")
NS=(50,100,200,400,800,1600)
DS=(16,32,64,128,256,512,1024,2048)


@lru_cache(maxsize=1)
def cohort():
    import json
    assert json.loads((HERE/"data/blood_manifest.json").read_text())["accession"]=="GSM5008737"
    m=pd.read_csv(HERE/"data/blood_cells.csv")
    x=sparse.load_npz(HERE/"data/blood_counts.npz")
    y=pd.Categorical(m["celltype.l2"],categories=TYPES).codes.astype(np.int64)
    assert np.array_equal(row_sum(x),m.umi) and min(y)>=0
    return m,x,y


def prepare():
    SCRATCH.mkdir(parents=True,exist_ok=True)
    m,x,y=cohort();path=SCRATCH/"blood_queries_GSM5008737.npz"
    if not path.exists():
        q=raw_ladder(x,m.umi.to_numpy(),np.arange(len(m)),[1024],1,0,seed=67081)[1024]
        assert np.all(row_sum(q)==1024)
        sparse.save_npz(path,q,compressed=False)
    (OUT/"blood_draws").mkdir(parents=True,exist_ok=True)


@lru_cache(maxsize=1)
def query_bank():
    m,x,y=cohort();q=sparse.load_npz(SCRATCH/"blood_queries_GSM5008737.npz")
    return {d:Query(q[idx]) for d,idx in m.groupby("donor").indices.items()}


def run(rep):
    dest=OUT/"blood_draws"/f"draw_{rep+1:02d}.csv.gz"
    if dest.exists(): return dest.name
    with threadpool_limits(1):
        m,x,y=cohort();query=query_bank(); donors=m.donor.to_numpy()
        groups=np.unique(donors)
        rng=np.random.default_rng([67081,2,rep])
        chosen=np.stack([rng.choice(np.flatnonzero(donors==d),400,replace=False) for d in groups])
        pos=np.arange(chosen.size).reshape(chosen.shape)
        ladder=raw_ladder(x,m.umi.to_numpy(),chosen.ravel(),DS,3,rep,seed=67081)
        counts=np.stack([np.bincount(y[donors==d],minlength=len(TYPES)) for d in groups])
        rows=[];cover=[]
        for h,donor in enumerate(groups):
            yr=y[donors==donor]
            dorder=rng.permutation(np.delete(np.arange(len(groups)),h))
            for nd in [7,1,2,4]:
                use=dorder[:nd]
                balanced=pos[use].T.ravel()
                for n in (NS if nd==7 else [400]):
                    indices=balanced[:n];ids=chosen.ravel()[indices]
                    assert n==len(np.unique(ids)) and not (donors[ids]==donor).any()
                    yy=y[ids]
                    class_n=np.bincount(yy,minlength=len(TYPES))
                    donor_n=np.array([(donors[ids]==g).sum() for g in groups])
                    miss=np.prod(hypergeom.pmf(0,counts.sum(1)[:,None],counts,donor_n[:,None]),axis=0)
                    cover.extend((rep+1,donor,nd,n,c,int(a),float(1-b)) for c,a,b in zip(TYPES,class_n,miss))
                    for d in (DS if nd==7 else [128,1024]):
                        z=ladder[d][indices]
                        assert row_sum(z).sum()==n*d
                        xt,feat,fitted,_=features_for(z,"sqrt")
                        pca,model,_=classifier(xt,yy)
                        q=query[donor].project_features(feat,fitted)
                        pred=model.predict(pca.transform(q))
                        f1,rec,cm=scores(yr,pred,len(TYPES))
                        rows.append((rep+1,donor," ".join(groups[use]),nd,n,d,n*d,1024,
                                     f1,rec,len(set(yy))," ".join(map(str,cm.ravel()))))
        assert len(rows)==8*(len(NS)*len(DS)+3*2)
        pd.DataFrame(cover,columns=["draw","donor","training_donors","n","cell_type","observed_training_cells",
            "expected_detection_probability"]).to_csv(dest.with_name(f"coverage_{rep+1:02d}.csv"),index=False)
        columns=["draw","donor","train_donor_ids","training_donors","n","depth_umi","budget_umi",
                 "query_umi","macro_f1","balanced_accuracy","observed_classes","confusion"]
        tmp=dest.with_suffix(".tmp");pd.DataFrame(rows,columns=columns).to_csv(tmp,index=False,compression="gzip")
        tmp.replace(dest)
    return dest.name


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=1);p.add_argument("--repeats",type=int,default=8)
    a=p.parse_args();prepare();start=time.monotonic()
    if a.workers==1:
        for rep in range(a.repeats):print(run(rep),round(time.monotonic()-start),flush=True)
    else:
        with ProcessPoolExecutor(a.workers) as pool:
            for msg in pool.map(run,range(a.repeats)):print(msg,round(time.monotonic()-start),flush=True)
