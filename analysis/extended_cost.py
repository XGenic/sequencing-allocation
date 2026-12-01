"""Price attainable depths using a measured library and test higher-depth training cohorts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from threadpoolctl import threadpool_limits
from paths import DATA, RESULTS
from blood_queries import queries, make_queries, fit_predict
from tcell_designs import priced_folds

DEPTHS=(32,128,512,1024,2048,3072,4096,5120,6144,7168,7500)
PER_CELL=0.20
PER_PAIR=4392/725000000

def calibration():
    histogram=pd.read_csv(DATA/"calibration_histogram.csv")
    metrics=pd.read_csv(DATA/"calibration_metrics.csv").iloc[0]
    cells=int(str(metrics["Estimated Number of Cells"]).replace(",",""))
    full=int(str(metrics["Number of Reads"]).replace(",",""))/cells
    r=histogram.supporting_read_pairs.to_numpy(); count=histogram.observed_umis.to_numpy()
    ceiling=count.sum()/cells
    def yield_at(frac):
        if frac==1:return ceiling
        return np.sum(count*(-np.expm1(r*np.log1p(-frac))))/cells
    rows=[]
    for d in (*DEPTHS,8192):
        f=brentq(lambda z:yield_at(z)-d,0,1) if d<=ceiling else np.nan
        price=PER_CELL+full*f*PER_PAIR
        rows.append((d,full*f,f,price,ceiling,full))
    return pd.DataFrame(rows,columns=["depth","raw_read_pairs_per_cell","fraction_of_calibration_run",
                        "cost_per_cell","maximum_observed_mean_umi","full_pairs_per_cell"]).set_index("depth")

def design(pool,cal):
    if pool==8192:
        return [(n,d,np.nan,np.nan) for n in (100,200) for d in (2048,4096,6144,7500,8192)]
    depths=[d for d in DEPTHS if d<=pool]
    cases=[]
    for cap in (50,100,250):
        for d in depths:
            unit=cal.loc[d,"cost_per_cell"];n=int(np.floor(cap/unit))
            assert n*unit<=cap and (n+1)*unit>cap
            cases.append((n,d,cap,n*unit))
    return cases

def run(rep):
    folder=RESULTS/"cost_draws";folder.mkdir(exist_ok=True);dest=folder/f"draw_{rep+1:02d}.csv.gz"
    if dest.exists():return dest.name
    with threadpool_limits(1):
        bank=queries();cal=calibration();rows=[]
        cases={pool:design(pool,cal) for pool in (4096,7500,8192)}
        for fold in priced_folds(rep,cases):
            for q,f1,ba,cm in fit_predict(fold.counts,fold.labels,fold.held,fold.truth,bank,(1024,2048)):
                rows.append((rep+1,fold.held,fold.eligibility,fold.cap,fold.cost,fold.n,fold.depth,q,f1,ba,
                             " ".join(map(str,fold.donor_counts)),cm))
        tmp=dest.with_suffix(".part")
        pd.DataFrame(rows,columns=["draw","donor","min_eligible_umi","dollar_cap","modeled_cost","n","depth","query_umi",
             "macro_f1","balanced_accuracy","train_cells_P1_to_P8","confusion"]).to_csv(tmp,index=False,compression="gzip")
        tmp.replace(dest)
    return dest.name

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--workers",type=int,default=1);p.add_argument("--draws",type=int,default=8)
    args=p.parse_args();make_queries();calibration().to_csv(RESULTS/"extended_calibration.csv")
    with ProcessPoolExecutor(args.workers) as pool:
        for msg in pool.map(run,range(args.draws)):print(msg,flush=True)
