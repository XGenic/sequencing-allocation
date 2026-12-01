"""Recreate the original eight target depths from the measured read-support histogram."""
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from paths import DATA,ALLOCATION

def main():
    hist=pd.read_csv(DATA/"calibration_histogram.csv")
    metrics=pd.read_csv(DATA/"calibration_metrics.csv").iloc[0]
    cells=int(str(metrics["Estimated Number of Cells"]).replace(",",""))
    reads=int(str(metrics["Number of Reads"]).replace(",",""))
    r=hist.supporting_read_pairs.to_numpy();n=hist.observed_umis.to_numpy()
    def recovered(f):return np.sum(n*(-np.expm1(r*np.log1p(-f))))/cells
    rows=[]
    for d in (16,32,64,128,256,512,1024,2048):
        frac=brentq(lambda f:recovered(f)-d,0,1-1e-12);rows.append((d,frac*(reads/cells),frac))
    pd.DataFrame(rows,columns=["target_mean_umi_per_cell","estimated_raw_pairs_per_cell","fraction_of_full_run"]).to_csv(ALLOCATION/"blood_read_calibration.csv",index=False)

if __name__=="__main__":main()
