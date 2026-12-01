"""Check the rejected re-export separately from the GEO-based classification experiments."""
import json
import sys
import numpy as np
import pandas as pd
from core import SCRATCH,OUT
import h5py
from prepare_blood import get,META


def main():
    SCRATCH.mkdir(parents=True,exist_ok=True);OUT.mkdir(exist_ok=True)
    url="https://zenodo.org/records/22883697/files/hao_citeseq_pbmc_rna.h5ad"
    with h5py.File(get(SCRATCH/"hao_rna.h5ad",url)) as f:
        x=f["X"];ptr=x["indptr"][:];n=len(ptr)-1;tot=np.zeros(n,np.int64)
        for s in range(0,n,1024):
            ix=ptr[s:min(n,s+1024)+1]
            tot[s:s+len(ix)-1]=np.add.reduceat(x["data"][ix[0]:ix[-1]],ix[:-1]-ix[0],dtype=np.int64)
        m=pd.read_csv(get(SCRATCH/"hao_original_metadata.csv.gz",META),index_col=0).loc[f["obs/_index/values"].asstr()[:]]
        result=dict(export="https://zenodo.org/records/22883697",cells=n,
                    matching_own_SCT=int((tot==f["obs/nCount_SCT"][:]).sum()),
                    matching_GEO_RNA=int((tot==m.nCount_RNA).sum()),
                    median_absolute_RNA_error=float(np.median(abs(tot-m.nCount_RNA))),
                    max_absolute_RNA_error=int(np.max(abs(tot-m.nCount_RNA))),used_for_analysis=False)
    (OUT/"export_count_audit.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(result)


if __name__=="__main__":main()
