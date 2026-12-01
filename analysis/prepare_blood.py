"""Prepare the untreated T-cell panel and an independent read-to-UMI calibration."""
import hashlib
import json
import sys
import urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import brentq
from core import HERE,SCRATCH,OUT
from paths import raw_directory
import h5py

DATA=HERE/"data"
TYPES=("CD4 Naive","CD4 TCM","CD4 TEM","CD8 Naive","CD8 TCM","CD8 TEM","Treg","MAIT")
META="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE164nnn/GSE164378/suppl/GSE164378_sc.meta.data_3P.csv.gz"
TENX="https://cf.10xgenomics.com/samples/cell-exp/3.0.0/pbmc_1k_v3/pbmc_1k_v3_"


def get(path,url):
    published=raw_directory()/path.name
    if published.is_file():
        return published
    if not path.exists():
        print("Downloading",path.name,flush=True)
        partial=path.with_name(path.name+".part")
        urllib.request.urlretrieve(url,partial)
        partial.replace(path)
    return path


def blood():
    import gzip
    geo = "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM5008nnn/GSM5008737/suppl/"
    stem = "GSM5008737_RNA_3P-"
    files = {n:get(SCRATCH/(stem+n),geo+stem+n) for n in ["matrix.mtx.gz","features.tsv.gz","barcodes.tsv.gz"]}
    table = pd.read_csv(get(SCRATCH/"hao_original_metadata.csv.gz",META),index_col=0)
    ids = pd.read_csv(files["barcodes.tsv.gz"],header=None).iloc[:,0]
    genes = pd.read_csv(files["features.tsv.gz"],header=None,sep="\t")
    assert set(ids)==set(table.index) and len(ids)==len(table)==161764 and ids.is_unique
    assert genes.iloc[:,2].eq("Gene Expression").all()
    m=table.loc[ids].copy()
    target=m.time.eq(0)&m["celltype.l2"].isin(TYPES)
    eligible=target & m.nCount_RNA.ge(2048)
    counts=m[eligible].groupby(["donor","celltype.l2"]).size().rename("eligible").reset_index()
    counts.to_csv(OUT/"blood_eligible.csv",index=False)
    rng=np.random.default_rng(614029);picked=np.zeros(len(m),bool)
    for h in sorted(m.donor.unique()):
        pool=np.flatnonzero(eligible & m.donor.eq(h))
        picked[rng.choice(pool,1200,replace=False)]=True
    lookup=np.full(len(m),-1,np.int32); lookup[picked]=np.arange(picked.sum(),dtype=np.int32)
    vv=[];rr=[];cc=[]; totals=np.zeros(len(m),np.int64); nnz=0
    with gzip.open(files["matrix.mtx.gz"],"rb") as source:
        assert b"coordinate integer" in source.readline()
        line=source.readline()
        while line.startswith(b"%"):
            line=source.readline()
        ng,nc,stored=map(int,line.split());assert (ng,nc)==(len(genes),len(ids))
        for chunk in pd.read_csv(source,sep=" ",header=None,names=["gene","cell","umi"],dtype=np.int32,chunksize=1000000):
            col=chunk.cell.to_numpy()-1; val=chunk.umi.to_numpy(); assert val.min()>0
            totals+=np.bincount(col,weights=val,minlength=len(m)).astype(np.int64)
            rows=lookup[col]; keep=rows>=0
            rr.append(rows[keep]); cc.append(chunk.gene.to_numpy()[keep]-1); vv.append(val[keep]); nnz+=len(col)
    assert nnz==stored and np.array_equal(totals,m.nCount_RNA), (int(np.sum(totals!=m.nCount_RNA)),np.max(np.abs(totals-m.nCount_RNA)))
    x=sparse.csr_matrix((np.concatenate(vv),(np.concatenate(rr),np.concatenate(cc))),shape=(picked.sum(),ng))
    m["umi"]=totals; selected=m.loc[picked,["donor","celltype.l2","umi","lane","time","nCount_RNA"]].copy();selected.index.name="cell"
    assert np.array_equal(np.asarray(x.sum(1)).ravel(),selected.umi)
    assert x.shape[0]==9600 and pd.crosstab(selected.donor,selected["celltype.l2"]).min().min()>0
    selected.to_csv(DATA/"blood_cells.csv"); pd.Series(genes.iloc[:,1].to_numpy(),name="gene").to_csv(DATA/"blood_genes.csv",index=False)
    sparse.save_npz(DATA/"blood_counts.npz",x)
    record=dict(accession="GSM5008737", matrix=geo+stem+"matrix.mtx.gz",labels=META,n_full=len(m),
                baseline=int(m.time.eq(0).sum()),baseline_target=int(target.sum()),eligible=int(eligible.sum()),
                analyzed=len(selected),types=TYPES,minimum_umi=2048,maximum_difference_author_total=0,
                sampling="1200 per donor, label-blind after eligibility; seed 614029", hashes={})
    for n,path in files.items():
        with path.open("rb") as s: record["hashes"][n]=hashlib.file_digest(s,"sha256").hexdigest()
    (DATA/"blood_manifest.json").write_text(json.dumps(record,indent=2),encoding="utf-8");print(record,flush=True)


def calibration():
    metrics=pd.read_csv(get(DATA/"calibration_metrics.csv",TENX+"metrics_summary.csv")).iloc[0]
    n=int(str(metrics["Estimated Number of Cells"]).replace(",",""))
    raw=int(str(metrics["Number of Reads"]).replace(",","")); full=raw/n
    with h5py.File(get(SCRATCH/"calibration_molecules.h5",TENX+"molecule_info.h5")) as f:
        called=f["barcode_info/pass_filter"][:,0]
        assert len(np.unique(called))==n
        iscell=np.zeros(len(f["barcodes"]),bool);iscell[called]=True
        hist=np.zeros(1,dtype=np.int64)
        for s in range(0,len(f["count"]),500000):
            b=f["barcode_idx"][s:s+500000]
            reads=f["count"][s:s+500000][iscell[b]]
            bins=np.bincount(reads)
            if len(bins)>len(hist): hist=np.pad(hist,(0,len(bins)-len(hist)))
            hist[:len(bins)]+=bins
    r=np.flatnonzero(hist); r=r[r>0]
    pd.DataFrame({"supporting_read_pairs":r,"observed_umis":hist[r]}).to_csv(DATA/"calibration_histogram.csv",index=False)
    def detected(frac):
        return np.sum(hist[r]*(-np.expm1(r*np.log1p(-frac))))/n
    result=[]
    for target in (16,32,64,128,256,512,1024,2048):
        frac=brentq(lambda f:detected(f)-target,0,1-1e-12)
        result.append((target,frac*full,frac))
    pd.DataFrame(result,columns=["target_mean_umi_per_cell","estimated_raw_pairs_per_cell",
                                 "fraction_of_full_run"]).to_csv(OUT/"blood_read_calibration.csv",index=False)
    print("Calibration",n,raw,result,flush=True)


if __name__=="__main__":
    DATA.mkdir(exist_ok=True); SCRATCH.mkdir(parents=True,exist_ok=True); OUT.mkdir(exist_ok=True)
    calibration(); blood()
