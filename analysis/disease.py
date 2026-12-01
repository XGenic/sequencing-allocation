"""Within-alpha/beta donor pseudobulk and correlation recovery in disjoint donor halves."""
from itertools import combinations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import rankdata,false_discovery_control
from threadpoolctl import threadpool_limits
from core import PANCREAS_DATA,HERE,OUT,MASK,raw_ladder,row_sum,transform
from paths import raw_directory

DATA=HERE/"data"
DEPTHS=(64,256,1024,4096,12500)
NAMES=np.array(["H1","H2","H3","H4","H5","H6","T2D1","T2D2","T2D3","T2D4"])
T2=np.char.startswith(NAMES,"T2D")


def prepare():
    if (DATA/"disease_counts.npz").exists():return
    src=raw_directory()
    s=pd.read_csv(src/"E-MTAB-5061.sdrf.txt",sep="\t");e=pd.read_csv(src/"ena_runs.tsv",sep="\t")
    d=s.merge(e,left_on="Comment[ENA_RUN]",right_on="run_accession",validate="one_to_one")
    d=d.rename(columns={"Source Name":"cell","Characteristics [individual]":"donor",
                        "Characteristics [inferred cell type]":"type","read_count":"raw_reads",
                        "Characteristics [disease]":"status"})
    d=d[d["Characteristics [single cell quality]"].eq("OK")&d.type.isin(["alpha cell","beta cell"])].copy()
    d["type"]=d.type.str.removesuffix(" cell")
    before=len(d);d=d[d.raw_reads>=50000].sort_values("cell").reset_index(drop=True)
    d=d[["cell","donor","type","status","raw_reads","run_accession"]]
    assert d.donor.str.startswith("T2D").eq(d.status.eq("type II diabetes mellitus")).all()
    gg={}
    with (src/"pancreas_refseq_rpkms_counts_3514sc.txt").open("rb") as stream:
        ids=pd.Index(stream.readline().decode().strip().split("\t")[1:])
        col=ids.get_indexer(d.cell);assert col.min()>=0
        col=col+2+len(ids)
        for line in stream:
            vals=line.rstrip(b"\r\n").split(b"\t");sym,ref=(a.decode() for a in vals[:2])
            if ref.startswith("ERCC-") or sym.startswith("ERCC-") or sym.lower()=="egfp":continue
            v=np.fromiter((int(vals[i]) for i in col),dtype=np.int32,count=len(d))
            if sym in gg:gg[sym]+=v
            else:gg[sym]=v
    x=sparse.csr_matrix(np.stack(list(gg.values()),axis=1))
    assert np.array_equal(pd.read_csv(PANCREAS_DATA/"genes.csv").gene,np.array(list(gg)))
    m=pd.read_csv(PANCREAS_DATA/"cells.csv");pilot=sparse.load_npz(PANCREAS_DATA/"counts.npz")
    h=d.donor.str.startswith("H");j=pd.Index(m.cell).get_indexer(d.cell[h])
    assert j.min()>=0 and (x[h.to_numpy()]!=pilot[j]).nnz==0
    d.to_csv(DATA/"disease_cells.csv",index=False);sparse.save_npz(DATA/"disease_counts.npz",x)
    (DATA/"disease_manifest.json").write_text(json.dumps(dict(qc_alpha_beta=before,eligible=len(d),
             min_raw_reads=50000,healthy_counts_reconciled=int(h.sum())),indent=2))


def pseudobulk(z,group):
    matrix=np.stack([np.asarray(z[group==i].sum(0)).ravel() for i in range(10)])
    return matrix*1e6/np.maximum(1,matrix.sum(1,keepdims=True))


def effect(logcpm,idx):
    return logcpm[idx[T2[idx]]].mean(0)-logcpm[idx[~T2[idx]]].mean(0)


def de_table(cpm,genes,ct):
    eligible=(cpm>=10).sum(0)>=5
    a=np.log2(1+cpm[:,eligible]);delta=effect(a,np.arange(10))
    exceed=np.zeros(len(delta),int)
    for case in combinations(range(10),4):
        mask=np.zeros(10,bool);mask[list(case)]=True
        perm=a[mask].mean(0)-a[~mask].mean(0)
        exceed+=(np.abs(perm)>=np.abs(delta)-1e-12)
    p=exceed/210
    assert p.min()>=1/210
    de=pd.DataFrame(dict(cell_type=ct,gene=genes[eligible],T2D_minus_healthy_log2_CPM=delta,
                         permutation_p=p,BH_FDR=false_discovery_control(p)))
    de.sort_values(["BH_FDR","permutation_p"]).to_csv(OUT/f"de_{ct}.csv.gz",index=False)


def scatter(z,group,panel):
    totals=row_sum(z)
    xt=transform(z[:,panel],totals,"sqrt",10000).toarray().astype(float)
    out=[]
    for i in range(10):
        q=xt[group==i];q=q-q.mean(0);out.append(q.T@q)
    return np.stack(out)


def correlations(sc,ids,cols):
    gram=sc[ids].sum(0)[np.ix_(cols,cols)]
    sd=np.sqrt(np.maximum(0,np.diag(gram)));den=sd[:,None]*sd
    tri=np.triu_indices(len(cols),1)
    cor=np.divide(gram,den,out=np.zeros_like(gram),where=den>0)
    return cor[tri],float((den[tri]>0).mean())


def ranks(x):
    r=rankdata(x);r-=r.mean()
    norm=np.linalg.norm(r)
    return r/norm if norm else np.zeros_like(r)


def study(ct,meta,matrix,genes):
    m=meta[meta.type==ct].reset_index(drop=True);x=matrix[meta.type.eq(ct).to_numpy()]
    group=pd.Categorical(m.donor,categories=NAMES).codes
    assert group.min()==0 and min(np.bincount(group))>=8
    cpm=pseudobulk(x,group);lc=np.log2(1+cpm);de_table(cpm,genes,ct)
    refs=[]; panels=[]; all_ids=np.arange(10)
    for healthy in combinations(range(6),3):
        for t2 in combinations(range(6,10),2):
            test=np.array(healthy+t2);train=np.setdiff1d(all_ids,test)
            incl=np.flatnonzero((cpm[test]>=10).sum(0)>=4)
            lfc=effect(lc,test)[incl]
            mean=cpm[test].mean(0);eligible=np.flatnonzero((mean>=500)&(mean<=5000)&~np.isin(genes,MASK))
            panel=eligible[np.argsort(np.abs(np.log(mean[eligible]/1000)),kind="stable")[:40]]
            assert len(panel)==40
            top=np.argsort(-np.abs(lfc),kind="stable")[:50]
            refs.append((train,test,incl,ranks(lfc),top,np.sign(lfc[top]),panel))
            panels.append((" ".join(NAMES[test])," ".join(genes[panel]),len(incl)))
    assert len(refs)==120
    union=np.unique(np.concatenate([v[-1] for v in refs]))
    full_scatter=scatter(x,group,union);records=[]
    scoring=[]
    for train,test,incl,ref_lfc,top,sign,panel in refs:
        cols=np.searchsorted(union,panel)
        corr,_=correlations(full_scatter,test,cols)
        scoring.append((train,test,incl,ref_lfc,top,sign,cols,ranks(corr)))
    def score(logs,sc,draw,arm,n,d):
        for tr,te,ix,ref,top,sign,cols,cr in scoring:
            delta=effect(logs,tr)[ix]
            corr,valid=correlations(sc,tr,cols)
            records.append((ct,draw,arm,n,d,n*d," ".join(NAMES[tr])," ".join(NAMES[te]),
                            float(ranks(delta)@ref),float(np.mean(np.sign(delta[top])==sign)),
                            float(ranks(corr)@cr),valid))
    score(lc,full_scatter,0,"full_reference",0,0)
    levels=sorted(set(DEPTHS)|{4*d for d in DEPTHS})
    for rep in range(8):
        rng=np.random.default_rng([34077,rep,0 if ct=="alpha" else 1])
        chosen=np.concatenate([rng.choice(np.flatnonzero(group==i),8,replace=False) for i in all_ids])
        ladder=raw_ladder(x,m.raw_reads.to_numpy(),chosen,levels,9,rep,seed=34077)
        for n,arm,mult in [(8,"shallow",1),(2,"deep",4)]:
            take=np.tile(np.arange(8)<n,10);gg=group[chosen[take]]
            for shallow in DEPTHS:
                d=shallow*mult;z=ladder[d][take]
                # Five training donors, each with n cells. The other five are the reference.
                score(np.log2(1+pseudobulk(z,gg)),scatter(z,gg,union),rep+1,arm,n*5,d)
    pd.DataFrame(panels,columns=["reference_donors","correlation_panel","n_DE_genes"]).to_csv(OUT/f"reference_panels_{ct}.csv",index=False)
    pd.DataFrame(records,columns=["cell_type","draw","arm","n","depth","budget","training_donors","reference_donors",
       "DE_effect_spearman","DE_top50_sign_agreement","correlation_spearman","fraction_estimable_pairs"]).to_csv(
           OUT/f"recovery_{ct}.csv.gz",index=False)


if __name__=="__main__":
    with threadpool_limits(1):
        prepare()
        m=pd.read_csv(DATA/"disease_cells.csv"); x=sparse.load_npz(DATA/"disease_counts.npz")
        g=pd.read_csv(PANCREAS_DATA/"genes.csv").gene.to_numpy()
        for name in ("alpha","beta"):
            study(name,m,x,g);print("Finished",name,flush=True)
