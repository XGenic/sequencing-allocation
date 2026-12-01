"""Rebuild score tables from confusion matrices and quantify donor sensitivity."""
import argparse
import json
import numpy as np
import pandas as pd
from paths import ALLOCATION, RESULTS, DATA
from core import PAN_TYPES
from blood import TYPES

def draws(study,number):
    files=sorted((RESULTS/(study+"_draws")).glob("draw_*.csv.gz"))
    assert len(files)==number,(study,len(files))
    return pd.concat([pd.read_csv(f) for f in files],ignore_index=True)

def audit_scores(table,k):
    z=table.dropna(subset=["macro_f1"])
    cm=np.fromstring(" ".join(z.confusion),dtype=np.int32,sep=" ").reshape(-1,k,k)
    diag=np.diagonal(cm,axis1=1,axis2=2); actual=cm.sum(2);pred=cm.sum(1)
    assert actual.min()>0 and np.allclose((2*diag/(actual+pred)).mean(1),z.macro_f1,rtol=0,atol=1e-12)
    assert np.allclose((diag/actual).mean(1),z.balanced_accuracy,rtol=0,atol=1e-12)

def dip(series):
    a=np.asarray(series)
    return max([0.]+[min(a[:j].max()-a[j],a[j+1:].max()-a[j]) for j in range(1,len(a)-1)])

def pan():
    z=draws("hvg",20);r=draws("pearson",20)
    assert len(z)==15840 and len(r)==2160
    audit_scores(z,6);audit_scores(r,6)
    old=pd.concat([pd.read_csv(f) for f in sorted((ALLOCATION/"pan_draws").glob("draw_*.csv.gz"))],ignore_index=True)
    orig=old[(old.variant=="pearson")&(old.arm=="deep")&old["query"].str.startswith("fixed")]
    matched=r[r.method.eq("per_query_library")].merge(orig,on=["draw","donor","arm","depth","budget","query_depth"],validate="one_to_one")
    assert len(matched)==1080 and (matched.confusion_x==matched.confusion_y).all()
    baseline=old[(old.variant=="log10k")&old["query"].str.startswith("fixed")].copy()
    baseline["method"]="variance";baseline["span"]=np.nan
    keys=["method","arm","depth","budget","query_depth"]
    t=pd.concat([z,baseline],ignore_index=True)
    t.groupby(keys,as_index=False).agg(macro_f1=("macro_f1","mean"),successful_fits=("macro_f1","count")).to_csv(RESULTS/"pan_hvg_scores.csv",index=False)
    paired=t.pivot(index=["method","draw","donor","budget","query_depth"],columns="arm",values="macro_f1").dropna().reset_index()
    paired["delta"]=paired.shallow-paired.deep
    rows=[]
    for key,g in paired.groupby(["method","budget","query_depth"]):
        donors=g.groupby("donor").delta.mean()
        rows.append((*key,g.shallow.mean(),g.deep.mean(),g.delta.mean(),int((donors>0).sum()),g.groupby("draw").delta.mean().sem(),len(g)))
    pd.DataFrame(rows,columns=["method","budget","query_depth","shallow","deep","shallow_minus_deep","donors_shallow",
                              "paired_draw_MCSE","paired_fits"]).to_csv(RESULTS/"pan_hvg_contrasts.csv",index=False)
    fits=z[z.query_depth.eq(10000)].copy()
    fits.assign(default=fits.span.eq(.3),wide=fits.span.gt(.3),failed=fits.span.isna()).groupby(
        ["method","arm","budget"],as_index=False).agg(default_span=("default","sum"),wider_span=("wide","sum"),
          failed=("failed","sum"),mean_features=("features","mean")).to_csv(RESULTS/"hvg_selector_audit.csv",index=False)
    strict=fits[fits.method.eq("seurat_v3")&fits.span.eq(.3)]
    strict.groupby(["arm","budget"],as_index=False).agg(default_only_f1=("macro_f1","mean"),successful_fits=("draw","size")).to_csv(RESULTS/"vst_default_only.csv",index=False)
    diprows=[]
    for (meth,q,arm),g in t.groupby(["method","query_depth","arm"]):
        a=g.groupby("budget").macro_f1.mean().sort_index()
        f,t2=(19200,153600) if arm=="shallow" else (9600,38400)
        dg=g.groupby(["donor","budget"]).macro_f1.mean().unstack("budget")
        diprows.append((meth,q,arm,a.loc[t2]-a.loc[f],dip(a),sum(dip(row)>=.02 for row in dg.to_numpy()),len(dg)))
    pd.DataFrame(diprows,columns=["method","query_depth","arm","specified_window_change","largest_recovered_dip","donors_dip_2pp","n_donors"]).to_csv(RESULTS/"pan_hvg_dips.csv",index=False)
    r.groupby(["method","query_depth","depth"],as_index=False).macro_f1.mean().to_csv(RESULTS/"pearson_query_scaling.csv",index=False)
    print("Audited pancreas scores and 1,080 exact prior Pearson confusion matrices.",flush=True)

def blood():
    z=draws("query",8);assert len(z)==9216 and (z.budget_umi==z.n*z.depth_umi).all()
    audit_scores(z,8)
    mean=z.groupby(["query_umi","budget_umi","n","depth_umi","donor"]).macro_f1.mean().unstack("donor")
    rng=np.random.default_rng(3427)
    weights=np.vstack([np.ones(8)/8,rng.multinomial(8,np.ones(8)/8,2000)/8,(1-np.eye(8))/7])
    ridges=[];exponents=[];alloc=[];sweep=[]
    for q in [256,1024,2048]:
        tab=mean.xs(q,level="query_umi")
        ridge={};sizes={}
        for b,g in tab.groupby(level="budget_umi"):
            g=g.sort_index(level="n");n=g.index.get_level_values("n").to_numpy()
            perf=g.to_numpy()@weights.T
            winner=perf.argmax(0);i=winner[0]
            ridge[b]=n[winner];sizes[b]=len(g)
            near=n[perf[:,0]>=perf[i,0]-.01]
            runner=(np.sort(perf[:,0])[-2] if len(g)>1 else np.nan)
            ridges.append((q,b,len(g),n[i],b//n[i],perf[i,0],perf[i,0]-runner," ".join(map(str,near)),
                           float(np.mean(winner[1:2001]==i))))
            alloc.extend((q,b,n[j],b//n[j],perf[j,0],float((winner[1:2001]==j).mean())) for j in range(len(g)))
        for minimum in [3,4,5,6]:
            budgets=np.array([b for b in ridge if sizes[b]>=minimum])
            logb=np.log2(budgets);w=(logb-logb.mean())/sum((logb-logb.mean())**2)
            a=w@np.stack([np.log2(ridge[b]) for b in budgets])
            exponents.append((q,minimum,len(budgets),min(budgets),max(budgets),a[0],1-a[0],*np.quantile(a[1:2001],[.025,.975]),
                              a[2001:].min(),a[2001:].max()))
        pair=z[(z.query_umi==q)&z.n.isin([100,400])].pivot(index=["budget_umi","donor","draw"],columns="n",values="macro_f1").dropna()
        for b,p in pair.groupby(level=0):
            delta=p[400]-p[100];dd=delta.groupby(level="donor").mean()
            sweep.append((q,b,p[100].mean(),p[400].mean(),delta.mean(),int((dd>0).sum()),delta.groupby(level="draw").mean().sem(),
                          (dd.sum()-dd.max())/7,(dd.sum()-dd.min())/7))
    pd.DataFrame(ridges,columns=["query_umi","budget_umi","candidates","best_n","best_depth","best_macro_f1","lead_over_runner_up","within_one_point_n","donor_resample_win_fraction"]).to_csv(RESULTS/"query_ridges.csv",index=False)
    pd.DataFrame(alloc,columns=["query_umi","budget_umi","n","training_depth","macro_f1","donor_resample_win_fraction"]).to_csv(RESULTS/"query_allocations.csv",index=False)
    pd.DataFrame(exponents,columns=["query_umi","min_candidates","budgets","first_budget","last_budget","cell_exponent","depth_exponent","donor_resample_low","donor_resample_high","omit_one_low","omit_one_high"]).to_csv(RESULTS/"ridge_exponents.csv",index=False)
    pd.DataFrame(sweep,columns=["query_umi","budget_umi","f1_100","f1_400","diff_400_minus_100","donors_favor_400","paired_draw_MCSE","omit_one_low","omit_one_high"]).to_csv(RESULTS/"query_crossovers.csv",index=False)
    print("Audited all 9,216 T-cell scores; original 3,072 query confusion matrices checked during refit.",flush=True)

def cost():
    z=draws("cost",8);audit_scores(z,8)
    cal=pd.read_csv(RESULTS/"extended_calibration.csv").set_index("depth")
    for r in z.itertuples():
        counts=np.fromstring(r.train_cells_P1_to_P8,sep=" ",dtype=int)
        assert counts[int(r.donor[1:])-1]==0 and counts.sum()==r.n
        if np.isfinite(r.dollar_cap):
            unit=cal.loc[r.depth,"cost_per_cell"]
            assert abs(r.modeled_cost-r.n*unit)<1e-8 and r.modeled_cost<=r.dollar_cap<(r.n+1)*unit
    k=["min_eligible_umi","query_umi","dollar_cap","n","depth"]
    z.groupby(k,dropna=False,as_index=False).agg(mean_macro_f1=("macro_f1","mean"),mean_cost=("modeled_cost","mean"),folds=("macro_f1","size")).to_csv(RESULTS/"cost_allocations.csv",index=False)
    row=[]
    for (minumi,q,cap),g in z.dropna(subset=["dollar_cap"]).groupby(k[:3]):
        s=g.pivot(index=["donor","draw"],columns="depth",values="macro_f1")
        ranked=s.mean().sort_values(ascending=False)
        best,next_depth=ranked.index[:2];delta=s[best]-s[next_depth];dd=delta.groupby("donor").mean()
        top=g.loc[g.depth.eq(best)].iloc[0]
        row.append((minumi,q,cap,int(top.n),best,ranked.iloc[0],next_depth,delta.mean(),int(dd.gt(0).sum()),delta.groupby("draw").mean().sem(),
                    " ".join(map(str,sorted(ranked.index[ranked>=ranked.iloc[0]-.01])))))
    pd.DataFrame(row,columns=["min_eligible_umi","query_umi","cap","best_n","best_depth","best_macro_f1","runner_depth","lead_over_runner_up",
                           "donors_favor_best","draw_MCSE","depths_within_one_point"]).to_csv(RESULTS/"cost_winners.csv",index=False)
    print("Audited",len(z),"cost and fixed-N evaluations.",flush=True)

def other():
    z=pd.read_csv(ALLOCATION/"recovery_beta.csv.gz")
    f=z[z.arm.eq("full_reference")].set_index(["training_donors","reference_donors"]).DE_effect_spearman
    b=z[z.arm.eq("shallow")&z.budget.eq(500000)].groupby(["training_donors","reference_donors"]).DE_effect_spearman.mean()
    d=b-f
    m=pd.read_csv(ALLOCATION/"pan_budget_summary.csv");mask=m[(m.variant=="masked_sqrt")&m["query"].eq("fixed_10k")]
    info=dict(pan_masked_shallow_gap_range=[mask.delta.min(),mask.delta.max()],beta_disjoint_splits=len(d),beta_reference_mean=f.mean(),
              beta_budgeted_mean=b.mean(),beta_positive_differences=int((d>0).sum()),beta_difference_median=d.median(),
              beta_difference_descriptive_10th_90th=d.quantile([.1,.9]).tolist())
    (RESULTS/"review_checks.json").write_text(json.dumps(info,indent=2))
    for group in ["all8","without_P6"]:
        t=pd.read_csv(RESULTS/f"paired_de_{group}.csv.gz")
        t.groupby("visit",as_index=False).agg(genes=("id","size"),tested=("deseq_pvalue","count"),
              wald_BH_05=("deseq_padj",lambda x:x.lt(.05).sum()),pooled_BH_05=("BH_both_visits",lambda x:x.lt(.05).sum()),
              paired_t_BH_05=("paired_t_BH",lambda x:x.lt(.05).sum()),paired_exact_BH_05=("paired_exact_BH",lambda x:x.lt(.05).sum()),
              minimum_Wald_BH=("deseq_padj","min")).to_csv(RESULTS/f"de_summary_{group}.csv",index=False)
    rec=pd.read_csv(RESULTS/"paired_recovery_draws.csv.gz")
    assert len(rec)==9240 and all(not(set(r.discovery_donors.split())&set(r.reference_donors.split())) for r in rec.itertuples())
    assert len(rec[rec.arm.eq("all_cells_full_depth")])==140
    print("Checked two paired DE contrasts and 70 directed disjoint donor splits per visit.",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("parts",nargs="+",choices=["pan","blood","cost","other"])
    for a in p.parse_args().parts:globals()[a]()
