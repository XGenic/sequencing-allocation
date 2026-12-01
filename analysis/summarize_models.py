"""Audit model scores from class confusions and summarize paired budget comparisons."""
import json
import numpy as np
import pandas as pd
from paths import ROOT, RESULTS

OUT=ROOT/"results/models"

def paired_stats(values):
    donors=values.groupby(level="donor").mean()
    assert len(donors)==8 and len(values)==64
    omit=(donors.sum()-donors)/7
    return [values.mean(),int(donors.gt(0).sum()),values.groupby(level="draw").mean().sem(),
            omit.min(),omit.max(),donors.min(),donors.max()]

STATS=["delta","donors_positive","draw_mcse","leave_one_min","leave_one_max","donor_min","donor_max"]

def main():
    files=sorted((OUT/"draws").glob("draw_*.csv.gz"));assert len(files)==8
    data=pd.concat([pd.read_csv(p) for p in files],ignore_index=True)
    assert len(data)==13824 and data.test_cells.eq(1200).all()
    assert not data.duplicated(["study","draw","donor","model","eligibility","n","depth","query_umi"]).any()
    assert (data.n*data.depth==data.budget_umi).all()
    for r in data.itertuples():
        counts=np.fromstring(r.training_cells_P1_to_P8,sep=" ",dtype=int)
        assert len(counts)==8 and counts.sum()==r.n and counts[int(r.donor[1:])-1]==0
    cm=np.fromstring(" ".join(data.confusion),sep=" ",dtype=np.int32).reshape(-1,8,8)
    true,pred=cm.sum(2),cm.sum(1);diag=np.diagonal(cm,axis1=1,axis2=2)
    assert (true>0).all() and np.all(cm.sum((1,2))==1200)
    assert np.allclose((2*diag/(true+pred)).mean(1),data.macro_f1,rtol=0,atol=1e-12)
    assert np.allclose((diag/true).mean(1),data.balanced_accuracy,rtol=0,atol=1e-12)
    logistic=data[data.model.eq("logistic")]
    for study,folder in [("molecules","query_draws"),("dollars","cost_draws")]:
        old=pd.concat([pd.read_csv(RESULTS/folder/p.name) for p in files],ignore_index=True)
        keys=["draw","donor","query_umi","n","depth"]
        if study=="molecules":old=old.rename(columns={"depth_umi":"depth"})
        else:
            old=old[old.dollar_cap.eq(100)].rename(columns={"min_eligible_umi":"eligibility"})
            keys.append("eligibility")
        match=logistic[logistic.study.eq(study)].merge(old,on=keys,validate="one_to_one")
        assert len(match)==2304 and match.confusion_x.eq(match.confusion_y).all()
    mol=data[data.study.eq("molecules")];cost=data[data.study.eq("dollars")]
    g=["model","budget_umi","n","depth","query_umi"]
    mol.groupby(g,as_index=False).macro_f1.mean().to_csv(OUT/"allocations.csv",index=False)
    contrasts=[];by_donor=[]
    for (model,b,q),part in mol.groupby(["model","budget_umi","query_umi"]):
        p=part.pivot(index=["draw","donor"],columns="n",values="macro_f1")
        delta=p[400]-p[100]
        contrasts.append([model,b,q,p[100].mean(),p[400].mean(),*paired_stats(delta)])
        by_donor.extend([model,b,q,h,v] for h,v in delta.groupby("donor").mean().items())
    pd.DataFrame(contrasts,columns=["model","budget_umi","query_umi","f1_100","f1_400",*STATS]).to_csv(OUT/"contrasts.csv",index=False)
    pd.DataFrame(by_donor,columns=["model","budget_umi","query_umi","donor","delta_400_minus_100"]).to_csv(OUT/"donor_contrasts.csv",index=False)
    keys=["model","eligibility","query_umi","dollar_cap","n","depth"]
    cost.groupby(keys,as_index=False).agg(macro_f1=("macro_f1","mean"),modeled_cost=("modeled_cost","mean")).to_csv(OUT/"dollar_curves.csv",index=False)
    peaks=[];tail=[]
    for (model,pool,q),part in cost.groupby(["model","eligibility","query_umi"]):
        p=part.pivot(index=["draw","donor"],columns="depth",values="macro_f1")
        ranked=p.mean().sort_values(ascending=False);best,second=ranked.index[:2]
        near=" ".join(map(str,sorted(ranked.index[ranked>=ranked.iloc[0]-.01])))
        best_n=int(part.loc[part.depth.eq(best),"n"].iloc[0])
        peaks.append([model,pool,q,best,best_n,ranked.iloc[0],near,second,*paired_stats(p[best]-p[second])])
        if pool==7500:
            for level in sorted({2048,4096,int(best)}):
                tail.append([model,q,level,ranked[level],ranked[7500],*paired_stats(p[level]-p[7500])])
    pd.DataFrame(peaks,columns=["model","eligibility","query_umi","best_depth","best_n","best_f1","depths_within_1pp","runner_depth",*STATS]).to_csv(OUT/"dollar_peaks.csv",index=False)
    pd.DataFrame(tail,columns=["model","query_umi","depth_compared_to_7500","f1_at_depth","f1_at_7500",*STATS]).to_csv(OUT/"dollar_tail.csv",index=False)
    s=pd.read_csv(RESULTS/"hvg_selector_audit.csv");v=s[s.method.eq("seurat_v3")];ex=pd.read_csv(RESULTS/"ridge_exponents.csv")
    k=pd.read_csv(RESULTS/"cost_allocations.csv")
    penalty=k[k.dollar_cap.eq(100)].pivot(index=["depth","query_umi"],columns="min_eligible_umi",values="mean_macro_f1").dropna()
    penalty["gap_broader_minus_stricter"]=penalty[4096]-penalty[7500]
    penalty.reset_index().to_csv(OUT/"eligibility_review_check.csv",index=False)
    r=dict(unique_training_designs=1920,logistic_query_confusions_reproduced=len(logistic),
           audited_scores=len(data),n_query_donors=8,paired_draws=8,
           vst_default_success=int(v.default_span.sum()),vst_default_fallback=int(v.wider_span.sum()),
           vst_failed_after_fallback=int(v.failed.sum()),vst_fallback_fraction=float(v.wider_span.sum()/(v.default_span.sum()+v.wider_span.sum())),
           ridge_4_candidate=ex.loc[ex.min_candidates.eq(4),["query_umi","cell_exponent","donor_resample_low","donor_resample_high"]].to_dict("records"))
    (OUT/"audit.json").write_text(json.dumps(r,indent=2)+"\n",encoding="utf8")
    print("Verified 13,824 model scores, including 4,608 archived logistic confusion matrices.",flush=True)

if __name__=="__main__":main()
