"""Audit individual predictions and summarize paired allocation contrasts."""
import argparse
import json
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import hypergeom
from core import PANCREAS_DATA,HERE,OUT,PAN_TYPES
from blood import TYPES
from blood_cost import PER_CELL,PER_PAIR


def read_draws(folder,pattern,count):
    files=sorted((OUT/folder).glob(pattern));assert len(files)==count,(folder,len(files))
    return pd.concat([pd.read_csv(f) for f in files],ignore_index=True)


def check_predictions(df,types):
    k=len(types)
    # Each stored confusion table is in true-class row / predicted-class column order.
    cm=np.fromstring(" ".join(df.confusion),sep=" ",dtype=np.int32).reshape(-1,k,k)
    diag=np.diagonal(cm,axis1=1,axis2=2);support=cm.sum(2);pred=cm.sum(1)
    assert support.min()>0
    f1=2*diag/(support+pred)
    assert np.allclose(f1.mean(1),df.macro_f1,rtol=0,atol=1e-12)
    assert np.allclose((diag/support).mean(1),df.balanced_accuracy,rtol=0,atol=1e-12)
    return cm,f1


def recovered_dip(z):
    # Largest loss with a subsequent recovery, measured by the smaller of the two legs.
    v=np.asarray(z)
    return max([0.]+[min(max(v[:j])-v[j],max(v[j+1:])-v[j]) for j in range(1,len(v)-1)])


def pancreas():
    t=read_draws("pan_draws","draw_*.csv.gz",20);assert len(t)==118800
    cm,f1=check_predictions(t,PAN_TYPES)
    assert not t.duplicated(["draw","donor","arm","budget","variant","query"]).any()
    assert (t.n*t.depth==t.budget).all()
    old=pd.read_csv(HERE/"results/pilot/fold_scores.csv")
    orig=t[(t.variant=="log10k")&t["query"].str.startswith("fixed")].merge(
        old,left_on=["draw","donor","arm","budget","query_depth"],
        right_on=["repeat","heldout","arm","training_read_budget","test_reads_per_cell"],validate="one_to_one")
    assert len(orig)==len(old) and np.allclose(orig.macro_f1_x,orig.macro_f1_y,rtol=0,atol=1e-12)
    bytype=t[["draw","donor","arm","budget","variant","query"]].copy()
    for i,typ in enumerate(PAN_TYPES):bytype[typ]=f1[:,i]
    bytype.groupby(["arm","budget","variant","query"])[list(PAN_TYPES)].mean().to_csv(OUT/"pan_cell_type_f1.csv")
    base=(t.variant=="log10k")&(t["query"]=="fixed_10k")&(t.arm=="deep")
    tmp=t.loc[base,["budget","draw","donor","depth"]].copy()
    alpha=PAN_TYPES.index("alpha"); tmp["alpha_support"]=cm[base,alpha,:].sum(1)
    tmp["alpha_predicted"]=cm[base,:,alpha].sum(1);tmp["alpha_recall"]=cm[base,alpha,alpha]/tmp.alpha_support
    for ty in ("gamma","delta"):
        i=PAN_TYPES.index(ty);tmp[f"{ty}_to_alpha"]=cm[base,i,alpha]
        tmp[f"{ty}_errors"]=cm[base,i,:].sum(1)-cm[base,i,i]
    tmp.groupby("depth").mean(numeric_only=True).to_csv(OUT/"pan_deep_error_details.csv")
    v=t[["draw","donor","arm","budget","variant","query","macro_f1"]].copy()
    own=v[((v.arm=="shallow")&(v["query"]=="common_shallow"))|((v.arm=="deep")&(v["query"]=="common_deep"))].copy()
    own["query"]="own_depth";v=pd.concat([v,own],ignore_index=True)
    key=["variant","query","budget"]
    paired=v.pivot(index=key+["draw","donor"],columns="arm",values="macro_f1").reset_index()
    assert paired.shallow.notna().all() and paired.deep.notna().all()
    paired["delta"]=paired.shallow-paired.deep
    donor=paired.groupby(key+["donor"])[["shallow","deep","delta"]].mean().reset_index()
    donor.to_csv(OUT/"pan_donor_means.csv",index=False)
    rows=[]
    for ident,a in paired.groupby(key):
        dd=a.groupby("donor").delta.mean(); dr=a.groupby("draw").delta.mean()
        omitted=(dd.sum()-dd)/(len(dd)-1)
        rows.append((*ident,a.shallow.mean(),a.deep.mean(),a.delta.mean(),a.delta.median(),dr.sem(),
                     int((dd>0).sum()),dd.min(),dd.max(),omitted.min(),omitted.max()))
    sm=pd.DataFrame(rows,columns=key+["shallow","deep","delta","pair_median","MCSE","donors_shallow",
                                      "min_donor","max_donor","omit_one_low","omit_one_high"])
    sm.to_csv(OUT/"pan_budget_summary.csv",index=False)
    pilot=sm.loc[(sm.variant=="log10k")&(sm["query"]=="fixed_10k"),["budget","delta"]].rename(columns={"delta":"pilot_delta"})
    ranks=sm.merge(pilot,on="budget",validate="many_to_one")
    ranks["negative_gap"]=ranks.delta<0
    ranks["within_one_point"]=ranks.delta.abs()<=.01
    ranks["reversal_beyond_one_point"]=((ranks.delta*ranks.pilot_delta<0)&(ranks.delta.abs()>.01)&(ranks.pilot_delta.abs()>.01))
    ranks.groupby(["variant","query"])[["negative_gap","within_one_point","reversal_beyond_one_point"]].sum().to_csv(OUT/"pan_rank_sensitivity.csv")
    cross=[];dips=[]
    for (variant,q),a in sm.groupby(["variant","query"]):
        a=a.sort_values("budget");b=a.budget.to_numpy();diff=a.delta.to_numpy()
        for i in np.flatnonzero(diff[:-1]*diff[1:]<0):
            cross.append((variant,q,b[i],b[i+1],diff[i],diff[i+1]))
        for arm in ["shallow","deep"]:
            src=donor[(donor.variant==variant)&(donor["query"]==q)]
            ds=[recovered_dip(z.sort_values("budget")[arm]) for _,z in src.groupby("donor")]
            earlier,later=(19200,153600) if arm=="shallow" else (9600,38400)
            aa=a.set_index("budget")[arm]
            dips.append((variant,q,arm,recovered_dip(aa),sum(d>=.02 for d in ds),
                         float(aa[later]-aa[earlier])))
    pd.DataFrame(cross,columns=["variant","query","lower_budget","upper_budget","lower_delta","upper_delta"]).to_csv(OUT/"pan_crossovers.csv",index=False)
    pd.DataFrame(dips,columns=["variant","query","arm","recovered_dip","donors_dip_ge_2pp","review_window_change"]).to_csv(OUT/"pan_dips.csv",index=False)
    w=paired[paired["query"].isin(["common_shallow","common_deep"])].pivot(
        index=["variant","budget","draw","donor"],columns="query",values=["shallow","deep"])
    ss=w["shallow","common_shallow"];sd=w["shallow","common_deep"];ds=w["deep","common_shallow"];dd=w["deep","common_deep"]
    dec=pd.DataFrame({"own_depth":ss-dd,"training_allocation":((ss-ds)+(sd-dd))/2,
                      "query_depth":((ss-sd)+(ds-dd))/2})
    assert np.allclose(dec.own_depth,dec.training_allocation+dec.query_depth)
    dec.groupby(["variant","budget"]).mean().to_csv(OUT/"pan_depth_decomposition.csv")
    diag=read_draws("pan_draws","diagnostics_*.csv",20)
    diag.groupby(["arm","depth"]).mean(numeric_only=True).to_csv(OUT/"pan_mechanism.csv")
    t2=t[(t.budget==3750000)&(t["query"]=="fixed_10k")&(t.variant=="log10k")].copy()
    tt=t2.pivot(index=["donor","draw"],columns="arm",values="macro_f1")
    counts=t2[t2.arm=="deep"].set_index(["donor","draw"]).training_class_counts.str.split(expand=True).astype(int)
    tt["delta"]=tt.shallow-tt.deep;tt["deep_gamma"]=counts.iloc[:,PAN_TYPES.index("gamma")]
    tt["deep_delta"]=counts.iloc[:,PAN_TYPES.index("delta")]
    tt.to_csv(OUT/"pan_high_budget_pairs.csv")
    h2=t[(t.donor=="H2")&(t.arm=="deep")&(t.depth==64)&(t["query"]=="fixed_10k")].groupby("variant").macro_f1.mean()
    h2.to_csv(OUT/"pan_H2_control.csv")
    m=pd.read_csv(PANCREAS_DATA/"cells.csv");g=pd.read_csv(PANCREAS_DATA/"genes.csv").gene.to_numpy()
    x=sparse.load_npz(PANCREAS_DATA/"counts.npz");stats=[]
    for ty,idx in m.groupby("cell_type").indices.items():
        summed=np.asarray(x[idx].sum(0)).ravel();top=np.argsort(-summed)[:5]; k=x[idx,top[0]].toarray().ravel();N=m.raw_reads.to_numpy()[idx]
        stats.append((ty,g[top[0]],summed[top[0]]/summed.sum(),summed[top].sum()/summed.sum(),
                      *[float(hypergeom.sf(0,N,k,d).mean()) for d in (16,64)]))
    pd.DataFrame(stats,columns=["cell_type","top_gene","pooled_fraction","top5_fraction","P_detect_at16","P_detect_at64"]).to_csv(OUT/"pan_marker_fractions.csv",index=False)
    print("Verified 118800 pancreas evaluations and 7920 original-score comparisons.",flush=True)


def frontier(g,score="macro_f1"):
    a=g.sort_values([score,"n"],ascending=[False,True]);w=a.iloc[0]
    return dict(candidates=len(g),best_n=int(w.n),best_depth=int(w.depth_umi),best_f1=w[score],
                within_1pp_counts=" ".join(map(str,sorted(a.loc[a[score]>=w[score]-.01,"n"].unique()))))


def blood():
    t=read_draws("blood_draws","draw_*.csv.gz",8);c=read_draws("blood_price_draws","draw_*.csv.gz",8)
    cm,f1=check_predictions(t,TYPES);check_predictions(c,TYPES)
    assert len(t)==3456 and len(c)==1984 and np.array_equal(t.n*t.depth_umi,t.budget_umi)
    assert all(r.donor not in r.train_donor_ids.split() and len(set(r.train_donor_ids.split()))==r.training_donors for r in t.itertuples())
    group=["training_donors","budget_umi","n","depth_umi"]
    s=t.groupby(group).macro_f1.agg(["mean","median"]).reset_index().rename(columns={"mean":"macro_f1"})
    s.to_csv(OUT/"blood_allocation_summary.csv",index=False)
    t.groupby(group+["donor"]).macro_f1.mean().to_csv(OUT/"blood_donor_means.csv")
    tc=t[group].copy()
    for i,nm in enumerate(TYPES):tc[nm]=f1[:,i]
    tc.groupby(group)[list(TYPES)].mean().to_csv(OUT/"blood_class_f1.csv")
    full=s[s.training_donors==7].copy()
    ridges=[dict(budget_umi=b,**frontier(q)) for b,q in full.groupby("budget_umi")]
    pd.DataFrame(ridges).to_csv(OUT/"blood_umi_ridge.csv",index=False)
    cov=read_draws("blood_draws","coverage_*.csv",8)
    cov["observed_presence"]=cov.observed_training_cells.gt(0)
    cov.groupby(["training_donors","n","cell_type"])[["observed_presence","expected_detection_probability",
          "observed_training_cells"]].mean().to_csv(OUT/"blood_class_coverage.csv")
    extra=c[c.study=="normalization"].copy()
    both=pd.concat([extra[["draw","donor","n","depth_umi","budget_umi","transform","macro_f1"]],
                    t[(t.training_donors==7)&(t.n.isin([100,400]))].assign(transform="sqrt")[
                        ["draw","donor","n","depth_umi","budget_umi","transform","macro_f1"]]])
    both.groupby(["transform","budget_umi","n","depth_umi"]).macro_f1.mean().to_csv(OUT/"blood_normalization.csv")
    bp=both.pivot(index=["transform","budget_umi","draw","donor"],columns="n",values="macro_f1").dropna().reset_index()
    bp["delta"]=bp[400]-bp[100]
    comparisons=[]
    for (method,b),part in bp.groupby(["transform","budget_umi"]):
        donors=part.groupby("donor").delta.mean()
        comparisons.append((method,b,part[100].mean(),part[400].mean(),part.delta.mean(),
                int((donors>0).sum()),donors.min(),donors.max(),part.groupby("draw").delta.mean().sem()))
    pd.DataFrame(comparisons,columns=["transform","budget_umi","F1_100","F1_400","delta_400_minus_100",
           "donors_favoring_400","min_donor_delta","max_donor_delta","draw_MCSE"]).to_csv(OUT/"blood_4x_contrasts.csv",index=False)
    dips=[]
    for (method,n),g in both.groupby(["transform","n"]):
        mean=g.groupby("depth_umi").macro_f1.mean()
        vals=[recovered_dip(q.groupby("depth_umi").macro_f1.mean()) for _,q in g.groupby("donor")]
        dips.append((method,n,recovered_dip(mean),sum(z>=.02 for z in vals)))
    pd.DataFrame(dips,columns=["transform","n","recovered_dip","donors_dip_ge_2pp"]).to_csv(OUT/"blood_dips.csv",index=False)
    price=c[c.study=="pooled_dollars"].copy()
    assert ((price.dollar_cap-price.modeled_cost_USD).between(0,.24)).all()
    price.groupby(["dollar_cap","n","depth_umi","modeled_cost_USD"]).macro_f1.mean().to_csv(OUT/"blood_equal_dollar_fits.csv")
    cal=pd.read_csv(OUT/"blood_read_calibration.csv").set_index("target_mean_umi_per_cell").estimated_raw_pairs_per_cell
    info=json.loads((HERE/"data/blood_manifest.json").read_text()); fraction=info["eligible"]/info["baseline"]
    full["estimated_pairs"]=full.n*full.depth_umi.map(cal)
    full["amortized_enriched_USD"]=PER_CELL*full.n+PER_PAIR*full.estimated_pairs
    full["amortized_unsorted_USD"]=full.amortized_enriched_USD/fraction
    full["one_full_pooled_library_USD"]=2000+PER_PAIR*full.estimated_pairs/fraction
    full["seven_full_libraries_USD"]=14000+PER_PAIR*full.estimated_pairs/fraction
    full["pooled_low_seq_rate_USD"]=PER_CELL*full.n+4392/800e6*full.estimated_pairs
    full["pooled_high_seq_rate_USD"]=PER_CELL*full.n+4392/650e6*full.estimated_pairs
    full.to_csv(OUT/"blood_cost_scenarios.csv",index=False)
    pared=[]
    for scenario in ["amortized_enriched_USD","amortized_unsorted_USD","one_full_pooled_library_USD","seven_full_libraries_USD"]:
        best=-1
        for _,r in full.sort_values([scenario,"macro_f1"],ascending=[True,False]).iterrows():
            if r.macro_f1>best:
                pared.append((scenario,r[scenario],r.n,r.depth_umi,r.macro_f1));best=r.macro_f1
    pd.DataFrame(pared,columns=["scenario","modeled_USD","n","depth_umi","macro_f1"]).to_csv(OUT/"blood_cost_frontiers.csv",index=False)
    print("Verified 3456 blood allocation fits and 1984 cost / normalization fits.",flush=True)


def disease():
    both=pd.concat([pd.read_csv(OUT/f"recovery_{ty}.csv.gz") for ty in ("alpha","beta")])
    assert all(not(set(a.split())&set(b.split())) for a,b in zip(both.training_donors,both.reference_donors))
    assert len(both)==2*(120+8*120*2*5)
    metrics=["DE_effect_spearman","DE_top50_sign_agreement","correlation_spearman","fraction_estimable_pairs"]
    both.groupby(["cell_type","arm","budget"])[metrics].mean().to_csv(OUT/"disease_recovery_summary.csv")
    stats=[]
    for ty in ["alpha","beta"]:
        z=pd.read_csv(OUT/f"de_{ty}.csv.gz")
        stats.append((ty,len(z),int((z.BH_FDR<.05).sum()),z.BH_FDR.min(),z.permutation_p.min()))
    pd.DataFrame(stats,columns=["cell_type","genes_tested","FDR_below_0.05","minimum_FDR","minimum_P"]).to_csv(OUT/"disease_DE_summary.csv",index=False)
    print("Verified all disjoint donor halves and both full-depth disease contrasts.",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("studies",nargs="*",default=["pancreas","blood","disease"])
    a=p.parse_args()
    for name in a.studies:{"pancreas":pancreas,"blood":blood,"disease":disease}[name]()
