"""Four integrated figures spanning the raw-read, molecule, cost and donor endpoints."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter
from matplotlib.patches import Rectangle
from paths import ROOT,FIGURES

R=ROOT/"results"
TEAL="#176979"; RUST="#b74928"; PURPLE="#66518b"; GOLD="#9a6b11"; INK="#23383d"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8.5,"axes.titleweight":"bold",
    "axes.titlesize":9.7,"axes.labelsize":8.4,"legend.fontsize":7.1,"axes.spines.right":False,
    "axes.spines.top":False,"axes.edgecolor":"#8b9fa3","text.color":INK,"axes.labelcolor":INK,
    "xtick.color":INK,"ytick.color":INK,"xtick.labelsize":7.5,"ytick.labelsize":7.5,
    "pdf.fonttype":42,"legend.frameon":False,"lines.linewidth":1.6})
def read(p):return pd.read_csv(R/p)
def points(x,_=None):
    if x>=1e6:return f"{x/1e6:.3g}M"
    if x>=1e3:return f"{x/1e3:.3g}k"
    return f"{x:g}"
def panel(ax,letter,title):
    ax.set_title(f"{letter}   {title}",loc="left",pad=6);ax.set_axisbelow(True)
    ax.grid(axis="y",color="#e1e8e7",lw=.6)
def logaxis(a,ticks):
    a.set_xscale("log",base=2);a.set_xticks(ticks);a.xaxis.set_major_formatter(FuncFormatter(points))
def make():
    return plt.subplots(2,2,figsize=(8.55,5.47),layout="constrained")
def save(fig,stem):
    fig.savefig(FIGURES/(stem+".pdf"),metadata={"Title":stem.replace("_"," "),"Author":"Sequencing allocation study"})
    fig.savefig(FIGURES/(stem+".png"),dpi=270,facecolor="white")
    plt.close(fig)
def trend(a,x,y,label,color,mark="o",style="-"):
    a.plot(x,y,marker=mark,ls=style,color=color,label=label,ms=3.2)
# Classifier styles shared by the allocation and cost figures: (label, color, line style, line width)
MODELS={"logistic":("Logistic",TEAL,"-",2.1),"knn_whitened":("kNN, whitened",RUST,"--",1.5),
        "knn_unwhitened":("kNN, unwhitened","#d39066","-",1.2),"knn_cosine":("kNN, cosine",PURPLE,"-",1.2),
        "knn_cv":("kNN, CV-chosen k","#a99cc9","-",1.2),"random_forest":("Random forest",GOLD,"-",1.2),
        "centroid_spearman":("Spearman centroid","#6f8a90","-",1.2)}
def contrast(a,x,y,functional,model):
    """Paired 400 − 100 contrast; open markers where the winning arm is within 3 points of chance."""
    label,color,style,width=MODELS[model]
    a.plot(x,y,ls=style,color=color,lw=width,label=label)
    a.scatter(x,y,s=17,zorder=3,color=[color if f else "white" for f in functional],edgecolors=color,linewidths=1)

def preprocessing():
    z=read("allocation/pan_budget_summary.csv");g=z[z["query"].eq("fixed_10k")]
    s=read("controls/pan_hvg_contrasts.csv");s=s[s.query_depth.eq(10000)]
    p=read("controls/pearson_query_scaling.csv")
    f,axes=make();a,b,c,d=axes.flat
    panel(a,"A","Broad pancreas types at fixed query depth")
    for transform,label,color in [("log10k","Log",RUST),("sqrt","Square root",TEAL)]:
        x=g[g.variant.eq(transform)].sort_values("budget")
        for arm,n,mark,line in [("shallow",300,"o","-"),("deep",75,"s","--")]:
            trend(a,x.budget,x[arm],f"{label}, {n} cells",color,mark,line)
    a.set_ylim(.49,1.037);a.set_ylabel("Held-out macro-F1");a.set_xlabel("Training raw reads")
    logaxis(a,[4800,19200,76800,307200,1228800,3750000]);a.legend(loc="lower right",ncol=2,columnspacing=.6)
    panel(b,"B","Training gene selection changes the gap")
    for m,l,col in [("variance","Transformed variance",RUST),("seurat","Binned dispersion",TEAL),("seurat_v3","VST, wider spans as needed",PURPLE)]:
        x=s[s.method.eq(m)].sort_values("budget");trend(b,x.budget,100*x.shallow_minus_deep,l,col)
    b.axhline(0,lw=.8,color="#697a7e");logaxis(b,[4800,19200,76800,307200,1228800,3750000])
    b.set_ylabel("300 − 75 cells (F1 points)");b.set_xlabel("Training raw reads");b.legend(loc="upper right")
    panel(c,"C","Training and query depth at 4,800 reads")
    low=z[z.variant.eq("log10k")&z.budget.eq(4800)].set_index("query")
    groups=["common_shallow","common_deep","own_depth"];xx=np.arange(3)
    for arm,label,col,off in [("shallow","300 training cells",TEAL,-.18),("deep","75 training cells",RUST,.18)]:
        bars=c.bar(xx+off,low.loc[groups,arm],.33,label=label,color=col)
        c.bar_label(bars,fmt="%.2f",padding=1,fontsize=7)
    c.set_xticks(xx,["Both 16","Both 64","Own depth"]);c.set_ylim(0,1.08);c.set_ylabel("Held-out macro-F1")
    c.set_xlabel("Raw reads per query cell");c.legend(loc="upper left",ncol=2,columnspacing=.65)
    panel(d,"D","Query rescaling of the 50k-read model")
    for method,label,col,off in [("per_query_library","Observed library",TEAL,-.18),("training_median_library","Training median",RUST,.18)]:
        x=p[p.method.eq(method)&p.depth.eq(50000)].sort_values("query_depth")
        bars=d.bar(xx+off,x.macro_f1,.33,label=label,color=col);d.bar_label(bars,fmt="%.2f",padding=1,fontsize=7)
    d.set_xticks(xx,["1k","10k","50k"]);d.set_ylim(0,1.16);d.set_ylabel("Held-out macro-F1")
    d.set_xlabel("Raw reads per query cell");d.legend(loc="upper left",ncol=2,columnspacing=.65)
    save(f,"1_preprocessing")

def allocation():
    arms=read("models/robustness_arms.csv");con=read("models/robustness_contrasts.csv")
    fixed=arms[arms.query_condition.eq("fixed_1024")];chance=fixed.chance_prior.mean()
    heat=read("controls/query_allocations.csv");heat=heat[heat.query_umi.eq(1024)].pivot(index="n",columns="training_depth",values="macro_f1")
    f,axes=make();a,b,c,d=axes.flat
    panel(a,"A","T-cell scores at 25,600 UMIs by classifier")
    s=fixed[fixed.budget_umi.eq(25600)].set_index(["model","n"]);xx=np.arange(len(MODELS))
    a.axhspan(chance,chance+.03,color="#e9eeec",zorder=0);a.axhline(chance,color="#697a7e",ls=":",lw=1.1,label="Chance")
    for n,col,off in [(100,RUST,-.19),(400,TEAL,.19)]:
        values=[s.loc[(m,n),"macro_f1"] for m in MODELS]
        bars=a.bar(xx+off,values,.36,color=col,label=f"{n} cells")
        a.bar_label(bars,fmt="%.2f",padding=1,fontsize=5.9)
    a.set_xticks(xx,["Logistic","kNN\nwhitened","kNN\nunwhitened","kNN\ncosine","kNN\nCV k","Random\nforest","Spearman\ncentroid"],fontsize=6.3)
    a.set_ylim(0,.31);a.set_ylabel("Held-out macro-F1");a.legend(ncol=3,loc="upper right",columnspacing=.7)
    panel(b,"B","Logistic macro-F1 on the molecule grid")
    b.grid(False);pal=LinearSegmentedColormap.from_list("allocation",["#f3f4ed","#aed5ca","#23737d","#103f56"])
    b.imshow(heat.to_numpy(),aspect="auto",origin="lower",cmap=pal,vmin=.05,vmax=.52)
    for i,j in np.ndindex(heat.shape):
        value=heat.iat[i,j];near=value<chance+.03
        b.text(j,i,f"{value:.2f}",ha="center",va="center",fontsize=6.7,style="italic" if near else "normal",
               color="white" if value>.325 else ("#8a9a9e" if near else INK))
    for n,depth in [(100,256),(400,64),(100,2048),(400,512)]:
        i=heat.index.get_loc(n);j=heat.columns.get_loc(depth)
        b.add_patch(Rectangle((j-.47,i-.46),.94,.92,fill=False,edgecolor="#a4381d",lw=1.2))
    b.set_xticks(range(8),["16","32","64","128","256","512","1k","2k"]);b.set_yticks(range(6),[str(v) for v in heat.index])
    b.set_xlabel("Training UMIs per cell");b.set_ylabel("Training cells")
    panel(c,"C","400 − 100 cells by classifier, 1,024-UMI queries")
    q=con[con.query_condition.eq("fixed_1024")]
    for m in MODELS:
        x=q[q.model.eq(m)].sort_values("budget_umi")
        contrast(c,x.budget_umi,100*x.delta,np.where(x.delta>0,x.functional_400,x.functional_100),m)
    c.axhline(0,color="#697a7e",lw=.8);logaxis(c,sorted(q.budget_umi.unique()))
    c.set_xlabel("Total training UMIs");c.set_ylabel("400 − 100 cells (F1 points)")
    panel(d,"D","Query depth sets the sign at 25,600 UMIs")
    depth={"common_shallow":64,"fixed_256":256,"fixed_1024":1024,"fixed_2048":2048}
    g=con[con.budget_umi.eq(25600)&con.query_condition.isin(depth)].assign(query=lambda t:t.query_condition.map(depth))
    for m in MODELS:
        x=g[g.model.eq(m)].sort_values("query")
        contrast(d,x["query"],100*x.delta,np.where(x.delta>0,x.functional_400,x.functional_100),m)
    d.axhline(0,color="#697a7e",lw=.8);logaxis(d,[64,256,1024,2048])
    d.axvspan(48,85,color="#e9eeec",zorder=0);d.axvspan(190,340,color="#e9eeec",zorder=0)
    d.text(64,9.4,"400-cell\ndepth",ha="center",fontsize=6.4,color="#536970")
    d.text(256,9.4,"100-cell\ndepth",ha="center",fontsize=6.4,color="#536970")
    d.set_xticks([64,256,1024,2048],["64","256","1k","2k"])
    d.set_ylim(-15,12);d.set_xlabel("UMIs per query cell");d.set_ylabel("400 − 100 cells (F1 points)")
    handles,labels=c.get_legend_handles_labels()
    f.legend(handles,labels,loc="outside lower center",ncol=7,fontsize=6.6,columnspacing=1.1,handlelength=2.2)
    save(f,"2_allocation_and_models")

def economics():
    z=read("models/robustness_cost_curves.csv");cal=read("controls/extended_calibration.csv").dropna(subset=["raw_read_pairs_per_cell"])
    elig=read("controls/tcell_eligibility.csv").groupby(["donor","min_umi"]).n.sum().unstack()
    f,axes=make();a,b,c,d=axes.flat
    panel(a,"A","Reads needed to reach a molecule depth")
    trend(a,cal.depth,cal.raw_read_pairs_per_cell/1000,"Calibration samples",TEAL)
    a.scatter(cal.maximum_observed_mean_umi.iloc[-1],cal.full_pairs_per_cell.iloc[-1]/1000,marker="D",s=26,color=RUST,label="Full library")
    a.set_xlabel("Mean captured UMIs per cell");a.set_ylabel("Read pairs per cell (thousands)");a.legend(loc="upper left")
    a.xaxis.set_major_formatter(FuncFormatter(points))
    panel(b,"B","Depth eligibility changes the donor pool");xx=np.arange(len(elig))
    for minumi,col,off in [(4096,TEAL,-.17),(7500,RUST,.17)]:
        b.bar(xx+off,100*elig[minumi]/elig[0],width=.31,color=col,label=f"≥{minumi:,} UMIs")
    b.set_xticks(xx,elig.index);b.set_ylabel("Baseline target T cells retained (%)");b.set_ylim(0,120);b.legend(ncol=2,loc="upper left")
    b.set_xlabel("Donor")
    for ax,pool,num in [(c,4096,"C"),(d,7500,"D")]:
        panel(ax,num,f"$100 designs, ≥{pool:,}-UMI pool")
        q=z[z.eligibility.eq(pool)&z.query_umi.eq(1024)]
        ax.axhline(q.chance_prior.mean(),color="#697a7e",ls=":",lw=1.1)
        for m in MODELS:
            label,color,style,width=MODELS[m]
            x=q[q.model.eq(m)].sort_values("depth")
            ax.plot(x.depth,x.macro_f1,ls=style,color=color,lw=width,marker="o",ms=2.6,label=label)
        ticks=[32,128,512,2048,4096] if pool==4096 else [32,128,512,2048,7500]
        logaxis(ax,ticks);ax.set_xticks(ticks,["32","128","512","2k","4k" if pool==4096 else "7.5k"])
        ax.set_ylim(.0,.50);ax.set_xlabel("Training UMIs per cell");ax.set_ylabel("Held-out macro-F1")
    handles,labels=c.get_legend_handles_labels()
    f.legend(handles,labels,loc="outside lower center",ncol=7,fontsize=6.6,columnspacing=1.1,handlelength=2.2)
    save(f,"3_sequencing_cost")

def continuous():
    s=read("controls/paired_recovery_summary.csv");g=read("allocation/disease_recovery_summary.csv")
    test=pd.concat([read("controls/de_summary_all8.csv").assign(group="8 donors"),
                    read("controls/de_summary_without_P6.csv").assign(group="7 donors")],ignore_index=True)
    raw=pd.read_csv(R/"controls/paired_recovery_draws.csv.gz");raw=raw[raw.arm.eq("all_cells_full_depth")]
    f,axes=make();a,b,c,d=axes.flat
    panel(a,"A","Monocyte fold-change ranks across donors")
    bins=np.linspace(-.4,.6,22)
    for label,visit,col in [("Middle visit","early",TEAL),("Day 7","late7",RUST)]:
        v=raw.loc[raw.visit.eq(visit),"effect_spearman"]
        a.hist(v,bins=bins,alpha=.35,color=col,edgecolor=col,label=label);a.axvline(v.mean(),color=col,ls="--",lw=1.4)
    a.set_xlabel("Full-depth Spearman correlation");a.set_ylabel("Directed four-versus-four splits");a.legend()
    panel(b,"B","Budgeted monocyte effect recovery")
    for lab,visit,col in [("Middle","early",TEAL),("Day 7","late7",RUST)]:
        v=s[s.visit.eq(visit)]
        for n,mark,style in [(40,"s","--"),(160,"o","-")]:
            x=v[v.cells_per_donor_visit.eq(n)].sort_values("umi_per_donor_visit")
            trend(b,x.umi_per_donor_visit,x.mean_effect_spearman,f"{lab}, {n} cells",col,mark,style)
        b.axhline(v.loc[v.arm.eq("all_cells_full_depth"),"mean_effect_spearman"].iloc[0],ls=":",color=col,lw=1.3)
    b.set_ylim(-.025,.29);logaxis(b,[2560,10240,40960,163840]);b.set_xlabel("UMIs per training donor and visit");b.set_ylabel("Mean effect correlation")
    b.legend(ncol=2,loc="center left",columnspacing=.65,fontsize=6.8)
    panel(c,"C","Genes passing 5% FDR by paired test")
    c.axis("off")
    rows=[]
    for v,title in [("early","Middle"),("late7","Day 7")]:
        for group in ["8 donors","7 donors"]:
            x=test[test.visit.eq(v)&test.group.eq(group)].iloc[0]
            rows.append([title,group.split()[0],str(x.wald_BH_05),str(x.paired_t_BH_05),str(x.paired_exact_BH_05)])
    table=c.table(cellText=rows,colLabels=["Visit","Donors","Wald","t-test","Exact"],cellLoc="center",loc="center",
                  bbox=[.01,.18,.98,.73]);table.auto_set_font_size(False);table.set_fontsize(8.2)
    for (i,j),cell in table.get_celld().items():
        cell.set_edgecolor("#cadad8");cell.set_linewidth(.5);cell.set_facecolor("#dfece8" if i==0 else ("#f5f8f6" if i%2==0 else "white"))
    c.text(.02,.035,"Seven-donor sensitivity excludes P6.",transform=c.transAxes,fontsize=7.4)
    panel(d,"D","Pancreas gene-pair correlation recovery")
    for typ,col in [("alpha",TEAL),("beta",PURPLE)]:
        v=g[g.cell_type.eq(typ)]
        for arm,n,mark,sty in [("deep",10,"s","--"),("shallow",40,"o","-")]:
            x=v[v.arm.eq(arm)].sort_values("budget");trend(d,x.budget,x.correlation_spearman,f"{typ}, {n} cells",col,mark,sty)
        d.axhline(v.loc[v.arm.eq("full_reference"),"correlation_spearman"].iloc[0],color=col,ls=":",lw=1.3)
    d.set_ylim(-.04,.65);logaxis(d,[2560,10240,40960,163840,500000]);d.set_ylabel("Mean correlation of gene-pair ranks")
    d.set_xlabel("Raw reads across five training donors");d.legend(ncol=2,loc="center left",columnspacing=.7,fontsize=6.8)
    save(f,"4_donor_signal")

if __name__=="__main__":
    preprocessing();allocation();economics();continuous()
