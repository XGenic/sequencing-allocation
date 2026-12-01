"""Reproduce, audit and navigate the sequencing allocation experiments."""
import argparse
import csv
import hashlib
from html.parser import HTMLParser
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from urllib.parse import unquote,urlsplit
import urllib.request

ROOT=Path(__file__).resolve().parent
ENV=os.environ.copy()
ENV.update(PYTHONDONTWRITEBYTECODE="1",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",NUMBA_NUM_THREADS="1",
           MKL_NUM_THREADS="1",MPLCONFIGDIR=str(ROOT/".cache/matplotlib"))

def digest(path):
    with path.open("rb") as handle:return hashlib.file_digest(handle,"sha256").hexdigest()

def ledger():
    with (ROOT/"data/sources.csv").open(newline="",encoding="utf8") as f:return list(csv.DictReader(f))

def raw_source():
    return Path(os.environ.get("ALLOCATION_RAW",ROOT/"data/raw")).resolve()

def check_raw(path,row):
    return path.is_file() and path.stat().st_size==int(row["bytes"]) and digest(path)==row["sha256"]

def fetch():
    folder=raw_source();folder.mkdir(parents=True,exist_ok=True)
    for row in ledger():
        target=folder/row["file"]
        if target.exists():
            if not check_raw(target,row):raise ValueError(f"Existing source has a different digest: {target}")
            continue
        print("Retrieving",row["file"],flush=True)
        with tempfile.NamedTemporaryFile(dir=folder,delete=False,suffix=".part") as file:
            temp=Path(file.name)
        try:
            if row["file"] == "ena_runs.tsv":
                # ENA can return these run records in a different row order.
                shutil.copyfile(ROOT / "provenance/archive_records/ena_runs.tsv", temp)
            else:
                request = urllib.request.Request(row["url"], headers={"User-Agent": "SequencingAllocation/1.0 (+https://github.com/XGenic/sequencing-allocation)"})
                with temp.open("wb") as file:
                    with urllib.request.urlopen(request,timeout=180) as response:
                        shutil.copyfileobj(response,file,4*1024*1024)
            if not check_raw(temp,row):raise ValueError(f"Published bytes differ from recorded source {row['file']}")
            temp.replace(target)
        finally:
            temp.unlink(missing_ok=True)

def check_html(path):
    class Links(HTMLParser):
        def handle_starttag(self,tag,attrs):
            a=dict(attrs)
            for field in ("href","src"):
                value=a.get(field,"")
                if value.startswith("data:"):continue
                url=urlsplit(value)
                if url.path and not url.scheme:
                    target=(path.parent/unquote(url.path)).resolve()
                    if not target.is_relative_to(ROOT) or not target.is_file():raise ValueError((path.name,value))
    Links().feed(path.read_text(encoding="utf8"))

def verify(raw=False):
    entries=(ROOT/"SHA256SUMS.txt").read_text(encoding="utf8").splitlines()
    for entry in entries:
        checksum,name=entry.split("  ",1);p=(ROOT/name).resolve()
        if not p.is_relative_to(ROOT) or digest(p)!=checksum:raise ValueError(name)
    for p in [ROOT/"paper/manuscript.html",*sorted((ROOT/"supplement").glob("*.html"))]:check_html(p)
    if raw:
        for row in ledger():
            if not check_raw(raw_source()/row["file"],row):raise ValueError(row["file"])
    print(f"Verified {len(entries)} versioned files and offline report links."+
          (f" Verified all {len(ledger())} raw source files." if raw else ""),flush=True)

def call(root,script,*args,extra_env=None):
    env={**ENV,**(extra_env or {})}
    subprocess.run([sys.executable,"-B",str(root/"analysis"/script),*map(str,args)],check=True,cwd=root,env=env)

def fresh(root,with_data=True):
    root.mkdir(parents=True,exist_ok=False)
    shutil.copytree(ROOT/"analysis",root/"analysis",ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
    shutil.copy(ROOT/"run.py",root/"run.py")
    if with_data:shutil.copytree(ROOT/"data",root/"data",ignore=shutil.ignore_patterns("raw"))
    else:(root/"data").mkdir()
    for stage in ("pilot","ordinary_pca","allocation","controls","models"):(root/"results"/stage).mkdir(parents=True)
    (root/"paper/figures").mkdir(parents=True)
    if (ROOT/"paper/manuscript.html").exists():shutil.copy(ROOT/"paper/manuscript.html",root/"paper/manuscript.html")

def compare_tables(a,b):
    import pandas as pd
    left=pd.read_csv(a);right=pd.read_csv(b)
    pd.testing.assert_frame_equal(left,right,check_dtype=False,rtol=1e-10,atol=1e-12)

def audit(root):
    call(root,"check_results.py","--results-dir",root/"results/pilot")
    call(root,"check_results.py","--results-dir",root/"results/ordinary_pca")
    call(root,"summarize.py","pancreas","blood","disease")
    call(root,"summarize_round.py","pan","blood","cost","other")
    call(root,"summarize_models.py")
    subprocess.run([sys.executable,"-B","-c","from model_diagnostic import summarize; summarize()"],
                   check=True,cwd=root/"analysis",env=ENV)
    call(root,"classifier_robustness.py","--summarize-only")
    call(root,"matched_queries.py")
    call(root,"cost_sensitivity.py")
    call(root,"replicate_tcells.py","--summarize-only")
    call(root,"review_metrics.py")
    call(root,"blood_pipeline_sensitivity.py","--audit-only")
    call(root,"ninth_donor.py","--summarize-only")
    call(root,"cost_query_depth.py","--summarize-only")
    call(root,"class_weight_sensitivity.py","--summarize-only")
    call(root,"blood_depth_controls.py","--summarize-only")
    call(root,"replication_effects.py")
    call(root,"lower_threshold.py","--summarize-only")
    call(root,"stratified_training.py","--summarize-only")
    call(root,"larger_budget.py","--summarize-only")

def isolated(check,workers):
    cache=ROOT/".cache";cache.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as directory:
        root=Path(directory)/"study";fresh(root)
        def omit(parent,files):
            rel=Path(parent).relative_to(ROOT/"results").as_posix()
            return ["draw_01.csv.gz"] if check=="replay" and rel in ("controls/query_draws","controls/cost_draws") else []
        shutil.copytree(ROOT/"results",root/"results",dirs_exist_ok=True,ignore=omit)
        if check=="audit":
            audit(root)
            for stage in ("allocation","controls","models","replication","review_metrics","pipeline_sensitivity",
                          "ninth_donor","cost_query_depth","class_weight_sensitivity","blood_depth_controls",
                          "replication_effects","lower_threshold","stratified_training","larger_budget"):
                for table in (root/"results"/stage).glob("*.csv"):compare_tables(table,ROOT/"results"/stage/table.name)
            print("All corresponding summary tables match the checked-in results.",flush=True)
            return
        import pandas as pd
        results=root/"results"
        call(root,"experiment.py","--repeats",1,"--results-dir",root/".cache/pilot_draw")
        first=pd.read_csv(root/".cache/pilot_draw/fold_scores.csv")
        prev=pd.read_csv(ROOT/"results/pilot/fold_scores.csv")
        pd.testing.assert_frame_equal(first,prev[prev.repeat.eq(1)].reset_index(drop=True),rtol=1e-10,atol=1e-12)
        for script,folder in [("blood_queries.py","query_draws"),("extended_cost.py","cost_draws")]:
            call(root,script,"--workers",workers,"--draws",1)
            compare_tables(results/"controls"/folder/"draw_01.csv.gz",ROOT/"results/controls"/folder/"draw_01.csv.gz")
        call(root,"model_family.py","--draw",1,"--workers",1,"--output",root/".cache/models")
        compare_tables(root/".cache/models/draw_01.csv.gz",ROOT/"results/models/draws/draw_01.csv.gz")
        print("Independent first-draw replay matched the pilot, query, price and nonlinear results.",flush=True)

def reproduce(dest,workers):
    fresh(dest)
    # Pre-cap inventory is an extraction input to the offline cost analysis.
    inventory=Path("results/controls/tcell_eligibility.csv")
    shutil.copy(ROOT/inventory,dest/inventory)
    call(dest,"experiment.py")
    call(dest,"experiment.py","--unwhitened")
    call(dest,"calibrate_allocation.py")
    for name,args in [("pancreas",["--workers",workers]),("blood",["--workers",workers]),
                      ("blood_cost",[]),("disease",[]),("pan_hvg",["hvg","--workers",workers]),
                      ("pan_hvg",["pearson","--workers",workers]),("blood_queries",["--workers",workers]),
                      ("extended_cost",["--workers",workers]),("paired_de",["--workers",1]),("paired_recovery",[]),
                      ("model_family",["--workers",workers]),("model_diagnostic",["--workers",workers]),
                      ("classifier_robustness",["--workers",workers]),("replicate_tcells",["--workers",workers]),
                      ("blood_pipeline_sensitivity",["--workers",workers]),("ninth_donor",[]),("cost_query_depth",[]),
                      ("class_weight_sensitivity",[]),("blood_depth_controls",["--workers",workers]),("lower_threshold",[]),
                      ("stratified_training",["--workers",workers]),("larger_budget",["--workers",workers])]:
        call(dest,name+".py",*args)
    audit(dest)
    for key in ("pilot/fold_scores.csv","ordinary_pca/fold_scores.csv","allocation/pan_budget_summary.csv",
                "controls/query_crossovers.csv","controls/paired_recovery_summary.csv","models/contrasts.csv","models/dollar_curves.csv",
                "models/robustness_contrasts.csv","models/robustness_cost_contrasts.csv",
                "models/matched_query_contrasts.csv","models/matched_query_changes.csv","models/matched_review_oracle.csv",
                "models/cost_class_f1.csv","models/cost_class_decomposition.csv","models/cost_cohort_mix.csv",
                "models/cost_training_coverage.csv","models/cost_saturation_designs.csv",
                "replication/contrasts.csv","replication/policy_changes.csv",
                "replication/arms.csv","replication/donor_contrasts.csv","review_metrics/contrasts.csv",
                "review_metrics/class_f1.csv","pipeline_sensitivity/contrasts.csv","ninth_donor/contrasts.csv",
                "cost_query_depth/contrasts.csv","class_weight_sensitivity/contrasts.csv"):
        compare_tables(dest/"results"/key,ROOT/"results"/key)
    for stage in ("blood_depth_controls","replication_effects","lower_threshold","stratified_training","larger_budget"):
        for table in (ROOT/"results"/stage).glob("*.csv"):
            compare_tables(dest/"results"/stage/table.name,table)
    call(dest,"publication_figures.py");call(dest,"render_paper.py")
    print("Rebuilt analyses and manuscript in",dest,flush=True)

def rebuild_data(dest):
    import numpy as np
    from scipy import sparse
    raw=raw_source()
    for row in ledger():
        if not check_raw(raw/row["file"],row):raise ValueError(row["file"])
    fresh(dest,with_data=False)
    call(dest,"experiment.py","--source-dir",raw,"--rebuild","--prepare-only")
    shutil.copy(raw/"calibration_metrics.csv",dest/"data/calibration_metrics.csv")
    e={"ALLOCATION_RAW":str(raw)}
    call(dest,"prepare_blood.py",extra_env=e)
    subprocess.run([sys.executable,"-B","-c","from disease import prepare; prepare()"],cwd=dest/"analysis",check=True,env={**ENV,**e})
    call(dest,"extract.py",extra_env=e)
    files=list((dest/"data").rglob("*.npz"))
    assert len(files)==6
    for path in files:
        orig=ROOT/"data"/path.relative_to(dest/"data")
        if path.name=="visit_pseudobulk.npz":assert np.array_equal(np.load(path)["counts"],np.load(orig)["counts"])
        else:
            x,y=sparse.load_npz(path),sparse.load_npz(orig)
            assert x.shape==y.shape and (x!=y).nnz==0,path
    for path in (dest/"data").rglob("*.csv"):compare_tables(path,ROOT/"data"/path.relative_to(dest/"data"))
    inventory=Path("results/controls/tcell_eligibility.csv")
    compare_tables(dest/inventory,ROOT/inventory)
    print("All six matrices and their cell/gene tables agree with the archived source rebuild.",flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="action",required=True)
    sub.add_parser("verify").add_argument("--raw",action="store_true")
    sub.add_parser("fetch-sources");sub.add_parser("figures");sub.add_parser("paper");sub.add_parser("audit")
    for name in ("replay","model-check","reproduce"):
        obj=sub.add_parser(name);obj.add_argument("--workers",type=int,default=2)
        if name=="reproduce":obj.add_argument("--to",required=True,type=Path)
    sub.add_parser("rebuild-data").add_argument("--to",required=True,type=Path)
    a=p.parse_args()
    if a.action=="verify":verify(a.raw)
    elif a.action=="fetch-sources":fetch()
    elif a.action in ("audit","replay"):isolated(a.action,getattr(a,"workers",1))
    elif a.action=="rebuild-data":rebuild_data(a.to.resolve())
    elif a.action=="reproduce":reproduce(a.to.resolve(),a.workers)
    elif a.action=="figures":call(ROOT,"publication_figures.py")
    elif a.action=="paper":call(ROOT,"render_paper.py")
    else:
        call(ROOT,"model_family.py","--workers",a.workers);call(ROOT,"model_diagnostic.py","--workers",a.workers)
        call(ROOT,"summarize_models.py")

if __name__=="__main__":main()
