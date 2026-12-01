"""Canonical locations for shared inputs, generated scores and disposable caches."""
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data"
ALLOCATION=ROOT/"results/allocation"
RESULTS=ROOT/"results/controls"
ALLOCATION_CACHE=ROOT/".cache/allocation"
CACHE=ROOT/".cache/controls"
FIGURES=ROOT/"paper/figures"
for path in (RESULTS,CACHE,ALLOCATION_CACHE,FIGURES):
    path.mkdir(parents=True,exist_ok=True)

def raw_directory():
    return Path(os.environ.get("ALLOCATION_RAW",DATA/"raw"))

def geo_source():
    path=raw_directory()
    if not (path/"GSM5008737_RNA_3P-matrix.mtx.gz").is_file():
        raise FileNotFoundError("Run python run.py fetch-sources to retrieve the full source files.")
    return path
