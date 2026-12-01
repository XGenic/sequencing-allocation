"""Rebuild the independent day-0 Kotliarov human T-cell panel (base R + Python)."""
import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from paths import ROOT

CACHE = ROOT / ".cache" / "replication"
R_READER = Path(__file__).with_suffix(".R")
REBUILD = ("uv run --no-project --python /usr/bin/python3.12 --with-requirements "
           "requirements.txt python -B analysis/prepare_replication.py --output .cache/replication-rebuild")
FILES = {
    "20706645": ("H1_day0_scranNorm_adtbatchNorm_dist_clustered_TSNE_labels.rds", 591964106,
                 "ff73425696b4603e6a008414a888e6d2", "bae61df51141567b246d21727d47b33a47165bbfaeb7e9e3816528dec4ccaeb9"),
    "20706633": ("clustree_node_labels_withCellTypeLabels.txt", 1515,
                 "ba0e47f34e09178590aceeea480b7226", "5bab99546568ec22ad715f3dd14b1342916460708a02741325a0034ec403a8c7"),
}
# Exact author strings, preserving distinctions narrowed by the six-type comparison.
TYPE_MAP = {
    "CD4+ Naive T": "CD4 Naive",
    "CD4+ Central/Transitional Memory T": "CD4 TCM",
    "CD4+ TEMRA/ Effector Memory T": "CD4 TEM",
    "CD8+ Naive T": "CD8 Naive",
    "CD8+ Central/ Transitional Memory T": "CD8 TCM",
    "CD8+ TEMRA/ Effector Memory T": "CD8 TEM",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def author_files():
    CACHE.mkdir(parents=True, exist_ok=True)
    records = {}
    for file_id, (name, length, md5, hash256) in FILES.items():
        url = f"https://ndownloader.figshare.com/files/{file_id}"
        path = CACHE / file_id
        if not path.exists():
            partial = path.with_suffix(".part")
            with urllib.request.urlopen(url) as source, partial.open("wb") as dest:
                shutil.copyfileobj(source, dest)
            require(partial.stat().st_size == length and sha256(partial) == hash256,
                    f"Incomplete/corrupt download for {name}")
            partial.replace(path)
        else:
            require(path.stat().st_size == length and sha256(path) == hash256, f"Corrupt cache: {path}")
        records[file_id] = dict(filename=name, url=url, bytes=length, figshare_md5=md5, sha256=hash256)
    return records


def build(tmp, records, out):
    # A gene-by-barcode R compressed sparse column matrix is a barcode-by-gene
    # compressed sparse row matrix when its two axes are exchanged.
    raw_cells = pd.read_csv(tmp / "raw_cells.csv", keep_default_na=False).cell
    genes = pd.read_csv(tmp / "genes.csv", keep_default_na=False)
    raw_index = pd.Index(raw_cells)
    require(raw_index.is_unique and genes.gene.ne("").all(), "Missing gene name or duplicated raw barcode")
    x, i, p = (np.memmap(tmp / f"{slot}.i32", dtype="<i4", mode="r") for slot in ("x", "i", "p"))
    raw = sparse.csr_matrix((x, i, p), shape=(len(raw_cells), len(genes)), copy=False)
    meta = pd.read_csv(tmp / "metadata.csv", dtype={"cluster": str, "donor": str, "batch": str})
    raw_rows = raw_index.get_indexer(meta.cell)
    require(meta.cell.is_unique and (raw_rows >= 0).all() and not meta.isna().any().any(),
            "Metadata absent or did not align unambiguously to the raw RNA barcodes")
    # Use source raw-barcode order throughout, not a sorted or label-grouped cell table.
    order = np.argsort(raw_rows)
    meta = meta.iloc[order].reset_index(drop=True)
    annotated = raw[raw_rows[order]]
    umi = np.asarray(annotated.sum(axis=1, dtype=np.int64)).ravel()
    require(np.array_equal(umi, meta.nUMI) and np.array_equal(umi, meta.total_counts),
            "The original raw RNA counts disagree with author per-cell RNA totals")
    require(meta.timepoint.eq("d0").all(), "Non-baseline sample in day-0 RDS")
    meta["umi"] = umi
    dictionary = pd.read_csv(CACHE / "20706633", sep="\t", encoding="latin-1", dtype=str)
    labels = dictionary.loc[dictionary.clustering.eq("p3_dist_3")].set_index("cluster", verify_integrity=True)
    require(meta.cluster.map(labels.label).equals(meta.K3), "Fine cluster IDs disagree with author K3 labels")
    meta["source_label"] = meta.cluster.map(labels["Cell Type label"])
    require(meta.source_label.notna().all() and set(TYPE_MAP).issubset(meta.source_label), "Unresolved annotation")
    meta["cell_type"] = meta.source_label.map(TYPE_MAP)
    target = meta.cell_type.notna()
    depth = meta.umi.ge(2048)
    candidate = target & depth
    support = pd.crosstab(meta.loc[candidate, "donor"], meta.loc[candidate, "cell_type"]).reindex(
        index=sorted(meta.donor.unique()), columns=TYPE_MAP.values(), fill_value=0)
    eligible = support.gt(0).all(axis=1) & support.sum(axis=1).ge(400)
    selected = list(support.index[eligible][:8])
    require(bool(selected), "No eligible donor")
    rng = np.random.default_rng(614029)
    picked = np.zeros(len(meta), dtype=bool)
    for donor in selected:
        pool = np.flatnonzero(candidate & meta.donor.eq(donor))
        rows = rng.choice(pool, size=1200, replace=False) if len(pool) > 1200 else pool
        picked[rows] = True

    out.mkdir(parents=True, exist_ok=False)
    cells = meta.loc[picked, ["cell", "donor", "cell_type", "umi", "source_label"]]
    counts = annotated[picked]
    require(counts.has_canonical_format and np.array_equal(np.asarray(counts.sum(axis=1)).ravel(), cells.umi),
            "Invalid or misaligned panel matrix")
    cells.to_csv(out / "cells.csv", index=False)
    genes.to_csv(out / "genes.csv", index=False)
    sparse.save_npz(out / "counts.npz", counts)

    stages = meta.assign(annotated=1, at_depth=depth, target=target, candidate=candidate, panel=picked)
    fields = ["annotated", "at_depth", "target", "candidate", "panel"]
    donors = stages.groupby("donor")[fields].sum()
    donors["batches"] = meta.groupby("donor").batch.agg(lambda values: ";".join(sorted(set(values))))
    donors["types_at_depth"] = support.gt(0).sum(axis=1)
    donors["eligible_donor"] = eligible
    donors["selected_donor"] = donors.index.isin(selected)
    donors.to_csv(out / "donor_inventory.csv")
    stages.groupby(["donor", "batch"])[fields].sum().to_csv(out / "batch_inventory.csv")
    # Zeroes matter: tabulate all author fine labels in every donor, even when absent.
    grid = pd.MultiIndex.from_product([donors.index, labels.index], names=["donor", "cluster"])
    inventory = stages.groupby(["donor", "cluster"])[fields].sum().reindex(grid, fill_value=0).reset_index()
    inventory["K3"] = inventory.cluster.map(labels.label)
    inventory["source_label"] = inventory.cluster.map(labels["Cell Type label"])
    inventory["cell_type"] = inventory.source_label.map(TYPE_MAP)
    inventory.to_csv(out / "baseline_inventory.csv", index=False)

    def totals(values):
        return dict(cells=len(values), sum_umi=int(np.sum(values)), mean_umi=float(np.mean(values)),
                    median_umi=float(np.median(values)), min_umi=int(np.min(values)), max_umi=int(np.max(values)))

    workflow = "https://github.com/niaid/baseline/blob/9ac8aa781ed73b509e1410f147f6799e9a77da86/citeseq/R/"
    ledger = dict(
        article="https://doi.org/10.1038/s41591-020-0769-8",
        dataset="https://doi.org/10.35092/yhjc.11349761.v1",
        figshare_record="https://api.figshare.com/v2/articles/11349761/versions/1",
        attribution="Kotliarov Y, Mulé MP, Martins A, Sparks R, Tsang JS (2020), NIH Figshare, version 1.",
        license={"name": "CC BY 4.0", "url": "https://creativecommons.org/licenses/by/4.0/"},
        source_files=records,
        author_workflow={"normalization": workflow + "dsbnorm_prot_scrannorm_rna.R",
                         "fine_labels": workflow + "clustree_labels.r",
                         "subject_field": workflow + "sig_scores_calc_by_cluster.r"},
        source="Human baseline PBMC CITE-seq; 20 healthy participants selected by subsequent vaccine response. "
               "Only author-filtered day-0 singlets; original expression and annotation files unchanged.",
        assay="Seurat v2 h1@raw.data original RNA UMI counts, not @data, @scale.data or assay$CITE. "
              "All stored values verified finite, nonnegative, integer-valued before int32 conversion. "
              "All raw feature names/order retained; no gene filtering or renormalization.",
        alignment="Unique meta.data row names equal barcode_check; each matched to raw.data column name. "
                  "Every one of the 53,201 aligned row sums equals both nUMI and total_counts. "
                  "Other raw barcodes have no final author metadata and are never used.",
        raw_counts_shape_cells_genes=list(raw.shape), raw_stored_entries=raw.nnz,
        annotation="p3_dist_3 from author ADT clusters matches K3 via clustree table. "
                   "sampleid is donor; timepoint is d0; joint_classification_global is SNG_Singlet.",
        type_mapping=TYPE_MAP, type_order=list(TYPE_MAP.values()), excluded_labels="All other labels excluded; no imputation.",
        sampling="Require >=2048 RNA UMIs and mapped fine type. Donor requires >=400 such cells and all six "
                 "types. First eight eligible donor IDs in ascending lexicographic order, or all if fewer. "
                 "Within donor, select all up to 1200; above cap, NumPy default_rng(614029), one shared RNG, "
                 "label-blind choice without replacement in donor order; final rows in source raw barcode order.",
        num_source_donors=len(donors), eligible_donors=list(support.index[eligible]), selected_donors=selected,
        inventory_definitions={"annotated": "final day-0 author-annotated singlet", "at_depth": ">=2048 raw RNA UMIs",
                               "target": "one of six mapped fine labels at any depth", "candidate": "target AND at_depth",
                               "panel": "retained after donor selection and cell cap"},
        annotated_rna_totals=totals(umi), target_rna_totals=totals(umi[target]),
        candidate_rna_totals=totals(umi[candidate]), retained_rna_totals=totals(cells.umi),
        counts_shape_cells_genes=list(counts.shape), counts_nnz=counts.nnz,
        rebuild=dict(command=REBUILD, dependencies="Python 3.12; pinned requirements.txt; base Rscript on PATH "
                     "(used R 4.3.3, no Seurat or Matrix package needed). Author files cached in .cache/replication/.")
    )
    ledger["output_sha256"] = {name: sha256(out / name) for name in
                               ("cells.csv", "genes.csv", "counts.npz", "donor_inventory.csv",
                                "batch_inventory.csv", "baseline_inventory.csv")}
    (out / "source_ledger.json").write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
    print(donors.to_string(), flush=True)
    print("Selected cells:", len(cells), "RNA genes:", counts.shape[1], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path, help="New directory for the rebuilt panel and its source ledger")
    out = p.parse_args().output
    if out.exists():
        p.error(f"Destination must not exist: {out}")
    records = author_files()
    with tempfile.TemporaryDirectory(prefix="extract-", dir=CACHE) as work:
        subprocess.run(["Rscript", str(R_READER), str(CACHE / "20706645"), work], check=True)
        build(Path(work), records, out)


if __name__ == "__main__":
    main()
