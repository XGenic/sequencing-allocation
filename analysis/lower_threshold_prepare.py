"""Extract the native-depth inventory and query-only extension of the Kotliarov panel."""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from ninth_donor_prepare import FROZEN
from paths import DATA
from prepare_replication import CACHE, R_READER, TYPE_MAP, author_files, require, sha256

ADD = DATA / "lower_threshold"


def extract(tmp, out, records):
    genes = pd.read_csv(tmp / "genes.csv", keep_default_na=False)
    pd.testing.assert_frame_equal(genes, pd.read_csv(FROZEN / "genes.csv", keep_default_na=False))
    barcodes = pd.Index(pd.read_csv(tmp / "raw_cells.csv", keep_default_na=False).cell)
    x, i, p = (np.memmap(tmp / f"{slot}.i32", dtype="<i4", mode="r") for slot in ("x", "i", "p"))
    raw = sparse.csr_matrix((x, i, p), shape=(len(barcodes), len(genes)), copy=False)
    m = pd.read_csv(tmp / "metadata.csv", dtype={"cluster": str, "donor": str, "batch": str})
    rows = barcodes.get_indexer(m.cell)
    require(barcodes.is_unique and m.cell.is_unique and (rows >= 0).all() and not m.isna().any().any(), "Ambiguous source barcode")
    order = np.argsort(rows)
    rows, m = rows[order], m.iloc[order].reset_index(drop=True)
    m["umi"] = np.asarray(raw.sum(axis=1, dtype=np.int64)).ravel()[rows]
    require(m.umi.equals(m.nUMI) and m.umi.equals(m.total_counts) and m.timepoint.eq("d0").all(), "Invalid native RNA totals/timepoint")
    mapping = pd.read_csv(CACHE / "20706633", sep="\t", encoding="latin-1", dtype=str)
    mapping = mapping[mapping.clustering.eq("p3_dist_3")].set_index("cluster", verify_integrity=True)
    require(m.cluster.map(mapping.label).equals(m.K3), "Invalid fine label")
    m["source_label"] = m.cluster.map(mapping["Cell Type label"])
    require(m.source_label.notna().all(), "Unmapped source cluster")
    m["cell_type"] = m.source_label.map(TYPE_MAP)
    fields = ["cell", "donor", "cell_type", "umi", "source_label"]
    mapped = m.loc[m.cell_type.notna(), fields]
    frozen = pd.read_csv(FROZEN / "cells.csv", dtype={"donor": str})
    match = pd.Index(mapped.cell).get_indexer(frozen.cell)
    require((match >= 0).all(), "Frozen cell absent from source")
    pd.testing.assert_frame_equal(mapped.iloc[match].reset_index(drop=True), frozen)
    frozen_counts = sparse.load_npz(FROZEN / "counts.npz")
    require((frozen_counts != raw[rows[mapped.index[match]]]).nnz == 0, "Frozen reference matrix differs from source")
    mapped = mapped.copy()
    mapped["frozen"] = mapped.cell.isin(frozen.cell)
    extra = mapped.umi.ge(1024) & ~mapped.frozen
    counts = raw[rows[mapped.index[extra]]]
    require(counts.has_canonical_format and np.array_equal(np.asarray(counts.sum(axis=1)).ravel(), mapped.umi[extra]), "Invalid additional query counts")
    out.mkdir(parents=True, exist_ok=False)
    mapped.to_csv(out / "mapped_cells.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    sparse.save_npz(out / "additional_counts.npz", counts)
    original = json.loads((FROZEN / "source_ledger.json").read_text())
    ledger = {k: original[k] for k in ["article", "dataset", "figshare_record", "attribution", "license", "source", "assay", "annotation", "type_mapping"]}
    ledger.update(analysis="Retrospective query-only extension, not a change to the frozen training panel or original protocol.",
                  source_files=records, original_source_ledger_sha256=sha256(FROZEN / "source_ledger.json"),
                  gene_axis="data/replication/genes.csv", gene_axis_sha256=sha256(FROZEN / "genes.csv"),
                  selection="Metadata contains all author-filtered day-0 singlets with one of the six mapped labels, with no additional UMI filter or donor/type/cell cap. Source raw barcode order. Native RNA totals match both author total_counts and nUMI for all annotated singlets.",
                  matrix_rows="mapped_cells.csv.gz rows with umi >= 1024 AND frozen == False, in file order, all genes in shared gene order. Entries are native integer RNA counts, NOT normalized or thinned. Frozen barcodes and raw counts were checked exactly against the original panel and are not duplicated here.",
                  rebuild="python -B analysis/lower_threshold_prepare.py --output NEW_DIR (pinned Python environment; base Rscript on PATH; same verified Figshare cache as prepare_replication.py)",
                  annotated_singlets=len(m), mapped_cells=len(mapped), donors=mapped.donor.nunique(), frozen_cells=len(frozen),
                  additional_cells=int(extra.sum()), counts_shape_cells_genes=list(counts.shape), counts_nnz=counts.nnz,
                  total_additional_native_umi=int(mapped.umi[extra].sum()),
                  output_sha256={f: sha256(out / f) for f in ("mapped_cells.csv.gz", "additional_counts.npz")})
    (out / "source_ledger.json").write_text(json.dumps(ledger, indent=2) + "\n")
    print(f"Mapped {len(mapped)} cells; verified {len(frozen)} frozen cells; extracted {extra.sum()} additional queries.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ADD)
    out = parser.parse_args().output
    if out.exists():
        parser.error(f"Source reconstruction requires a new directory: {out}")
    records = author_files()
    with tempfile.TemporaryDirectory(prefix="lower-threshold-", dir=CACHE) as tmp:
        subprocess.run(["Rscript", str(R_READER), str(CACHE / "20706645"), tmp], check=True)
        extract(Path(tmp), out, records)


if __name__ == "__main__":
    main()
