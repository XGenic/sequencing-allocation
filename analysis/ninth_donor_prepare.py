"""Extract only the ninth eligible donor; cross-check the frozen eight against the same raw RDS."""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from paths import DATA
from prepare_replication import CACHE, R_READER, TYPE_MAP, author_files, require, sha256

FROZEN = DATA / "replication"
ADD = DATA / "ninth_donor"


def extract(tmp, out, records):
    genes = pd.read_csv(tmp / "genes.csv", keep_default_na=False)
    pd.testing.assert_frame_equal(genes, pd.read_csv(FROZEN / "genes.csv", keep_default_na=False))
    raw_ids = pd.Index(pd.read_csv(tmp / "raw_cells.csv", keep_default_na=False).cell)
    x, i, p = (np.memmap(tmp / f"{slot}.i32", dtype="<i4", mode="r") for slot in ("x", "i", "p"))
    raw = sparse.csr_matrix((x, i, p), shape=(len(raw_ids), len(genes)), copy=False)
    m = pd.read_csv(tmp / "metadata.csv", dtype={"cluster": str, "donor": str, "batch": str})
    rows = raw_ids.get_indexer(m.cell)
    require(raw_ids.is_unique and m.cell.is_unique and (rows >= 0).all() and not m.isna().any().any(), "Ambiguous raw barcode")
    order = np.argsort(rows)
    rows, m = rows[order], m.iloc[order].reset_index(drop=True)
    m["umi"] = np.asarray(raw.sum(axis=1, dtype=np.int64)).ravel()[rows]
    require(m.umi.equals(m.nUMI) and m.umi.equals(m.total_counts) and m.timepoint.eq("d0").all(), "Invalid raw RNA totals or timepoint")
    mapping = pd.read_csv(CACHE / "20706633", sep="\t", encoding="latin-1", dtype=str)
    mapping = mapping[mapping.clustering.eq("p3_dist_3")].set_index("cluster", verify_integrity=True)
    require(m.cluster.map(mapping.label).equals(m.K3), "Invalid fine label")
    m["source_label"] = m.cluster.map(mapping["Cell Type label"])
    require(m.source_label.notna().all(), "Unmapped cluster")
    m["cell_type"] = m.source_label.map(TYPE_MAP)
    candidate = m.cell_type.notna() & m.umi.ge(2048)
    support = pd.crosstab(m.loc[candidate, "donor"], m.loc[candidate, "cell_type"]).reindex(columns=TYPE_MAP.values(), fill_value=0)
    eligible = sorted(support.index[support.gt(0).all(axis=1) & support.sum(axis=1).ge(400)])
    ledger = json.loads((FROZEN / "source_ledger.json").read_text())
    require(eligible == ledger["selected_donors"] + ["279"] == ledger["eligible_donors"], "Not the sole omitted eligible donor")
    rng = np.random.default_rng(614029)
    selected = []
    for donor in eligible:
        pool = np.flatnonzero(candidate & m.donor.eq(donor))
        selected.append(np.sort(rng.choice(pool, 1200, replace=False)) if len(pool) > 1200 else pool)
    first, new = np.sort(np.concatenate(selected[:-1])), selected[-1]
    fields = ["cell", "donor", "cell_type", "umi", "source_label"]
    frozen_cells = pd.read_csv(FROZEN / "cells.csv", dtype={"donor": str})
    pd.testing.assert_frame_equal(m.loc[first, fields].reset_index(drop=True), frozen_cells)
    frozen_counts = sparse.load_npz(FROZEN / "counts.npz")
    require((frozen_counts != raw[rows[first]]).nnz == 0, "Frozen reference matrix differs from RDS")
    cells = m.loc[new, fields]
    counts = raw[rows[new]]
    require(counts.has_canonical_format and not cells.cell.isin(frozen_cells.cell).any() and cells.cell_type.nunique() == 6,
            "Invalid added donor or overlapping barcode")
    out.mkdir(parents=True, exist_ok=False)
    cells.to_csv(out / "cells.csv", index=False)
    sparse.save_npz(out / "counts.npz", counts)
    source = dict(analysis="Retrospective ninth-donor sensitivity; not a revision of the prespecified replication.",
                  article=ledger["article"], dataset=ledger["dataset"], attribution=ledger["attribution"], license=ledger["license"],
                  source_files=records, original_source_ledger_sha256=sha256(FROZEN / "source_ledger.json"),
                  shared_gene_axis="data/replication/genes.csv", gene_axis_sha256=sha256(FROZEN / "genes.csv"),
                  alignment="Original base-R export of day-0 author singlets. Raw RNA row sums equal both original RNA totals. "
                            "Matched all frozen cells (metadata, gene order and integer counts) to the RDS before appending donor 279 in source barcode order.",
                  selection=ledger["sampling"], sensitivity_change="Keep all nine eligible donor IDs, same cap and RNG. Store only additional rows here.",
                  eligible_donors=eligible, frozen_cells=len(first), additional_donor="279", donor_279_annotated=int(m.donor.eq("279").sum()),
                  donor_279_candidates=int(support.loc["279"].sum()), donor_279_retained=len(cells), donor_279_by_type=cells.cell_type.value_counts().to_dict(),
                  counts_shape_cells_genes=list(counts.shape), counts_nnz=counts.nnz, total_umi=int(cells.umi.sum()),
                  output_sha256={f: sha256(out / f) for f in ["cells.csv", "counts.npz"]})
    (out / "source_ledger.json").write_text(json.dumps(source, indent=2) + "\n")
    print(f"Verified {len(first)} frozen cells and {len(genes)} genes; extracted {len(cells)} additional donor 279 cells.", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ADD, help="New directory; never writes to the frozen source panel")
    out = p.parse_args().output
    if out.exists():
        p.error(f"Destination exists: {out}")
    records = author_files()
    with tempfile.TemporaryDirectory(prefix="ninth-extract-", dir=CACHE) as tmp:
        subprocess.run(["Rscript", str(R_READER), str(CACHE / "20706645"), tmp], check=True)
        extract(Path(tmp), out, records)


if __name__ == "__main__":
    main()
