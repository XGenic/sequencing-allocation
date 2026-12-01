# Data and observation units

| Files | Rows and columns | Provenance |
| --- | --- | --- |
| `pancreas/counts.npz`, `pancreas/cells.csv`, `pancreas/genes.csv` | 995 QC-pass cells by endogenous gene symbol, six healthy donors. `raw_reads` includes the unassigned read category. | Segerstolpe et al., E-MTAB-5061 and ENA PRJEB15401 |
| `disease_counts.npz`, `disease_cells.csv` | 1,156 alpha and beta cells from ten donors. Uses the pilot’s pancreas gene order. | Same pancreas study |
| `blood_counts.npz`, `blood_cells.csv`, `blood_genes.csv` | 9,600 baseline T cells by gene, 1,200 per donor. Includes the original `celltype.l2` labels. | Hao et al., GSM5008737 |
| `high_t_counts.npz`, `high_t_cells.csv` | 4,918 members of the capped, label-blind higher-depth training pools. Boolean columns distinguish selection into each pool. Columns follow `geo_genes.csv`. | Same original GEO RNA matrix |
| `visit_counts.npz`, `visit_cells.csv` | 6,144 CD14 monocytes selected across eight donors and three visits for the budgeted response experiment. Columns follow `geo_genes.csv`. | Same original GEO RNA matrix |
| `visit_pseudobulk.npz`, `visit_samples.csv` | Dense integer array under key `counts`. Rows are the 24 donor-visit strata, summed across all 42,690 CD14 cells. | Same original GEO RNA matrix |
| `calibration_histogram.csv`, `calibration_metrics.csv` | Molecules grouped by observed supporting read-pair count, and the independent full-library metrics. | 10x 1k PBMC v3 |

Single-cell NPZ files are SciPy CSR matrices with cells in rows. The row order of each matching cell file is authoritative. The GEO feature IDs distinguish genes with duplicated symbols. The author’s middle visit is encoded as 2 in metadata and described as day 3 in the publication.

The [source ledger](sources.csv) records the nine full inputs used to rebuild these matrices. The [blood manifest](blood_manifest.json), [pancreas manifest](pancreas/manifest.json) and [additional cohort audit](extraction.json) record alignment and filtering checks. Each class confusion string uses true class on rows and predicted class on columns in row-major order.

The T-cell class order is CD4 Naive, CD4 TCM, CD4 TEM, CD8 Naive, CD8 TCM, CD8 TEM, Treg and MAIT. Pancreas classes are acinar, alpha, beta, delta, ductal and gamma.
