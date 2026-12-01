# Sequencing more cells or sequencing each cell deeper?

This repository brings the healthy-pancreas pilot, both follow-up studies and the T-cell classifier check into one analysis. It contains the six analyzed count matrices, donor and cell metadata, complete draw-level scores, a seven-page manuscript and four publication figures. The computational analyses run offline from the included inputs.

**[Read the manuscript](paper/sequencing_allocation.pdf)** · [HTML and figure descriptions](paper/manuscript.html) · [Figure-to-result index](provenance/figure_sources.csv)

## Datasets used

| Analysis | Exact public source | Inputs used |
| --- | --- | --- |
| Pancreas cell-type pilot and disease follow-up | Segerstolpe et al., [ArrayExpress E-MTAB-5061](https://www.ebi.ac.uk/biostudies/arrayexpress/studies/E-MTAB-5061) and [ENA PRJEB15401](https://www.ebi.ac.uk/ena/browser/view/PRJEB15401) | Integer read-count columns of `pancreas_refseq_rpkms_counts_3514sc.txt`, the SDRF sample annotations and ENA per-run read totals. The pilot used 995 cells from six healthy donors. The disease follow-up used 1,156 alpha and beta cells from ten donors. |
| Blood cell-type, cost and donor-response studies | Hao et al., [GEO GSE164378](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE164378), RNA sample [GSM5008737](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM5008737) | The RNA 3′ UMI matrix, barcodes and features (`GSM5008737_RNA_3P-*`) and the series-level annotations (`GSE164378_sc.meta.data_3P.csv.gz`). The T-cell study used baseline cells from eight donors. The paired response study used CD14 monocytes across three visits. |
| Read-pair cost calibration | 10x Genomics, [1k PBMCs from a Healthy Donor (v3 chemistry)](https://www.10xgenomics.com/datasets/1-k-pbm-cs-from-a-healthy-donor-v-3-chemistry-3-standard-3-0-0), sample `pbmc_1k_v3`, Cell Ranger 3.0.0 | The molecule-info HDF5 file and metrics-summary CSV relate supporting read pairs to captured UMIs. The classification experiments use the cohorts above. |

The [nine-file source ledger](data/sources.csv) gives each exact download URL, local filename, byte count and SHA-256 checksum. The [data guide](data/DATA.md) maps each analysis-ready matrix to its cell, donor and gene tables.

## Findings

| Endpoint | Observed result |
| --- | --- |
| Broad pancreas cell types | At 19,200 raw training reads, changing log normalization to square-root normalization reduced the 300-cell lead over 75 cells from 34.8 to 2.4 macro-F1 points. |
| Fine T-cell subtypes | At 25,600 captured training UMIs, logistic regression favored 100 cells by 12.5 macro-F1 points on 1,024-UMI queries. On 64-UMI queries it favored 400 cells by 5.0 points. Each direction held in all eight donors. A random forest and cosine kNN followed the same pattern. The apparent reversal by whitened 15-neighbor kNN came from a 100-cell arm scoring below chance (0.080 versus 0.117). None of five prespecified alternatives reproduced it. At 204,800 UMIs no classifier favored 100 cells. |
| Sequencing cost | At a modeled $100 in the ≥7,500-UMI training pool on 1,024-UMI queries, 192 cells × 7,500 UMIs scored below 363 × 4,096 for six of seven classifiers. The penalty was 2.3 to 5.6 F1 points, in all eight donors for each. The Spearman centroid rule was flat, and best depths ranged from 1,024 to 6,144 UMIs. |
| Donor-level expression | At 163,840 UMIs per donor and visit, middle-visit effect-rank recovery was 0.076 for 160 cells versus 0.069 for 40. Independent full-depth donor halves reached 0.260. |

## Repository map

| Location | Contents |
| --- | --- |
| [paper](paper/manuscript.html) | Editable manuscript, typeset PDF and four figures in vector PDF and high-resolution PNG |
| [data](data/DATA.md) | Shared analysis inputs, identifiers, raw-data ledger and count units |
| [analysis](analysis) | Study programs, shared donor allocations, original and nonlinear classifiers, summaries and paper rendering |
| [results/pilot](results/pilot) and [results/ordinary_pca](results/ordinary_pca) | Original healthy-donor results and the unwhitened sensitivity |
| [results/allocation](results/allocation) | Pancreas normalization and marker checks, T-cell grid and costs, disease and coexpression recovery |
| [results/controls](results/controls) | HVG selectors, query-depth controls, extended costs and paired vaccine responses |
| [results/models](results/models) | Paired logistic and kNN confusions, donor contrasts, cost surfaces, the fixed-neighborhood-fraction check, and the prespecified classifier and query-depth robustness check (`robustness_*`) |
| [supplement](supplement) | Earlier reports with working links into the canonical tables, plus the earlier figures |
| [provenance](provenance) | Source records, original archive digests, pilot replay, model and robustness protocols, review corrections and figure index |

## Run and verify

On a computer with Git, Python 3.12 and access to this private repository, clone the study and verify the included inputs. These six matrices are sufficient to rerun the analyses offline after installing the dependencies.

```shell
git clone https://github.com/XGenic/sequencing-allocation.git
cd sequencing-allocation
python run.py verify
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on macOS or Linux, or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell. Then run the following commands from the repository root.

```shell
python -m pip install -r requirements.txt
python run.py audit
python run.py replay --workers 1
```

`audit` reconstructs scores from confusion counts, recalculates study summaries in temporary storage, and compares the tables with the versioned results. `replay` starts from a cold query cache and independently refits one draw of the pancreas pilot, both extended blood controls and the model-family study. Both commands preserve the checked-in outputs.

To refit every study, specify a new destination. The command seeds it with the shared input matrices and programs, then recreates scores and figures there. The original experiment seeds, budgets and donor partitions are preserved.

```shell
python run.py reproduce --to ../sequencing-allocation-rerun --workers 2
```

The model-specific entry point resumes completed draws. To generate a fresh model draw without a full reproduction, write it to a separate directory.

```shell
python analysis/model_family.py --draw 1 --workers 1 --output .cache/model-replay
python run.py model-check --workers 2
python analysis/classifier_robustness.py --workers 2
python run.py figures
python run.py paper
```

`classifier_robustness.py` runs the prespecified comparator, chance-baseline and query-depth check defined in the [robustness protocol](provenance/robustness_protocol.txt). It resumes completed draws, asserts that every archived logistic and kNN confusion is reproduced, and writes `results/models/robustness_*`.

## Rebuild the inputs from the public datasets

From the activated environment, run the commands below to recreate the analysis inputs in a new directory. Fetching populates `data/raw/` with the nine source files (1.92 GB total) and verifies each against the ledger. Eight files come from the public archives. The ninth is the [exact ENA run-report snapshot](provenance/archive_records/ena_runs.tsv) used by the study. ENA can return the same run records in a different order, which changes the checksum. The ledger preserves the original query URL.

```shell
python run.py fetch-sources
python run.py verify --raw
python run.py rebuild-data --to ../sequencing-allocation-input-rebuild
```

`rebuild-data` reads those files and compares all six rebuilt matrices and their cell/gene tables with the included inputs. Choose a destination that does not yet exist. If you already have the nine files, set `ALLOCATION_RAW` to their directory and start with `verify --raw`. If you received the portable Git bundle, use `git clone sequencing-allocation.bundle sequencing-allocation` for the clone step above.

## Reading the results

Macro-F1 is computed per held-out donor and averaged equally across donors and draws. Differences in F1 points are 100 times the difference in macro-F1. For the eight T-cell subtypes, guessing at the training class frequencies is expected to score 0.117, and the robustness tables report that baseline for every design. The 20 pancreas draws and eight blood draws represent retrospective sampling variability. Folds share training donors. Pancreas budgets count raw single-end reads, while the blood counts represent captured RNA UMIs. Monetary estimates use a separate 10x read-pair calibration and an amortized pricing scenario.

The original low-budget predictions, marker masking, rare-class coverage, differential-expression sensitivity tests and alternative cost assumptions are retained in the [allocation report](supplement/allocation_studies.html) and [control report](supplement/control_studies.html). The final model test used the fixed [model protocol](provenance/model_protocol.txt). The [review notes](provenance/review_notes.md) identify which earlier interpretations changed.
