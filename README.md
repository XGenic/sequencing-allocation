# Sequencing more cells or sequencing each cell deeper?

This repository brings the healthy-pancreas pilot, both follow-up studies and the T-cell classifier check into one analysis. It contains the six analyzed count matrices, donor and cell metadata, complete draw-level scores, a seven-page manuscript and four publication figures. The computational analyses run offline from the included inputs.

**[Read the manuscript](paper/sequencing_allocation.pdf)** · [HTML and figure descriptions](paper/manuscript.html) · [Figure-to-result index](provenance/figure_sources.csv)

## Findings

| Endpoint | Observed result |
| --- | --- |
| Broad pancreas cell types | At 19,200 raw training reads, changing log normalization to square-root normalization reduced the 300-cell lead over 75 cells from 34.8 to 2.4 macro-F1 points. |
| Fine T-cell subtypes | At 25,600 captured UMIs on 1,024-UMI queries, logistic regression favored 100 cells by 12.5 points. On the same data, 15-neighbor classification favored 400 cells by 6.8 points. All eight donors showed both directions. |
| Sequencing cost | At a modeled $100 in the ≥7,500-UMI training pool, both primary classifiers peaked at 435 cells × 2,048 UMIs on 1,024-UMI queries. The 192 × 7,500 design lost 3.1 logistic and 5.7 nearest-neighbor F1 points. |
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
| [results/models](results/models) | Paired logistic and kNN confusions, donor contrasts, cost surfaces and the fixed-neighborhood-fraction check |
| [supplement](supplement) | Earlier reports with working links into the canonical tables, plus the earlier figures |
| [provenance](provenance) | Source records, original archive digests, pilot replay, model protocol, review corrections and figure index |

## Run and verify

Python 3.12 was used for the analyses. The checksum verifier requires only the Python standard library. For refitting or rendering, install the pinned packages in an isolated environment.

```shell
python run.py verify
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
python run.py figures
python run.py paper
```

## Source files and portable Git history

The Desktop working copy includes all nine original source files under `data/raw/` (1.92 GB). The portable Git bundle includes the analysis-ready data. Git omits the full archive downloads and generated caches. Each original input has a URL, byte count and SHA-256 digest in the [source ledger](data/sources.csv).

```shell
git clone sequencing-allocation.bundle sequencing-allocation
cd sequencing-allocation
python run.py fetch-sources
python run.py verify --raw
python run.py rebuild-data --to ../sequencing-allocation-input-rebuild
```

The Desktop copy can start with `verify --raw`. `rebuild-data` streams the full archives into a new destination and compares all six matrices and their cell/gene tables with the included inputs. The optional `ALLOCATION_RAW` environment variable selects another directory holding the nine source files.

## Reading the results

Macro-F1 is computed per held-out donor and averaged equally across donors and draws. Differences in F1 points are 100 times the difference in macro-F1. The 20 pancreas draws and eight blood draws represent retrospective sampling variability. Folds share training donors. Pancreas budgets count raw single-end reads, while the blood counts represent captured RNA UMIs. Monetary estimates use a separate 10x read-pair calibration and an amortized pricing scenario.

The original low-budget predictions, marker masking, rare-class coverage, differential-expression sensitivity tests and alternative cost assumptions are retained in the [allocation report](supplement/allocation_studies.html) and [control report](supplement/control_studies.html). The final model test used the fixed [model protocol](provenance/model_protocol.txt). The [review notes](provenance/review_notes.md) identify which earlier interpretations changed.
