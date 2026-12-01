# More Cells or Deeper Sequencing? How Preprocessing, Query Depth, and Scoring Change Fixed-Budget Comparisons of Cell-Type References

On the same pancreas queries, changing preprocessing reduced an apparent 34.8-point allocation gap to 2.4 points. In two T-cell cohorts at 204,800 training UMIs and 1,024-UMI queries, five classifiers improved both macro-F1 and overall accuracy with 400 rather than 100 reference cells. Class-balanced logistic regression instead gained macro-F1 and lost accuracy. The classifier, query depth and types included in the score all matter.

**[Read the manuscript](paper/sequencing_allocation.pdf)** · [HTML and figure descriptions](paper/manuscript.html) · [Figure-to-result index](provenance/figure_sources.csv)

The standalone PDF links to the exact Git commit containing its evidence. Table links open the archived CSV files directly. For offline reading, open `paper/manuscript.html` in the checkout to follow links to local files. Edit the manuscript in that HTML file and run `python run.py paper` to rebuild the PDF with the supplied vector figures and Typst’s embedded fonts. When updating results for a new release, commit the evidence first, update the manuscript’s `evidence-snapshot` link, then rebuild the PDF.

## Datasets used

| Analysis | Exact public source | Inputs used |
| --- | --- | --- |
| Pancreas cell-type pilot and disease follow-up | Segerstolpe et al., [ArrayExpress E-MTAB-5061](https://www.ebi.ac.uk/biostudies/arrayexpress/studies/E-MTAB-5061) and [ENA PRJEB15401](https://www.ebi.ac.uk/ena/browser/view/PRJEB15401) | Integer read-count columns of `pancreas_refseq_rpkms_counts_3514sc.txt`, the SDRF sample annotations and ENA per-run read totals. The pilot used 995 cells from six healthy donors. The disease follow-up used 1,156 alpha and beta cells from ten donors. |
| Blood cell-type, cost and donor-response studies | Hao et al., [GEO GSE164378](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE164378), RNA sample [GSM5008737](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM5008737) | The RNA 3′ UMI matrix, barcodes and features (`GSM5008737_RNA_3P-*`) and the series-level annotations (`GSE164378_sc.meta.data_3P.csv.gz`). The T-cell study used baseline cells from eight donors. The paired response study used CD14 monocytes across three visits. |
| Independent T-cell replication | Kotliarov, Sparks et al., [Nature Medicine](https://doi.org/10.1038/s41591-020-0769-8), [NIH Figshare v1](https://doi.org/10.35092/yhjc.11349761.v1) | Raw RNA UMIs and author protein-defined groups from baseline 10x 3′ v2 PBMCs. 5,741 cells from eight donors, compared with a separate Hao refit on 8,904 cells with the same six group names. |
| Read-pair cost calibration | 10x Genomics, [1k PBMCs from a Healthy Donor (v3 chemistry)](https://www.10xgenomics.com/datasets/1-k-pbm-cs-from-a-healthy-donor-v-3-chemistry-3-standard-3-0-0), sample `pbmc_1k_v3`, Cell Ranger 3.0.0 | The molecule-info HDF5 file and metrics-summary CSV relate supporting read pairs to captured UMIs. The classification experiments use the cohorts above. |

The [original nine-file source ledger](data/sources.csv) and [external two-file source ledger](data/replication/source_ledger.json) give download URLs and checksums. The [data guide](data/DATA.md) maps matrices to their cell, donor and gene tables.

## Findings

| Endpoint | Observed result |
| --- | --- |
| Broad pancreas cell types | At 19,200 training reads, 300 versus 75 cells led by 34.8 macro-F1 points under log-CP10k but only 2.4 under square root on the same 10,000-read queries. Training-median-scaled log favored 300 by 1.33–5.85 points across eleven budgets. [Normalization comparisons](results/allocation/pan_budget_summary.csv) |
| Blood preprocessing | At 400 × 64, identical 1,024-UMI queries scored 0.122 with square-root logistic and 0.235 with training-median log (chance 0.118). With the latter, the 400-minus-100 contrast was −0.82 macro-F1 points but −4.67 accuracy points (8/8 donors favored 100 on accuracy). [Absolute scores](results/blood_depth_controls/arms.csv) |
| Raw-count naive Bayes | At 204,800 UMIs on 1,024-UMI queries in Hao-8, the old pooled prior (one cell’s depth per class) favored 100 cells by 4.54 macro-F1 points. Fixing the prior at 512 UMIs per class in both arms instead favored 400 by 1.05 points (8/8 donors, both arms above chance, below the two-point preference criterion). [Paired contrasts](results/blood_depth_controls/contrasts.csv) |
| Fixed-budget T-cell prediction | At 204,800 UMIs on identical 1,024-UMI queries, all five original non-logistic classifiers with two working arms gained mean macro-F1 and accuracy with 400 × 512 versus 100 × 2,048. Ordinary-PC kNN, CV-kNN and random forest gained macro-F1 in **8/8 donors in each six-type cohort**. Accuracy is a retrospective endpoint. [All classifiers and metrics](results/review_metrics/contrasts.csv) |
| Primary replication and its sensitivities | Class-balanced logistic macro-F1 increased by 4.16 points in Hao-6 (7/8) and 3.37 in Kotliarov-6 (6/8); the latter missed the frozen gate. The nine-donor refit changes every training panel and is reported only as a supplemental check, not a new replication. [Frozen protocol](provenance/replication_protocol.txt) · [Class F1](results/review_metrics/class_f1.csv) · [Logistic class weights](results/class_weight_sensitivity/contrasts.csv) |
| Which subtypes count? | On the same six-label logistic predictions, omitting CD4 TEM and CD8 TCM from the macro average changed the 1,024-query gap to **−0.84** in Hao and **+1.31** in Kotliarov. Using all six types, the Kotliarov-minus-Hao difference was −0.79 points (descriptive donor-bootstrap interval −3.83 to +2.70); training folds overlap. [Class omissions](results/replication_effects/omission_summary.csv) · [Bootstrap](results/replication_effects/donor_bootstrap.csv) |
| Which subtypes enter training? | At 204,800 UMIs on the same 1,024-UMI queries, holding sparse examples fixed at ten per listed type changed the logistic 400-minus-100 mean macro-F1 gap to −0.38 points in Hao-6 and −0.87 in Kotliarov-6; ordinary-PC kNN still gained +2.84 and +3.16. Within 400 × 512, substituting sparse for other examples raised macro-F1 but lowered accuracy for both models at both query depths in every panel. [Quota contrasts](results/stratified_training/contrasts.csv) |
| Does the 204,800-UMI result scale? | The macro-F1 gain from doubling cell count at half the training depth (1,024 versus 2,048 UMIs) fell at every budget step, for both classifiers in each panel at both query depths. At 3,276,800 UMIs depth won on mean macro-F1 in all twelve combinations; one of six met the two-point/seven-donor rule on 1,024-UMI queries versus five of six on 2,048-UMI queries. [Main-text Figure 3](paper/manuscript.html#large-grid) · [Five-budget grid](results/larger_budget/contrasts.csv) |
| Cost illustration | At the same 363 × 4,096 design and two common query depths, restricting the training pool alone lowered logistic F1 by 6.30–6.38 points. The two allocations within the stricter pool differed by 2.33–2.89. On a separate ≥7,500 held-out panel, the shallower design still led by 1.65 and 1.80 points on common 4,096 and 7,500 queries, averaging only represented types. [Pool contrast](results/models/eligibility_review_check.csv) · [High-depth queries](results/cost_query_depth/contrasts.csv) |
| Supplement S1: donor-level recovery | Neither allocation approached the middle-visit monocyte benchmark. Centered 40-gene covariance had rank at most 5 versus 35 in pancreas. These endpoints do not establish allocation equivalence or an optimum. |

The Hao-8 query cap was a retrospective diagnostic, later specified before the six-type fits. With square-root-CP10k logistic regression, thinning rescued the 400 × 64 arm’s macro-F1 but not overall accuracy. At 204,800, capping discards 75% of the query molecules only for the 400 × 512 arm; the change in the gap is that arm’s loss, not an equal-query allocation effect.

In Kotliarov, 16/20 donors met the six-type/400-cell rule at ≥1,024 native UMIs versus 9/20 at ≥2,048. Relaxing only query eligibility in the frozen eight increased the common 1,024-UMI test panel from 5,741 to 10,555 cells: the logistic gap moved from +3.37 to +4.18 macro-F1 points, with accuracy still favoring 100 cells. [Inventory and query-only check](results/lower_threshold/contrasts.csv).

## Repository map

| Location | Contents |
| --- | --- |
| [paper](paper/manuscript.html) | Editable manuscript, typeset PDF and publication figures in vector PDF and high-resolution PNG |
| [data](data/DATA.md) | Shared analysis inputs, identifiers, raw-data ledger and count units |
| [analysis](analysis) | Study programs, shared donor allocations, original and nonlinear classifiers, summaries and paper rendering |
| [results/pilot](results/pilot) and [results/ordinary_pca](results/ordinary_pca) | Original healthy-donor results and the unwhitened sensitivity |
| [results/allocation](results/allocation) | Pancreas normalization and marker checks, T-cell grid and costs, disease and coexpression recovery |
| [results/controls](results/controls) | HVG selectors, query-depth controls, extended costs and paired vaccine responses |
| [results/models](results/models) | Archived classifier and robustness results, paired post-review query policies (`matched_*`), per-class cost effects, training coverage and saturation sensitivities (`cost_*`) |
| [results/replication](results/replication) | Six-class Hao and Kotliarov refits: all 16 draw files, arm scores and chance, paired donor contrasts, and changes under query capping |
| [results/review_metrics](results/review_metrics) | Confusion-derived absolute scores, donor and class contrasts, training and query support, and pancreas resampling overlap |
| [results/pipeline_sensitivity](results/pipeline_sensitivity), [results/ninth_donor](results/ninth_donor), [results/cost_query_depth](results/cost_query_depth) | Paired post-review refits for logistic preprocessing and C, nine-donor Kotliarov, and high-depth queries on the $100 designs |
| [results/class_weight_sensitivity](results/class_weight_sensitivity) | Retrospective paired logistic fits with balanced versus unweighted training loss in all three original T-cell panels |
| [results/blood_depth_controls](results/blood_depth_controls) | Alternatives to square-root normalization on the same Hao training cells, query cells and molecules |
| [results/replication_effects](results/replication_effects) | Fixed-prediction scoring with selected types omitted and donor-bootstrap comparisons between the two six-type cohorts |
| [results/lower_threshold](results/lower_threshold) | Kotliarov donor eligibility and query-only sensitivity to relaxing the observed-depth cutoff |
| [results/stratified_training](results/stratified_training) | Paired 100- and 400-cell training refits with exact donor and subtype counts, including a 400-versus-400 substitution at the same depth |
| [results/larger_budget](results/larger_budget) | Label-blind logistic and ordinary-PC kNN refits across five budgets (204,800–3,276,800 UMIs) in all three frozen T-cell panels |
| [supplement](supplement) | Earlier reports with working links into the canonical tables, plus the earlier figures |
| [provenance](provenance) | Source records, original archive digests, pilot replay, model and robustness protocols, review corrections and figure index |

## Run and verify

After installing the dependencies, all classifier fits run offline from the included matrices, including the supplemental donor and lower-threshold query inputs.

**Python version.** The pinned requirements need **Python 3.12**: `numpy==1.26.4`, `scipy==1.13.0`, `scikit-learn==1.4.2` and `numba==0.60.0` have no Python 3.13 builds, so `pip install -r requirements.txt` fails on newer interpreters. `python run.py verify` uses only the standard library and runs on Python 3.11 or later.

```shell
git clone https://github.com/XGenic/sequencing-allocation.git
cd sequencing-allocation
python run.py verify
python3.12 -m venv .venv
```

On Windows, create the environment with `py -3.12 -m venv .venv` instead. Activate it with `source .venv/bin/activate` on macOS or Linux, or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell. Then run the following commands from the repository root.

```shell
python -m pip install -r requirements.txt
python run.py audit
python run.py replay --workers 1
```

`audit` reconstructs scores from confusion counts, recalculates study summaries in temporary storage, and compares the tables with the versioned results. `replay` starts from a cold query cache and independently refits one draw of the pancreas pilot, both extended blood controls and the model-family study. Both commands preserve the checked-in outputs.

To refit every study, specify a new destination. It is seeded with the shared matrices, programs and the archived before-capping eligibility inventory (computed during raw-data extraction). Scores and figures are rebuilt there with the original experiment seeds, budgets and donor partitions.

```shell
python run.py reproduce --to ../sequencing-allocation-rerun --workers 2
```

The model-specific entry point resumes completed draws. To generate a fresh model draw without a full reproduction, write it to a separate directory.

```shell
python analysis/model_family.py --draw 1 --workers 1 --output .cache/model-replay
python run.py model-check --workers 2
python analysis/classifier_robustness.py --workers 2
python analysis/matched_queries.py
python analysis/cost_sensitivity.py
python run.py figures
python run.py paper
```

`classifier_robustness.py` runs the prespecified comparator, chance-baseline and query-depth check defined in the [robustness protocol](provenance/robustness_protocol.txt). It resumes completed draws, asserts that every archived logistic and kNN confusion is reproduced, and writes `results/models/robustness_*`.

The two post-review scripts reanalyze the archived draws; they do not refit classifiers or change the historical protocol. `matched_queries.py` compares common and arm-capped queries and flags contrasts where either arm fails. `cost_sensitivity.py` reconstructs class F1, inventories the eligible and sampled cells, and prices alternative saturation curves without assigning scores to untested cell counts. `run.py audit` recomputes these tables in isolation.

To refit the independent benchmark alone or reconstruct its tables without touching the archived results:

```shell
python analysis/replicate_tcells.py --workers 8 --output .cache/replication-refit
python analysis/replicate_tcells.py --summarize-only --draws-from results/replication --output .cache/replication-audit
```

The [replication protocol](provenance/replication_protocol.txt) defines the endpoint and donor criteria. Both studies use eight draws, eight donor holdouts, six equal training budgets, seven classifiers and six query policies. The draw files retain six-by-six confusion matrices and actual training class support.

The later review analyses are retrospective. `run.py reproduce` refits them, and `run.py audit` checks them from the archived confusions. To regenerate individual analyses in a working copy with the study inputs and baseline results available:

```shell
python analysis/review_metrics.py --output .cache/metric-review
python analysis/blood_pipeline_sensitivity.py --workers 2
python analysis/ninth_donor.py --output .cache/nine-donor-fit
python analysis/cost_query_depth.py --output .cache/high-query-fit
python analysis/class_weight_sensitivity.py --output .cache/class-weight-fit
python analysis/blood_depth_controls.py --workers 2 --output .cache/blood-depth-fit
python analysis/replication_effects.py --output .cache/replication-effects
python analysis/lower_threshold.py --output .cache/lower-threshold-fit
python analysis/stratified_training.py --workers 2 --output .cache/stratified-fit
python analysis/larger_budget.py --workers 2 --output .cache/larger-budget-fit
```

Use `python analysis/blood_pipeline_sensitivity.py --audit-only` to check the published fit without replacing it. `ninth_donor.py --summarize-only` and `cost_query_depth.py --summarize-only` reconstruct summary tables without fitting.

## Rebuild the inputs from the public datasets

From the activated environment, run the commands below to recreate the analysis inputs in a new directory. Fetching populates `data/raw/` with the nine source files (1.92 GB total) and verifies each against the ledger. Eight files come from the public archives. The ninth is the [exact ENA run-report snapshot](provenance/archive_records/ena_runs.tsv) used by the study. ENA can return the same run records in a different order, which changes the checksum. The ledger preserves the original query URL.

```shell
python run.py fetch-sources
python run.py verify --raw
python run.py rebuild-data --to ../sequencing-allocation-input-rebuild
```

`rebuild-data` reads those files and compares all six rebuilt matrices and their cell/gene tables with the included inputs. Choose a destination that does not yet exist. If you already have the nine files, set `ALLOCATION_RAW` to their directory and start with `verify --raw`. If you received the portable Git bundle, use `git clone sequencing-allocation.bundle sequencing-allocation` for the clone step above.

To rebuild the independent seventh matrix from the authors’ Figshare files, install base R (`Rscript`; extraction used 4.3.3, no Seurat required). In the Python environment run `python analysis/prepare_replication.py --output .cache/replication-rebuild`. It downloads and verifies the two source files, checks raw UMI totals for every annotated cell, and writes a new directory. The [ledger](data/replication/source_ledger.json) records digests for comparison. R is not needed to refit or audit the classifiers.

`python analysis/ninth_donor_prepare.py --output .cache/donor-279` extracts only the additional eligible donor from those same public source files, checking the frozen eight donors’ raw counts and metadata first. The [add-on ledger](data/ninth_donor/source_ledger.json) identifies its gene axis and checksums.

`python analysis/lower_threshold_prepare.py --output .cache/lower-threshold-inputs` rebuilds the [query-only expansion](data/lower_threshold/source_ledger.json) from the same source files. The 20-donor inventory includes mapped cells below 1,024 UMIs; the additional count matrix includes only non-frozen cells with at least 1,024 UMIs.

## Reading the results

Macro-F1 weights donors equally after averaging draws. One F1 point is 0.01. Training-prior chance is fold-specific: about 0.117 in the original eight-type analysis and 0.153–0.159 across the six-class cohort/arm means. Each arm must exceed its mean prior by at least 0.03 and beat its donor prior in seven of eight donors. A counted preference additionally requires a two-point mean gap and seven concordant donor signs. Pancreas budgets count raw reads. Blood budgets thin captured UMIs, not sequencing reads. Dollar estimates use a separate 10x read-pair calibration.

The original low-budget predictions, marker masking, rare-class coverage, differential-expression sensitivity tests and alternative cost assumptions are retained in the [allocation report](supplement/allocation_studies.html) and [control report](supplement/control_studies.html). The final model test used the fixed [model protocol](provenance/model_protocol.txt). The [review notes](provenance/review_notes.md) identify which earlier interpretations changed.

## License and citation

Code (`run.py`, `analysis/`) is released under the [MIT License](LICENSE). The manuscript, figures, result tables, protocols and documentation are released under [CC BY 4.0](LICENSE-DATA.md). The inputs under `data/` derive from third-party public datasets and keep their original terms. Citation metadata is in [`CITATION.cff`](CITATION.cff).
