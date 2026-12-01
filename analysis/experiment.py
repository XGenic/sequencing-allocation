"""Run the matched-read healthy-pancreas experiment.

python experiment.py                       # use the cohort included in the bundle
python experiment.py --rebuild              # recreate the cohort from public archives
python experiment.py --help
"""

import argparse
import hashlib
import json
import platform
import shutil
import time
import urllib.request
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits


HERE = Path(__file__).resolve().parents[1]
ACCESSION = "E-MTAB-5061"
MATRIX_FILE = "pancreas_refseq_rpkms_counts_3514sc.txt"
SDRF_FILE = "E-MTAB-5061.sdrf.txt"
RUN_FILE = "ena_runs.tsv"
FTP = "https://ftp.ebi.ac.uk/biostudies/fire/E-MTAB-/061/E-MTAB-5061/Files/"
ENA = (
    "https://www.ebi.ac.uk/ena/portal/api/filereport?accession=PRJEB15401"
    "&result=read_run&fields=run_accession,experiment_accession,sample_accession,"
    "sample_alias,experiment_alias,library_layout,read_count,base_count&format=tsv&limit=0"
)
SOURCES = {MATRIX_FILE: FTP + MATRIX_FILE, SDRF_FILE: FTP + SDRF_FILE, RUN_FILE: ENA}
ARCHIVE_SIZES = {MATRIX_FILE: 722957491, SDRF_FILE: 2665069}
CELL_TYPES = ("acinar", "alpha", "beta", "delta", "ductal", "gamma")
DONORS = ("H1", "H2", "H3", "H4", "H5", "H6")
SHALLOW_DEPTHS = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 12500)
TEST_DEPTHS = (1000, 10000, 50000)
PRIMARY_TEST_DEPTH = 10000
SHALLOW_PER_DONOR = 60
DEEP_PER_DONOR = 15
DEPTH_RATIO = SHALLOW_PER_DONOR // DEEP_PER_DONOR
N_FEATURES = 1000
N_COMPONENTS = 20
MEAN_LOSS_PENALTY = 0.01
MASTER_SEED = 20261127
N_REPEATS = 20


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch_source(path, url):
    expected_size = ARCHIVE_SIZES.get(path.name)
    if path.is_file() and (expected_size is None or path.stat().st_size == expected_size):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    print(f"Downloading {path.name}", flush=True)
    with urllib.request.urlopen(url, timeout=180) as source, temporary.open("wb") as target:
        shutil.copyfileobj(source, target, length=1024 * 1024)
    if expected_size is not None and temporary.stat().st_size != expected_size:
        raise ValueError(f"Incomplete source file: {path.name}")
    temporary.replace(path)


def build_cohort(source_dir, cohort_dir):
    for name, url in SOURCES.items():
        fetch_source(source_dir / name, url)
    sdrf = pd.read_csv(source_dir / SDRF_FILE, sep="\t")
    runs = pd.read_csv(source_dir / RUN_FILE, sep="\t")
    data = sdrf.merge(runs, left_on="Comment[ENA_RUN]", right_on="run_accession",
                      validate="one_to_one")
    assert len(data) == len(sdrf) == len(runs) == 3514
    assert data["Source Name"].is_unique and data["library_layout"].eq("SINGLE").all()
    assert data["sample_alias"].eq(ACCESSION + ":" + data["Source Name"]).all()
    data = data.rename(columns={"Source Name": "cell", "Characteristics [individual]": "donor",
                                "Characteristics [inferred cell type]": "cell_type",
                                "read_count": "raw_reads"})
    healthy = data["Characteristics [disease]"].eq("normal")
    quality = data["Characteristics [single cell quality]"].eq("OK")
    data["cell_type"] = data["cell_type"].str.removesuffix(" cell")
    selected = data.loc[healthy & quality & data["cell_type"].isin(CELL_TYPES),
                        ["cell", "donor", "cell_type", "run_accession", "raw_reads"]]
    selected = selected.sort_values("cell").reset_index(drop=True)
    assert set(selected.donor) == set(DONORS)
    max_depth = max(max(SHALLOW_DEPTHS) * DEPTH_RATIO, max(TEST_DEPTHS))
    assert selected.raw_reads.min() >= max_depth
    assert pd.crosstab(selected.donor, selected.cell_type).min().min() > 0

    # The first half of the deposited matrix holds RPKM. Only the second half
    # contains integer reads. Keep the original order until the metadata join.
    genes = {}
    controls = np.zeros(len(selected), dtype=np.int64)
    control_names = []
    source_rows = 0
    with (source_dir / MATRIX_FILE).open("rb") as stream:
        header = stream.readline().decode("ascii").rstrip().split("\t")
        assert header[0] == "#samples"
        sample_ids = pd.Index(header[1:])
        assert sample_ids.is_unique and set(sample_ids) == set(data.cell)
        count_columns = 2 + len(sample_ids) + sample_ids.get_indexer(selected.cell)
        assert count_columns.min() >= 2 + len(sample_ids)
        for line in stream:
            fields = line.rstrip(b"\r\n").split(b"\t")
            if len(fields) != 2 + 2 * len(sample_ids):
                raise ValueError(f"Unexpected number of entries on source row {source_rows + 1}")
            symbol = fields[0].decode("utf-8")
            refseq = fields[1].decode("utf-8")
            counts = np.fromiter((int(fields[i]) for i in count_columns),
                                 dtype=np.int32, count=len(selected))
            assert counts.min() >= 0
            if (symbol.startswith("ERCC-") or refseq.startswith("ERCC-")
                    or symbol.lower() == "egfp" or refseq.lower() == "egfp"):
                control_names.append((symbol, refseq))
                controls += counts
            elif symbol in genes:
                genes[symbol] += counts
            else:
                genes[symbol] = counts
            source_rows += 1
    assert len(control_names) == 93, control_names[-4:]
    counts = sparse.csr_matrix(np.stack(list(genes.values()), axis=1))
    selected["endogenous_reads"] = np.asarray(counts.sum(axis=1)).ravel()
    selected["control_reads"] = controls
    selected["other_reads"] = selected.raw_reads - selected.endogenous_reads - controls
    assert selected.other_reads.min() >= 0 and selected.endogenous_reads.min() > 0
    cohort_dir.mkdir(parents=True, exist_ok=True)
    sparse.save_npz(cohort_dir / "counts.npz", counts)
    selected.to_csv(cohort_dir / "cells.csv", index=False)
    pd.Series(list(genes), name="gene").to_csv(cohort_dir / "genes.csv", index=False)
    manifest = {
        "accession": ACCESSION, "sequencing_archive": "PRJEB15401",
        "sources": {name: {"url": url, "bytes": (source_dir / name).stat().st_size,
                           "sha256": digest(source_dir / name)} for name, url in SOURCES.items()},
        "source_cells": len(data), "healthy_wells": int(healthy.sum()),
        "healthy_qc_pass": int((healthy & quality).sum()), "included_cells": len(selected),
        "source_rows": source_rows, "excluded_control_rows": len(control_names),
        "endogenous_symbols": counts.shape[1], "nonzero_counts": counts.nnz,
        "cohort_sha256": {name: digest(cohort_dir / name)
                          for name in ("counts.npz", "cells.csv", "genes.csv")},
    }
    (cohort_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Prepared {len(selected)} cells, {counts.shape[1]} genes", flush=True)


def read_ladder(counts, raw_reads, cells, depths, stream_id, repeat):
    """Uniform nested thinning of all raw reads, with a final non-feature category."""
    n_genes = counts.shape[1]
    levels = sorted(set(depths), reverse=True)
    row_data = {d: [] for d in levels}
    col_indices = {d: [] for d in levels}
    indptr = {d: [0] for d in levels}
    for cell in cells:
        start, end = counts.indptr[cell:cell + 2]
        values = counts.data[start:end].astype(np.int64)
        residual = int(raw_reads[cell] - values.sum())
        assert residual >= 0 and levels[0] <= raw_reads[cell]
        colors = np.append(values, residual)
        columns = np.append(counts.indices[start:end], np.int32(n_genes))
        rng = np.random.default_rng([MASTER_SEED, stream_id, repeat, int(cell)])
        for depth in levels:
            drawn = rng.multivariate_hypergeometric(colors, depth)
            assert drawn.sum() == depth
            nonzero = drawn > 0
            colors = drawn[nonzero]
            columns = columns[nonzero]
            # The residual column can consume budget but cannot become a predictor.
            endo = len(columns) - int(columns[-1] == n_genes)
            row_data[depth].append(colors[:endo].astype(np.int32))
            col_indices[depth].append(columns[:endo])
            indptr[depth].append(indptr[depth][-1] + endo)
    result = {}
    for depth in levels:
        matrix = sparse.csr_matrix((np.concatenate(row_data[depth]),
                                    np.concatenate(col_indices[depth]), indptr[depth]),
                                   shape=(len(cells), n_genes))
        totals = np.asarray(matrix.sum(axis=1)).ravel()
        assert np.all(totals <= depth)
        normalized = matrix.astype(np.float32)
        scale = (10000.0 / np.maximum(totals, 1)).astype(np.float32)
        normalized.data *= np.repeat(scale, np.diff(normalized.indptr))
        np.log1p(normalized.data, out=normalized.data)
        result[depth] = (normalized, totals)
    return result


def fit_model(train, labels, whiten=True):
    # Every moment, feature ranking, PCA axis, class weight, and coefficient
    # below sees only this arm's thinned cells from the five training donors.
    sums = np.asarray(train.sum(axis=0, dtype=np.float64)).ravel()
    sums_squared = np.asarray(train.power(2).sum(axis=0, dtype=np.float64)).ravel()
    variance = np.maximum(0, sums_squared / len(labels) - (sums / len(labels)) ** 2)
    ranking = np.argsort(-variance, kind="stable")
    features = np.sort(ranking[:min(N_FEATURES, np.count_nonzero(variance))])
    x = train[:, features].toarray().astype(np.float64)
    pca = PCA(n_components=N_COMPONENTS, whiten=whiten, svd_solver="randomized",
              iterated_power=5, random_state=2301)
    pca.fit(x)
    assert pca.explained_variance_[-1] > 0
    # sklearn's C multiplies the sum of losses. Fix the L2 penalty on MEAN loss.
    model = LogisticRegression(C=1 / (MEAN_LOSS_PENALTY * len(labels)),
                               class_weight="balanced", solver="lbfgs",
                               max_iter=1000, tol=1e-6)
    # Apply the same projection procedure to training and held-out cells.
    model.fit(pca.transform(x), labels)
    return features, pca, model


def evaluate(truth, prediction):
    n_types = len(CELL_TYPES)
    confusion = np.bincount(truth * n_types + prediction,
                            minlength=n_types ** 2).reshape(n_types, n_types)
    true_positive = confusion.diagonal()
    support = confusion.sum(axis=1)
    predicted = confusion.sum(axis=0)
    assert support.min() > 0 and support.sum() == len(truth)
    recall = true_positive / support
    f1 = 2 * true_positive / (support + predicted)
    metrics = dict(macro_f1=float(f1.mean()), balanced_accuracy=float(recall.mean()),
                   accuracy=float(true_positive.sum() / len(truth)))
    per_type = [dict(cell_type=cell_type, support=int(support[i]), predicted=int(predicted[i]),
                     true_positive=int(true_positive[i]), f1=float(f1[i]), recall=float(recall[i]))
                for i, cell_type in enumerate(CELL_TYPES)]
    return metrics, per_type


def run_experiment(cohort_dir, results_dir, repeats, whiten=True):
    results_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((cohort_dir / "manifest.json").read_text(encoding="utf-8"))
    for name, expected in manifest["cohort_sha256"].items():
        assert digest(cohort_dir / name) == expected, f"Cohort checksum mismatch for {name}"
    meta = pd.read_csv(cohort_dir / "cells.csv")
    counts = sparse.load_npz(cohort_dir / "counts.npz")
    assert counts.shape == (len(meta), manifest["endogenous_symbols"])
    assert np.array_equal(np.asarray(counts.sum(axis=1)).ravel(), meta.endogenous_reads)
    donor_ids = meta.donor.to_numpy()
    raw_reads = meta.raw_reads.to_numpy()
    y = pd.Categorical(meta.cell_type, categories=CELL_TYPES).codes.astype(np.int64)
    assert y.min() >= 0
    donor_cells = {donor: np.flatnonzero(donor_ids == donor) for donor in DONORS}
    # These query profiles are fixed across arms, budgets and training repeats.
    query = read_ladder(counts, raw_reads, np.arange(len(meta)), TEST_DEPTHS, 1, 0)
    query_by_donor = {donor: {d: query[d][0][indices] for d in TEST_DEPTHS}
                      for donor, indices in donor_cells.items()}
    del query
    rows, class_rows = [], []
    ladder_depths = set(SHALLOW_DEPTHS) | {d * DEPTH_RATIO for d in SHALLOW_DEPTHS}
    start_time = time.monotonic()
    for repeat in range(repeats):
        rng = np.random.default_rng([MASTER_SEED, 2, repeat])
        # Fewer/deeper uses the first 15 of exactly the same 60 shuffled cells
        # per donor, with no use of cell type in either draw.
        chosen = np.concatenate([rng.choice(donor_cells[donor], size=SHALLOW_PER_DONOR,
                                            replace=False) for donor in DONORS])
        assert len(np.unique(chosen)) == len(chosen)
        rank_in_donor = np.tile(np.arange(SHALLOW_PER_DONOR), len(DONORS))
        training = read_ladder(counts, raw_reads, chosen, ladder_depths, 3, repeat)
        for donor, test_indices in donor_cells.items():
            keep_donor = donor_ids[chosen] != donor
            for arm, per_donor, multiplier in (("shallow", SHALLOW_PER_DONOR, 1),
                                               ("deep", DEEP_PER_DONOR, DEPTH_RATIO)):
                in_train = np.flatnonzero(keep_donor & (rank_in_donor < per_donor))
                train_indices = chosen[in_train]
                assert not np.intersect1d(train_indices, test_indices).size
                assert len(train_indices) == (len(DONORS) - 1) * per_donor
                assert set(donor_ids[train_indices]) == set(DONORS) - {donor}
                labels = y[train_indices]
                for shallow_depth in SHALLOW_DEPTHS:
                    depth = shallow_depth * multiplier
                    budget = (len(DONORS) - 1) * SHALLOW_PER_DONOR * shallow_depth
                    assert len(labels) * depth == budget
                    mat, mapped = training[depth]
                    features, pca, model = fit_model(mat[in_train], labels, whiten)
                    for test_depth, test_matrix in query_by_donor[donor].items():
                        xt = test_matrix[:, features].toarray().astype(np.float64)
                        pred = model.predict(pca.transform(xt))
                        metrics, per_type = evaluate(y[test_indices], pred)
                        key = dict(repeat=repeat + 1, heldout=donor, arm=arm,
                                   training_read_budget=budget, test_reads_per_cell=test_depth)
                        rows.append(dict(**key, train_cells=len(labels), train_reads_per_cell=depth,
                                         train_endogenous_reads=int(mapped[in_train].sum()),
                                         train_types=len(model.classes_), test_cells=len(pred),
                                         selected_genes=len(features), pcs=pca.n_components_, **metrics))
                        class_rows.extend(dict(**key, **item) for item in per_type)
        print(f"Repeat {repeat + 1}/{repeats} completed in "
              f"{time.monotonic() - start_time:.1f}s cumulative", flush=True)
    scores = pd.DataFrame(rows)
    scores.to_csv(results_dir / "fold_scores.csv", index=False)
    pd.DataFrame(class_rows).to_csv(results_dir / "cell_type_scores.csv.gz", index=False)
    pd.crosstab(meta.donor, meta.cell_type).to_csv(results_dir / "cohort_by_donor.csv")
    summarize(scores, results_dir)
    versions = dict(python=platform.python_version(), numpy=np.__version__,
                    scipy=scipy.__version__, pandas=pd.__version__, sklearn=sklearn.__version__)
    (results_dir / "run.json").write_text(json.dumps(dict(
        versions=versions, seed=MASTER_SEED, repeats=repeats, fitted_models=len(scores)//len(TEST_DEPTHS),
        raw_training_depths_per_shallow_cell=SHALLOW_DEPTHS, test_depths=TEST_DEPTHS,
        primary_test_depth=PRIMARY_TEST_DEPTH, shallow_train_cells=5*SHALLOW_PER_DONOR,
        deep_train_cells=5*DEEP_PER_DONOR, components=N_COMPONENTS, max_features=N_FEATURES,
        pca_whitening=whiten, mean_loss_l2_penalty=MEAN_LOSS_PENALTY), indent=2), encoding="utf-8")


def summarize(scores, results_dir):
    design = ["test_reads_per_cell", "training_read_budget"]
    paired = scores.pivot(index=design + ["heldout", "repeat"], columns="arm",
                          values="macro_f1").reset_index()
    assert not paired[["shallow", "deep"]].isna().any().any()
    paired["delta"] = paired.shallow - paired.deep
    by_donor = paired.groupby(design + ["heldout"])[["shallow", "deep", "delta"]].mean()
    by_donor.to_csv(results_dir / "donor_means.csv")
    statistics = []
    for (test_depth, budget), frame in paired.groupby(design, sort=True):
        deltas = frame.groupby("heldout").delta.mean()
        omitted = (deltas.sum() - deltas) / (len(deltas) - 1)
        # Repeat-level variability is Monte Carlo noise conditional on this cohort.
        repeat_delta = frame.groupby("repeat").delta.mean()
        statistics.append(dict(
            test_reads_per_cell=test_depth, training_read_budget=budget,
            shallow_reads_per_cell=budget // (5 * SHALLOW_PER_DONOR),
            deep_reads_per_cell=budget // (5 * DEEP_PER_DONOR),
            shallow_macro_f1=frame.shallow.mean(), deep_macro_f1=frame.deep.mean(),
            delta_shallow_minus_deep=deltas.mean(), donors_favoring_shallow=int((deltas>0).sum()),
            donors_favoring_deep=int((deltas<0).sum()), donor_delta_min=deltas.min(),
            donor_delta_max=deltas.max(), omit_one_mean_delta_min=omitted.min(),
            omit_one_mean_delta_max=omitted.max(), paired_delta_mcse=repeat_delta.sem()))
    pd.DataFrame(statistics).to_csv(results_dir / "budget_summary.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort-dir", type=Path, default=HERE / "data/pancreas")
    parser.add_argument("--source-dir", type=Path, default=HERE / "data/raw")
    parser.add_argument("--results-dir", type=Path,
                        help="default: results/pilot or results/ordinary_pca")
    parser.add_argument("--rebuild", action="store_true",
                        help="download source files if needed and rebuild cohort")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--repeats", type=int, default=N_REPEATS)
    parser.add_argument("--unwhitened", action="store_true",
                        help="keep ordinary PC score variances for the sensitivity analysis")
    args = parser.parse_args()
    if args.rebuild or not (args.cohort_dir / "manifest.json").exists():
        build_cohort(args.source_dir, args.cohort_dir)
    if not args.prepare_only:
        assert args.repeats >= 1
        warnings.filterwarnings("error", category=ConvergenceWarning)
        result_dir = args.results_dir or HERE / "results" / ("ordinary_pca" if args.unwhitened else "pilot")
        with threadpool_limits(limits=1):
            run_experiment(args.cohort_dir, result_dir, args.repeats,
                           whiten=not args.unwhitened)


if __name__ == "__main__":
    main()
