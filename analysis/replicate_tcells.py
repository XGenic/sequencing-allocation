"""Refit all seven archived rules within each six-label T-cell cohort. See provenance/replication_protocol.txt."""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import gzip
from multiprocessing import get_all_start_methods, get_context
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits

from blood import DS
from classifier_robustness import MODELS, fit, predict
from core import raw_ladder, row_sum, transform
from paths import DATA, ROOT
from replication_summary import (ARMS, BUDGETS, C, COHORTS, DRAWS, LABELS, allocations, chance, metadata,
                                 metrics, query_depths, summarize, vector)

OUT = ROOT / "results/replication"
# Read-only after initialization; fork shares this one cohort's data and query bank between draws.
_WORK = None


def with_source_rows(x, rows, size):
    """Insert empty CSR rows so raw_ladder keys the RNG by the original source index."""
    assert len(rows) == x.shape[0] and np.all(np.diff(rows) > 0)
    ptr = np.zeros(size + 1, dtype=x.indptr.dtype)
    ptr[1 + rows] = np.diff(x.indptr)
    np.cumsum(ptr, out=ptr)
    return sparse.csr_matrix((x.data, x.indices, ptr), shape=(size, x.shape[1]), copy=False)


def query_bank(x, totals, rows, groups):
    size = x.shape[0]
    center = raw_ladder(x, totals, rows, [1024], 1, 0, seed=67081)[1024]
    # Keep exactly the old 1,024 library, and add an independent sample WITHOUT replacement
    # from the molecules not in it. The smaller depths now all descend from that same center.
    remain = x[rows] - center
    assert (remain.data >= 0).all() and np.array_equal(row_sum(remain), totals[rows] - 1024)
    extra = raw_ladder(with_source_rows(remain, rows, size), totals - 1024, rows, [1024], 12, 0, seed=63581)[1024]
    ladder = raw_ladder(with_source_rows(center, rows, size), np.full(size, 1024), rows,
                        [d for d in DS if d < 1024], 11, 0, seed=63581)
    ladder.update({1024: center, 2048: center + extra})
    bank = {}
    previous = None
    for d in DS:
        z = ladder[d]
        z.sort_indices()
        total = row_sum(z)
        assert np.all(total == d) and (previous is None or (previous > z).nnz == 0)
        normalized = transform(z, total, "sqrt", 10000)
        for donor, ix in groups.items():
            bank[d, donor] = normalized[ix].tocsc()
        previous = z
    return bank


def prepare(cohort):
    m = metadata(cohort)
    path = DATA / ("blood_counts.npz" if cohort == COHORTS[0] else "replication/counts.npz")
    x = sparse.load_npz(path)
    rows = m.index.to_numpy()
    assert sparse.isspmatrix_csr(x) and np.issubdtype(x.dtype, np.integer) and (x.data >= 0).all()
    if cohort == COHORTS[1]:
        assert x.shape[0] == len(m)
    totals = row_sum(x)
    assert np.array_equal(totals[rows], m.umi)
    y = pd.Categorical(m.cell_type, categories=LABELS).codes.astype(np.int64)
    groups = m.groupby("donor", sort=True).indices
    bank = query_bank(x, totals, rows, groups)
    return m, x, totals, y, bank


def fit_draw(job):
    cohort, draw, folder = job
    m, x, totals, y, bank = _WORK
    chosen, folds = allocations(m, draw - 1)
    source = m.index.to_numpy()[chosen]
    ladder = raw_ladder(x, totals, source, DS, 3, draw - 1, seed=67081)
    groups = m.groupby("donor", sort=True).indices
    donors = m.donor.to_numpy()
    records = []
    for donor, order in folds.items():
        truth = y[groups[donor]]
        support = np.bincount(truth, minlength=C)
        for n in ARMS:
            ix = order[:n]
            ids = chosen[ix]
            train_donors = donors[ids]
            assert len(np.unique(ids)) == n and not (train_donors == donor).any()
            labels = y[ids]
            counts = np.bincount(labels, minlength=C)
            per_donor = np.array([(train_donors == g).sum() for g in groups])
            other = np.delete(per_donor, list(groups).index(donor))
            assert other.max() - other.min() <= 1
            base = dict(cohort=cohort, draw=draw, donor=donor, n=n, test_cells=len(truth),
                        train_class_support=vector(counts), train_donor_support=vector(per_donor))
            base["chance_prior"], base["chance_uniform"] = chance(support, counts)
            for budget in BUDGETS:
                depth = budget // n
                z = ladder[depth][ix]
                assert np.all(row_sum(z) == depth)
                # The archived rules have two unused trailing vote columns for Treg/MAIT.
                # They get no votes; the CV-only tuning metric drops unsupported labels.
                # Metrics/chance below have *six* classes and never use archived eight-class scoring.
                state = fit(z, labels, train_donors)
                policy_depths = query_depths(n, budget)
                for q in sorted(set(policy_depths.values())):
                    predictions = predict(state, bank[q, donor])
                    for model in MODELS:
                        pred = predictions[model]
                        assert pred.min() >= 0 and pred.max() < C
                        cm = np.bincount(truth * C + pred, minlength=C * C).reshape(C, C)
                        f1, ba = metrics(cm)
                        predicted = cm.sum(0)
                        record = dict(**base, depth=depth, budget_umi=budget, query_umi=q, model=model,
                                      confusion=vector(cm.ravel()), macro_f1=f1, balanced_accuracy=ba,
                                      top_class_share=predicted.max()/len(truth), predicted_classes=(predicted > 0).sum(),
                                      chosen_k=state["k_cv"] if model == "knn_cv" else np.nan)
                        records.extend(dict(**record, policy=p) for p, qp in policy_depths.items() if qp == q)
    path = folder / f"draw_{draw:02d}.csv.gz"
    temp = path.with_suffix(".part")
    # Suppress time and original filename in the gzip header for replayable bytes.
    with temp.open("xb") as f, gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0) as gz:
        pd.DataFrame(records).to_csv(gz, index=False)
    temp.rename(path)
    return path


def run(output, workers):
    global _WORK
    output.mkdir(exist_ok=True, parents=True)
    if any(output.iterdir()):
        raise FileExistsError(f"Cold runs require an empty output directory: {output}. Choose another --output.")
    with threadpool_limits(limits=1):
        for cohort in COHORTS:
            folder = output / cohort
            folder.mkdir()
            _WORK = prepare(cohort)
            jobs = [(cohort, draw, folder) for draw in DRAWS]
            try:
                if workers == 1:
                    for job in jobs:
                        print(fit_draw(job), flush=True)
                else:
                    # Share the prepared bank; on platforms without fork, do not pickle it per draw.
                    limit = min(workers, len(jobs))
                    executor = (ProcessPoolExecutor(limit, mp_context=get_context("fork"))
                                if "fork" in get_all_start_methods() else ThreadPoolExecutor(limit))
                    with executor as pool:
                        for path in pool.map(fit_draw, jobs):
                            print(path, flush=True)
            finally:
                _WORK = None
    summarize(output, output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=4, help="Concurrent draws, with one numerical thread per process")
    p.add_argument("--output", type=Path, default=OUT, help="Empty destination for a cold refit; table destination for an audit")
    p.add_argument("--summarize-only", action="store_true", help="Validate every draw and regenerate summary tables without fitting")
    p.add_argument("--draws-from", type=Path, help="Read previously fitted draws here rather than --output (summarize only)")
    args = p.parse_args()
    if args.workers < 1 or (args.draws_from is not None and not args.summarize_only):
        p.error("--workers must be positive and --draws-from requires --summarize-only")
    if args.summarize_only:
        summarize(args.draws_from or args.output, args.output)
    else:
        run(args.output, args.workers)


if __name__ == "__main__":
    main()
