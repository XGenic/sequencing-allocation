"""Retrospective label-blind larger-budget grid on the three frozen T-cell panels.

Keep all original candidate prefixes, donor orders, UMI ladders and queries. The
extension samples 58 unused cells per donor per draw independently of the old
RNG; no label enters the ordering. New allocations cap at 3,200 cells: compare
both supported arms at 3,276,800 UMIs, not a hypothetical 6,400-cell arm.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from itertools import combinations
from multiprocessing import get_all_start_methods, get_context
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits

from blood import TYPES
from classifier_robustness import DRAWS as HAO8_BRIDGE, MARGIN, MIN_DELTA, MIN_DONORS
from core import raw_ladder, row_sum, transform
from paths import ALLOCATION, DATA, RESULTS, ROOT
from reference_predictions import predict_pair
from replicate_tcells import with_source_rows
from replication_summary import COHORTS, DRAWS, LABELS, PAIR, allocations, metadata, paired_stats, unpack, vector

OUT = ROOT / 'results/larger_budget'
HAO8 = 'hao_eight'
PANELS = (HAO8, *COHORTS)
MODELS = ('logistic', 'knn_unwhitened')
BUDGETS = (204800, 409600, 819200, 1638400, 3276800)
DEPTHS = (512, 1024, 2048)
QUERIES = (1024, 2048)
CAP = 3200
GRID = [(b, d, b // d) for b in BUDGETS for d in DEPTHS if b // d <= CAP]
SPARSE_TYPES = ('CD4 TEM', 'CD8 TCM', 'Treg', 'MAIT')
METRICS = ('macro_f1', 'accuracy', 'sparse_macro_f1', 'other_macro_f1')
KEY = ['draw', 'donor', 'n', 'depth', 'query_umi', 'model']
GROUP = ['cohort', 'model', 'budget_umi', 'query_umi']
_WORK = None


def panel(cohort):
    if cohort == HAO8:
        m = pd.read_csv(DATA / 'blood_cells.csv', dtype={'donor': str}).rename(columns={'celltype.l2': 'cell_type'})
        labels = TYPES
    else:
        m, labels = metadata(cohort), LABELS
    assert m.cell.is_unique and m.umi.ge(2048).all() and m.index.is_monotonic_increasing
    assert m.donor.nunique() == 8 and set(m.cell_type) == set(labels)
    return m, labels


def expanded_orders(m, rep):
    """Use archived first cycle to recover its complete round-robin permutation."""
    groups = m.groupby('donor', sort=True).indices
    old, folds = allocations(m, rep)
    old = old.reshape(len(groups), 400)
    per_donor = (CAP + len(groups) - 2) // (len(groups) - 1)
    chosen = np.empty((len(groups), per_donor), dtype=np.int64)
    chosen[:, :400] = old
    for i, ids in enumerate(groups.values()):
        assert len(ids) >= per_donor
        unused = np.setdiff1d(ids, old[i], assume_unique=True)
        rng = np.random.default_rng([67081, 4, rep, i])
        chosen[i, 400:] = rng.choice(unused, per_donor - 400, replace=False)
    assert np.unique(chosen).size == chosen.size
    positions = np.arange(chosen.size).reshape(chosen.shape)
    orders = {}
    for i, (h, original) in enumerate(folds.items()):
        donors = original[:len(groups)-1] // 400
        assert set(donors) == set(range(len(groups))) - {i}
        order = positions[donors].T.ravel()[:CAP]
        np.testing.assert_array_equal(chosen.ravel()[order[:2800]], old[donors].T.ravel())
        np.testing.assert_array_equal(chosen.ravel()[order[:400]], old.ravel()[original])
        orders[h] = order
    return chosen.ravel(), orders


def prepare(cohort):
    m, labels = panel(cohort)
    x = sparse.load_npz(DATA / ('replication/counts.npz' if cohort == 'kotliarov_six' else 'blood_counts.npz'))
    source = m.index.to_numpy()
    totals = row_sum(x)
    assert sparse.isspmatrix_csr(x) and np.issubdtype(x.dtype, np.integer) and (x.data >= 0).all()
    np.testing.assert_array_equal(totals[source], m.umi)
    # Rebuild just the two archived query depths offline. Preserve the row keys
    # and order of the nonzero gene columns, including in the residual library.
    center = raw_ladder(x, totals, source, [1024], 1, 0, seed=67081)[1024]
    residual = x[source] - center
    assert (residual.data >= 0).all()
    np.testing.assert_array_equal(row_sum(residual), totals[source] - 1024)
    extra = raw_ladder(with_source_rows(residual, source, x.shape[0]), totals - 1024,
                       source, [1024], 12, 0, seed=63581)[1024]
    bank = {}
    groups = m.groupby('donor', sort=True).indices
    for q, matrix in ((1024, center), (2048, center + extra)):
        matrix.sort_indices()
        assert (row_sum(matrix) == q).all()
        norm = transform(matrix, row_sum(matrix), 'sqrt', 10000)
        for h, rows in groups.items():
            bank[q, h] = norm[rows].tocsc()
    y = pd.Categorical(m.cell_type, categories=labels).codes.astype(np.int64)
    return m, labels, x, totals, y, bank




def fit_draw(job):
    cohort, draw, folder = job
    m, labels, x, totals, y, bank = _WORK
    chosen, orders = expanded_orders(m, draw-1)
    groups = m.groupby('donor', sort=True).indices
    donors = m.donor.to_numpy()
    ladder = raw_ladder(x, totals, m.index.to_numpy()[chosen], DEPTHS, 3, draw-1, seed=67081)
    for d in DEPTHS:
        assert (row_sum(ladder[d]) == d).all()
    rows = []
    c = len(labels)
    for held, order in orders.items():
        truth = y[groups[held]]
        queries = {q: bank[q, held] for q in QUERIES}
        for b, d, n in GRID:
            ix = order[:n]
            ids = chosen[ix]
            assert len(np.unique(ids)) == n and not np.any(donors[ids] == held)
            counts = np.array([(donors[ids] == h).sum() for h in groups])
            assert counts.sum() == n and np.ptp(counts[counts > 0]) <= 1 and (counts > 0).sum() == 7
            yy = y[ids]
            train = ladder[d][ix]
            assert n*d == b and train.data.sum(dtype=np.int64) == b
            support = vector(np.bincount(yy, minlength=c))
            for q, method, yyhat in predict_pair(train, yy, queries):
                cm = np.bincount(truth*c + yyhat, minlength=c*c)
                rows.append((cohort, draw, held, n, d, b, q, method, support, vector(counts), vector(cm)))
    z = pd.DataFrame(rows, columns=['cohort', 'draw', 'donor', 'n', 'depth', 'budget_umi', 'query_umi', 'model',
                                   'train_class_support', 'train_donor_support', 'confusion'])
    path = folder / f'draw_{draw:02d}.csv.gz'
    z.to_csv(path, index=False, compression={'method': 'gzip', 'mtime': 0})
    return path


def fit_all(out, workers):
    global _WORK
    out.mkdir(exist_ok=True, parents=True)
    if any(out.iterdir()):
        raise FileExistsError(f'Cold fits require an empty --output directory: {out}')
    with threadpool_limits(1):
        for cohort in PANELS:
            folder = out / cohort
            folder.mkdir()
            _WORK = prepare(cohort)
            jobs = [(cohort, draw, folder) for draw in DRAWS]
            try:
                if workers == 1:
                    for job in jobs:
                        print(fit_draw(job), flush=True)
                else:
                    size = min(workers, len(jobs))
                    executor = (ProcessPoolExecutor(size, mp_context=get_context('fork'))
                                if 'fork' in get_all_start_methods() else ThreadPoolExecutor(size))
                    with executor as pool:
                        for path in pool.map(fit_draw, jobs):
                            print(path, flush=True)
            finally:
                _WORK = None


def check_archive(frame, cohort, draw):
    name = f'draw_{draw:02d}.csv.gz'
    def read(path):
        return pd.read_csv(path / name, dtype={'donor': str}).rename(columns={'depth_umi': 'depth'})
    def compare(old, current, source):
        old = old.set_index(KEY).sort_index()
        now = current.set_index(KEY).sort_index()
        assert now.index.is_unique and old.index.equals(now.index), source
        assert np.array_equal(old.confusion, now.confusion), (cohort, draw, source)
        return dict(cohort=cohort, draw=draw, source=source, matched_confusions=len(now))
    bridge = frame[frame.budget_umi.eq(BUDGETS[0]) & frame.n.isin((100, 400))]
    folder = HAO8_BRIDGE if cohort == HAO8 else ROOT / 'results/replication' / cohort
    old = read(folder)
    policy = 'query_condition' if cohort == HAO8 else 'policy'
    old = old[old.budget_umi.eq(BUDGETS[0]) & old[policy].isin(('fixed_1024', 'fixed_2048')) & old.model.isin(MODELS)]
    audit = [compare(old, bridge, 'two_model_bridge')]
    if cohort == HAO8:
        previous = frame[frame.model.eq('logistic') & frame.n.le(1600)]
        for source, path, qs in (('original_allocation', ALLOCATION/'blood_draws', (1024,)),
                                 ('fixed_query_grid', RESULTS/'query_draws', QUERIES)):
            old = read(path)
            if 'training_donors' in old:
                old = old[old.training_donors.eq(7)]
            old = old[old.depth.isin(DEPTHS) & old.query_umi.isin(qs) & old.budget_umi.isin(BUDGETS)].assign(model='logistic')
            audit.append(compare(old, previous[previous.query_umi.isin(qs)], source))
    return audit


def score_draw(frame, cohort, draw, m, labels):
    groups = m.groupby('donor', sort=True).indices
    design = pd.DataFrame(GRID, columns=['budget_umi', 'depth', 'n'])
    expected = pd.MultiIndex.from_product([groups, QUERIES, MODELS], names=['donor','query_umi','model']).to_frame(index=False)
    expected = expected.merge(design, how='cross').assign(draw=draw)
    assert len(frame) == len(expected) and len(frame.merge(expected, validate='one_to_one')) == len(expected)
    assert frame.cohort.eq(cohort).all() and frame.notna().all().all()
    y = pd.Categorical(m.cell_type, categories=labels).codes
    c = len(labels)
    cm = unpack(frame.confusion, c*c).reshape(-1, c, c)
    support, pred = cm.sum(2), cm.sum(1)
    train = unpack(frame.train_class_support, c)
    donor_n = unpack(frame.train_donor_support, len(groups))
    chosen, orders = expanded_orders(m, draw-1)
    donors = m.donor.to_numpy()
    for (held, n), rows in frame.groupby(['donor', 'n']).indices.items():
        ids = chosen[orders[held][:n]]
        assert len(np.unique(ids)) == n and not np.any(donors[ids] == held)
        assert (support[rows] == np.bincount(y[groups[held]], minlength=c)).all()
        assert (train[rows] == np.bincount(y[ids], minlength=c)).all()
        assert (donor_n[rows] == [(donors[ids] == h).sum() for h in groups]).all()
    assert (support > 0).all() and not ((pred > 0) & (train == 0)).any()
    tp = cm.diagonal(axis1=1, axis2=2)
    f1 = 2*tp / (support+pred)
    p, r = support/support.sum(1)[:, None], train/frame.n.to_numpy()[:, None]
    sparse_types = np.isin(labels, SPARSE_TYPES)
    return frame.assign(macro_f1=f1.mean(1), accuracy=tp.sum(1)/support.sum(1),
                        sparse_macro_f1=f1[:, sparse_types].mean(1), other_macro_f1=f1[:, ~sparse_types].mean(1),
                        chance_prior=(2*p*r/(p+r)).mean(1), chance_prior_accuracy=(p*r).sum(1))


def summarize(source, out):
    out.mkdir(parents=True, exist_ok=True)
    audit, frames = [], []
    for cohort in PANELS:
        m, labels = panel(cohort)
        for draw in DRAWS:
            z = pd.read_csv(source / cohort / f'draw_{draw:02d}.csv.gz', dtype={'donor': str})
            frames.append(score_draw(z, cohort, draw, m, labels))
            audit.extend(check_archive(z, cohort, draw))
    z = pd.concat(frames, ignore_index=True)
    levels = [*METRICS, 'chance_prior', 'chance_prior_accuracy']
    by_donor = z.groupby([*GROUP, 'depth', 'n', 'donor'], as_index=False)[levels].mean()
    by_donor['macro_above_prior'] = by_donor.macro_f1 - by_donor.chance_prior
    arms, contrasts, donors = [], [], []
    for group, block in z.groupby(GROUP):
        key = dict(zip(GROUP, group, strict=True))
        arm = by_donor
        for k, v in key.items():
            arm = arm[arm[k].eq(v)]
        functional = {}
        for (d, n), g in arm.groupby(['depth','n']):
            assert len(g) == 8
            means = g[[*levels, 'macro_above_prior']].mean().to_dict()
            count = int(g.macro_above_prior.gt(0).sum())
            functional[d] = means['macro_above_prior'] >= MARGIN and count >= MIN_DONORS
            arms.append(dict(**key, depth=d, n=n, **means, donors_above_prior=count, functional=functional[d]))
        for shallow, deep in combinations(sorted(functional), 2):
            b = key['budget_umi']
            design = dict(**key, shallow_depth=shallow, shallow_n=b//shallow, deep_depth=deep, deep_n=b//deep,
                          both_functional=functional[shallow] and functional[deep],
                          shallow_functional=functional[shallow], deep_functional=functional[deep])
            for metric in METRICS:
                paired = block.pivot(index=PAIR, columns='depth', values=metric)
                assert len(paired) == 64 and not paired.isna().any().any()
                a, bdeep = paired[shallow], paired[deep]
                delta = a - bdeep
                stats = paired_stats(delta)
                preference = 'not_applicable'
                if metric == 'macro_f1':
                    preference = 'neither'
                    if design['both_functional'] and stats['delta'] >= MIN_DELTA and stats['donors_positive'] >= MIN_DONORS:
                        preference = 'shallower'
                    if design['both_functional'] and stats['delta'] <= -MIN_DELTA and stats['donors_negative'] >= MIN_DONORS:
                        preference = 'deeper'
                contrasts.append(dict(**design, metric=metric, shallow_score=a.mean(), deep_score=bdeep.mean(), **stats,
                                      donors_tied=8-stats['donors_positive']-stats['donors_negative'], preference=preference))
                means = pd.concat({'shallow_score': a, 'deep_score': bdeep, 'delta': delta}, axis=1).groupby('donor').mean()
                donors.extend(dict(**design, metric=metric, donor=h, **row.to_dict()) for h, row in means.iterrows())
    designs = [dict(budget_umi=b, depth=d, n=b//d, available=b//d<=CAP) for b in BUDGETS for d in DEPTHS]
    for name, rows in [('design_grid', designs), ('archive_checks', audit), ('arms', arms), ('donor_arms', by_donor),
                       ('contrasts', contrasts), ('donor_contrasts', donors)]:
        pd.DataFrame(rows).to_csv(out / f'{name}.csv', index=False)
    print(f'Checked {len(z)} confusions and {sum(a["matched_confusions"] for a in audit)} archived reference rows.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=OUT)
    p.add_argument('--summarize-only', action='store_true')
    p.add_argument('--draws-from', type=Path, help='Read existing draw files here (summarize-only)')
    p.add_argument('--workers', type=int, default=2)
    args = p.parse_args()
    if args.workers < 1 or (args.draws_from and not args.summarize_only):
        p.error('--workers must be positive; --draws-from requires --summarize-only')
    if not args.summarize_only:
        fit_all(args.output, args.workers)
    summarize(args.draws_from or args.output, args.output)


if __name__ == '__main__':
    main()
