"""Retrospective donor- and type-margin controls at 204,800 training molecules.

Training manifests store zero-based row numbers in the frozen source count matrix,
IN FIT ORDER. No cache is needed. In each donor×type stratum all controlled arms
use prefixes of one order, favoring overlap with the archived label-blind sample.
The fixed-sparse design does not fix the counts of the four other classes.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from multiprocessing import get_all_start_methods, get_context
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linprog
from threadpoolctl import threadpool_limits

from blood import TYPES
from classifier_robustness import DRAWS as ARCHIVE8, MARGIN, MIN_DONORS
from core import raw_ladder, row_sum, transform
from paths import DATA, ROOT
from reference_predictions import predict_pair
from replicate_tcells import with_source_rows
from replication_summary import COHORTS, DRAWS, LABELS, allocations, metadata, vector

OUT = ROOT / 'results/stratified_training'
PANELS = ('hao_eight', *COHORTS)
SPARSE = ('CD4 TEM', 'CD8 TCM', 'Treg', 'MAIT')
MODELS = ('logistic', 'knn_unwhitened')
Q = (1024, 2048)
BUDGET = 204800
SIZES = {'blind100': 100, 'blind400': 400, 'quota100': 100, 'locked400': 400, 'scaled400': 400}
COMPARISONS = [('blind400', 'blind100'), ('locked400', 'quota100'), ('scaled400', 'quota100'), ('scaled400', 'locked400')]
GROUP = ['cohort', 'model', 'query_umi']
WORK = None


def panel_metadata(panel):
    if panel == 'hao_eight':
        m = pd.read_csv(DATA/'blood_cells.csv', dtype={'donor': str}).rename(columns={'celltype.l2': 'cell_type'})
        labels = TYPES
    else:
        m, labels = metadata(panel), LABELS
    assert m.cell.is_unique and m.index.is_unique and m.umi.ge(2048).all()
    assert m.donor.nunique() == 8 and m.groupby('donor').cell_type.nunique().eq(len(labels)).all()
    return m, labels


def prepare(panel):
    m, labels = panel_metadata(panel)
    x = sparse.load_npz(DATA/('replication/counts.npz' if panel == 'kotliarov_six' else 'blood_counts.npz'))
    totals, rows = row_sum(x), m.index.to_numpy()
    assert np.array_equal(totals[rows], m.umi) and sparse.isspmatrix_csr(x)
    # Exactly the archived center plus 1024 draws without replacement from its remainder.
    center = raw_ladder(x, totals, rows, [1024], 1, 0, seed=67081)[1024]
    remain = x[rows] - center
    assert (remain.data >= 0).all() and np.array_equal(row_sum(remain), totals[rows] - 1024)
    extra = raw_ladder(with_source_rows(remain, rows, len(totals)), totals - 1024, rows, [1024], 12, 0, seed=63581)[1024]
    bank = {}
    for q, counts in [(1024, center), (2048, center + extra)]:
        counts.sort_indices()
        assert np.all(row_sum(counts) == q) and (counts < center).nnz == 0
        norm = transform(counts, row_sum(counts), 'sqrt', 10000)
        for held, ids in m.groupby('donor').indices.items():
            bank[q, held] = norm[ids].tocsc()
    return m, labels, x, totals, bank


def quotas(labels):
    rare = np.isin(labels, SPARSE)
    assert (~rare).sum() == 4
    base = np.where(rare, 10, (100 - 10*rare.sum())//4)
    return {'quota100': base, 'locked400': np.where(rare, 10, base + 75), 'scaled400': 4*base}


def transport(cap, donor_n, type_n, lower, tie, prefer=None):
    """Integral min-cost transportation with parallel linear-cost arcs per stratum.

    Among feasible tables extending lower, first maximize shared prefixes with
    prefer (if supplied), then minimize L1 distance to the independent-margin
    table donor_n × type_n / n. Arc order is seeded; costs are integral. No query input.
    """
    d, k = cap.shape
    n = donor_n.sum()
    assert n == type_n.sum() and (lower <= cap).all()
    target_num = np.outer(donor_n, type_n)
    arcs, costs, upper = [], [], []
    for i, j in zip(*np.unravel_index(np.argsort(tie, axis=None), cap.shape)):
        lo, hi, t = lower[i, j], cap[i, j], target_num[i, j]
        if lo == hi:
            continue
        shared = 0 if prefer is None else prefer[i, j]
        breaks = sorted({lo, hi, *[v for v in (t//n, (t+n-1)//n, shared) if lo < v < hi]})
        for a, b in zip(breaks, breaks[1:]):
            arcs.append((i, j))
            # Scale by n to compute exact integer slopes, including the fractional-target kink.
            # Difference between any two feasible L1 totals is at most 2*n before scaling.
            cost, remainder = divmod(abs(n*b - t) - abs(n*a - t), b-a)
            assert remainder == 0
            costs.append(cost - n*(2*n + 1)*(b <= shared))
            upper.append((0, b - a))
    ii, jj = np.asarray(arcs).T
    eq = np.zeros((d+k, len(arcs)))
    eq[ii, np.arange(len(arcs))] = eq[d+jj, np.arange(len(arcs))] = 1
    rhs = np.r_[donor_n-lower.sum(1), type_n-lower.sum(0)]
    result = linprog(costs, A_eq=eq[:-1], b_eq=rhs[:-1], bounds=upper, method='highs-ds')
    if not result.success:
        raise RuntimeError(f'Transport solve failed: donor {donor_n}, type {type_n}: {result.message}')
    inc = np.rint(result.x).astype(int)
    assert np.max(np.abs(inc-result.x)) < 1e-6
    table = lower.copy()
    np.add.at(table, (ii, jj), inc)
    assert np.array_equal(table.sum(1), donor_n) and np.array_equal(table.sum(0), type_n)
    assert (lower <= table).all() and (table <= cap).all()
    return table


def designs(m, labels, draw):
    groups = m.groupby('donor', sort=True).indices
    dc = pd.Categorical(m.donor, categories=list(groups)).codes
    yc = pd.Categorical(m.cell_type, categories=labels).codes
    quotas_by_arm = quotas(labels)
    chosen, orders = allocations(m, draw-1)
    # Candidate order from the original draw is uniform within donor. Append the
    # independently shuffled remainder so capacity always covers the entire pool.
    rng = np.random.default_rng([20261201, 1, draw])
    rank = np.empty(len(m), dtype=int)
    for i, ids in enumerate(groups.values()):
        primary = chosen[dc[chosen] == i]
        seq = np.r_[primary, rng.permutation(np.setdiff1d(ids, primary))]
        rank[seq] = np.arange(len(seq))
    out = {}
    for h, (held, order) in enumerate(orders.items()):
        blind = chosen[order]
        arms = {'blind100': blind[:100], 'blind400': blind}
        # The held-out donor contributes neither cells nor capacities.
        strata = {(i, j): np.array([], dtype=int) if i == h else
                  ids[yc[ids] == j][np.argsort(rank[ids[yc[ids] == j]])]
                  for i, ids in enumerate(groups.values()) for j in range(len(labels))}
        cap = np.array([[len(strata[i, j]) for j in range(len(labels))] for i in range(len(groups))])
        tie = np.random.default_rng([20261201, 2, draw, h]).random(cap.shape)
        tables = {}
        for arm, target in quotas_by_arm.items():
            n = target.sum()
            donor_seq = dc[blind[:n]]
            donor_n = np.bincount(donor_seq, minlength=len(groups))
            lower = tables.get('quota100', np.zeros_like(cap))
            table = transport(cap, donor_n, target, lower, tie, tables.get('locked400'))
            tables[arm] = table
            base = arms.get('quota100', np.array([], dtype=int))
            seq = np.empty(n, dtype=int)
            seq[:len(base)] = base
            for i in range(len(groups)):
                more = np.concatenate([strata[i,j][lower[i,j]:table[i,j]] for j in range(len(labels))])
                seq[len(base):][donor_seq[len(base):] == i] = more[np.argsort(rank[more])]
            assert np.array_equal(dc[seq], donor_seq) and len(np.unique(seq)) == n and h not in dc[seq]
            assert np.array_equal(np.bincount(yc[seq], minlength=len(labels)), target)
            arms[arm] = seq
        out[held] = arms
    return out


def fit_draw(job):
    panel, draw, folder = job
    m, labels, x, totals, bank = WORK
    k = len(labels)
    y = pd.Categorical(m.cell_type, categories=labels).codes.astype(int)
    groups = m.groupby('donor', sort=True).indices
    src = m.index.to_numpy()
    arms_by_donor = designs(m, labels, draw)
    positions = np.unique(np.concatenate([ids for arms in arms_by_donor.values() for ids in arms.values()]))
    # Keep the intervening 1024 rung; drawing 512 straight from 2048 would NOT replay the archive.
    ladder = raw_ladder(x, totals, src[positions], [2048, 1024, 512], 3, draw-1, seed=67081)
    for depth, z in ladder.items():
        assert np.all(row_sum(z) == depth) and (depth == 2048 or (z > ladder[depth*2]).nnz == 0)
    records, samples = [], []
    for held, arms in arms_by_donor.items():
        truth = y[groups[held]]
        for arm, ids in arms.items():
            n, depth = len(ids), BUDGET//len(ids)
            z = ladder[depth][np.searchsorted(positions, ids)]
            assert np.all(row_sum(z) == depth) and z.sum() == BUDGET
            train = y[ids]
            base = dict(cohort=panel, draw=draw, donor=held, arm=arm, n=n, depth=depth, budget_umi=BUDGET)
            support = vector(np.bincount(train, minlength=k))
            samples.append(dict(**base, train_class_support=support, source_rows=vector(src[ids])))
            for q, model, pred in predict_pair(z, train, {q: bank[q, held] for q in Q}):
                cm = np.bincount(truth*k + pred, minlength=k*k).reshape(k,k)
                records.append(dict(**base, model=model, query_umi=q, train_class_support=support, confusion=vector(cm.ravel())))
    for name, rows in [('folds', records), ('samples', samples)]:
        pd.DataFrame(rows).to_csv(folder/f'{name}_{draw:02d}.csv.gz', index=False, compression={'method':'gzip','mtime':0})
    return f'{panel} draw {draw}'


def audit_samples(m, labels, panel, draw, samples):
    """Reconstruct membership/margins from published source IDs, not optimizer internals."""
    groups = m.groupby('donor', sort=True).indices
    chosen, folds = allocations(m, draw-1)
    assert len(samples) == len(groups)*len(SIZES) and samples.draw.eq(draw).all() and samples.cohort.eq(panel).all()
    targets = quotas(labels)
    shared_ceiling = np.minimum(targets['locked400'], targets['scaled400'])
    audit = []
    for held, order in folds.items():
        block = samples[samples.donor.eq(held)].set_index('arm', verify_integrity=True)
        arms = {}
        for arm, n in SIZES.items():
            r = block.loc[arm]
            ids = np.fromstring(r.source_rows, sep=' ', dtype=int)
            assert len(np.unique(ids)) == len(ids) == r.n == n and n*r.depth == r.budget_umi == BUDGET
            train = m.loc[ids]
            assert not train.donor.eq(held).any()
            blind = m.iloc[chosen[order[:n]]]
            assert np.array_equal(train.donor, blind.donor)
            support = train.cell_type.value_counts().reindex(labels, fill_value=0).to_numpy()
            assert vector(support) == r.train_class_support
            if arm in targets:
                assert np.array_equal(support, targets[arm])
            else:
                assert np.array_equal(ids, blind.index)
            arms[arm] = ids
        for big, small in COMPARISONS[:3]:
            assert np.array_equal(arms[big][:100], arms[small])
        def common(a,b):
            return len(np.intersect1d(arms[a],arms[b]))
        shared = np.intersect1d(arms['locked400'], arms['scaled400'])
        shared_counts = m.loc[shared].cell_type.value_counts().reindex(labels, fill_value=0).to_numpy()
        # Direct certificate of maximal pairing, independent of the transport solver.
        # Only the required sparse-for-other substitutions can differ between 400-cell arms.
        assert np.array_equal(shared_counts, shared_ceiling)
        audit.append(dict(cohort=panel, draw=draw, donor=held, feasible=True,
                          training_pool_by_type=vector(m.loc[m.donor.ne(held)].cell_type.value_counts().reindex(labels)),
                          donor_order=vector(groups), donor_margin_100=vector(m.loc[arms['blind100']].donor.value_counts().reindex(groups,fill_value=0)),
                          donor_margin_400=vector(m.loc[arms['blind400']].donor.value_counts().reindex(groups,fill_value=0)),
                          shared_quota100_blind100=common('quota100','blind100'), shared_locked400_blind400=common('locked400','blind400'),
                          shared_scaled400_blind400=common('scaled400','blind400'), shared_locked400_scaled400=len(shared),
                          shared_locked400_scaled400_by_type=vector(shared_counts),
                          class_margin_overlap_ceiling=int(shared_ceiling.sum())))
    return audit


def fold_scores(panel, draw, m, labels, folds, samples):
    """Validate design coverage, held-donor support and blind confusions against archive."""
    k = len(labels)
    keys = ['donor','arm','model','query_umi']
    expected = pd.MultiIndex.from_product([m.donor.unique(),list(SIZES),MODELS,Q], names=keys)
    actual = pd.MultiIndex.from_frame(folds[keys])
    assert len(actual) == len(expected) and actual.is_unique and expected.difference(actual).empty
    assert folds.draw.eq(draw).all() and folds.cohort.eq(panel).all()
    assert (folds.n == folds.arm.map(SIZES)).all() and (folds.n*folds.depth == BUDGET).all() and folds.budget_umi.eq(BUDGET).all()
    folder = ARCHIVE8 if panel == 'hao_eight' else ROOT/'results/replication'/panel
    archive = pd.read_csv(folder/f'draw_{draw:02d}.csv.gz',dtype={'donor':str})
    archive = archive[archive.budget_umi.eq(BUDGET) & archive.model.isin(MODELS) & archive.query_umi.isin(Q)]
    joins = ['donor','n','model','query_umi']
    ref = folds[folds.arm.str.startswith('blind')][joins+['confusion']]
    compared = archive.merge(ref,on=joins,validate='many_to_one',suffixes=('_archived',''))
    assert len(archive) == len(compared) and len(compared[joins].drop_duplicates()) == len(ref)
    assert compared.confusion.eq(compared.confusion_archived).all()
    supports = samples.set_index(['donor','arm']).train_class_support
    rare = np.isin(labels, SPARSE)
    rows, types = [], []
    for r in folds.itertuples():
        cm = np.fromstring(r.confusion, sep=' ', dtype=int).reshape(k,k)
        train = np.fromstring(r.train_class_support, sep=' ', dtype=int)
        assert (cm >= 0).all() and r.train_class_support == supports.loc[r.donor,r.arm]
        truth, pred = cm.sum(1), cm.sum(0)
        assert np.array_equal(truth, m.loc[m.donor.eq(r.donor)].cell_type.value_counts().reindex(labels))
        assert (pred[train == 0] == 0).all() and truth.min() > 0
        f1 = 2*cm.diagonal()/(truth+pred)
        p, t = truth/truth.sum(), train/train.sum()
        prior_f1 = 2*p*t/(p+t)
        key = dict(cohort=panel, draw=draw, donor=r.donor, arm=r.arm, model=r.model, query_umi=r.query_umi)
        rows.append(dict(**key, macro_f1=f1.mean(), sparse_f1=f1[rare].mean(), other_f1=f1[~rare].mean(),
                         accuracy=cm.trace()/truth.sum(), prior_macro_f1=prior_f1.mean(), prior_accuracy=p@t))
        for j,label in enumerate(labels):
            types.append(dict(**key, cell_type=label, subset='sparse' if rare[j] else 'other',
                              f1=f1[j], train_cells=train[j], query_cells=truth[j]))
    return rows, types


def reduction(raw, class_scores=False):
    keys = GROUP + (['subset','cell_type'] if class_scores else [])
    metrics = ['f1','train_cells','query_cells'] if class_scores else ['macro_f1','sparse_f1','other_f1','accuracy','prior_macro_f1','prior_accuracy']
    # Equal draw weights within held donor; each donor then contributes equally.
    donor = raw.groupby(keys+['arm','donor'])[metrics].mean().reset_index()
    assert raw.groupby(keys+['arm','donor']).size().eq(8).all()
    levels = donor.groupby(keys+['arm'])[metrics].mean()
    if not class_scores:
        donor['margin'] = donor.macro_f1-donor.prior_macro_f1
        levels['f1_above_prior'] = levels.macro_f1-levels.prior_macro_f1
        levels['donors_above_prior'] = donor.assign(above=donor.margin.gt(0)).groupby(keys+['arm']).above.sum()
        levels['functional'] = levels.f1_above_prior.ge(MARGIN) & levels.donors_above_prior.ge(MIN_DONORS)
    stats, gaps = [], []
    for group, rows in donor.groupby(keys):
        for big, small in COMPARISONS:
            key = dict(zip(keys,group,strict=True), minuend=big, subtrahend=small)
            a = rows[rows.arm.eq(big)].set_index('donor')[metrics]
            b = rows[rows.arm.eq(small)].set_index('donor')[metrics]
            delta = a-b
            assert len(delta) == 8 and not delta.isna().any().any()
            rec = dict(**key, donors=8, paired_draw_donors=64)
            if not class_scores:
                rec['both_functional'] = bool(levels.loc[group+(big,), 'functional'] and levels.loc[group+(small,), 'functional'])
            for name in metrics:
                rec[f'delta_{name}'] = delta[name].mean()
                if name not in ('train_cells','query_cells','prior_macro_f1','prior_accuracy'):
                    rec[f'{name}_positive'] = int((delta[name]>0).sum())
                    rec[f'{name}_negative'] = int((delta[name]<0).sum())
            stats.append(rec)
            gaps.extend(dict(**key,donor=d, **{'delta_'+name:v[name] for name in metrics}) for d,v in delta.iterrows())
    return levels.reset_index(), donor, pd.DataFrame(stats), pd.DataFrame(gaps)


def summarize(output):
    audits, rows, types = [], [], []
    for panel in PANELS:
        m, labels = panel_metadata(panel)
        for draw in DRAWS:
            s, f = (pd.read_csv(output/panel/f'{name}_{draw:02d}.csv.gz', dtype={'donor':str}) for name in ('samples','folds'))
            audits.extend(audit_samples(m, labels, panel, draw, s))
            full, per_type = fold_scores(panel, draw, m, labels, f, s)
            rows.extend(full)
            types.extend(per_type)
    pd.DataFrame(audits).to_csv(output/'sampling_audit.csv',index=False)
    for prefix, raw in [('',rows),('type_',types)]:
        for name, frame in zip(('arms','donor_arms','contrasts','donor_contrasts'), reduction(pd.DataFrame(raw),bool(prefix)),strict=True):
            frame.to_csv(output/f'{prefix}{name}.csv',index=False)
    print(f'{len(audits)} feasible donor/draw blocks; {len(rows)} confusions; {len(rows)*2//5} exact blind archive matches.',flush=True)


def main():
    global WORK
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--summarize-only', action='store_true')
    args = parser.parse_args()
    if not args.summarize_only:
        if args.workers < 1:
            parser.error('--workers must be positive')
        args.output.mkdir(parents=True,exist_ok=True)
        if any(args.output.iterdir()):
            parser.error(f'Cold runs need an empty directory: {args.output}. Use --output or --summarize-only.')
        with threadpool_limits(1):
            for panel in PANELS:
                folder = args.output/panel
                folder.mkdir()
                WORK = prepare(panel)
                jobs = [(panel,r,folder) for r in DRAWS]
                try:
                    if args.workers == 1:
                        for job in jobs:
                            print(fit_draw(job), flush=True)
                    else:
                        workers = min(args.workers,len(jobs))
                        pool = (ProcessPoolExecutor(workers,mp_context=get_context('fork')) if 'fork' in get_all_start_methods()
                                else ThreadPoolExecutor(workers))
                        with pool:
                            for result in pool.map(fit_draw, jobs):
                                print(result, flush=True)
                finally:
                    WORK = None
    summarize(args.output)


if __name__ == '__main__':
    main()
