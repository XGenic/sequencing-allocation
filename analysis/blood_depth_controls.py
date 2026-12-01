"""Retrospective Hao-8 depth controls on frozen donors, draws, arms and molecules.

Logistic variants differ only in transform/scale, including variance ranking
recomputed on transformed training cells. All use the original whitened PCA
and balanced C=100/n logistic fit. Integer-count multinomial NBs use all
measured genes and equal priors among represented classes. The fixed-mass
fit adds 512 pseudomolecules per represented class, distributed by pooled
training gene proportions smoothed with one uniform pseudomolecule in the
entire pool. Sensitivities use one training cell's depth on that profile,
or Laplace (one count per gene per class). No held-out choice of smoothing.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.naive_bayes import MultinomialNB
from threadpoolctl import threadpool_limits

from blood import TYPES, cohort
from blood_queries import QS, make_queries
from classifier_robustness import DRAWS as ROBUSTNESS, EXTRA_DEPTHS, MARGIN, MIN_DONORS, folds
from core import Query, classifier, features_for, raw_ladder, scores
from paths import ALLOCATION, CACHE, DATA, ROOT
from replication_summary import ARMS, DRAWS, PAIR, allocations, paired_stats, query_depths, unpack, vector

OUT = ROOT / 'results/blood_depth_controls'
BUDGETS = (25600, 204800)
LOGISTIC = {'sqrt_cp10k': 'sqrt', 'log_cp10k': 'log', 'log_train_median': 'adaptive'}
NB = 'count_multinomial_nb'
POOLED_NB = 'count_multinomial_nb_pooled'
FIXED_NB = 'count_multinomial_nb_pooled_fixed_512'
FIXED_MASS = 512
MODELS = (*LOGISTIC, NB, POOLED_NB, FIXED_NB)
KEY = ['draw', 'donor', 'n', 'depth', 'query_umi']
K = len(TYPES)


@lru_cache(maxsize=1)
def raw_queries():
    meta, _, _ = cohort()
    groups = meta.groupby('donor').indices
    # The fixed 256 is nested in 1024, nested in 2048. The 64 and 512
    # are on the separate archived 2048-rooted ladder, *not* drawn from
    # the fixed 256/1024 molecules. common_deep=256 reuses fixed_256.
    fixed = {q: sparse.load_npz(CACHE / f'tquery_{q}.npz') for q in QS}
    branch = raw_ladder(fixed[2048], np.full(len(meta), 2048), np.arange(len(meta)),
                        EXTRA_DEPTHS, 21, 0, seed=90211)
    result = {(q, h): Query(x[idx]) for q, x in {**fixed, 64: branch[64], 512: branch[512]}.items()
              for h, idx in groups.items()}
    assert all(np.issubdtype(v.matrix.dtype, np.integer) and v.matrix.data.min() >= 0
               and (v.total == q).all() for (q, _), v in result.items())
    return result


def count_models(train, labels, depth):
    """Audit each smoothing mass, equal label priors and class-conditional distributions."""
    assert np.issubdtype(train.dtype, np.integer) and train.data.min() >= 0
    assert (np.asarray(train.sum(axis=1)).ravel() == depth).all()
    classes, support = np.unique(labels, return_counts=True)
    counts = np.stack([np.asarray(train[labels == c].sum(axis=0)).ravel() for c in classes])
    observed = support[:, None] * depth
    np.testing.assert_array_equal(counts.sum(axis=1, keepdims=True), observed)
    width = train.shape[1]
    pooled = (counts.sum(axis=0) + 1 / width) / (train.shape[0] * depth + 1)
    assert np.isfinite(pooled).all() and (pooled > 0).all()
    np.testing.assert_allclose(pooled.sum(), 1, rtol=1e-12, atol=0)
    fits = {}
    for name, alpha, mass in ((NB, 1., width), (POOLED_NB, depth * pooled, depth),
                              (FIXED_NB, FIXED_MASS * pooled, FIXED_MASS)):
        np.testing.assert_allclose(np.broadcast_to(alpha, (width,)).sum(), mass, rtol=1e-12, atol=0)
        model = MultinomialNB(alpha=alpha, force_alpha=True, fit_prior=False).fit(train, labels)
        np.testing.assert_array_equal(model.classes_, classes)
        np.testing.assert_allclose(np.exp(model.class_log_prior_), 1 / len(classes), rtol=1e-12)
        probabilities = np.exp(model.feature_log_prob_)
        np.testing.assert_allclose(probabilities.sum(axis=1), 1, rtol=1e-12, atol=0)
        np.testing.assert_allclose(probabilities, (counts + alpha) / (observed + mass), rtol=1e-12, atol=0)
        fits[name] = model
    return fits


def fit_draw(draw):
    rows = []
    with threadpool_limits(1):
        bank = raw_queries()
        for donor, n, depth, train, labels, _, truth in folds(draw - 1):
            if n * depth not in BUDGETS:
                continue
            queries = {q: bank[q, donor] for q in sorted(set(query_depths(n, n * depth).values()))}
            support = vector(np.bincount(labels, minlength=K))
            count_fits = count_models(train, labels, depth)
            for model in MODELS:
                if model in count_fits:
                    predictions = {q: count_fits[model].predict(z.matrix) for q, z in queries.items()}
                    n_features = train.shape[1]
                else:
                    x, features, fitted, _ = features_for(train, LOGISTIC[model])
                    pca, lr, _ = classifier(x, labels)
                    predictions = {q: lr.predict(pca.transform(z.project_features(features, fitted)))
                                   for q, z in queries.items()}
                    n_features = len(features)
                for q, pred in predictions.items():
                    _, _, cm = scores(truth, pred, K)
                    rows.append((draw, donor, n, depth, q, model, n_features, support, vector(cm.ravel())))
    return pd.DataFrame(rows, columns=[*KEY, 'model', 'n_features', 'train_support', 'confusion'])


def reconstruct(frame):
    """Check every distinct refit depth against data and every archived policy alias."""
    meta = pd.read_csv(DATA / 'blood_cells.csv')
    panel_width = len(pd.read_csv(DATA / 'blood_genes.csv'))
    truth = pd.crosstab(meta.donor, meta['celltype.l2'])[list(TYPES)]
    assert truth.shape == (8, K) and truth.sum(1).eq(1200).all() and truth.gt(0).all().all()
    assert set(frame.draw) == set(DRAWS) and not frame.duplicated([*KEY, 'model']).any()
    assert frame.notna().all().all()
    labels = pd.Categorical(meta['celltype.l2'], categories=TYPES).codes
    policy_map = pd.DataFrame([(n, budget // n, q, policy) for budget in BUDGETS for n in ARMS
                               for policy, q in query_depths(n, budget).items()],
                              columns=['n', 'depth', 'query_umi', 'policy'])
    expected = policy_map.drop(columns='policy').drop_duplicates().merge(
        pd.MultiIndex.from_product([DRAWS, truth.index, MODELS], names=['draw', 'donor', 'model']).to_frame(index=False),
        how='cross')
    assert len(frame) == len(expected) and len(frame.merge(expected, validate='one_to_one')) == len(expected)
    train = unpack(frame.train_support, K)
    for draw, g in frame.groupby('draw'):
        chosen, by_donor = allocations(meta, draw - 1)
        for (donor, n), arm in g.groupby(['donor', 'n']):
            support = np.bincount(labels[chosen[by_donor[donor][:n]]], minlength=K)
            assert arm.train_support.eq(vector(support)).all()
        base = g[g.model.eq('sqrt_cp10k')].set_index(KEY).confusion
        name = f'draw_{draw:02d}.csv.gz'
        old = pd.read_csv(ROBUSTNESS / name)
        old = old[old.model.eq('logistic') & old.budget_umi.isin(BUDGETS)].set_index(KEY)
        # Compare *all* archived policy rows (including fixed/common aliases).
        assert old.index.unique().sort_values().equals(base.index.sort_values())
        assert old.confusion.eq(base.reindex(old.index)).all()
        original = pd.read_csv(ALLOCATION / 'blood_draws' / name).rename(columns={'depth_umi': 'depth'})
        original = original[original.training_donors.eq(7) & original.budget_umi.isin(BUDGETS) & original.n.isin(ARMS)]
        fixed = base[base.index.get_level_values('query_umi') == 1024]
        assert fixed.sort_index().equals(original.set_index(KEY).confusion.sort_index())
    same_depth = frame[frame.depth.eq(FIXED_MASS) & frame.model.isin([FIXED_NB, POOLED_NB])]
    same_depth = same_depth.pivot(index=KEY, columns='model', values='confusion')
    assert not same_depth.empty and same_depth[FIXED_NB].equals(same_depth[POOLED_NB])
    raw = frame.model.isin([NB, POOLED_NB, FIXED_NB])
    assert frame.loc[raw, 'n_features'].eq(panel_width).all()
    assert frame.loc[~raw, 'n_features'].between(1, 1000).all()
    cm = unpack(frame.confusion, K*K).reshape(-1, K, K)
    support, predicted, tp = cm.sum(2), cm.sum(1), cm.diagonal(axis1=1, axis2=2)
    np.testing.assert_array_equal(support, truth.loc[frame.donor].to_numpy())
    assert not np.any((train == 0) & (predicted > 0))
    p = support / support.sum(1, keepdims=True)
    r = train / train.sum(1, keepdims=True)
    z = frame.assign(budget_umi=frame.n * frame.depth, macro_f1=(2 * tp / (support + predicted)).mean(1),
                     chance_prior=(2 * r * p / (r + p)).mean(1), accuracy=tp.sum(1) / support.sum(1),
                     chance_prior_accuracy=(r * p).sum(1))
    return z.merge(policy_map, on=['n', 'depth', 'query_umi'])


def summaries(z):
    arms, contrasts, changes, donors = [], [], [], []
    for (model, budget), g in z.groupby(['model', 'budget_umi']):
        group = dict(model=model, budget_umi=budget)
        def paired(series, comparison, metric):
            means = series.groupby('donor').mean()
            assert len(means) == 8 and len(series) == 64
            donors.extend(dict(**group, comparison=comparison, metric=metric, donor=h, delta=v) for h, v in means.items())
            return paired_stats(series)
        for policy, block in g.groupby('policy'):
            functional = {}
            for n, arm in block.groupby('n'):
                levels = arm.groupby('donor')[['macro_f1', 'chance_prior', 'accuracy', 'chance_prior_accuracy']].mean()
                above = levels.macro_f1 - levels.chance_prior
                functional[n] = above.mean() >= MARGIN and above.gt(0).sum() >= MIN_DONORS
                mass = {NB: arm.n_features.iloc[0], POOLED_NB: budget // n, FIXED_NB: FIXED_MASS}.get(model)
                arms.append(dict(**group, policy=policy, n=n, depth=budget // n, query_umi=int(arm.query_umi.iloc[0]),
                                 class_pseudomolecule_mass=mass,
                                 **levels.mean().to_dict(), macro_above_prior=above.mean(),
                                 donors_above_prior=int(above.gt(0).sum()), functional=functional[n]))
            for metric in ('macro_f1', 'accuracy'):
                p = block.pivot(index=PAIR, columns='n', values=metric)
                contrast = paired(p[400] - p[100], '400_minus_100:' + policy, metric)
                contrasts.append(dict(**group, policy=policy, metric=metric, score_100=p[100].mean(), score_400=p[400].mean(),
                                      **contrast, functional_100=functional[100], functional_400=functional[400],
                                      both_functional=all(functional.values())))
        for metric in ('macro_f1', 'accuracy'):
            p = g[g.n.eq(400)].pivot(index=PAIR, columns='policy', values=metric)
            for q in (1024, 2048):
                thin, fixed = p.common_shallow, p[f'fixed_{q}']
                changes.append(dict(**group, n=400, thin_umi=budget // 400, fixed_umi=q, metric=metric,
                                    score_thin=thin.mean(), score_fixed=fixed.mean(),
                                    **paired(thin - fixed, f'400:thin_minus_fixed_{q}', metric)))
    return {f'{k}.csv': pd.DataFrame(v) for k, v in [('arms', arms), ('contrasts', contrasts),
                                                     ('thin_vs_fixed', changes), ('donor_deltas', donors)]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--output', type=Path, default=OUT)
    p.add_argument('--summarize-only', action='store_true', help='audit archived confusions and rebuild summaries without fitting')
    args = p.parse_args()
    path = args.output / 'folds.csv.gz'
    if args.summarize_only:
        frame = pd.read_csv(path)
    else:
        args.output.mkdir(parents=True, exist_ok=True)
        make_queries()
        raw_queries()  # shared read-only on fork platforms
        if args.workers == 1:
            frame = pd.concat(map(fit_draw, DRAWS), ignore_index=True)
        else:
            with ProcessPoolExecutor(args.workers) as pool:
                frame = pd.concat(pool.map(fit_draw, DRAWS), ignore_index=True)
    tables = summaries(reconstruct(frame))
    if not args.summarize_only:
        frame.to_csv(path, index=False, compression={'method': 'gzip', 'mtime': 0})
    for name, table in tables.items():
        table.to_csv(args.output / name, index=False)
    print(f'Checked {len(frame)} distinct held-out confusions, including {frame.model.eq("sqrt_cp10k").sum()} exact archived baselines.')


if __name__ == '__main__':
    main()
