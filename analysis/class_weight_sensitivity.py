"""Retrospective logistic class-weight ablation at 204,800 training UMIs.

Keep the original references, features, whitened PCs, C=100/n and fixed 1,024
and 2,048 queries. Change only class_weight; no tuning or new donor selection.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from threadpoolctl import threadpool_limits

from blood import DS, TYPES, cohort
from blood_queries import make_queries, queries
from classifier_robustness import MARGIN, MIN_DONORS
from core import classifier, features_for, raw_ladder, scores
from paths import ROOT
from replicate_tcells import prepare
from replication_summary import ARMS, COHORTS, DRAWS, LABELS, allocations, paired_stats, unpack, vector
from review_metrics import HAO8, observed

BUDGET = 204800
DEPTHS = (1024, 2048)
PANELS = (HAO8, *COHORTS)
OUT = ROOT / 'results/class_weight_sensitivity'
FOLD = ['draw', 'donor', 'n', 'query_umi']


def refit(panel):
    if panel == HAO8:
        m, x, y = cohort()
        make_queries()
        totals, bank, k = m.umi.to_numpy(), queries(), len(TYPES)
    else:
        m, x, totals, y, bank = prepare(panel)
        k = len(LABELS)
    groups = m.groupby('donor', sort=True).indices
    rows = []
    for draw in DRAWS:
        chosen, folds = allocations(m, draw - 1)
        # Thin on the complete original ladder, including source-row RNG keys.
        ladder = raw_ladder(x, totals, m.index.to_numpy()[chosen], DS, 3, draw - 1, seed=67081)
        for donor, order in folds.items():
            truth = y[groups[donor]]
            for n in ARMS:
                ix = order[:n]
                labels = y[chosen[ix]]
                xt, feat, _, _ = features_for(ladder[BUDGET // n][ix], 'sqrt')
                pca, balanced, train = classifier(xt, labels)
                unweighted = clone(balanced).set_params(class_weight=None).fit(train, labels)
                assert unweighted.n_iter_.max() < unweighted.max_iter
                for q in DEPTHS:
                    test = pca.transform(bank[q, donor][:, feat].toarray().astype(np.float64))
                    for weight, model in [('balanced', balanced), ('unweighted', unweighted)]:
                        _, _, cm = scores(truth, model.predict(test), k)
                        rows.append((panel, draw, donor, n, BUDGET // n, BUDGET, q, weight, vector(cm.ravel())))
    return pd.DataFrame(rows, columns=['cohort', 'draw', 'donor', 'n', 'depth', 'budget_umi', 'query_umi',
                                       'class_weight', 'confusion'])


def summarize(frame):
    assert set(frame.cohort) == set(PANELS) and frame.budget_umi.eq(BUDGET).all()
    assert frame.n.mul(frame.depth).eq(BUDGET).all() and not frame.isna().any().any()
    rows = []
    for panel, z in frame.groupby('cohort'):
        m, labels, archive, _ = observed(panel)
        ref = archive[archive.model.eq('logistic') & archive.budget_umi.eq(BUDGET) &
                      archive.policy.isin(['fixed_1024', 'fixed_2048'])].set_index(FOLD).sort_index()
        expected = pd.MultiIndex.from_product([DRAWS, sorted(m.donor.unique()), ARMS, DEPTHS], names=FOLD)
        assert ref.index.equals(expected) and len(expected) == 256
        assert set(z.class_weight) == {'balanced', 'unweighted'}
        for weight, g in z.groupby('class_weight'):
            g = g.set_index(FOLD).sort_index()
            assert g.index.equals(ref.index)
            if weight == 'balanced':
                assert g.confusion.eq(ref.confusion).all(), f'{panel}: balanced refit differs from archive'
            cm = unpack(g.confusion, len(labels)**2).reshape(-1, len(labels), len(labels))
            support, tp = cm.sum(2), cm.diagonal(axis1=1, axis2=2)
            truth = pd.crosstab(m.donor, m.cell_type).loc[g.index.get_level_values('donor'), list(labels)]
            np.testing.assert_array_equal(support, truth.to_numpy())
            macro = (2 * tp / (support + cm.sum(1))).mean(1)
            g = g.assign(macro_f1=macro, accuracy=tp.sum(1) / support.sum(1), above_prior=macro-ref.chance_prior)
            for q, common in g.groupby(level='query_umi'):
                above = common.above_prior.groupby(['donor','n']).mean().unstack('n')
                functional = (above.mean() >= MARGIN) & (above.gt(0).sum() >= MIN_DONORS)
                for metric in ('macro_f1', 'accuracy'):
                    arms = common[metric].droplevel('query_umi').unstack('n')
                    means = arms.groupby('donor').mean().mean()
                    rows.append(dict(cohort=panel, budget_umi=BUDGET, query_umi=q, class_weight=weight,
                                     metric=metric, score_100=means[100], score_400=means[400],
                                     **paired_stats(arms[400] - arms[100]),
                                     functional_100=functional[100], functional_400=functional[400]))
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=OUT)
    p.add_argument('--summarize-only', action='store_true', help='rebuild contrasts from stored confusions')
    args = p.parse_args()
    path = args.output / 'folds.csv.gz'
    if args.summarize_only:
        frame = pd.read_csv(path, dtype={'donor': str})
    else:
        args.output.mkdir(parents=True, exist_ok=True)
        with threadpool_limits(1):
            frame = pd.concat([refit(panel) for panel in PANELS], ignore_index=True)
    table = summarize(frame)
    if not args.summarize_only:
        frame.to_csv(path, index=False, compression={'method':'gzip','mtime':0})
    table.to_csv(args.output / 'contrasts.csv', index=False)
    print(f'Checked {len(frame)} held-out confusions, including {len(frame)//2} exact balanced archive matches.', flush=True)


if __name__ == '__main__':
    main()
