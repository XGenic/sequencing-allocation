"""Retrospective Hao-8 logistic sensitivity; no tuning, model selection or new splits.

Same per-arm features and 20 PCA directions for all four fits. If L is the
class-balanced mean multinomial log loss (balanced weights sum to n), sklearn
minimizes L + ||W||²/(2*n*C) over slopes, not intercepts. C=100/n fixes
1/(n*C)=0.01; C=1 gives 0.01 at n=100 and 0.0025 at n=400. This is in the
coordinates presented to the classifier: if u is an unwhitened score and
w=u/sqrt(eigenvalue), isotropic shrinkage on whitened coefficients penalizes
unwhitened coefficients in proportion to the eigenvalues.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np
import pandas as pd
from sklearn.base import clone
from threadpoolctl import threadpool_limits

from blood import TYPES
from blood_queries import make_queries
from classifier_robustness import (bank, chance, folds, MARGIN, MIN_DONORS,
                                   OUT as MODELS)
from core import classifier, features_for, scores
from paths import ALLOCATION, ROOT
from summarize_models import STATS, paired_stats

OUT = ROOT / 'results/pipeline_sensitivity'
FOLD_FILE = OUT / 'fold_scores.csv.gz'
BUDGETS = (25600, 204800)
PCA = ('whitened', 'unwhitened')
RULE = ('100/n', '1')
METRICS = ('macro_f1', 'balanced_accuracy', 'micro_accuracy')
GROUP = ['pca', 'C_rule', 'budget_umi', 'query_condition']
PAIR = ['draw', 'donor']
COLUMNS = ['draw', 'donor', 'budget_umi', 'n', 'depth', 'pca', 'C_rule', 'C',
           'mean_loss_l2_strength', 'solver_iterations', 'query_condition', 'query_umi', *METRICS,
           'chance_prior', 'chance_uniform', 'chance_micro_prior', 'confusion']


def policies(budget, depth):
    return {'fixed_1024': 1024, 'fixed_2048': 2048, 'common_shallow': budget // 400,
            'common_deep': budget // 100, 'cap_2048': min(2048, depth)}


def run_draw(rep):
    rows = []
    with threadpool_limits(1):
        queries = bank()
        for held, n, depth, counts, train_y, _, truth in folds(rep):
            budget = n * depth
            if budget not in BUDGETS:
                continue
            xt, feat, _, _ = features_for(counts, 'sqrt')
            pca, original, train_w = classifier(xt, train_y)
            scale = np.sqrt(pca.explained_variance_)
            assert (scale > 0).all()
            policy = policies(budget, depth)
            query_w = {d: pca.transform(queries[d, held][:, feat].toarray().astype(np.float64))
                       for d in sorted(set(policy.values()))}
            prior, uniform = chance(truth, train_y)
            prior_micro = np.bincount(train_y, minlength=len(TYPES)) @ np.bincount(truth, minlength=len(TYPES)) / (n * len(truth))
            for coords in PCA:
                train = train_w if coords == 'whitened' else train_w * scale
                query = query_w if coords == 'whitened' else {d: q * scale for d, q in query_w.items()}
                # Rules coincide at n=100; never refit an identical model.
                for c in dict.fromkeys((100 / n, 1.0)):
                    model = (original if coords == 'whitened' and c == original.C
                             else clone(original).set_params(C=c, max_iter=20000).fit(train, train_y))
                    assert model.n_iter_.max() < model.max_iter
                    by_depth = {}
                    for d, q in query.items():
                        f1, ba, cm = scores(truth, model.predict(q), len(TYPES))
                        by_depth[d] = (f1, ba, cm.trace() / cm.sum(), prior, uniform, prior_micro,
                                       ' '.join(map(str, cm.ravel())))
                    for rule, value in zip(RULE, (100 / n, 1.0)):
                        if value == c:
                            rows.extend((rep + 1, held, budget, n, depth, coords, rule, c, 1 / (n * c),
                                         model.n_iter_.max(), cond, d, *by_depth[d]) for cond, d in policy.items())
    return pd.DataFrame(rows, columns=COLUMNS)


def audit(z):
    keys = ['draw', 'donor', 'budget_umi', 'n', 'pca', 'C_rule', 'query_condition']
    expected = pd.MultiIndex.from_product([range(1, 9), [f'P{i}' for i in range(1, 9)], BUDGETS,
                                           (100, 400), PCA, RULE, policies(25600, 64)], names=keys)
    actual = pd.MultiIndex.from_frame(z[keys])
    assert actual.is_unique and len(actual) == len(expected) and expected.difference(actual).empty
    assert (z.n * z.depth == z.budget_umi).all() and z.notna().all().all()
    for (budget, depth), g in z.groupby(['budget_umi', 'depth']):
        assert g.query_umi.eq(g.query_condition.map(policies(budget, depth))).all()
    assert z.C.eq(np.where(z.C_rule.eq('1'), 1., 100 / z.n)).all()
    np.testing.assert_allclose(z.mean_loss_l2_strength, 1 / (z.n * z.C))
    cm = np.fromstring(' '.join(z.confusion), sep=' ', dtype=int).reshape(len(z), 8, 8)
    support, predicted = cm.sum(2), cm.sum(1)
    diag = cm.diagonal(axis1=1, axis2=2)
    assert (cm >= 0).all() and (support > 0).all() and (support.sum(1) == 1200).all()
    np.testing.assert_allclose(np.column_stack(((2 * diag / (support + predicted)).mean(1),
                                                (diag / support).mean(1), diag.sum(1) / support.sum(1))),
                               z[list(METRICS)], atol=1e-12, rtol=0)
    assert z.groupby(['draw', 'donor', 'n', 'depth', 'pca', 'C', 'query_umi']).confusion.nunique().eq(1).all()

    # Audit each policy row against the archived comparator, at its actual
    # query depth (aliases, including the cap, need not be distinct fits).
    base = z[z.pca.eq('whitened') & z.C_rule.eq('100/n')]
    keys = ['donor', 'n', 'depth', 'query_umi']
    for draw, g in base.groupby('draw'):
        name = f'draw_{draw:02d}.csv.gz'
        old = pd.read_csv(MODELS / 'robustness_draws' / name)
        ref = old[old.model.eq('logistic')].drop_duplicates(keys).set_index(keys)
        match = g.join(ref[['confusion', 'chance_prior', 'chance_uniform']], on=keys,
                       rsuffix='_archive', validate='many_to_one')
        assert match.confusion.eq(match.confusion_archive).all(), draw
        np.testing.assert_allclose(match[['chance_prior', 'chance_uniform']],
                                   match[['chance_prior_archive', 'chance_uniform_archive']], atol=1e-12, rtol=0)
        raw = pd.read_csv(ALLOCATION / 'blood_draws' / name).rename(columns={'depth_umi': 'depth'})
        raw = raw[raw.training_donors.eq(7)].set_index(keys)
        fixed = g[g.query_condition.eq('fixed_1024')].join(raw.confusion.rename('original'), on=keys,
                                                           validate='one_to_one')
        assert fixed.confusion.eq(fixed.original).all(), draw
    return dict(fold_policy_scores=len(z), draws=8, held_out_donors=8, classes=list(TYPES),
                paired_training_arms=len(z.drop_duplicates(['draw', 'donor', 'n', 'depth'])),
                unique_logistic_fits=len(z.drop_duplicates(['draw', 'donor', 'n', 'depth', 'pca', 'C'])),
                max_solver_iterations=int(z.solver_iterations.max()),
                baseline_policy_rows_matching_robustness_archive=len(base),
                baseline_distinct_depth_confusions_matching_robustness_archive=len(base.drop_duplicates(['draw', *keys])),
                fixed_1024_confusions_matching_original_allocation=int(base.query_condition.eq('fixed_1024').sum()),
                balanced_accuracy_chance=1 / len(TYPES), uniform_micro_accuracy_chance=1 / len(TYPES))


def summaries(z):
    arms, contrasts, donor_rows = [], [], []
    for key, g in z.groupby(GROUP):
        group = dict(zip(GROUP, key))
        for n, arm in g.groupby('n'):
            donor = arm.groupby('donor')[[*METRICS, 'chance_prior', 'chance_uniform', 'chance_micro_prior']].mean()
            above = donor.macro_f1 - donor.chance_prior
            arms.append(dict(**group, n=n, depth=int(arm.depth.iloc[0]), query_umi=int(arm.query_umi.iloc[0]),
                             **donor.mean().to_dict(), macro_above_prior=above.mean(),
                             donors_above_prior=int(above.gt(0).sum()),
                             functional=above.mean() >= MARGIN and above.gt(0).sum() >= MIN_DONORS))
        for metric in METRICS:
            pair = g.pivot(index=PAIR, columns='n', values=metric)
            delta = pair[400] - pair[100]
            donor = delta.groupby('donor').mean()
            contrasts.append(dict(**group, metric=metric, score_100=pair[100].mean(), score_400=pair[400].mean(),
                                  **dict(zip(STATS, paired_stats(delta))), donors_negative=int(donor.lt(0).sum())))
            donor_rows.extend(dict(**group, metric=metric, donor=d, delta_400_minus_100=v) for d, v in donor.items())
    return {'arms.csv': pd.DataFrame(arms), 'contrasts.csv': pd.DataFrame(contrasts),
            'donor_contrasts.csv': pd.DataFrame(donor_rows)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers', type=int, default=1, help='parallelize across the eight draws')
    p.add_argument('--audit-only', action='store_true', help='check saved scores, summaries and original archives without fitting')
    a = p.parse_args()
    if a.audit_only:
        z = pd.read_csv(FOLD_FILE, dtype={'C_rule': str})
    else:
        OUT.mkdir(exist_ok=True)
        make_queries()
        if a.workers == 1:
            z = pd.concat(map(run_draw, range(8)), ignore_index=True)
        else:
            with ProcessPoolExecutor(a.workers) as pool:
                z = pd.concat(pool.map(run_draw, range(8)), ignore_index=True)
    report = audit(z)
    tables = summaries(z)
    if a.audit_only:
        assert report == json.loads((OUT / 'audit.json').read_text())
        for name, df in tables.items():
            pd.testing.assert_frame_equal(df, pd.read_csv(OUT / name, dtype={'C_rule': str}), rtol=0, atol=1e-12)
    else:
        z.to_csv(FOLD_FILE, index=False, compression={'method': 'gzip', 'mtime': 0})
        for name, df in tables.items():
            df.to_csv(OUT / name, index=False)
        (OUT / 'audit.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
