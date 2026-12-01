"""Post-review diagnostic, not a new cost optimum: hold the high-depth evaluation panel fixed.
Refit only the two original $100 logistic arms on their original training draws.
Test at four common depths on the held-out donor's existing label-blind pool_7500 panel.
Score overall accuracy and macro-F1 across types present in each donor's truth (not predictions).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits

from blood import TYPES
from blood_queries import make_queries, queries
from core import classifier, features_for, raw_ladder, row_sum, transform
from extended_cost import calibration, design
from paths import DATA, ROOT
from tcell_designs import priced_folds

OUT = ROOT / 'results/cost_query_depth'
DEPTHS = (1024, 2048, 4096, 7500)
ARMS = {363: 4096, 192: 7500}
K = len(TYPES)
KEY = ['draw', 'donor', 'n', 'query_umi']


def panel():
    m = pd.read_csv(DATA / 'high_t_cells.csv')
    idx = np.flatnonzero(m.pool_7500)
    p = m.iloc[idx]
    assert p.cell.is_unique and p.nCount_RNA.ge(7500).all()
    return p, idx


def class_ids(p):
    ids = pd.Categorical(p['celltype.l2'], categories=TYPES).codes.astype(np.int64)
    assert (ids >= 0).all()
    return ids


def confusion(y, pred):
    return np.bincount(y * K + pred, minlength=K*K).reshape(K, K)


def fit_draws():
    p, idx = panel()
    x = sparse.load_npz(DATA / 'high_t_counts.npz')
    totals = row_sum(x)
    assert np.array_equal(totals[idx], p.nCount_RNA)
    ladder = raw_ladder(x, totals, idx, DEPTHS, 31, 0, seed=482709)
    bank = {}
    for q, z in ladder.items():
        assert (row_sum(z) == q).all()
        norm = transform(z, row_sum(z), 'sqrt', 10000)
        for h, ix in p.groupby('donor').indices.items():
            bank[h, q] = norm[ix].tocsc()
    y = class_ids(p)
    del ladder, x
    make_queries()
    broad = queries()
    # The full training depth ladder is required to reproduce the archived thinning RNG.
    cases = {7500: [case for case in design(7500, calibration()) if case[2] == 100]}
    rows = []
    for rep in range(8):
        old = pd.read_csv(ROOT / f'results/controls/cost_draws/draw_{rep+1:02d}.csv.gz')
        old = old.query('min_eligible_umi == 7500 and dollar_cap == 100 and query_umi == 1024').set_index(['donor', 'n'])
        for fold in priced_folds(rep, cases):
            h, n = fold.held, fold.n
            if ARMS.get(n) != fold.depth:
                continue
            xt, feat, _, _ = features_for(fold.counts, 'sqrt')
            pca, lr, _ = classifier(xt, fold.labels)
            def predict(z):
                return lr.predict(pca.transform(z[:, feat].toarray().astype(np.float64)))
            # Same model and training data as the published arm, not just the same hyperparameters.
            ref = np.fromstring(old.loc[(h, n), 'confusion'], dtype=int, sep=' ')
            assert np.array_equal(confusion(fold.truth, predict(broad[1024, h])).ravel(), ref)
            train = np.bincount(fold.labels, minlength=K)
            truth = y[p.donor.eq(h).to_numpy()]
            for q in DEPTHS:
                cm = confusion(truth, predict(bank[h, q]))
                rows.append((rep+1, h, n, fold.depth, q, ' '.join(map(str, train)), ' '.join(map(str, cm.ravel()))))
    return pd.DataFrame(rows, columns=['draw', 'donor', 'n', 'train_umi', 'query_umi', 'train_support', 'confusion'])


def summarize(frame):
    p, _ = panel()
    truth_by_donor = {h: np.bincount(class_ids(g), minlength=K) for h, g in p.groupby('donor')}
    expected = pd.MultiIndex.from_product([range(1,9), sorted(truth_by_donor), ARMS, DEPTHS], names=KEY)
    assert not frame.duplicated(KEY).any() and len(frame) == len(expected)
    assert expected.difference(pd.MultiIndex.from_frame(frame[KEY])).empty
    rows = []
    for r in frame.itertuples(index=False):
        cm = np.fromstring(r.confusion, dtype=int, sep=' ').reshape(K, K)
        t = np.fromstring(r.train_support, dtype=int, sep=' ')
        obs = cm.sum(1)
        assert np.array_equal(obs, truth_by_donor[r.donor]) and (cm >= 0).all()
        assert ARMS[r.n] == r.train_umi and len(t) == K and t.sum() == r.n and (t >= 0).all()
        keep = obs > 0
        freq, prior = obs[keep] / obs.sum(), t[keep] / t.sum()
        f1 = (2 * cm.diagonal()[keep] / (obs + cm.sum(0))[keep]).mean()
        rows.append((r.draw, r.donor, r.query_umi, r.n, f1, cm.trace() / cm.sum(), (2*freq*prior/(freq+prior)).mean()))
    z = pd.DataFrame(rows, columns=['draw', 'donor', 'query_umi', 'n', 'present_macro_f1', 'accuracy', 'prior_present_macro_f1'])
    out = []
    for q, g in z.groupby('query_umi'):
        for metric in ('present_macro_f1', 'accuracy', 'prior_present_macro_f1'):
            pivot = g.pivot(index=['donor','draw'], columns='n', values=metric).groupby('donor').mean()
            delta = pivot[363] - pivot[192]
            out.append((q, metric, pivot[363].mean(), pivot[192].mean(), delta.mean(), int((delta>0).sum()), delta.min(), delta.max()))
    return pd.DataFrame(out, columns=['query_umi', 'metric', 'score_363x4096', 'score_192x7500', 'delta_363_minus_192', 'donors_positive', 'donor_min', 'donor_max'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--summarize-only', action='store_true')
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    archive = args.output / 'folds.csv.gz'
    if args.summarize_only:
        frame = pd.read_csv(archive)
    else:
        with threadpool_limits(1):
            frame = fit_draws()
        frame.to_csv(archive, index=False, compression={'method':'gzip', 'mtime':0})
    summarize(frame).to_csv(args.output / 'contrasts.csv', index=False)
    print(f'Checked {len(frame)} held-out high-depth cost evaluations.', flush=True)


if __name__ == '__main__':
    main()
