"""Retrospective sensitivity, design fixed here before fitting any nine-donor model.

Keep the frozen eight Kotliarov donors/cells in their original row order, append
all retained cells from 279 (the only further eligible donor), and run genuine
nine-way leave-one-donor-out. No held-out donor enters its fit. Training now uses
eight donor sources instead of seven; the cell-allocation RNG consumes a ninth
sample and produces new donor rotations/fold draws. This is not a ninth vote
added to the archived contrasts. Stable row keys preserve original-eight query
molecules. No change to the frozen replication, no retuning or donor substitution.

Only archived balanced PCA-logistic, all eight original draw seeds, both focal
budgets (25,600 and 204,800), both nested 100/400 arms, all six original query
policies. Average draws within donor then donors equally, score macro-F1, macro
recall and overall accuracy; only macro-F1 is gated. Apply the unchanged rule
(ceil(7D/8)=8 with D=9), including both arms' functionality and 0.02 effect.
Show all donor-specific scores, including 279. No outcomes select conditions.

Cold refit: python -B analysis/ninth_donor.py --output NEW_DIR
Audit: python -B analysis/ninth_donor.py --summarize-only --draws-from results/ninth_donor --output NEW_DIR
Source rebuild, if needed: python -B analysis/ninth_donor_prepare.py --output NEW_PANEL_DIR
All commands use the repository's pinned Python environment; source rebuild also needs base R.
"""
import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits

from blood import DS
from classifier_robustness import MARGIN, MIN_DELTA
from core import classifier, features_for, raw_ladder, row_sum, scores
from ninth_donor_prepare import ADD, FROZEN
from paths import ROOT
from replicate_tcells import query_bank
from replication_summary import (ARMS, C, COHORTS, DRAWS, LABELS, POLICIES, allocations, chance, metadata,
                                 metrics, query_depths, unpack, vector)

BUDGETS = (25600, 204800)
METRICS = ("macro_f1", "balanced_accuracy", "accuracy")
OUT = ROOT / "results/ninth_donor"


def panel(extra):
    original = metadata(COHORTS[1])
    new = pd.read_csv(extra / "cells.csv", dtype={"donor": str, "cell": str})
    m = pd.concat([original, new], ignore_index=True)
    sizes = m.groupby("donor").size()
    assert original.donor.nunique() == 8 and new.donor.eq("279").all() and len(sizes) == 9
    assert sizes.between(400, 1200).all() and m.groupby("donor").cell_type.nunique().eq(C).all()
    assert m.cell.is_unique and set(m.cell_type) == set(LABELS) and m.umi.ge(2048).all()
    return m


def fit_grid(m, extra, out):
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"Cold runs require empty output: {out}")
    x = sparse.vstack([sparse.load_npz(d / "counts.npz") for d in [FROZEN, extra]], format="csr")
    totals = row_sum(x)
    assert np.issubdtype(x.dtype, np.integer) and x.has_canonical_format and (x.data >= 0).all()
    assert np.array_equal(totals, m.umi)
    groups = m.groupby("donor", sort=True).indices
    y = pd.Categorical(m.cell_type, categories=LABELS).codes.astype(np.int64)
    donors = m.donor.to_numpy()
    bank = query_bank(x, totals, m.index.to_numpy(), groups)
    for draw in DRAWS:
        chosen, folds = allocations(m, draw - 1)
        ladder = raw_ladder(x, totals, chosen, DS, 3, draw - 1, seed=67081)
        records = []
        for donor, order in folds.items():
            truth = y[groups[donor]]
            for n in ARMS:
                ix = order[:n]
                ids = chosen[ix]
                train = np.bincount(y[ids], minlength=C)
                prior, _ = chance(np.bincount(truth, minlength=C), train)
                base = dict(draw=draw, donor=donor, n=n, test_cells=len(truth), train_class_support=vector(train),
                            train_donor_support=vector([(donors[ids] == g).sum() for g in groups]), chance_prior=prior)
                for budget in BUDGETS:
                    depth = budget // n
                    z = ladder[depth][ix]
                    assert np.all(row_sum(z) == depth)
                    xt, feat, _, _ = features_for(z, "sqrt")
                    pca, lr, _ = classifier(xt, y[ids])
                    policies = query_depths(n, budget)
                    for q in sorted(set(policies.values())):
                        query = bank[q, donor][:, feat].toarray().astype(np.float64)
                        f1, ba, cm = scores(truth, lr.predict(pca.transform(query)), C)
                        rec = dict(**base, budget_umi=budget, depth=depth, query_umi=q, macro_f1=f1, balanced_accuracy=ba,
                                   accuracy=cm.trace()/len(truth), confusion=vector(cm.ravel()))
                        records.extend(dict(**rec, policy=k) for k, v in policies.items() if v == q)
        path = out / f"draw_{draw:02d}.csv.gz"
        pd.DataFrame(records).to_csv(path, index=False, compression={"method": "gzip", "mtime": 0})
        print(path, flush=True)


def audited_frame(m, source):
    groups = m.groupby("donor", sort=True).indices
    donors = m.donor.to_numpy()
    y = pd.Categorical(m.cell_type, categories=LABELS).codes
    keys = ["donor", "budget_umi", "n", "policy"]
    expected = pd.MultiIndex.from_product([groups, BUDGETS, ARMS, POLICIES], names=keys)
    assert {p.name for p in source.glob("draw_*.csv.gz")} == {f"draw_{r:02d}.csv.gz" for r in DRAWS}
    frames = []
    for draw in DRAWS:
        g = pd.read_csv(source / f"draw_{draw:02d}.csv.gz", dtype={"donor": str})
        actual = pd.MultiIndex.from_frame(g[keys])
        assert len(actual) == len(expected) and actual.is_unique and expected.difference(actual).empty
        assert g.draw.eq(draw).all() and (g.depth * g.n == g.budget_umi).all()
        for (n, budget, policy), block in g.groupby(["n", "budget_umi", "policy"]):
            assert block.query_umi.eq(query_depths(n, budget)[policy]).all()
        cm = unpack(g.confusion, C*C).reshape(-1, C, C)
        truth = cm.sum(axis=2)
        train = unpack(g.train_class_support, C)
        train_donors = unpack(g.train_donor_support, len(groups))
        chosen, folds = allocations(m, draw - 1)
        for (donor, n), ix in g.groupby(["donor", "n"]).indices.items():
            ids = chosen[folds[donor][:n]]
            ds = np.array([(donors[ids] == other).sum() for other in groups])
            assert np.unique(ids).size == n and not (donors[ids] == donor).any() and ds[ds > 0].size == 8
            assert ds[ds > 0].max() - ds[ds > 0].min() <= 1
            assert (truth[ix] == np.bincount(y[groups[donor]], minlength=C)).all()
            assert (train[ix] == np.bincount(y[ids], minlength=C)).all() and (train_donors[ix] == ds).all()
        assert (truth.sum(axis=1) == g.test_cells).all() and not ((cm.sum(axis=1) > 0) & (train == 0)).any()
        assert g.groupby(["n", "budget_umi", "donor", "query_umi"]).confusion.nunique().eq(1).all()
        f1, ba = metrics(cm)
        for name, value in [("macro_f1", f1), ("balanced_accuracy", ba), ("accuracy", cm.trace(axis1=1, axis2=2)/g.test_cells),
                            ("chance_prior", chance(truth, train)[0])]:
            np.testing.assert_allclose(g[name], value, atol=1e-12, rtol=0)
            g[name] = value
        frames.append(g)
    return pd.concat(frames, ignore_index=True)


def summarize(m, source, out):
    frame = audited_frame(m, source)
    by_donor = frame.groupby(["budget_umi", "policy", "donor", "n"])[[*METRICS, "chance_prior"]].mean().unstack("n")
    by_donor.columns = [f"{name}_{n}" for name, n in by_donor.columns]
    for name in METRICS:
        by_donor[f"{name}_delta"] = by_donor[f"{name}_400"] - by_donor[f"{name}_100"]
    rows = []
    for (budget, policy), d in by_donor.groupby(level=["budget_umi", "policy"]):
        threshold = math.ceil(7*len(d)/8)
        r = dict(budget_umi=budget, policy=policy, donors=len(d), minimum_agree=threshold, draws=len(DRAWS),
                 query_umi_100=query_depths(100, budget)[policy], query_umi_400=query_depths(400, budget)[policy], **d.mean().to_dict())
        for n in ARMS:
            margin = d[f"macro_f1_{n}"] - d[f"chance_prior_{n}"]
            count = int(margin.gt(0).sum())
            r[f"donors_above_chance_{n}"] = count
            r[f"functional_{n}"] = bool(margin.mean() >= MARGIN and count >= threshold)
        for name in METRICS:
            r[f"{name}_positive"] = int(d[f"{name}_delta"].gt(0).sum())
            r[f"{name}_negative"] = int(d[f"{name}_delta"].lt(0).sum())
        pref = 0
        if r["functional_100"] and r["functional_400"]:
            if r["macro_f1_delta"] >= MIN_DELTA and r["macro_f1_positive"] >= threshold:
                pref = 400
            elif r["macro_f1_delta"] <= -MIN_DELTA and r["macro_f1_negative"] >= threshold:
                pref = 100
        rows.append(dict(**r, preference_both=pref))
    out.mkdir(parents=True, exist_ok=True)
    by_donor.to_csv(out / "donor_contrasts.csv")
    pd.DataFrame(rows).to_csv(out / "contrasts.csv", index=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel", type=Path, default=ADD, help="Additional donor files only; always uses the frozen eight alongside them")
    p.add_argument("--output", type=Path, default=OUT)
    p.add_argument("--summarize-only", action="store_true")
    p.add_argument("--draws-from", type=Path, help="Draw directory (audit only); defaults to output")
    args = p.parse_args()
    if args.draws_from and not args.summarize_only:
        p.error("--draws-from requires --summarize-only")
    m = panel(args.panel)
    with threadpool_limits(1):
        if not args.summarize_only:
            fit_grid(m, args.panel, args.output)
        summarize(m, args.draws_from or args.output, args.output)


if __name__ == "__main__":
    main()
