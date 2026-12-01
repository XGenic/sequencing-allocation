"""Retrospective Kotliarov query-only threshold sensitivity; training never changes.

At B=204800 and a common 1024 query UMIs, replay the frozen eight donors' eight
LODO folds in each of eight draws. Test each original donor only against its own
held-out fold. Separately, apply every one of the same frozen folds to each of the
12 other source donors: none of their cells supplied training or feature fitting.
Use all mapped queries >=1024 without caps or six-type/count eligibility screens.
Model a random frozen fold, NOT a vote/ensemble or an all-eight refit. For each
native stratum compute the metric within donor and fit, average fits within donor,
then weight donors equally within target. The >=1024 union adds the confusion
matrices before scoring. Accuracy includes every cell; macro-F1/recall average
only classes with positive truth support in that donor and stratum. A prediction
into an absent class still misses the true class. Do not interpret a comparison
of strata as a causal depth effect (different cells, class mixtures and support).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits

from core import classifier, features_for, raw_ladder, row_sum, transform
from lower_threshold_prepare import ADD, FROZEN
from paths import ROOT
from prepare_replication import TYPE_MAP, sha256
from replication_summary import ARMS, C, COHORTS, DRAWS, LABELS, allocations, metadata, unpack, vector

OUT = ROOT / "results/lower_threshold"
ARCHIVE = ROOT / "results/replication" / COHORTS[1]
BUDGET, QUERY = 204800, 1024
LOW, HIGH, ALL = "native_1024_2047", "native_ge2048", "native_ge1024"
METRICS = ("present_macro_f1", "present_macro_recall", "accuracy")


def panel():
    ledger = json.loads((ADD / "source_ledger.json").read_text())
    for name, digest in ledger["output_sha256"].items():
        assert sha256(ADD / name) == digest, name
    assert sha256(FROZEN / "genes.csv") == ledger["gene_axis_sha256"]
    assert sha256(FROZEN / "source_ledger.json") == ledger["original_source_ledger_sha256"]
    mapped = pd.read_csv(ADD / "mapped_cells.csv.gz", dtype={"donor": str, "cell": str})
    assert mapped.cell.is_unique and not mapped.isna().any().any() and mapped.donor.nunique() == 20
    assert mapped.umi.ge(0).all() and mapped.source_label.map(TYPE_MAP).equals(mapped.cell_type)
    frozen = metadata(COHORTS[1])
    assert frozen.donor.nunique() == 8 and mapped.cell.isin(frozen.cell).equals(mapped.frozen)
    pd.testing.assert_frame_equal(mapped.loc[mapped.frozen, frozen.columns].reset_index(drop=True), frozen)
    # The original cell cap did not bind in these eight. Their high stratum is the exact frozen reference.
    assert mapped.frozen.equals(mapped.donor.isin(frozen.donor) & mapped.umi.ge(2048))
    extra = mapped[mapped.umi.ge(QUERY) & ~mapped.frozen]
    q = pd.concat([frozen, extra[frozen.columns]], ignore_index=True)
    q["stratum"] = np.where(q.umi.ge(2048), HIGH, LOW)
    q["target"] = np.where(q.donor.isin(frozen.donor), "original_eight", "other_twelve")
    assert q.cell.is_unique and q.donor.nunique() == 20 and len(q) == mapped.umi.ge(QUERY).sum()
    return frozen, mapped, q


def inventory(mapped, out):
    original = pd.read_csv(FROZEN / "baseline_inventory.csv", dtype={"donor": str}).dropna(subset=["cell_type"])
    donors = pd.read_csv(FROZEN / "donor_inventory.csv", dtype={"donor": str}).set_index("donor")
    assert sorted(donors.index) == sorted(mapped.donor.unique())
    records, summaries = [], []
    native = None
    for threshold in (0, 1024, 2048):
        eligible = mapped[mapped.umi.ge(threshold)]
        counts = pd.crosstab(eligible.donor, eligible.cell_type).reindex(index=donors.index, columns=LABELS, fill_value=0)
        if threshold in (0, 2048):
            field = "target" if threshold == 0 else "candidate"
            expected = original.groupby(["donor", "cell_type"])[field].sum().unstack(fill_value=0).loc[donors.index, list(LABELS)]
            np.testing.assert_array_equal(counts, expected)
            np.testing.assert_array_equal(counts.sum(axis=1), donors[field])
        if threshold == 0:
            native = counts
        total, present = counts.sum(axis=1), counts.gt(0).sum(axis=1)
        complete, size_ok = present.eq(C), total.ge(400)
        passed = complete & size_ok
        lost = (native.gt(0) & counts.eq(0)).sum(axis=1)
        if threshold == 2048:
            np.testing.assert_array_equal(present, donors.types_at_depth)
            np.testing.assert_array_equal(passed, donors.eligible_donor)
            np.testing.assert_array_equal(donors.panel, mapped.loc[mapped.frozen].groupby("donor").size().reindex(donors.index, fill_value=0))
        for d, r in counts.iterrows():
            records.append(dict(donor=d, min_native_umi=threshold, **r.to_dict(), cells=total[d], types=present[d],
                                missing_before_depth=C-native.loc[d].gt(0).sum(), types_lost_to_depth=lost[d],
                                passes_400=size_ok[d], passes_six=complete[d], passes_both=passed[d], frozen_donor=donors.at[d,"selected_donor"]))
        summaries.append(dict(min_native_umi=threshold, donors=len(counts), cells=total.sum(), donors_six_types=complete.sum(),
                              donors_at_least_400=size_ok.sum(), donors_pass_both=passed.sum(), donors_any_native_absence=native.eq(0).any(axis=1).sum(),
                              donors_losing_any_type_to_depth=lost.gt(0).sum(), donors_full_native_but_missing_at_depth=(native.gt(0).all(axis=1)&~complete).sum(),
                              donors_size_only_failure=(complete&~size_ok).sum(), donors_types_only_failure=(~complete&size_ok).sum(),
                              donors_both_failures=(~complete&~size_ok).sum()))
    pd.DataFrame(records).to_csv(out / "threshold_inventory.csv", index=False)
    pd.DataFrame(summaries).to_csv(out / "threshold_summary.csv", index=False)


def fit(frozen, q, out):
    x = sparse.load_npz(FROZEN / "counts.npz")
    xq = sparse.vstack([x, sparse.load_npz(ADD / "additional_counts.npz")], format="csr")
    assert xq.has_canonical_format and np.issubdtype(xq.dtype, np.integer) and (xq.data >= 0).all()
    totals = row_sum(xq)
    np.testing.assert_array_equal(totals, q.umi)
    # Original row indices/seed reproduce the archived 1024 center exactly. Keys
    # for additional rows follow the frozen prefix in source raw barcode order.
    z = raw_ladder(xq, totals, q.index.to_numpy(), [QUERY], 1, 0, seed=67081)[QUERY]
    assert (row_sum(z) == QUERY).all()
    norm = transform(z, row_sum(z), "sqrt", 10000)
    groups = q.groupby("donor", sort=True).indices
    query = {d: norm[ix].tocsc() for d, ix in groups.items()}
    del xq, z, norm
    y = pd.Categorical(q.cell_type, categories=LABELS).codes.astype(np.int64)
    donors, strata = q.donor.to_numpy(), q.stratum.to_numpy()
    original = set(frozen.donor)
    for draw in DRAWS:
        chosen, folds = allocations(frozen, draw-1)
        # Keep the intermediate 1024 step on the frozen descending training ladder.
        train = raw_ladder(x, totals[:len(frozen)], chosen, [2048, 1024, 512], 3, draw-1, seed=67081)
        records = []
        for held, order in folds.items():
            for n in ARMS:
                ix = order[:n]
                ids = chosen[ix]
                depth = BUDGET // n
                z = train[depth][ix]
                assert np.unique(ids).size == n and not (donors[ids] == held).any() and (row_sum(z) == depth).all()
                xt, feat, _, _ = features_for(z, "sqrt")
                pca, lr, _ = classifier(xt, y[ids])
                base = dict(draw=draw, held_fold=held, n=n, depth=depth, budget_umi=BUDGET, query_umi=QUERY,
                            train_class_support=vector(np.bincount(y[ids], minlength=C)),
                            train_donor_support=vector([(donors[ids] == d).sum() for d in sorted(original)]))
                for donor, rows in groups.items():
                    if donor in original and donor != held:
                        continue
                    assert not (donors[ids] == donor).any()
                    pred = lr.predict(pca.transform(query[donor][:, feat].toarray().astype(np.float64)))
                    for stratum in (LOW, HIGH):
                        mask = strata[rows] == stratum
                        cm = np.bincount(y[rows][mask]*C + pred[mask], minlength=C*C)
                        records.append(dict(**base, donor=donor, stratum=stratum, test_cells=mask.sum(), confusion=vector(cm)))
        path = out / f"draw_{draw:02d}.csv.gz"
        pd.DataFrame(records).to_csv(path, index=False, compression={"method":"gzip", "mtime":0})
        print(path, flush=True)


def audit_draws(frozen, q, source):
    original = sorted(frozen.donor.unique())
    target = q.groupby("donor").target.first()
    truth = pd.crosstab([q.donor, q.stratum], q.cell_type).reindex(columns=LABELS, fill_value=0)
    expected = {(held, donor, n, s) for held in original for donor in target.index if donor == held or donor not in original
                for n in ARMS for s in (HIGH, LOW)}
    y = pd.Categorical(frozen.cell_type, categories=LABELS).codes
    donors = frozen.donor.to_numpy()
    assert {p.name for p in source.glob("draw_*.csv.gz")} == {f"draw_{d:02d}.csv.gz" for d in DRAWS}
    all_scores = []
    for draw in DRAWS:
        name = f"draw_{draw:02d}.csv.gz"
        g = pd.read_csv(source / name, dtype={"donor":str, "held_fold":str})
        assert len(g) == len(expected) and set(g[["held_fold","donor","n","stratum"]].itertuples(index=False,name=None)) == expected
        assert g.draw.eq(draw).all() and g.budget_umi.eq(BUDGET).all() and (g.depth*g.n).eq(BUDGET).all() and g.query_umi.eq(QUERY).all()
        frozen_draw = pd.read_csv(ARCHIVE / name, dtype={"donor":str}, usecols=["donor","model","budget_umi","policy","n","confusion","train_class_support","train_donor_support"])
        anchor = frozen_draw.query("model == 'logistic' and budget_umi == @BUDGET and policy == 'fixed_1024'").set_index(["donor","n"],verify_integrity=True)
        base = g[g.donor.eq(g.held_fold)&g.stratum.eq(HIGH)].set_index(["donor","n"])
        fields = ["confusion","train_class_support","train_donor_support"]
        pd.testing.assert_frame_equal(base[fields].sort_index(), anchor[fields].sort_index())
        chosen, folds = allocations(frozen, draw-1)
        cm = unpack(g.confusion, C*C).reshape(-1,C,C)
        train = unpack(g.train_class_support, C)
        train_donors = unpack(g.train_donor_support, len(original))
        assert not ((cm.sum(axis=1)>0)&(train==0)).any()
        np.testing.assert_array_equal(cm.sum(axis=(1,2)), g.test_cells)
        np.testing.assert_array_equal(cm.sum(axis=2), truth.loc[pd.MultiIndex.from_frame(g[["donor","stratum"]])])
        assert g.test_cells.gt(0).all()
        for (held,n), ix in g.groupby(["held_fold","n"]).indices.items():
            ids = chosen[folds[held][:n]]
            assert not set(donors[ids]) & set(g.iloc[ix].donor) and np.unique(ids).size == n
            assert (train[ix] == np.bincount(y[ids], minlength=C)).all()
            assert (train_donors[ix] == [(donors[ids] == d).sum() for d in original]).all()
        for (held, donor, n), ix in g.groupby(["held_fold","donor","n"]).indices.items():
            for s, m in [*(zip(g.stratum.iloc[ix], cm[ix], strict=True)), (ALL, cm[ix].sum(axis=0))]:
                support, predicted, correct = m.sum(axis=1), m.sum(axis=0), m.diagonal()
                keep = support > 0
                all_scores.append(dict(target=target[donor], stratum=s, donor=donor, draw=draw, held_fold=held, n=n,
                                       test_cells=m.sum(), types=keep.sum(), accuracy=correct.sum()/m.sum(),
                                       present_macro_f1=np.mean(2*correct[keep]/(support[keep]+predicted[keep])),
                                       present_macro_recall=np.mean(correct[keep]/support[keep])))
    return pd.DataFrame(all_scores)


def summarize(frozen, mapped, q, source, out):
    frame = audit_draws(frozen, q, source)
    out.mkdir(parents=True, exist_ok=True)
    inventory(mapped, out)
    keys = ["target","stratum","donor"]
    by_arm = frame.groupby(keys+["n"])[list(METRICS)].mean().unstack("n")
    by_arm.columns = [f"{metric}_{n}" for metric,n in by_arm.columns]
    for metric in METRICS:
        by_arm[f"{metric}_delta"] = by_arm[f"{metric}_400"] - by_arm[f"{metric}_100"]
    design = frame[frame.n.eq(100)].groupby(keys).agg(cells=("test_cells","first"), types=("types","first"), fits_per_arm=("held_fold","size"))
    assert (frame.groupby(keys)[["test_cells","types"]].nunique() == 1).all().all()
    donor = design.join(by_arm)
    donor.to_csv(out / "donor_contrasts.csv")
    summary = []
    for (target,s), block in donor.groupby(level=["target","stratum"]):
        summary.append(dict(target=target, stratum=s, donors=len(block), cells=block.cells.sum(), donors_all_six=block.types.eq(C).sum(),
                            draws=len(DRAWS), fits_per_arm_per_donor=block.fits_per_arm.iloc[0], **block[by_arm.columns].mean().to_dict(),
                            **{f"{metric}_donors_positive":block[f"{metric}_delta"].gt(0).sum() for metric in METRICS}))
    pd.DataFrame(summary).to_csv(out / "contrasts.csv", index=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=OUT)
    p.add_argument("--summarize-only", action="store_true")
    p.add_argument("--draws-from", type=Path)
    args = p.parse_args()
    if args.draws_from and not args.summarize_only:
        p.error("--draws-from requires --summarize-only")
    frozen, mapped, q = panel()
    with threadpool_limits(1):
        if not args.summarize_only:
            args.output.mkdir(parents=True, exist_ok=True)
            if any(args.output.iterdir()):
                p.error("Cold fits require an empty output directory")
            fit(frozen, q, args.output)
        summarize(frozen, mapped, q, args.draws_from or args.output, args.output)


if __name__ == "__main__":
    main()
