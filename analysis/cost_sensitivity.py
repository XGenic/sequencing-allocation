"""Post-review $100 sensitivities. Read archived scores; never refit or extrapolate F1."""
from itertools import zip_longest

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from blood import TYPES
from extended_cost import PER_CELL, PER_PAIR
from paths import DATA, RESULTS, ROOT
from summarize_models import paired_stats, STATS

OUT = ROOT / "results/models"
DONORS = tuple(f"P{i}" for i in range(1, 9))
GROUPS = {"P1-P4": DONORS[:4], "P5-P8": DONORS[4:], "All": DONORS}
ARMS = {4096: 363, 7500: 192}
RARE = ("Treg", "MAIT")  # The two sparsest subtypes in the strict capped panel.


def export(frame, name):
    frame.to_csv(OUT / f"cost_{name}.csv", index=False)


def paired_confusions():
    files = sorted((OUT / "robustness_cost_draws").glob("draw_*.csv.gz"))
    assert len(files) == 8
    z = pd.concat([pd.read_csv(f).query("eligibility == 7500 and depth in [4096, 7500]") for f in files], ignore_index=True)
    keys = ["model", "query_umi", "draw", "donor", "depth"]
    assert not z.duplicated(keys).any() and (z.depth.map(ARMS) == z.n).all()
    assert set(z.donor) == set(DONORS) and set(z.draw) == set(range(1, 9))
    assert set(z.query_umi) == {1024, 2048} and z.model.nunique() == 7 and len(z) == 7 * 2 * 64 * 2
    cm = np.stack([np.fromstring(c, dtype=np.int64, sep=" ").reshape(8, 8) for c in z.confusion])
    support = cm.sum(axis=2)
    query = pd.read_csv(DATA / "blood_cells.csv")
    observed = pd.crosstab(query.donor, query["celltype.l2"])[list(TYPES)]
    assert np.array_equal(support, observed.loc[z.donor].to_numpy()) and (support > 0).all()
    f1 = 2 * cm.diagonal(axis1=1, axis2=2) / (support + cm.sum(axis=1))
    np.testing.assert_allclose(f1.mean(axis=1), z.macro_f1, atol=1e-12, rtol=0)
    z = pd.concat([z, pd.DataFrame(f1, columns=TYPES)], axis=1)
    reference = pd.read_csv(OUT / "robustness_cost_contrasts.csv").query("depth == 4096").set_index(["model", "query_umi"])
    functional = pd.read_csv(OUT / "robustness_cost_curves.csv").query("eligibility == 7500").set_index(["model", "query_umi", "depth"]).functional
    classes, decomposition = [], []
    for (model, q), arms in z.groupby(["model", "query_umi"]):
        p = arms.pivot(index=["draw", "donor"], columns="depth", values=list(TYPES))
        delta = p.xs(4096, axis=1, level="depth") - p.xs(7500, axis=1, level="depth")
        assert delta.shape == (64, 8) and delta.notna().all().all()
        for subtype in TYPES:
            stats = dict(zip(STATS, paired_stats(delta[subtype])))
            classes.append(dict(model=model, query_umi=q, subtype=subtype, donors=8, draws=8,
                                distinct_query_cells=int(observed[subtype].sum()), f1_363x4096=p[subtype, 4096].mean(),
                                f1_192x7500=p[subtype, 7500].mean(), **stats, contribution_to_macro=stats['delta'] / 8))
        # Each term is a signed contribution to the original 8-class macro gap, not a new 2-/5-class macro-F1.
        d = delta.mean() / len(TYPES)
        rare = d.loc[list(RARE)].sum()
        cd8 = d.loc["CD8 TEM"]
        other = d.drop([*RARE, "CD8 TEM"]).sum()
        ref = reference.loc[model, q]
        for depth, col in ((4096, 'f1_at_depth'), (7500, 'f1_at_7500')):
            np.testing.assert_allclose(p.xs(depth, axis=1, level='depth').mean().mean(), ref[col], rtol=0, atol=1e-12)
        np.testing.assert_allclose(rare + cd8 + other, ref.delta, atol=1e-12, rtol=0)
        decomposition.append(dict(model=model, query_umi=q, delta_macro=d.sum(), treg_mait_contribution=rare,
                                  cd8_tem_contribution=cd8, other_five_contribution=other, subtypes_positive=int((d > 0).sum()),
                                  functional_363x4096=functional.loc[model, q, 4096], functional_192x7500=functional.loc[model, q, 7500]))
    export(pd.DataFrame(classes), "class_f1")
    export(pd.DataFrame(decomposition), "class_decomposition")
    return z, observed


def inventories(panel):
    source = pd.read_csv(RESULTS / "tcell_eligibility.csv")
    def counts(frame, value):
        return frame.pivot_table(index="donor", columns="subtype", values=value, aggfunc="sum", fill_value=0).reindex(index=DONORS, columns=TYPES, fill_value=0)
    base = counts(source[source.min_umi == 0], "n")
    rows = []
    for pool in ARMS:
        eligible = counts(source[source.min_umi == pool], "n")
        capped = counts(panel[panel[f"pool_{pool}"]].rename(columns={"celltype.l2": "subtype"}).assign(n=1), "n")
        assert np.array_equal(capped.sum(axis=1), eligible.sum(axis=1).clip(upper=400))
        for group, members in {**{h: (h,) for h in DONORS}, **GROUPS}.items():
            metrics = {k: c.loc[list(members)].sum() for k, c in (("baseline", base), ("eligible", eligible), ("capped", capped))}
            for s in (*TYPES, "All"):
                row = dict(eligibility=pool, donors=group, subtype=s)
                for k, values in metrics.items():
                    row[k] = int(values.sum() if s == "All" else values[s])
                rows.append(row)
    export(pd.DataFrame(rows), "cohort_mix")


def training_coverage(panel, observed, z):
    """Reproduce just the cell IDs of priced_folds, verifying their priors and archived donor counts."""
    priors = z.query("model == 'logistic' and query_umi == 1024").set_index(["draw", "donor", "n"]).chance_prior
    donors = panel.donor.to_numpy()
    labels = pd.Categorical(panel["celltype.l2"], categories=TYPES).codes
    assert (labels >= 0).all()
    folds = []
    for rep in range(8):
        archive = pd.read_csv(RESULTS / "cost_draws" / f"draw_{rep+1:02d}.csv.gz").query("dollar_cap == 100 and query_umi == 1024").set_index(["min_eligible_umi", "donor", "depth"])
        rng = np.random.default_rng([482709, rep]); ranks = rng.random(len(panel))
        orders = {h: rng.permutation([d for d in DONORS if d != h]) for h in DONORS}
        for pool in ARMS:
            candidates = np.flatnonzero(panel[f"pool_{pool}"])
            by_donor = {}
            for h in DONORS:
                ids = candidates[donors[candidates] == h]
                by_donor[h] = ids[np.argsort(ranks[ids])]
            for held, order in orders.items():
                sequence = np.array([i for row in zip_longest(*(by_donor[h] for h in order)) for i in row if i is not None])
                for depth, n in ARMS.items():
                    if depth > pool:
                        continue
                    ids = sequence[:n]; train = donors[ids]; types = labels[ids]
                    counts = np.bincount(types, minlength=len(TYPES))
                    a = archive.loc[pool, held, depth]
                    assert a.n == n and np.array_equal([sum(train == h) for h in DONORS], np.fromstring(a.train_cells_P1_to_P8, sep=" ", dtype=int))
                    if pool == 7500:
                        prob = counts / n; truth = observed.loc[held].to_numpy() / observed.loc[held].sum()
                        np.testing.assert_allclose(np.mean(2 * prob * truth / (prob + truth)), priors.loc[rep+1, held, n], rtol=0, atol=1e-12)
                    early = np.bincount(types[np.isin(train, DONORS[:4])], minlength=len(TYPES))
                    for typ, count, first in zip((*TYPES, "All"), [*counts, n], [*early, early.sum()]):
                        folds.append((pool, depth, n, typ, count, first, count-first))
    folds = pd.DataFrame(folds, columns=["eligibility", "depth", "n", "subtype", "count", "P1_P4", "P5_P8"])
    summary = folds.groupby(["eligibility", "depth", "n", "subtype"], as_index=False).agg(
        paired_folds=("count", "size"), mean_train_cells=("count", "mean"), min_train_cells=("count", "min"),
        max_train_cells=("count", "max"), folds_absent=("count", lambda s: (s == 0).sum()),
        mean_cells_P1_P4=("P1_P4", "mean"), mean_cells_P5_P8=("P5_P8", "mean"))
    export(summary, "training_coverage")


def support_scenario(r, counts, change):
    """Reassign the same supporting reads among molecules at fixed total raw reads/cell.

    Minus: merge pairs of equal-support molecules; plus: split multiread molecules
    into two with floor/ceil half their support. Change is the fractional change in
    full-run *observed* molecules. Fractional histogram counts are expectations;
    scenarios are illustrative, not estimated PBMC chemistry variation.
    """
    if change == 0:
        return r, counts
    if change < 0:
        participating = -2 * change
        assert 0 <= participating <= 1
        support = np.r_[r, 2 * r]
        weight = np.r_[counts * (1 - participating), counts * participating / 2]
    else:
        multi = r >= 2
        fraction = change * counts.sum() / counts[multi].sum()
        assert 0 <= fraction <= 1
        split = counts[multi] * fraction
        support = np.r_[r, r[multi] // 2, (r[multi] + 1) // 2]
        weight = np.r_[counts * (1 - fraction * multi), split, split]
    np.testing.assert_allclose(weight.sum(), counts.sum() * (1 + change), rtol=1e-12)
    np.testing.assert_allclose(support @ weight, r @ counts, rtol=1e-12)
    return support, weight


def price_scenarios():
    hist = pd.read_csv(DATA / "calibration_histogram.csv")
    metrics = pd.read_csv(DATA / "calibration_metrics.csv", thousands=",").iloc[0]
    cells = int(metrics["Estimated Number of Cells"])
    full_pairs = int(metrics["Number of Reads"]) / cells
    baseline = pd.read_csv(RESULTS / "extended_calibration.csv").set_index("depth")
    tested_n = pd.read_csv(OUT / "robustness_cost_curves.csv").query("eligibility == 7500").groupby("depth").n.unique()
    assert all(len(n) == 1 for n in tested_n)
    rows = []
    for name, change in (("merge", -0.1), ("observed", 0.0), ("split", 0.1)):
        r, counts = support_scenario(hist.supporting_read_pairs.to_numpy(), hist.observed_umis.to_numpy(), change)
        ceiling = counts.sum() / cells
        def yield_at(f):
            return ceiling if f == 1 else (-np.expm1(r * np.log1p(-f))) @ counts / cells
        for d, original in baseline.iterrows():
            ok = d <= ceiling  # Never extrapolate beyond the full-run read budget.
            f = brentq(lambda x: yield_at(x) - d, 0, 1) if ok else np.nan
            raw = full_pairs * f
            cost = PER_CELL + raw * PER_PAIR
            n = int(np.floor(100 / cost)) if ok else None
            if ok:
                assert n * cost <= 100 < (n + 1) * cost
            tested = int(tested_n[d][0]) if d in tested_n else None
            if name == "observed":
                np.testing.assert_allclose([ceiling, raw, f, cost], [original.maximum_observed_mean_umi, original.raw_read_pairs_per_cell,
                                           original.fraction_of_calibration_run, original.cost_per_cell], rtol=1e-11, equal_nan=True)
                assert n == tested
            rows.append(dict(scenario=name, full_yield_change=change, depth=d, full_yield_umi_per_cell=ceiling,
                             full_raw_pairs_per_cell=full_pairs, within_curve=ok, fraction_of_full_reads=f,
                             raw_pairs_per_cell=raw, dollars_per_cell=cost, affordable_n_at_100=n,
                             within_pool_7500=(d <= 7500), original_tested_n=tested,
                             cost_of_original_tested_n=(tested * cost if tested is not None else np.nan),
                             same_n_as_tested=(tested is not None and n == tested)))
    table = pd.DataFrame(rows)
    for c in ("affordable_n_at_100", "original_tested_n"):
        table[c] = table[c].astype("Int64")
    export(table, "saturation_designs")


if __name__ == "__main__":
    z, observed = paired_confusions()
    panel = pd.read_csv(DATA / "high_t_cells.csv")
    inventories(panel)
    training_coverage(panel, observed, z)
    price_scenarios()
