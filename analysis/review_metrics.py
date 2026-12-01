"""Retrospective metric sensitivity of the 100/400 T-cell comparisons; no model fits.

Read each policy from *its cohort's* prediction archive. There is no matching on
numeric query depth across studies. For Hao-eight, matched_queries checks the
aliases and constructs the per-arm caps from the correct archived predictions;
cap_depths_1024 matches depths, not necessarily subsets of the 1024 realization.
The other two cohorts used their own single nested bank. Nothing here changes
the primary macro-F1 gate or defines a gate for either alternative metric.
"""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from blood import TYPES
from classifier_robustness import BUDGETS, MARGIN, MIN_DELTA, MODELS
from core import PAN_TYPES, SEED
from matched_queries import policy_rows
from paths import DATA, ROOT
from replication_summary import ARMS, COHORTS, DRAWS, LABELS, POLICIES, allocations, metadata, query_depths, unpack

HAO8 = "hao_eight"
GROUP = ["model", "budget_umi", "policy"]
FOLD = ["draw", "donor"]
METRICS = ["macro_f1", "balanced_accuracy", "accuracy_micro_f1"]
REPLICATION = ROOT / "results/replication"


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)


def supports(m, labels):
    """Query support for distinct cells; train support for each draw's nested references."""
    truth = pd.crosstab(m.donor, m.cell_type).loc[:, list(labels)]
    groups = m.groupby("donor", sort=True).indices
    y = pd.Categorical(m.cell_type, categories=labels).codes
    assert (y >= 0).all() and (truth > 0).all().all()
    rows = []
    for draw in DRAWS:
        chosen, folds = allocations(m, draw - 1)
        for donor, order in folds.items():
            for n in ARMS:
                ids = chosen[order[:n]]
                assert len(np.unique(ids)) == n and not np.isin(ids, groups[donor]).any()
                rows.append((draw, donor, n, *np.bincount(y[ids], minlength=len(labels))))
    train = pd.DataFrame(rows, columns=[*FOLD, "n", *labels]).set_index([*FOLD, "n"])
    return truth, train


def observed(cohort):
    if cohort == HAO8:
        m = pd.read_csv(DATA / "blood_cells.csv", dtype={"donor": str}).rename(columns={"celltype.l2": "cell_type"})
        return m, TYPES, policy_rows(), (*POLICIES, "cap_depths_1024")
    frames = []
    for draw in DRAWS:
        z = pd.read_csv(REPLICATION / cohort / f"draw_{draw:02d}.csv.gz", dtype={"donor": str})
        assert z.draw.eq(draw).all() and z.cohort.eq(cohort).all()
        frames.append(z)
    return metadata(cohort), LABELS, pd.concat(frames, ignore_index=True), POLICIES


def score(z, labels, truth, train, policies):
    """Compute every metric from its own confusion, before either draw or donor averaging."""
    key = GROUP + FOLD + ["n"]
    expected = pd.MultiIndex.from_product([MODELS, BUDGETS, policies, DRAWS, truth.index, ARMS], names=key)
    actual = pd.MultiIndex.from_frame(z[key])
    assert actual.is_unique and len(actual) == len(expected) and expected.difference(actual).empty
    assert (z.depth * z.n == z.budget_umi).all()
    for (n, budget, policy), group in z.groupby(["n", "budget_umi", "policy"]):
        q = min(1024, budget // n) if policy == "cap_depths_1024" else query_depths(n, budget)[policy]
        assert group.query_umi.eq(q).all()
    c = len(labels)
    cm = unpack(z.confusion, c*c).reshape(-1, c, c)
    observed, predicted = cm.sum(2), cm.sum(1)
    tp = cm.diagonal(axis1=1, axis2=2)
    np.testing.assert_array_equal(observed, truth.loc[z.donor].to_numpy())
    selected = train.loc[pd.MultiIndex.from_frame(z[[*FOLD, "n"]])].to_numpy()
    if "train_class_support" in z:
        np.testing.assert_array_equal(selected, unpack(z.train_class_support, c))
    assert not ((selected == 0) & (predicted > 0)).any()
    p, q = observed / observed.sum(1)[:, None], selected / z.n.to_numpy()[:, None]
    prior = (2*p*q / (p+q)).mean(1)
    f1 = 2*tp / (observed + predicted)
    macro, ba = f1.mean(1), (tp / observed).mean(1)
    close(prior, z.chance_prior)
    close(macro, z.macro_f1)
    close(ba, z.balanced_accuracy)
    result = z[[*key, "query_umi"]].assign(macro_f1=macro, balanced_accuracy=ba,
                  accuracy_micro_f1=tp.sum(1)/observed.sum(1), chance_prior=prior)
    result[list(labels)] = f1
    return result


def paired(frame, outcomes):
    """One record per model/budget/policy/donor/outcome. First difference within draw."""
    arms = frame.pivot(index=GROUP + FOLD, columns="n", values=outcomes)
    a, b = (arms.xs(n, axis=1, level="n") for n in ARMS)
    assert a.notna().all().all() and b.notna().all().all()
    donor = GROUP + ["donor"]
    by_donor = pd.concat({"score_100": a, "score_400": b, "delta": b-a}, axis=1).groupby(donor).mean()
    by_donor.columns.names = ["stat", "outcome"]
    return by_donor.stack("outcome", future_stack=True).reset_index().rename_axis(columns=None)


def summarize(d):
    keys = [*GROUP, "outcome"]
    group = d.groupby(keys).delta
    d["leave_one_out"] = (group.transform("sum") - d.delta) / (group.transform("size") - 1)
    return d.assign(positive=d.delta.gt(0), negative=d.delta.lt(0)).groupby(keys, as_index=False).agg(
        score_100=("score_100", "mean"), score_400=("score_400", "mean"), delta=("delta", "mean"),
        donors=("donor", "size"), donors_positive=("positive", "sum"), donors_negative=("negative", "sum"),
        donor_min=("delta", "min"), donor_max=("delta", "max"),
        leave_one_min=("leave_one_out", "min"), leave_one_max=("leave_one_out", "max"))


def gate(cohort, frame, s):
    # Exactly the two-arm replication/matched-query rule, *only* on macro-F1.
    g = s[s.outcome.eq("macro_f1")].set_index(GROUP).drop(columns="outcome").copy()
    g["minimum_agree"] = np.ceil(7 * g.donors / 8).astype(int)
    dm = frame.groupby(GROUP + ["n", "donor"])[["macro_f1", "chance_prior"]].mean()
    margin = dm.macro_f1 - dm.chance_prior
    for n in ARMS:
        m = margin.xs(n, level="n").groupby(GROUP)
        g[f"above_chance_{n}"] = m.mean()
        g[f"donors_above_chance_{n}"] = margin.xs(n, level="n").gt(0).groupby(GROUP).sum()
        g[f"functional_{n}"] = g[f"above_chance_{n}"].ge(MARGIN) & g[f"donors_above_chance_{n}"].ge(g.minimum_agree)
    both = g.functional_100 & g.functional_400
    g["preference_both"] = np.select([both & g.delta.ge(MIN_DELTA) & g.donors_positive.ge(g.minimum_agree),
                                      both & g.delta.le(-MIN_DELTA) & g.donors_negative.ge(g.minimum_agree)], [400, 100], 0)
    old = (pd.read_csv(ROOT / "results/models/matched_query_contrasts.csv") if cohort == HAO8
           else pd.read_csv(REPLICATION / "contrasts.csv").query("cohort == @cohort"))
    old = old.rename(columns={"f1_100": "score_100", "f1_400": "score_400"}).set_index(GROUP)
    assert g.index.is_unique and old.index.is_unique and set(g.index) == set(old.index)
    for col in ["score_100", "score_400", "delta", "donor_min", "donor_max", "leave_one_min", "leave_one_max",
                "donors_positive", "donors_negative", "functional_100", "functional_400", "preference_both"]:
        close(g[col], old.loc[g.index, col])
    return g.reset_index()


def pancreas_sampling(m):
    """Replay just the sampling step in pancreas.run, not thinning or classifier fitting."""
    groups = m.groupby("donor", sort=True).indices
    picked = {h: [] for h in groups}
    for repeat in range(20):
        rng = np.random.default_rng([SEED, 2, repeat])
        for h, ids in groups.items():
            picked[h].append(rng.choice(ids, 60, replace=False))
    rows = []
    for h, draws in picked.items():
        for per in (15, 60):
            a = [set(d[:per]) for d in draws]
            pairwise = [len(u & v) for u, v in combinations(a, 2)]
            rows.append(dict(donor=h, available=len(groups[h]), cells_per_training_draw=per, draws=len(a),
                             fraction_selected_per_draw=per / len(groups[h]), distinct_ever_drawn=len(set.union(*a)),
                             same_cells_in_every_draw=len(set.intersection(*a)), pair_overlap_min=min(pairwise),
                             pair_overlap_mean=np.mean(pairwise), pair_overlap_max=max(pairwise)))
    return pd.DataFrame(rows)


def support_table(truth, cohort):
    z = truth.rename_axis(index="donor", columns="subtype").stack().rename("query_support").reset_index()
    z["query_cells_in_donor"] = z.groupby("donor").query_support.transform("sum")
    z["macro_class_weight_within_donor"] = 1 / len(truth.columns)
    return z.assign(cohort=cohort)


def analyze(out):
    tables = {}
    def add(name, frame, cohort):
        tables.setdefault(name, []).append(frame.assign(cohort=cohort))
    for cohort in (HAO8, *COHORTS):
        m, labels, z, policies = observed(cohort)
        truth, train = supports(m, labels)
        frame = score(z, labels, truth, train, policies)
        info = frame.groupby(GROUP + ["n"]).query_umi.first().unstack("n").add_prefix("query_umi_").reset_index()
        donors = paired(frame, [*METRICS, *labels])
        summary = summarize(donors).merge(info, on=GROUP, validate="many_to_one")
        gates = gate(cohort, frame, summary)
        overall = summary[summary.outcome.isin(METRICS)].rename(columns={"outcome": "metric"})
        add("contrasts", overall, cohort)
        add("donor_contrasts", donors[donors.outcome.isin(METRICS)].rename(columns={"outcome": "metric"}), cohort)
        add("macro_gates", gates, cohort)
        primary = overall[overall.model.eq("logistic") & overall.budget_umi.isin([25600, 204800]) &
                          overall.policy.isin(["fixed_1024", "fixed_2048", "cap_2048"])]
        add("primary_logistic", primary, cohort)
        classes = summary[summary.outcome.isin(labels)].rename(columns={"outcome": "subtype"}).copy()
        classes["distinct_test_cells_of_subtype"] = classes.subtype.map(truth.sum())
        classes["contribution_to_macro_delta"] = classes.delta / len(labels)
        close(classes.groupby(GROUP).contribution_to_macro_delta.sum(), gates.set_index(GROUP).delta)
        add("class_f1", classes, cohort)
        # Include the donor-specific class scores for the highlighted logistic comparisons.
        class_dm = donors[donors.outcome.isin(labels) & donors.model.eq("logistic") &
                          donors.budget_umi.isin([25600, 204800])].rename(columns={"outcome": "subtype"})
        inventory = support_table(truth, cohort)
        add("donor_logistic_class_f1", class_dm.merge(inventory[["donor", "subtype", "query_support"]],
            on=["donor", "subtype"], validate="many_to_one"), cohort)
        add("query_support", inventory, cohort)
        counts = train.rename_axis(columns="subtype").stack().rename("cells").reset_index()
        coverage = counts.assign(absent=counts.cells.eq(0)).groupby(["n", "subtype"], as_index=False).agg(
            folds=("cells", "size"), mean_train_cells=("cells", "mean"), min_train_cells=("cells", "min"),
            max_train_cells=("cells", "max"), folds_absent=("absent", "sum"))
        add("training_coverage", coverage, cohort)
    pan = pd.read_csv(DATA / "pancreas/cells.csv")
    add("query_support", support_table(pd.crosstab(pan.donor, pan.cell_type).loc[:, list(PAN_TYPES)], "pancreas"), "pancreas")
    add("pancreas_sampling", pancreas_sampling(pan), "pancreas")
    out.mkdir(parents=True, exist_ok=True)
    for name, parts in tables.items():
        table = pd.concat(parts, ignore_index=True)
        table = table[["cohort", *table.columns.drop("cohort")]]
        table.to_csv(out / f"{name}.csv", index=False)
        print(f"{name}: {len(table)} rows")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT / "results/review_metrics")
    analyze(p.parse_args().output)
