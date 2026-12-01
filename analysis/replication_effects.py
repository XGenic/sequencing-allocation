"""Retrospective high-budget fixed-query effects, conditional on the archived fits.

review_metrics computes class F1 on each full confusion, differences the two
arms within draw and held-out donor, then averages the eight draws per donor.
Here omission changes only which of those F1 terms enter the macro average:
all predictions, including false positives from omitted true types, stand.
The reviewer-defined sparse set is a fixed list, not a cohort-specific cutoff.

For the two independent six-label cohorts we resample whole donors, separately
with replacement in each cohort, sharing the sampled indices across methods and
query depths within cohort. Report unadjusted percentile ranges of mean paired
gaps and of Kotliarov minus Hao; do not refit, pool cells, or pair cohorts by
donor number. These descriptive ranges condition on the overlapping training
folds and selected panels, not a confidence guarantee or test of equivalence.
They do not change the prespecified agreement/functionality gates.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from paths import ROOT

BUDGET = 204800
POLICIES = ("fixed_1024", "fixed_2048")
SIX = ("hao_six", "kotliarov_six")
LABELS = {"CD4 Naive", "CD4 TCM", "CD4 TEM", "CD8 Naive", "CD8 TCM", "CD8 TEM"}
PANELS = {"hao_eight": LABELS | {"Treg", "MAIT"}, **dict.fromkeys(SIX, LABELS)}
SPARSE = {"CD4 TEM", "CD8 TCM", "Treg", "MAIT"}
SCORES = ["score_100", "score_400", "delta"]
KEY = ["cohort", "model", "budget_umi", "policy"]
REPLICATES = 100_000
SEED = 67081


def high_budget(frame):
    return frame[frame.budget_umi.eq(BUDGET) & frame.policy.isin(POLICIES)].copy()


def close(a, b):
    np.testing.assert_allclose(a, b, atol=1e-12, rtol=0)


def omissions(classes, donors, gates):
    by_donor = []
    for cohort, labels in PANELS.items():
        panel = classes[classes.cohort.eq(cohort)]
        assert panel.model.eq("logistic").all()
        keys = [*KEY, "donor"]
        assert not panel.duplicated(keys + ["subtype"]).any()
        assert set(panel.policy) == set(POLICIES) and panel.groupby("policy").donor.nunique().eq(8).all()
        assert panel.groupby(keys).subtype.agg(set).apply(lambda s: s == labels).all()
        close(panel.score_400 - panel.score_100, panel.delta)
        for name, removed in [("all", set()), ("omit_cd4_tem", {"CD4 TEM"}), ("omit_sparse_set", labels & SPARSE)]:
            retained = panel[~panel.subtype.isin(removed)]
            means = retained.groupby(keys, as_index=False)[SCORES].mean()
            means["class_average"] = name
            means["omitted_types"] = ";".join(sorted(removed))
            means["retained_types"] = len(labels - removed)
            by_donor.append(means)
    d = pd.concat(by_donor, ignore_index=True)
    groups = [*KEY, "class_average", "omitted_types", "retained_types"]
    summary = d.assign(positive=d.delta.gt(0)).groupby(groups, as_index=False).agg(
        score_100=("score_100", "mean"), score_400=("score_400", "mean"), delta=("delta", "mean"),
        donors=("donor", "size"), donors_positive=("positive", "sum"))
    # Audit both the unchanged donor-level outcomes and the frozen headline scores.
    for frame, ref, keys, cols in [
        (d, donors, [*KEY, "donor"], SCORES),
        (summary, gates, KEY, [*SCORES, "donors", "donors_positive"]),
    ]:
        actual = frame[frame.class_average.eq("all")].set_index(keys).sort_index()
        expected = ref[ref.model.eq("logistic")].set_index(keys).sort_index()
        pd.testing.assert_index_equal(actual.index, expected.index)
        close(actual[cols], expected[cols])
    return d[[*groups, "donor", *SCORES]], summary


def donor_bootstrap(donors, gates):
    # One independent PCG64 child stream per cohort in SIX order; sort donors
    # explicitly. No draws, labels, methods or individual cells are resampled.
    resamples = {}
    for cohort, seed in zip(SIX, np.random.SeedSequence(SEED).spawn(2), strict=True):
        names = sorted(donors.loc[donors.cohort.eq(cohort), "donor"].unique())
        rng = np.random.Generator(np.random.PCG64(seed))
        n = len(names)
        resamples[cohort] = (names, rng.integers(n, size=(REPLICATES, n)))
    rows = []
    for (model, policy), group in gates[gates.cohort.isin(SIX)].groupby(["model", "policy"]):
        assert set(group.cohort) == set(SIX) and len(group) == 2
        if not (group.functional_100 & group.functional_400).all():
            continue  # Report all methods with two functional arms in both panels.
        point, draws = {}, {}
        row = dict(model=model, budget_umi=BUDGET, policy=policy, resamples=REPLICATES, seed=SEED)
        for cohort in SIX:
            z = donors[donors.cohort.eq(cohort) & donors.model.eq(model) & donors.policy.eq(policy)]
            names, idx = resamples[cohort]
            delta = z.set_index("donor").loc[names, "delta"].to_numpy()
            assert delta.shape == (len(names),)
            row[f"{cohort}_donors"] = len(names)
            point[cohort] = delta.mean()
            close(point[cohort], group.loc[group.cohort.eq(cohort), "delta"].item())
            draws[cohort] = delta[idx].mean(axis=1)
        diff = "kotliarov_minus_hao"
        point[diff] = point[SIX[1]] - point[SIX[0]]
        draws[diff] = draws[SIX[1]] - draws[SIX[0]]
        for comparison, estimate in point.items():
            row[f"{comparison}_delta"] = estimate
            row[f"{comparison}_p025"], row[f"{comparison}_p975"] = np.percentile(
                draws[comparison], [2.5, 97.5], method="linear")
        rows.append(row)
    return pd.DataFrame(rows)


def class_support(query, train):
    q = query[query.cohort.isin(PANELS)].copy()
    assert not q.duplicated(["cohort", "donor", "subtype"]).any()
    keys = ["cohort", "subtype"]
    counts = q.assign(small=q.query_support.between(1, 10)).groupby(keys, as_index=False).agg(
        query_donors=("donor", "size"), query_donors_with_1_to_10=("small", "sum"),
        min_query_cells=("query_support", "min"), max_query_cells=("query_support", "max"))
    table = train.merge(counts, on=keys, validate="many_to_one")
    return table.assign(in_sparse_set=table.subtype.isin(SPARSE))


def analyze(source, output):
    def read(name):
        return pd.read_csv(source / f"{name}.csv", dtype={"donor": str})

    classes = high_budget(read("donor_logistic_class_f1"))
    donors = high_budget(read("donor_contrasts"))
    donors = donors[donors.metric.eq("macro_f1")]
    gates = high_budget(read("macro_gates"))
    d, summary = omissions(classes, donors, gates)
    tables = {"omission_by_donor": d, "omission_summary": summary, "donor_bootstrap": donor_bootstrap(donors, gates),
              "class_support": class_support(read("query_support"), read("training_coverage"))}
    output.mkdir(exist_ok=True, parents=True)
    for name, frame in tables.items():
        frame.to_csv(output / f"{name}.csv", index=False)
        print(f"{name}: {len(frame)} rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "results/review_metrics")
    parser.add_argument("--output", type=Path, default=ROOT / "results/replication_effects")
    args = parser.parse_args()
    analyze(args.input, args.output)
