"""Post-review T-cell query policies; no classifier fitting or outcome-based tuning.

fixed_2048 vs cap_2048: both arms receive the identical archived library or
use min(2048, training depth) molecules from that library, respectively.
The comparison changes the observation policy, not the training fits.

blood_queries.make_queries nests 256 within 1024 within 2048. In a *separate*
branch classifier_robustness.bank nests 16/32/64/128/512 within 2048. Thus
cap_depths_1024 uses the right depths on the same cells but not necessarily
literal subsets of the fixed_1024 realization. common_shallow/deep instead
use identical queries for both arms, at one or the other training depth.

The separate 25,600-UMI oracle reproduces the reviewer's max of two *arm
means* using held-out outcomes. It is neither the deterministic cap rule nor
an unbiased estimate of a deployable policy. Do not select per fold or cell.
"""
import numpy as np
import pandas as pd
from classifier_robustness import (
    BUDGETS, DRAWS, MIN_DELTA, MIN_DONORS, MODELS, OUT, ROWS_PER_DRAW,
    arm_summary, load,
)
from summarize_models import STATS, paired_stats

GROUP = ["model", "budget_umi"]
PAIR = ["draw", "donor"]
ARMS = (100, 400)
FIXED = (256, 1024, 2048)


def policy_rows():
    z = load(DRAWS, ROWS_PER_DRAW)
    assert (z.n * z.depth == z.budget_umi).all()
    keys = GROUP + ["n"] + PAIR
    conditions = [f"fixed_{q}" for q in FIXED] + ["common_shallow", "common_deep"]
    full = pd.MultiIndex.from_product(
        [MODELS, BUDGETS, ARMS, range(1, 9), [f"P{i}" for i in range(1, 9)], conditions],
        names=keys + ["query_condition"],
    )
    actual = pd.MultiIndex.from_frame(z[full.names])
    assert actual.is_unique and len(actual) == len(full) and full.difference(actual).empty
    desired = {f"fixed_{q}": q for q in FIXED}
    desired.update(common_shallow=z.budget_umi // 400, common_deep=z.budget_umi // 100)
    for name, depth in desired.items():
        at = z.query_condition.eq(name)
        assert z.query_umi[at].eq(depth if np.isscalar(depth) else depth[at]).all()

    # At coincident depths, e.g. common_deep=256 at budget 25,600, the
    # stored rows are aliases of one prediction, not additional replicates.
    depth_keys = keys + ["query_umi"]
    aliases = z[z.duplicated(depth_keys, keep=False)]
    measures = ["confusion", "macro_f1", "top_class_share", "chance_prior", "chance_uniform"]
    assert aliases.groupby(depth_keys)[measures].nunique(dropna=False).eq(1).all().all()
    assert z[measures].notna().all().all()
    by_depth = z.drop_duplicates(depth_keys)
    selected = [z.rename(columns={"query_condition": "policy"})]
    for available, policy in [(1024, "cap_depths_1024"), (2048, "cap_2048")]:
        mask = by_depth.query_umi.eq(np.minimum(available, by_depth.depth))
        r = by_depth.loc[mask].assign(policy=policy)
        assert len(r) == len(full) // len(conditions) and not r.duplicated(keys).any()
        selected.append(r.drop(columns="query_condition"))
    return pd.concat(selected, ignore_index=True)


def analyze(z):
    summaries = []
    for (model, budget, policy), g in z.groupby(GROUP + ["policy"]):
        p = g.pivot(index=PAIR, columns="n", values="macro_f1")
        assert len(p) == 64 and not p.isna().any().any()
        delta = p[400] - p[100]
        stats = dict(zip(STATS, paired_stats(delta)))
        neg = int(delta.groupby(level="donor").mean().lt(0).sum())
        row = dict(model=model, budget_umi=budget, policy=policy, paired_folds=len(p), **stats, donors_negative=neg)
        for n in ARMS:
            arm = g[g.n.eq(n)]
            assert arm.query_umi.nunique() == 1
            summary = arm_summary(arm)
            row[f"query_umi_{n}"] = int(arm.query_umi.iloc[0])
            row[f"f1_{n}"] = summary["macro_f1"]
            for field in ("chance_prior", "above_chance", "donors_above_chance", "top_class_share", "functional"):
                row[f"{field}_{n}"] = summary[field]
        both = row["functional_100"] and row["functional_400"]
        pos = stats["donors_positive"]
        pref = 0
        if both and stats["delta"] >= MIN_DELTA and pos >= MIN_DONORS:
            pref = 400
        elif both and stats["delta"] <= -MIN_DELTA and neg >= MIN_DONORS:
            pref = 100
        summaries.append(dict(**row, both_functional=both, preference_both=pref))
    return pd.DataFrame(summaries)


def policy_changes(z):
    """Paired change of the signed allocation gap on introducing the cap."""
    rows = []
    for (model, budget), g in z.groupby(GROUP):
        p = g.pivot(index=PAIR, columns=["policy", "n"], values="macro_f1")
        assert len(p) == 64 and not p.isna().any().any()
        for cap, fixed in [("cap_2048", "fixed_2048"), ("cap_depths_1024", "fixed_1024")]:
            a = p[cap] - p[fixed]
            diff = a[400] - a[100]
            rows.append(dict(model=model, budget_umi=budget, capped=cap, fixed=fixed,
                             paired_folds=len(diff), change_f1_100=a[100].mean(), change_f1_400=a[400].mean(),
                             **dict(zip(STATS, paired_stats(diff)))))
    return pd.DataFrame(rows)


def review_oracle(summary):
    rows = []
    for model, g in summary[summary.budget_umi.eq(25600)].groupby("model"):
        s = g.set_index("policy").loc[["fixed_1024", "cap_depths_1024"]]
        a, b = (s[f"f1_{n}"].idxmax() for n in ARMS)
        rows.append(dict(model=model, budget_umi=25600,
                         fixed_1024_delta=s.loc["fixed_1024", "delta"], cap_depths_delta=s.loc["cap_depths_1024", "delta"],
                         selected_query_umi_100=s.loc[a, "query_umi_100"], selected_query_umi_400=s.loc[b, "query_umi_400"],
                         oracle_f1_100=s.loc[a, "f1_100"], oracle_f1_400=s.loc[b, "f1_400"],
                         oracle_delta=s.loc[b, "f1_400"] - s.loc[a, "f1_100"]))
    return pd.DataFrame(rows)


def main():
    z = policy_rows()
    s = analyze(z)
    changes = policy_changes(z)
    oracle = review_oracle(s)
    s.to_csv(OUT / "matched_query_contrasts.csv", index=False)
    changes.to_csv(OUT / "matched_query_changes.csv", index=False)
    oracle.to_csv(OUT / "matched_review_oracle.csv", index=False)
    print(f"Summarized {len(s)} paired contrasts, {len(changes)} policy changes and {len(oracle)} descriptive oracle contrasts.")


if __name__ == "__main__":
    main()
