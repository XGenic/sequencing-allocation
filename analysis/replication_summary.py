"""Reconstruct six-class metrics and paired donor-weighted contrasts from replication draws."""
import math
from pathlib import Path

import numpy as np
import pandas as pd

from blood import TYPES
from classifier_robustness import K_GRID, MARGIN, MIN_DELTA, MODELS
from model_family import BUDGETS
from paths import DATA

COHORTS = ("hao_six", "kotliarov_six")
LABELS = TYPES[:6]
C = len(LABELS)
ARMS = (100, 400)
DRAWS = range(1, 9)
POLICIES = ("fixed_256", "fixed_1024", "fixed_2048", "common_shallow", "common_deep", "cap_2048")
PAIR = ["draw", "donor"]


def metadata(cohort):
    """Preserve source row numbers for both count indexing and per-cell RNG keys."""
    if cohort == COHORTS[0]:
        m = pd.read_csv(DATA / "blood_cells.csv", dtype={"donor": str, "cell": str}).rename(columns={"celltype.l2": "cell_type"})
        m = m[m.cell_type.isin(LABELS) & m.umi.ge(2048)]
    elif cohort == COHORTS[1]:
        m = pd.read_csv(DATA / "replication/cells.csv", dtype={"donor": str, "cell": str})
    else:
        raise ValueError(f"Unknown cohort: {cohort}")
    assert not m[["cell", "donor", "cell_type", "umi"]].isna().any().any() and m.cell.is_unique
    assert set(m.cell_type) == set(LABELS) and m.umi.ge(2048).all()
    sizes = m.groupby("donor").size()
    assert len(sizes) >= 3 and sizes.between(400, 1200).all()
    assert m.groupby("donor").cell_type.nunique().eq(C).all()
    return m


def query_depths(n, budget):
    return dict(zip(POLICIES, (256, 1024, 2048, budget // 400, budget // 100, min(2048, budget // n)), strict=True))


def allocations(m, rep):
    """Exactly the cell sampling and donor rotation of tcell_designs.reference_folds."""
    groups = m.groupby("donor", sort=True).indices
    rng = np.random.default_rng([67081, 2, rep])
    chosen = np.stack([rng.choice(g, 400, replace=False) for g in groups.values()])
    pos = np.arange(chosen.size).reshape(chosen.shape)
    by_held = {donor: pos[rng.permutation(np.delete(np.arange(len(groups)), h))].T.ravel()[:400]
               for h, donor in enumerate(groups)}
    return chosen.ravel(), by_held


def chance(truth, train):
    """Prior-guess and uniform-guess six-class F1 at the held donor's prevalence."""
    p = truth / truth.sum(axis=-1, keepdims=True)
    prior = train / train.sum(axis=-1, keepdims=True)
    def expected(q):
        return np.divide(2 * p * q, p + q, out=np.zeros_like(p), where=(p + q) > 0).mean(axis=-1)
    return expected(prior), expected(1 / C)


def metrics(cm):
    """Six-class macro-F1 and macro recall; zero denominator contributes zero."""
    truth, pred = cm.sum(axis=-1), cm.sum(axis=-2)
    diag = cm.diagonal(axis1=-2, axis2=-1)
    def mean_ratio(a, b):
        return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b > 0).mean(axis=-1)
    return mean_ratio(2 * diag, truth + pred), mean_ratio(diag, truth)


def vector(s):
    return " ".join(map(str, s))


def unpack(series, width):
    # Validate each *distinct* string's length before mapping back to individual folds.
    codes, strings = pd.factorize(series)
    assert (codes >= 0).all()
    entries = np.array([list(map(int, s.split())) for s in strings], dtype=np.int64)
    assert entries.shape == (len(strings), width) and (entries >= 0).all()
    return entries[codes]


def validate_draw(frame, cohort, m, draw):
    groups = m.groupby("donor", sort=True).indices
    keys = ["donor", "model", "budget_umi", "n", "policy"]
    need = pd.MultiIndex.from_product([list(groups), MODELS, BUDGETS, ARMS, POLICIES], names=keys)
    actual = pd.MultiIndex.from_frame(frame[keys])
    assert actual.is_unique and len(need) == len(frame) and need.difference(actual).empty
    assert frame.draw.eq(draw).all() and frame.cohort.eq(cohort).all()
    assert (frame.depth * frame.n == frame.budget_umi).all()
    for (n, budget, policy), g in frame.groupby(["n", "budget_umi", "policy"]):
        assert g.query_umi.eq(query_depths(n, budget)[policy]).all()
    cm = unpack(frame.confusion, C * C).reshape(-1, C, C)
    truth, pred = cm.sum(2), cm.sum(1)
    assert np.array_equal(truth.sum(1), frame.test_cells)
    labels = pd.Categorical(m.cell_type, categories=LABELS).codes
    chosen, folds = allocations(m, draw - 1)
    donors = m.donor.to_numpy()
    train = unpack(frame.train_class_support, C)
    donor_n = unpack(frame.train_donor_support, len(groups))
    for (donor, n), ix in frame.groupby(["donor", "n"]).indices.items():
        held = groups[donor]
        ids = chosen[folds[donor][:n]]
        assert len(np.unique(ids)) == n and not (donors[ids] == donor).any()
        assert (truth[ix] == np.bincount(labels[held], minlength=C)).all()
        assert (train[ix] == np.bincount(labels[ids], minlength=C)).all()
        assert (donor_n[ix] == [(donors[ids] == g).sum() for g in groups]).all()
    assert not ((pred > 0) & (train == 0)).any()
    f1, ba = metrics(cm)
    prior, uniform = chance(truth, train)
    share = pred.max(1) / frame.test_cells.to_numpy()
    for name, value in [("macro_f1", f1), ("balanced_accuracy", ba), ("chance_prior", prior),
                        ("chance_uniform", uniform), ("top_class_share", share)]:
        assert np.allclose(frame[name], value, atol=1e-12, rtol=0), name
        frame[name] = value  # inference uses the independently reconstructed metrics
    assert np.array_equal(frame.predicted_classes, (pred > 0).sum(1))
    cv = frame.model.eq("knn_cv")
    assert frame.chosen_k[cv].isin(K_GRID).all() and frame.chosen_k[~cv].isna().all()
    assert frame[cv].groupby(["donor", "budget_umi", "n"]).chosen_k.nunique().eq(1).all()
    assert frame.groupby(["donor", "model", "budget_umi", "n", "query_umi"]).confusion.nunique().eq(1).all()


def paired_stats(delta):
    donors = delta.groupby(level="donor").mean()
    leave_one = (donors.sum() - donors) / (len(donors) - 1)
    return dict(delta=donors.mean(), donors_positive=int(donors.gt(0).sum()), donors_negative=int(donors.lt(0).sum()),
                draw_mcse=delta.groupby(level="draw").mean().sem(), leave_one_min=leave_one.min(),
                leave_one_max=leave_one.max(), donor_min=donors.min(), donor_max=donors.max())


def summarize(draw_root: Path, output: Path, cohorts=COHORTS):
    arms, contrasts, by_donor, changes = [], [], [], []
    for cohort in cohorts:
        m = metadata(cohort)
        frames = []
        folder = draw_root / cohort
        assert {p.name for p in folder.glob("draw_*.csv.gz")} == {f"draw_{r:02d}.csv.gz" for r in DRAWS}
        for draw in DRAWS:
            z = pd.read_csv(folder / f"draw_{draw:02d}.csv.gz", dtype={"donor": str})
            validate_draw(z, cohort, m, draw)
            frames.append(z)
        frame = pd.concat(frames, ignore_index=True)
        nd = m.donor.nunique()
        threshold = math.ceil(7 * nd / 8)
        for (model, budget), block in frame.groupby(["model", "budget_umi"]):
            key = dict(cohort=cohort, model=model, budget_umi=budget)
            p = block.pivot(index=PAIR, columns=["policy", "n"], values="macro_f1")
            assert len(p) == nd * len(DRAWS) and not p.isna().any().any()
            for policy, g in block.groupby("policy"):
                levels = {}
                for n, a in g.groupby("n"):
                    donor = a.groupby("donor")[["macro_f1", "chance_prior", "chance_uniform", "top_class_share"]].mean()
                    margin = donor.macro_f1 - donor.chance_prior
                    count = int(margin.gt(0).sum())
                    levels[n] = bool(margin.mean() >= MARGIN and count >= threshold)
                    arms.append(dict(**key, policy=policy, n=n, depth=budget // n, query_umi=query_depths(n, budget)[policy],
                                     donors=nd, minimum_agree=threshold, **donor.mean().to_dict(), above_chance=margin.mean(),
                                     donors_above_chance=count, functional=levels[n]))
                gap = p[policy][400] - p[policy][100]
                stats = paired_stats(gap)
                both = all(levels.values())
                pref = 0
                if both and stats["delta"] >= MIN_DELTA and stats["donors_positive"] >= threshold:
                    pref = 400
                elif both and stats["delta"] <= -MIN_DELTA and stats["donors_negative"] >= threshold:
                    pref = 100
                dm = p[policy].groupby(level="donor").mean()
                contrasts.append(dict(**key, policy=policy, donors=nd, minimum_agree=threshold, paired_folds=len(p),
                                      query_umi_100=query_depths(100, budget)[policy], query_umi_400=query_depths(400, budget)[policy],
                                      f1_100=dm[100].mean(), f1_400=dm[400].mean(), **stats, functional_100=levels[100],
                                      functional_400=levels[400], both_functional=both, preference_both=pref))
                by_donor.extend(dict(**key, policy=policy, donor=d, f1_100=v[100], f1_400=v[400], delta=v[400]-v[100])
                                for d, v in dm.iterrows())
            a = p["cap_2048"] - p["fixed_2048"]
            changes.append(dict(**key, capped="cap_2048", fixed="fixed_2048", paired_folds=len(p),
                                change_f1_100=a[100].mean(), change_f1_400=a[400].mean(), **paired_stats(a[400] - a[100])))
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in [("arms", arms), ("contrasts", contrasts), ("donor_contrasts", by_donor), ("policy_changes", changes)]:
        pd.DataFrame(rows).to_csv(output / f"{name}.csv", index=False)
