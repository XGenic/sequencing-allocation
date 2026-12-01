"""Pre-specified comparator and query-depth robustness check for the T-cell allocation and $100 cost results.

Settings and decision rules are fixed in provenance/robustness_protocol.txt.
Archived logistic and kNN confusions are reproduced exactly on every fixed query.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import os
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
from sklearn.ensemble import RandomForestClassifier
from threadpoolctl import threadpool_limits
from paths import ROOT, CACHE, DATA
from blood import cohort, DS, TYPES
from blood_queries import make_queries, queries
from core import classifier, features_for, raw_ladder, row_sum, scores, transform
from extended_cost import calibration, design
from model_family import BUDGETS, K, neighbor_rules

OUT = ROOT/"results/models"
DRAWS = OUT/"robustness_draws"
COST_DRAWS = OUT/"robustness_cost_draws"
C = len(TYPES)
K_GRID = (1, 3, 5, 10, 15, 25)
EXTRA_DEPTHS = (16, 32, 64, 128, 512)
MARGIN, MIN_DELTA, MIN_DONORS, COST_DELTA = 0.03, 0.02, 7, 0.01
NEW = ("knn_unwhitened", "knn_cosine", "knn_cv", "random_forest", "centroid_spearman")
MODELS = ("logistic", "knn_whitened") + NEW
ROWS_PER_DRAW = 8 * 12 * 5 * len(MODELS)
COST_ROWS_PER_DRAW = 8 * 18 * 2 * len(MODELS)
COLUMNS = ["model", "macro_f1", "balanced_accuracy", "top_class_share", "predicted_classes",
           "chance_prior", "chance_uniform", "chosen_k", "confusion"]


@lru_cache(maxsize=1)
def bank():
    """Square-root-normalized held-out queries keyed by (UMIs per cell, donor)."""
    out = dict(queries())
    m, _, _ = cohort()
    q2048 = sparse.load_npz(CACHE/"tquery_2048.npz")
    ladder = raw_ladder(q2048, np.full(len(m), 2048), np.arange(len(m)), EXTRA_DEPTHS, 21, 0, seed=90211)
    groups = m.groupby("donor").indices
    for d, z in ladder.items():
        assert np.all(row_sum(z) == d)
        norm = transform(z, row_sum(z), "sqrt", 10000)
        for h, idx in groups.items():
            out[d, h] = norm[idx].tocsc()
    return out


def folds(rep):
    """tcell_designs.reference_folds for n = 100 and 400, also returning each training cell's donor."""
    m, x, y = cohort()
    donors = m.donor.to_numpy(); groups = np.unique(donors)
    rng = np.random.default_rng([67081, 2, rep])
    chosen = np.stack([rng.choice(np.flatnonzero(donors == h), 400, replace=False) for h in groups])
    pos = np.arange(chosen.size).reshape(chosen.shape)
    ladder = raw_ladder(x, m.umi.to_numpy(), chosen.ravel(), DS, 3, rep, seed=67081)
    for h, held in enumerate(groups):
        order = rng.permutation(np.delete(np.arange(len(groups)), h))
        sequence = pos[order].T.ravel()
        truth = y[donors == held]
        for n in (100, 400):
            ix = sequence[:n]; ids = chosen.ravel()[ix]
            assert len(np.unique(ids)) == n and not np.any(donors[ids] == held)
            for d in DS:
                if n * d not in BUDGETS:
                    continue
                z = ladder[d][ix]
                assert row_sum(z).sum() == n * d
                yield held, n, d, z, y[ids], donors[ids], truth


def priced(rep):
    """tcell_designs.priced_folds for the $100 designs, also returning each training cell's donor."""
    cal = calibration()
    cases = {pool: [v for v in design(pool, cal) if v[2] == 100] for pool in (4096, 7500)}
    m = pd.read_csv(DATA/"high_t_cells.csv")
    x = sparse.load_npz(DATA/"high_t_counts.npz")
    assert np.array_equal(row_sum(x), m.nCount_RNA)
    y = pd.Categorical(m["celltype.l2"], categories=TYPES).codes.astype(np.int64)
    original, _, yq = cohort(); donors = m.donor.to_numpy(); groups = np.unique(donors)
    rng = np.random.default_rng([482709, rep]); ranks = rng.random(len(m))
    orders = {h: rng.permutation(np.delete(groups, i)) for i, h in enumerate(groups)}
    for pool, designs in cases.items():
        depths = sorted({case[1] for case in designs})
        candidates = np.flatnonzero(m[f"pool_{pool}"].to_numpy())
        per_donor = {}
        for h in groups:
            ix = np.flatnonzero(donors[candidates] == h)
            per_donor[h] = ix[np.argsort(ranks[candidates[ix]])]
        ladder = raw_ladder(x, m.nCount_RNA.to_numpy(), candidates, depths, pool, rep, seed=482709)
        for held in groups:
            lists = [per_donor[h] for h in orders[held]]
            sequence = np.array([a[i] for i in range(max(map(len, lists))) for a in lists if i < len(a)])
            truth = yq[original.donor.eq(held)]
            for n, d, cap, cost in designs:
                ix = sequence[:n]; ids = candidates[ix]; z = ladder[d][ix]
                assert len(np.unique(ids)) == n and not np.any(donors[ids] == held) and row_sum(z).sum() == n * d
                yield pool, held, n, d, cost, z, y[ids], donors[ids], truth


def vote(dist, labels, k):
    """Inverse-distance votes among k nearest training cells; exact matches vote exclusively."""
    k = min(k, dist.shape[1])
    ix = np.argsort(dist, axis=1, kind="stable")[:, :k]
    near = np.take_along_axis(dist, ix, axis=1)
    weights = np.divide(1, near, out=np.zeros_like(near), where=near > 0)
    exact = near == 0; has_exact = exact.any(1)
    weights[has_exact] = exact[has_exact]
    votes = np.zeros((len(dist), C))
    np.add.at(votes, (np.arange(len(dist))[:, None], labels[ix]), weights)
    return votes.argmax(1)


def present_macro_f1(y, pred):
    cm = np.bincount(y * C + pred, minlength=C * C).reshape(C, C)
    support, predicted = cm.sum(1), cm.sum(0); keep = support > 0
    return float((2 * cm.diagonal()[keep] / (support[keep] + predicted[keep])).mean())


def choose_k(train, labels, train_donors):
    """Leave-one-training-donor-out choice of k with the PCA fixed from the full training fold."""
    dist = cdist(train, train, "euclidean")
    pred = {k: np.empty(len(labels), dtype=np.int64) for k in K_GRID}
    for g in np.unique(train_donors):
        inner = train_donors == g
        sub = dist[np.ix_(inner, ~inner)]
        for k in K_GRID:
            pred[k][inner] = vote(sub, labels[~inner], k)
    score = {k: present_macro_f1(labels, pred[k]) for k in K_GRID}
    return max(K_GRID, key=lambda k: (score[k], -k))


def ranked_unit(rows):
    r = rankdata(rows, axis=1)
    r -= r.mean(1, keepdims=True)
    norm = np.linalg.norm(r, axis=1, keepdims=True)
    return np.divide(r, norm, out=np.zeros_like(r), where=norm > 0), norm.ravel() > 0


def chance(truth, labels):
    """Expected macro-F1 of guessing at training frequencies, and at uniform frequencies."""
    p = np.bincount(truth, minlength=C) / len(truth)
    values = []
    for q in (np.bincount(labels, minlength=C) / len(labels), np.full(C, 1 / C)):
        values.append(float(np.mean(np.divide(2 * p * q, p + q, out=np.zeros(C), where=(p + q) > 0))))
    return values


def fit(z, labels, train_donors):
    """Fit the shared features, PCA and logistic model, then every comparator, on one training fold."""
    xt, feat, _, _ = features_for(z, "sqrt")
    pca, lr, train_w = classifier(xt, labels)
    scale = np.sqrt(pca.explained_variance_)
    train_u = train_w * scale
    classes = np.unique(labels)
    return dict(feat=feat, pca=pca, lr=lr, labels=labels, train_w=train_w, scale=scale, train_u=train_u,
                k_cv=choose_k(train_u, labels, train_donors),
                forest=RandomForestClassifier(n_estimators=500, max_features="sqrt", class_weight="balanced_subsample",
                                              random_state=20261130, n_jobs=1).fit(train_w, labels),
                classes=classes, centroids=ranked_unit(np.stack([xt[labels == c].mean(0) for c in classes]))[0],
                majority=np.bincount(labels, minlength=C).argmax())


def predict(s, query):
    labels = s["labels"]
    xq = query[:, s["feat"]].toarray().astype(np.float64)
    qw = s["pca"].transform(xq); qu = qw * s["scale"]
    euclid = cdist(qu, s["train_u"], "euclidean")
    cosine = np.maximum(cdist(qu, s["train_u"], "cosine"), 0)
    assert np.isfinite(cosine).all()
    ranks, varied = ranked_unit(xq)
    spearman = s["classes"][(ranks @ s["centroids"].T).argmax(1)]
    spearman[~varied] = s["majority"]
    return dict(logistic=s["lr"].predict(qw), knn_whitened=neighbor_rules(s["train_w"], labels, qw)[0],
                knn_unwhitened=vote(euclid, labels, K), knn_cosine=vote(cosine, labels, K),
                knn_cv=vote(euclid, labels, s["k_cv"]), random_forest=s["forest"].predict(qw),
                centroid_spearman=spearman)


def score_rows(s, predictions, truth, check):
    """One row per model. check(model, confusion) compares archived confusions where they exist."""
    chance_prior, chance_uniform = chance(truth, s["labels"])
    rows = []
    for model in MODELS:
        pred = predictions[model].astype(np.int64)
        f1, ba, cm = scores(truth, pred, C)
        confusion = " ".join(map(str, cm.ravel()))
        check(model, confusion)
        counts = np.bincount(pred, minlength=C)
        rows.append((model, f1, ba, counts.max() / len(pred), int((counts > 0).sum()), chance_prior, chance_uniform,
                     s["k_cv"] if model == "knn_cv" else np.nan, confusion))
    return rows


def write(frame, path):
    temp = path.with_suffix(f".{os.getpid()}.part")
    frame.to_csv(temp, index=False, compression={"method": "gzip", "mtime": 0})
    temp.replace(path)


def run(rep):
    path = DRAWS/f"draw_{rep+1:02d}.csv.gz"
    if path.exists():
        return path.name
    archived = pd.read_csv(OUT/"draws"/path.name)
    archived = archived[archived.study.eq("molecules")].set_index(["model", "donor", "n", "depth", "query_umi"]).confusion
    rows = []
    with threadpool_limits(1):
        queries_by_depth = bank()
        for held, n, d, z, labels, train_donors, truth in folds(rep):
            budget = n * d
            s = fit(z, labels, train_donors)
            predictions = {}
            for condition, qd in (("fixed_256", 256), ("fixed_1024", 1024), ("fixed_2048", 2048),
                                  ("common_shallow", budget // 400), ("common_deep", budget // 100)):
                if qd not in predictions:
                    predictions[qd] = predict(s, queries_by_depth[qd, held])
                def check(model, confusion, condition=condition, qd=qd):
                    if condition.startswith("fixed") and model in ("logistic", "knn_whitened"):
                        key = ("logistic" if model == "logistic" else "knn", held, n, d, qd)
                        assert confusion == archived.loc[key], (rep, key)
                for row in score_rows(s, predictions[qd], truth, check):
                    rows.append((rep + 1, held, n, d, budget, condition, qd, *row))
    assert len(rows) == ROWS_PER_DRAW
    write(pd.DataFrame(rows, columns=["draw", "donor", "n", "depth", "budget_umi", "query_condition", "query_umi", *COLUMNS]), path)
    return path.name


def run_cost(rep):
    path = COST_DRAWS/f"draw_{rep+1:02d}.csv.gz"
    if path.exists():
        return path.name
    archived = pd.read_csv(OUT/"draws"/path.name)
    archived = archived[archived.study.eq("dollars")].set_index(["model", "donor", "eligibility", "depth", "query_umi"])
    rows = []
    with threadpool_limits(1):
        queries_by_depth = bank()
        for pool, held, n, d, cost, z, labels, train_donors, truth in priced(rep):
            s = fit(z, labels, train_donors)
            for qd in (1024, 2048):
                def check(model, confusion, qd=qd):
                    if model in ("logistic", "knn_whitened"):
                        prior = archived.loc[("logistic" if model == "logistic" else "knn", held, pool, d, qd)]
                        assert confusion == prior.confusion and prior.n == n and abs(prior.modeled_cost - cost) < 1e-8, (rep, pool, d, qd)
                for row in score_rows(s, predict(s, queries_by_depth[qd, held]), truth, check):
                    rows.append((rep + 1, held, pool, n, d, cost, qd, *row))
    assert len(rows) == COST_ROWS_PER_DRAW
    write(pd.DataFrame(rows, columns=["draw", "donor", "eligibility", "n", "depth", "modeled_cost", "query_umi", *COLUMNS]), path)
    return path.name


def load(folder, per_draw):
    files = sorted(folder.glob("draw_*.csv.gz")); assert len(files) == 8
    z = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    assert len(z) == 8 * per_draw
    cm = np.fromstring(" ".join(z.confusion), sep=" ", dtype=np.int64).reshape(-1, C, C)
    true, pred, diag = cm.sum(2), cm.sum(1), np.diagonal(cm, axis1=1, axis2=2)
    assert (true > 0).all() and np.allclose((2 * diag / (true + pred)).mean(1), z.macro_f1, rtol=0, atol=1e-12)
    return z


def arm_summary(g):
    """Equal-donor means for one design, with the functional-arm rule."""
    donors = g.groupby("donor")[["macro_f1", "chance_prior", "chance_uniform", "top_class_share"]].mean()
    assert len(donors) == 8 and len(g) == 64
    above = int((donors.macro_f1 > donors.chance_prior).sum())
    return dict(macro_f1=donors.macro_f1.mean(), chance_prior=donors.chance_prior.mean(),
                chance_uniform=donors.chance_uniform.mean(), above_chance=donors.macro_f1.mean() - donors.chance_prior.mean(),
                donors_above_chance=above, top_class_share=donors.top_class_share.mean(),
                draw_mcse=g.groupby("draw").macro_f1.mean().sem(),
                functional=bool(donors.macro_f1.mean() >= donors.chance_prior.mean() + MARGIN and above >= MIN_DONORS))


def summarize():
    from summarize_models import paired_stats, STATS
    z = load(DRAWS, ROWS_PER_DRAW)
    arms = pd.DataFrame([dict(model=model, query_condition=cond, budget_umi=budget, n=n, query_umi=int(g.query_umi.iloc[0]),
                              **arm_summary(g))
                         for (model, cond, budget, n), g in z.groupby(["model", "query_condition", "budget_umi", "n"])])
    ok = arms.set_index(["model", "query_condition", "budget_umi", "n"]).functional
    contrasts = []
    for (model, cond, budget), g in z.groupby(["model", "query_condition", "budget_umi"]):
        p = g.pivot(index=["draw", "donor"], columns="n", values="macro_f1")
        delta = p[400] - p[100]
        stats = dict(zip(STATS, paired_stats(delta)))
        negative = int(delta.groupby(level="donor").mean().lt(0).sum())
        winner = 400 if stats["delta"] > 0 else 100
        agree = stats["donors_positive"] if winner == 400 else negative
        counted = abs(stats["delta"]) >= MIN_DELTA and agree >= MIN_DONORS and ok[model, cond, budget, winner]
        contrasts.append(dict(model=model, query_condition=cond, budget_umi=budget, f1_100=p[100].mean(), f1_400=p[400].mean(),
                              **stats, donors_negative=negative, functional_100=ok[model, cond, budget, 100],
                              functional_400=ok[model, cond, budget, 400],
                              counted_preference=(winner if counted else 0)))
    contrasts = pd.DataFrame(contrasts)
    pref = contrasts.set_index(["model", "query_condition", "budget_umi"]).counted_preference
    reversals = []
    for model in ("knn_whitened",) + NEW:
        for (cond, budget), base in pref.loc["logistic"].items():
            other = pref.loc[model, cond, budget]
            reversals.append(dict(comparator=model, query_condition=cond, budget_umi=budget, logistic_preference=base,
                                  comparator_preference=other, reversal=bool(base and other and base != other)))
    reversals = pd.DataFrame(reversals)
    primary = reversals[reversals.query_condition.eq("fixed_1024") & reversals.budget_umi.eq(25600)]
    count = int(primary[primary.comparator.isin(NEW)].reversal.sum())
    k_choice = (z[z.model.eq("knn_cv") & z.query_condition.eq("fixed_1024")]
                .groupby(["n", "budget_umi"]).chosen_k.value_counts().rename("folds").reset_index())
    arms.to_csv(OUT/"robustness_arms.csv", index=False)
    contrasts.to_csv(OUT/"robustness_contrasts.csv", index=False)
    reversals.to_csv(OUT/"robustness_reversals.csv", index=False)
    k_choice.to_csv(OUT/"robustness_knn_k.csv", index=False)
    return dict(scores=len(z), archived_confusions_reproduced=int((z.query_condition.str.startswith("fixed") &
                                                                   z.model.isin(["logistic", "knn_whitened"])).sum()),
                primary_budget_umi=25600, primary_query="fixed_1024",
                new_comparators_with_reversal=count, new_comparators=len(NEW), verdict=verdict(count),
                reversing_comparators=primary[primary.reversal].comparator.tolist())


def summarize_cost():
    from summarize_models import paired_stats, STATS
    z = load(COST_DRAWS, COST_ROWS_PER_DRAW)
    curves = pd.DataFrame([dict(model=model, eligibility=pool, query_umi=q, depth=d, n=int(g.n.iloc[0]),
                                modeled_cost=g.modeled_cost.mean(), **arm_summary(g))
                           for (model, pool, q, d), g in z.groupby(["model", "eligibility", "query_umi", "depth"])])
    ok = curves.set_index(["model", "eligibility", "query_umi", "depth"]).functional
    peaks, contrasts = [], []
    for (model, pool, q), g in curves.groupby(["model", "eligibility", "query_umi"]):
        best = g.loc[g.macro_f1.idxmax()]
        near = " ".join(map(str, sorted(g.depth[g.macro_f1 >= best.macro_f1 - 0.01])))
        peaks.append(dict(model=model, eligibility=pool, query_umi=q, best_depth=int(best.depth), best_n=int(best.n),
                          best_f1=best.macro_f1, depths_within_1pp=near, functional_best=bool(best.functional)))
    for (model, q), g in z[z.eligibility.eq(7500)].groupby(["model", "query_umi"]):
        p = g.pivot(index=["draw", "donor"], columns="depth", values="macro_f1")
        for ref in (4096, 2048):
            stats = dict(zip(STATS, paired_stats(p[ref] - p[7500])))
            counted = stats["delta"] >= COST_DELTA and stats["donors_positive"] >= MIN_DONORS and ok[model, 7500, q, ref]
            contrasts.append(dict(model=model, query_umi=q, depth=ref, f1_at_depth=p[ref].mean(), f1_at_7500=p[7500].mean(),
                                  **stats, functional_depth=bool(ok[model, 7500, q, ref]), counted_penalty=bool(counted)))
    peaks, contrasts = pd.DataFrame(peaks), pd.DataFrame(contrasts)
    primary = contrasts[contrasts.query_umi.eq(1024) & contrasts.depth.eq(4096)]
    count = int(primary[primary.model.isin(NEW)].counted_penalty.sum())
    curves.to_csv(OUT/"robustness_cost_curves.csv", index=False)
    peaks.to_csv(OUT/"robustness_cost_peaks.csv", index=False)
    contrasts.to_csv(OUT/"robustness_cost_contrasts.csv", index=False)
    return dict(scores=len(z), archived_confusions_reproduced=int(z.model.isin(["logistic", "knn_whitened"]).sum()),
                primary_contrast="363 x 4096 minus 192 x 7500, eligibility 7500, query 1024",
                new_comparators_with_penalty=count, new_comparators=len(NEW), verdict=verdict(count),
                penalized_comparators=primary[primary.counted_penalty].model.tolist())


def verdict(count):
    return "robust" if count >= 3 else "partly robust" if count >= 1 else "not robust"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--draws", type=int, default=8, help="number of draws to fit (summaries need all 8)")
    p.add_argument("--study", choices=("molecules", "cost", "both"), default="both")
    p.add_argument("--summarize-only", action="store_true")
    a = p.parse_args()
    jobs = [(run, DRAWS), (run_cost, COST_DRAWS)]
    jobs = jobs[:1] if a.study == "molecules" else jobs[1:] if a.study == "cost" else jobs
    if not a.summarize_only:
        make_queries()
        for function, folder in jobs:
            folder.mkdir(parents=True, exist_ok=True)
            if a.workers == 1:
                for r in range(a.draws):
                    print(function(r), flush=True)
            else:
                with ProcessPoolExecutor(a.workers) as pool:
                    for name in pool.map(function, range(a.draws)):
                        print(folder.name, name, flush=True)
    summary = dict(protocol="provenance/robustness_protocol.txt")
    if len(list(DRAWS.glob("draw_*.csv.gz"))) == 8:
        summary["molecule_budget"] = summarize()
    if len(list(COST_DRAWS.glob("draw_*.csv.gz"))) == 8:
        summary["dollar_budget"] = summarize_cost()
    (OUT/"robustness_verdict.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
