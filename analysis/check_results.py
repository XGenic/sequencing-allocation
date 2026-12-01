"""Check delivered measurements against their underlying per-class counts."""

from pathlib import Path
import json

import numpy as np
import pandas as pd


def audit(root):
    raw = pd.read_csv(root / "fold_scores.csv")
    per_class = pd.read_csv(root / "cell_type_scores.csv.gz")
    summary = pd.read_csv(root / "budget_summary.csv")
    settings = json.loads((root / "run.json").read_text(encoding="utf-8"))
    ids = ["test_reads_per_cell", "training_read_budget", "repeat", "heldout", "arm"]
    assert not raw.duplicated(ids).any()
    assert not per_class.duplicated(ids + ["cell_type"]).any()
    truth = 2 * per_class.true_positive / (per_class.support + per_class.predicted)
    assert np.allclose(truth, per_class.f1)
    pooled = per_class.groupby(ids).agg(macro_f1=("f1", "mean"), types=("cell_type", "count"),
                                         correct=("true_positive", "sum"), cells=("support", "sum"),
                                         predicted=("predicted", "sum"))
    merged = raw.merge(pooled, on=ids, validate="one_to_one", suffixes=("", "_from_counts"))
    assert len(merged) == len(raw) == settings["fitted_models"] * len(settings["test_depths"])
    assert len(raw) == 6 * 2 * 11 * settings["repeats"] * 3
    assert (merged.types == 6).all() and (merged.test_cells == merged.cells).all()
    assert (merged.predicted == merged.cells).all()
    assert np.allclose(merged.macro_f1, merged.macro_f1_from_counts)
    assert np.allclose(merged.accuracy, merged.correct / merged.cells)
    assert (raw.training_read_budget == raw.train_cells * raw.train_reads_per_cell).all()
    assert (raw.train_endogenous_reads <= raw.training_read_budget).all()
    assert (raw.loc[raw.arm == "shallow", "train_cells"] == 300).all()
    assert (raw.loc[raw.arm == "deep", "train_cells"] == 75).all()
    assert raw.groupby("heldout").test_cells.nunique().eq(1).all()
    assert raw.groupby("heldout").test_cells.first().sum() == 995
    for test_depth, g in summary.groupby("test_reads_per_cell"):
        g = g.sort_values("training_read_budget")
        assert len(g) == 11
        for row in g.itertuples():
            part = raw[(raw.training_read_budget == row.training_read_budget) &
                       (raw.test_reads_per_cell == test_depth)]
            key = part.groupby(["heldout", "arm"]).macro_f1.mean().unstack()
            diff = key.shallow - key.deep
            assert np.isclose(key.shallow.mean(), row.shallow_macro_f1)
            assert np.isclose(key.deep.mean(), row.deep_macro_f1)
            assert np.isclose(diff.mean(), row.delta_shallow_minus_deep)
            assert (diff > 0).sum() == row.donors_favoring_shallow
        s = g.delta_shallow_minus_deep.to_numpy()
        k = np.flatnonzero(s[1:] * s[:-1] < 0)
        print(f"Test depth {test_depth:,}: {len(k)} adjacent sign change(s)")
        for i in k:
            print(g.iloc[i:i+2][["training_read_budget", "shallow_macro_f1", "deep_macro_f1",
                                "delta_shallow_minus_deep", "donors_favoring_shallow",
                                "omit_one_mean_delta_min", "omit_one_mean_delta_max",
                                "paired_delta_mcse"]].to_string(index=False))
    print(f"Verified {settings['fitted_models']:,} model fits, {len(raw):,} evaluations "
          f"and {len(per_class):,} cell-type scores.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path(__file__).resolve().parents[1] / "results/pilot")
    audit(parser.parse_args().results_dir)
