"""Metric correctness on small known examples (no model training)."""

import numpy as np
import pandas as pd
import pytest

from fairprivsynth.evaluation.fairness import compare_gaps, group_stats
from fairprivsynth.evaluation.fidelity import duplicate_rate, missingness_pattern_tvd
from fairprivsynth.evaluation.uncertainty import bootstrap_prediction_cis, fold_summary
from fairprivsynth.spec import DatasetSpec
from fairprivsynth.splitting import choose_strata, make_folds


def test_missingness_pattern_tvd_known():
    a = pd.DataFrame({"x": [1, np.nan, 3, 4], "y": [1, 2, np.nan, 4]})
    assert missingness_pattern_tvd(a, a, ["x", "y"]) == 0
    b = pd.DataFrame({"x": [1, 2, 3, 4], "y": [1, 2, 3, 4]})
    assert missingness_pattern_tvd(a, b, ["x", "y"]) == pytest.approx(0.5)  # patterns 00:.5/1.0 -> 0.5


def test_duplicate_rate_known():
    df = pd.DataFrame({"a": [1, 1, 2, 2, 3], "b": [0.1, 0.1, 0.2, 0.3, np.nan]})
    assert duplicate_rate(df) == pytest.approx(0.2)


def test_group_stats_undefined_metrics_are_none_with_reason():
    # group b has no positives -> its TPR is undefined; only one group with TPR -> EO undefined (not 0)
    yt = np.array([1, 0, 1, 0, 0, 0, 0, 0])
    yp = np.array([1, 0, 0, 0, 1, 0, 0, 0])
    g = np.array(["a"] * 4 + ["b"] * 4)
    r = group_stats(yt, yp, g, 1, min_count=2)
    assert r["equal_opportunity_diff"] is None
    assert r["metric_status"]["equal_opportunity_diff"]["status"] == "unavailable"
    assert r["equalized_odds_diff"] is not None and "partial" in r["metric_status"]["equalized_odds_diff"]["reason"]
    assert r["per_group"]["b"]["n_positive"] == 0 and r["group_sizes"] == {"a": 4, "b": 4}


def test_compare_gaps_direction_and_unavailable():
    c = compare_gaps(
        {"demographic_parity_diff": 0.3, "equal_opportunity_diff": None, "equalized_odds_diff": 0.1},
        {"demographic_parity_diff": 0.1, "equal_opportunity_diff": 0.2, "equalized_odds_diff": 0.102},
    )
    assert c["demographic_parity_diff"]["change"] == "decreased" and c["demographic_parity_diff"][
        "difference"
    ] == pytest.approx(-0.2)
    assert c["equal_opportunity_diff"]["status"] == "unavailable" and c["equal_opportunity_diff"]["difference"] is None
    assert c["equalized_odds_diff"]["change"] == "unchanged"


def test_fold_summary_ignores_undefined_and_never_zero_fills():
    s = fold_summary([0.2, None, float("nan"), 0.4])
    assert s["n_valid"] == 2 and s["n_folds"] == 4 and s["mean"] == pytest.approx(0.3)
    assert s["values"][1] is None and s["values"][2] is None and s["ci"][0] < 0.3 < s["ci"][1]
    assert fold_summary([None, None])["mean"] is None
    one = fold_summary([0.5])
    assert one["std"] is None and one["ci"] is None


def test_bootstrap_ci_brackets_point_estimate():
    rng = np.random.default_rng(0)
    yt = rng.integers(0, 2, 300)
    yp = np.where(rng.random(300) < 0.8, yt, 1 - yt)
    g = rng.choice(["a", "b"], 300)
    ci = bootstrap_prediction_cis(yt, yp, g, 1, 15, n_boot=200, seed=0)
    acc = (yt == yp).mean()
    assert ci["accuracy"][0] < acc < ci["accuracy"][1] and ci["demographic_parity_diff"] is not None


def test_folds_are_disjoint_cover_all_and_stratify_jointly():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=200), "y": rng.choice(["p", "n"], 200), "s": rng.choice(["a", "b"], 200)})
    spec = DatasetSpec(label="y", sensitive="s").resolved()
    folds, info = make_folds(df, spec, "classification", 5, 0)
    assert info["strategy"] == "joint" and len(folds) == 5
    allte = np.concatenate([te for _, te in folds])
    assert sorted(allte) == list(range(200))
    for tr, te in folds:
        assert not set(tr) & set(te) and len(tr) + len(te) == 200


def test_strata_fallback_when_cells_too_small():
    df = pd.DataFrame({"x": range(40), "y": ["p"] * 20 + ["n"] * 20, "s": ["a"] * 38 + ["b"] * 2})
    spec = DatasetSpec(label="y", sensitive="s").resolved()
    _, name, why = choose_strata(df, spec, "classification", 5)
    assert name == "target" and "joint" in why
    from fairprivsynth import ConfigError

    with pytest.raises(ConfigError):
        choose_strata(df, spec, "classification", 5, "joint")
