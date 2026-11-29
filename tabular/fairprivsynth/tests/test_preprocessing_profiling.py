import numpy as np
import pandas as pd
import pytest

from fairprivsynth import DatasetProfile, DatasetSpec, split_data
from fairprivsynth.datasets import SAMPLE_SPEC
from fairprivsynth.preprocessing import AdaptivePreprocessor
from fairprivsynth.splits import LeakageError


def _prep(df, spec=SAMPLE_SPEC):
    return AdaptivePreprocessor(DatasetProfile(df, spec)).fit(df)


def test_encode_decode_roundtrip(sample_df):
    prep = _prep(sample_df)
    x, y, s = prep.transform_all(sample_df)
    back = prep.assemble(prep.decode_features(x), y, s)
    assert list(back.columns) == list(sample_df.columns)
    assert (back["occupation"] == sample_df["occupation"]).all()
    assert (back["approved"] == sample_df["approved"]).all()
    ok = sample_df["hours"].notna()
    assert np.allclose(back["hours"][ok], sample_df["hours"][ok].clip(*prep.numeric_ranges["hours"]), atol=1e-3)
    # imputed-missing scores come back as NaN again (missingness restored)
    assert back["score"].isna().sum() == sample_df["score"].isna().sum()


def test_preprocessor_stats_come_from_fit_data_only(sample_df):
    train, other = sample_df.iloc[:300], sample_df.iloc[300:].copy()
    prep = _prep(train)
    mean_before = prep.numeric_means.copy()
    prep.transform_features(other.assign(hours=other["hours"] * 100))
    assert np.array_equal(mean_before, prep.numeric_means)


def test_unseen_category_is_zero_block_not_category_zero(sample_df):
    prep = _prep(sample_df)
    odd = sample_df.iloc[:3].copy()
    odd["occupation"] = "astronaut"
    x = prep.transform_features(odd)
    sl = prep.categorical_slices[list(prep.categorical_maps).index("occupation")]
    assert x[:, sl].sum() == 0


def test_profile_diagnostics_detect_issues():
    rng = np.random.default_rng(0)
    n = 400
    sex = rng.choice(["M", "F"], n, p=[0.95, 0.05])
    df = pd.DataFrame(
        {
            "a": rng.normal(size=n),
            "cat": rng.choice(["x", "y", "rare"], n, p=[0.5, 0.495, 0.005]),
            "mostly_missing": np.where(rng.random(n) < 0.8, np.nan, 1.0),
            "sex": sex,
            "y": np.where(rng.random(n) < (0.1 + 0.3 * (sex == "M")), "1", "0"),
        }
    )
    df.loc[:5, "a"] = 100.0  # outliers
    df.loc[:1, "cat"] = "rare"  # guarantee a rare category
    df = pd.concat([df, df.iloc[:60]])  # duplicates
    spec = DatasetSpec("t", "y", "sex", min_group_count=30)
    p = DatasetProfile(df, spec)
    d = p.diagnostics
    assert p.dropped_columns == ["mostly_missing"]
    assert "cat" in d["rare_categories"]["columns"]
    assert d["sensitive"]["groups_below_min_group_count"] == ["F"]
    assert d["sensitive"]["base_rate_gap"] > 0.1
    assert "a" in d["outliers"]
    assert d["duplicates"]["frac_duplicate_rows"] > 0.05
    topics = {r.topic for r in p.recommend()}
    assert {"missingness", "sensitive_groups", "privacy", "outliers", "fairness"} <= topics
    assert "fairness" in p.suggested_modes()


def test_split_is_disjoint_and_detects_overlap(sample_df):
    sp = split_data(sample_df, SAMPLE_SPEC, 0.2, 0.2, seed=3)
    sp.assert_disjoint()
    assert sum(sp.sizes().values()) == len(sample_df)
    sp.test = pd.concat([sp.test, sp.train.iloc[:2]])
    with pytest.raises(LeakageError):
        sp.assert_disjoint()
