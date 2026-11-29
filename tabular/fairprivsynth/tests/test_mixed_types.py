"""Preprocessing round-trips on a mixed-type table and generation of every supported column kind."""

import numpy as np
import pytest

from fairprivsynth import DatasetSpec, SpecError, SynthConfig, TabularSynthesizer
from fairprivsynth.datasets import MIXED_SPEC_KW, make_mixed_dataset
from fairprivsynth.preprocessing import AdaptivePreprocessor
from fairprivsynth.profiling import DatasetProfile

FAST = dict(
    training={"epochs": 4, "auto_size": False, "batch_size": 64, "patience": 4},
    model={"latent_dim": 6, "hidden_dim": 32},
)


@pytest.fixture(scope="module")
def mixed():
    return make_mixed_dataset(400, seed=1)


def _prep(df):
    spec = DatasetSpec(**MIXED_SPEC_KW).resolved()
    return AdaptivePreprocessor(DatasetProfile(df, spec), 0).fit(df), spec


def test_encode_decode_roundtrip(mixed):
    prep, spec = _prep(mixed)
    x = prep.transform_features(mixed)
    assert np.isfinite(x).all() and x.shape[1] == prep.input_dim
    back = prep.decode_features(x)
    np.testing.assert_allclose(back["age"], mixed["age"])
    m = mixed["income"].notna()
    np.testing.assert_allclose(back.loc[m, "income"], mixed.loc[m, "income"], rtol=1e-4)
    assert back["income"].isna().sum() == mixed["income"].isna().sum()  # missingness restored
    assert (back["region_code"] == mixed["region_code"]).all() and back["region_code"].dtype.kind == "i"
    e = mixed["education"].notna()
    assert (back.loc[e, "education"] == mixed.loc[e, "education"]).all()
    assert back["member"].dtype == bool and (back["member"] == mixed["member"]).all()
    o = mixed["occupation"].notna()
    assert (back.loc[o, "occupation"] == mixed.loc[o, "occupation"]).all()


def test_ordinal_uses_declared_order(mixed):
    prep, _ = _prep(mixed)
    assert list(prep.ordinal_maps["education"]) == ["school", "college", "graduate"]


def test_undeclared_ordinal_level_raises(mixed):
    bad = mixed.copy()
    bad.loc[0, "education"] = "phd"
    with pytest.raises(SpecError, match="declared levels"):
        _prep(bad)


def test_unseen_category_is_counted_not_silent(mixed):
    prep, _ = _prep(mixed)
    new = mixed.head(5).copy()
    new.loc[new.index[0], "occupation"] = "astronaut"
    x = prep.transform_features(new)
    blk = prep.categorical_slices[list(prep.categorical_maps).index("occupation")]
    assert x[0, blk].sum() == 0
    assert prep.unseen_summary(new) == {"occupation": 1}


def test_fit_on_train_only_no_test_statistics(mixed):
    tr, te = mixed.iloc[:300], mixed.iloc[300:].copy()
    prep, _ = _prep(tr)
    before = (prep.numeric_means.copy(), dict(prep.categorical_maps))
    te["age"] = te["age"] + 1000
    prep.transform_features(te)
    assert np.array_equal(prep.numeric_means, before[0]) and prep.categorical_maps == before[1]
    assert prep.numeric_ranges["age"][1] < 1000


@pytest.mark.parametrize("mode", ["none", "both"])
def test_generation_preserves_schema(mixed, mode):
    syn = TabularSynthesizer(
        DatasetSpec(**MIXED_SPEC_KW), SynthConfig(mode=mode, random_state=0).with_overrides(**FAST)
    )
    syn.fit(mixed)
    s = syn.sample(250)
    assert list(s.columns) == list(mixed.columns)
    assert s["age"].dtype.kind == "i" and s["region_code"].dtype.kind == "i"
    assert set(s["region_code"]) <= {11, 22, 33, 44}
    assert set(s["education"].dropna()) <= {"school", "college", "graduate"}
    assert set(s["group"]) <= {"A", "B", "C"} and set(s["outcome"]) <= {"approved", "denied"}
    assert (s["constant_flag"] == 1).all()
    lo, hi = mixed["age"].min(), mixed["age"].max()
    assert s["age"].between(lo, hi).all()


def test_regression_target_end_to_end():
    df = make_mixed_dataset(300, seed=2, regression=True)
    syn = TabularSynthesizer(DatasetSpec(**MIXED_SPEC_KW), SynthConfig(mode="none").with_overrides(**FAST))
    syn.fit(df, holdout_size=0.25)
    assert syn.prep.target_type == "regression"
    rep = syn.evaluate(config=None)
    assert rep.metrics["tstr_rmse"] is not None and rep.metrics["tstr_mae"] is not None
    assert "tstr_score" not in rep.metrics and rep.reference["tstr_rmse"] is not None
    assert rep.metrics["group_mean_gap"] is not None


def test_target_free_and_sensitive_free_generation(mixed):
    df = mixed.drop(columns=["outcome", "group"])
    syn = TabularSynthesizer(
        DatasetSpec(categorical=["region_code"]), SynthConfig(mode="privacy").with_overrides(**FAST)
    )
    syn.fit(df, holdout_size=0.2)
    s = syn.sample(100)
    assert list(s.columns) == list(df.columns)
    rep = syn.evaluate()
    assert rep.utility["status"] == "not_applicable" and rep.fairness["status"] == "not_applicable"
    assert rep.metrics["mean_ks"] is not None and rep.metrics["mia_auc"] is not None
    assert "no target" in rep.unavailable.get("tstr_score", "no target") or "tstr_score" not in rep.metrics


def test_fairness_mode_requires_sensitive():
    from fairprivsynth import ConfigError

    with pytest.raises(ConfigError, match="sensitive"):
        TabularSynthesizer(DatasetSpec(label="outcome"), SynthConfig(mode="fairness"))


def test_high_missing_column_dropped_and_reported(mixed):
    df = mixed.copy()
    df["mostly_missing"] = np.where(np.arange(len(df)) % 10 == 0, 1.0, np.nan)
    syn = TabularSynthesizer(DatasetSpec(**MIXED_SPEC_KW), SynthConfig().with_overrides(**FAST)).fit(df)
    assert "mostly_missing" in syn.exclusions.columns_dropped
    assert "mostly_missing" not in syn.sample(10).columns
    assert syn.schema_summary()["mostly_missing"]["role"] == "excluded"
