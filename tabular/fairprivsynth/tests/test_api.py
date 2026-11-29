"""Public API semantics: evaluate() data sources, leakage guards, save/load, determinism, get_config."""

import json
from pathlib import Path

import pandas as pd
import pytest

from fairprivsynth import DatasetSpec, EvaluationConfig, LeakageError, NotFittedError, SynthConfig, TabularSynthesizer
from fairprivsynth.datasets import make_sample_dataset
from fairprivsynth.synthesizer import subtract_rows

FAST = dict(
    training={"epochs": 4, "auto_size": False, "batch_size": 64, "patience": 4},
    model={"latent_dim": 6, "hidden_dim": 32},
    evaluation={"n_bootstrap": 20},
)
SPEC = DatasetSpec(name="sample", label="approved", sensitive="sex")


@pytest.fixture(scope="module")
def df():
    return make_sample_dataset(500, seed=3)


@pytest.fixture(scope="module")
def fitted(df):
    return TabularSynthesizer(SPEC, SynthConfig(mode="both", random_state=7).with_overrides(**FAST)).fit(
        df, holdout_size=0.2
    )


def test_desired_api_shape(df, fitted, tmp_path):
    synthetic = fitted.sample(n=200)
    rep = fitted.evaluate(original=df, synthetic=synthetic, config=EvaluationConfig(n_bootstrap=20))
    assert rep.protocol["name"] == "original_minus_fit_rows"
    assert rep.protocol["n_removed_as_fit_rows"] == fitted.fit_info["n_train"] + fitted.fit_info["n_validation"]
    assert rep.meta["n_holdout"] == fitted.fit_info["n_holdout"] == 100
    paths = rep.save(str(tmp_path / "evaluation_report"))
    assert json.loads(Path(paths["json"]).read_text())["report_type"] == "single_evaluation"


def test_evaluate_in_sample_is_refused(df):
    syn = TabularSynthesizer(SPEC, SynthConfig().with_overrides(**FAST)).fit(df)
    with pytest.raises(LeakageError, match="in-sample"):
        syn.evaluate(original=df)
    with pytest.raises(LeakageError):
        syn.evaluate()  # no reserved holdout


def test_holdout_rows_never_used_for_fitting(df, fitted):
    rest, removed = subtract_rows(fitted._holdout_df, fitted._fit_rows, [c for c in df.columns])
    assert removed == 0 or removed <= fitted._holdout_df.duplicated().sum() + 0  # only coincidental duplicates
    assert len(fitted._fit_rows) + len(fitted._holdout_df) == len(df)


def test_subtract_rows_is_a_multiset_difference():
    a = pd.DataFrame({"x": [1, 1, 1, 2]})
    rest, n = subtract_rows(a, pd.DataFrame({"x": [1, 2]}), ["x"])
    assert n == 2 and rest["x"].tolist() == [1, 1]


def test_sampling_is_deterministic(fitted):
    pd.testing.assert_frame_equal(fitted.sample(50, seed=3), fitted.sample(50, seed=3))
    assert not fitted.sample(50, seed=3).equals(fitted.sample(50, seed=4))


def test_fit_is_deterministic_on_cpu(df):
    cfg = SynthConfig(mode="fairness", random_state=11).with_overrides(**FAST)
    a = TabularSynthesizer(SPEC, cfg).fit(df).sample(40, seed=1)
    b = TabularSynthesizer(SPEC, cfg).fit(df).sample(40, seed=1)
    pd.testing.assert_frame_equal(a, b)


def test_save_load_roundtrip(fitted, df, tmp_path):
    fitted.save(str(tmp_path / "m"))
    re = TabularSynthesizer.load(str(tmp_path / "m"))
    pd.testing.assert_frame_equal(fitted.sample(60, seed=5), re.sample(60, seed=5))
    assert re.get_config()["config"] == fitted.get_config()["config"] and re.mode == "both"
    assert re.exclusions.n_rows_used == fitted.exclusions.n_rows_used
    rep = re.evaluate(original=df.iloc[:120])  # training rows unknown after load: flagged, not hidden
    assert rep.protocol["name"] == "provided_original_unverified"
    assert any("training rows not available" in w for w in rep.warnings)


def test_get_config_and_not_fitted():
    syn = TabularSynthesizer(SPEC, mode="privacy")
    cfg = syn.get_config()
    assert cfg["mode"] == "privacy" and cfg["config"]["privacy"]["enabled"] is True
    with pytest.raises(NotFittedError):
        syn.sample(5)
    with pytest.raises(NotFittedError):
        syn.get_config(effective=True)


def test_evaluate_holdout_does_not_touch_self(df):
    syn = TabularSynthesizer(SPEC, SynthConfig(mode="none").with_overrides(**FAST))
    rep = syn.evaluate_holdout(df, test_size=0.25, random_state=0)
    assert not syn.is_fitted and rep.protocol["name"] == "holdout"
    assert rep.protocol["split"]["n_test"] == 125 and rep.meta["n_holdout"] == 125
