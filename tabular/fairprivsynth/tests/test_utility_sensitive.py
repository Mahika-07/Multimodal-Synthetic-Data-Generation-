"""EvaluationConfig.utility_includes_sensitive controls whether downstream models see the sensitive attribute."""

import numpy as np
import pandas as pd

from fairprivsynth import DatasetSpec, EvaluationConfig, SynthConfig, TabularSynthesizer
from fairprivsynth.evaluation.utility import model_features, utility_report
from fairprivsynth.preprocessing import AdaptivePreprocessor
from fairprivsynth.profiling import DatasetProfile


def _sex_driven(n, seed):
    """Label is determined by the sensitive attribute; the other feature is pure noise."""
    rng = np.random.default_rng(seed)
    sex = rng.choice(["f", "m"], n)
    return pd.DataFrame({"noise": rng.normal(size=n), "sex": sex, "y": np.where(sex == "m", "pos", "neg")})


def test_model_features_shape():
    df = _sex_driven(100, 0)
    spec = DatasetSpec(label="y", sensitive="sex").resolved()
    prep = AdaptivePreprocessor(DatasetProfile(df, spec), 0).fit(df)
    assert model_features(prep, df).shape[1] + 2 == model_features(prep, df, True).shape[1]


def test_include_sensitive_changes_what_the_model_sees():
    tr, te = _sex_driven(400, 1), _sex_driven(200, 2)
    spec = DatasetSpec(label="y", sensitive="sex").resolved()
    prep = AdaptivePreprocessor(DatasetProfile(tr, spec), 0).fit(tr)
    off, _ = utility_report(prep, tr, te, tr, include_sensitive=False)
    on, _ = utility_report(prep, tr, te, tr, include_sensitive=True)
    assert on["primary"]["tstr_score"] == 1.0 and off["primary"]["tstr_score"] < 0.7
    assert on["protocol"]["sensitive_attribute_as_feature"] is True
    assert off["protocol"]["sensitive_attribute_as_feature"] is False


def test_option_reaches_reports():
    df = _sex_driven(300, 3)
    cfg = SynthConfig(mode="none").with_overrides(
        training={"epochs": 3, "auto_size": False}, model={"latent_dim": 4, "hidden_dim": 16}
    )
    syn = TabularSynthesizer(DatasetSpec(label="y", sensitive="sex"), cfg).fit(df, holdout_size=0.3)
    rep = syn.evaluate(config=EvaluationConfig(utility_includes_sensitive=True, n_bootstrap=0))
    assert rep.meta["utility_includes_sensitive"] is True and "used as a model input: **yes**" in rep.to_markdown()
