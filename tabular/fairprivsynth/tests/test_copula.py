"""Factor Gaussian copula backend (model.backend="copula")."""

import numpy as np
import pytest
import torch

from fairprivsynth import ConfigError, DatasetSpec, SynthConfig, TabularSynthesizer
from fairprivsynth.datasets import MIXED_SPEC_KW, SAMPLE_SPEC, make_mixed_dataset, make_sample_dataset
from fairprivsynth.models.copula import GaussianCopulaFairModel

FAST = dict(training={"epochs": 8, "auto_size": False, "batch_size": 64, "patience": 8})


def _cfg(mode="both", **kw):
    return SynthConfig(mode=mode).with_overrides(model={"backend": "copula", **kw.pop("model", {})}, **FAST, **kw)


@pytest.fixture(scope="module")
def sample_data():
    return make_sample_dataset(500, seed=3)


@pytest.fixture(scope="module")
def fitted(sample_data):
    return TabularSynthesizer(SAMPLE_SPEC, _cfg()).fit(sample_data, holdout_size=0.2)


def test_fit_sample_schema_and_completeness(fitted, sample_data):
    out = fitted.sample(300, seed=1)
    assert isinstance(fitted.model, GaussianCopulaFairModel)
    assert list(out.columns) == list(sample_data.columns)
    assert out.isna().sum().sum() == 0  # complete output by default
    assert not out.astype(str).isin(["__missing__"]).any().any()
    assert set(out["sex"]) <= set(sample_data["sex"]) and set(out["approved"]) <= set(sample_data["approved"])
    assert out["age"].dtype.kind == "i"


def test_sampling_is_deterministic(fitted):
    assert fitted.sample(200, seed=5).equals(fitted.sample(200, seed=5))
    assert not fitted.sample(200, seed=5).equals(fitted.sample(200, seed=6))


def test_factor_count_and_full_rank(sample_data):
    syn = TabularSynthesizer(SAMPLE_SPEC, _cfg(model={"copula_factors": 3})).fit(sample_data)
    assert syn.model.k == 3 and float(syn.model.psi.max()) > 0  # unique variances only for k < d
    full = TabularSynthesizer(SAMPLE_SPEC, _cfg(model={"copula_factors": None})).fit(sample_data)
    assert full.model.k == full.model.d and float(full.model.psi.max()) == 0


def test_untrained_copula_reproduces_correlation(sample_data):
    """With 0 epochs of fine-tuning the model is the Gaussian copula itself: whitening then colouring is identity."""
    syn = TabularSynthesizer(SAMPLE_SPEC, _cfg(mode="none", model={"copula_factors": None})).fit(sample_data)
    m = syn.model
    U = torch.tensor(m.to_U(*syn.prep.transform_all(syn._train_df)[:2], randomize=False), dtype=torch.float32)
    rec = m.decode_u(m.encode_u(U))
    assert torch.corrcoef(torch.stack([rec[:, 0], U[:, 0]]))[0, 1] > 0.9


def test_fairness_losses_tracked(sample_data):
    active = TabularSynthesizer(
        SAMPLE_SPEC,
        SynthConfig(mode="both").with_overrides(
            fairness={"ramp_epochs": 50},
            model={"backend": "copula"},
            training={"epochs": 70, "auto_size": False, "patience": 70, "early_stopping_start_epoch": "auto"},
        ),
    ).fit(sample_data)
    assert active.history["fairness_activity"]["status"] == "full"
    assert active.history["fairness_terms_computed"] > 0
    off = TabularSynthesizer(SAMPLE_SPEC, _cfg(mode="privacy")).fit(sample_data)
    assert off.history["fairness_activity"]["status"] == "off" and off.history["fairness_terms_computed"] == 0


def test_privacy_noise_applies_to_copula_bank(sample_data):
    syn = TabularSynthesizer(SAMPLE_SPEC, _cfg(mode="privacy", privacy={"target_sigma": 0.5})).fit(sample_data)
    assert syn.bank.privatized
    assert not np.allclose(syn.bank.z, syn.artifacts["z_raw"])


def test_regression_target_and_missing_values():
    df = make_mixed_dataset(300, seed=2, regression=True)
    spec = DatasetSpec(**MIXED_SPEC_KW)
    syn = TabularSynthesizer(spec, _cfg()).fit(df, holdout_size=0.2)
    out = syn.sample(200, seed=0)
    assert syn.prep.target_type == "regression"
    assert out.isna().sum().sum() == 0 and not out.astype(str).isin(["__missing__"]).any().any()
    rep = syn.evaluate(synthetic=out)
    assert rep.metrics["tstr_rmse"] is not None and "prediction_mean_gap" in rep.metrics
    assert "tstr_rmse" in rep.reference


def test_target_free_and_no_sensitive(sample_data):
    spec = DatasetSpec(name="nolabel")
    syn = TabularSynthesizer(spec, _cfg(mode="privacy")).fit(sample_data.drop(columns=["approved", "sex"]))
    out = syn.sample(100, seed=0)
    assert list(out.columns) == [c for c in sample_data.columns if c not in ("approved", "sex")]
    assert not syn.model.has_target


def test_save_load_roundtrip(fitted, tmp_path):
    fitted.save(tmp_path / "m")
    loaded = TabularSynthesizer.load(tmp_path / "m")
    assert isinstance(loaded.model, GaussianCopulaFairModel)
    assert loaded.sample(100, seed=2).equals(fitted.sample(100, seed=2))


def test_copula_rejects_the_scm_layer():
    with pytest.raises(ConfigError, match="copula"):
        SynthConfig(mode="privacy").with_overrides(model={"backend": "copula", "use_causal_scm": True}).validate()


def test_cross_validation_runs(sample_data):
    cv = TabularSynthesizer(SAMPLE_SPEC, _cfg()).evaluate_cv(sample_data, n_splits=2)
    assert len(cv.folds) == 2 and "tstr_score" in cv.aggregate


# ---------------------------------------------------------------- chained gradient-boosting target (default)
def test_gradient_boosting_target_is_default_and_replaces_labels(fitted):
    from fairprivsynth.models.target_model import ChainedTargetModel

    assert fitted.effective_config.model.copula_target == "gradient_boosting"
    assert isinstance(fitted.target_model, ChainedTargetModel)
    assert fitted.fit_info["copula_target"]["model"] == "gradient boosting classifier"


def test_copula_target_option_skips_chained_step(sample_data):
    syn = TabularSynthesizer(SAMPLE_SPEC, _cfg(model={"copula_target": "copula"})).fit(sample_data)
    assert syn.target_model is None


def test_gradient_boosting_target_regression_range_and_utility():
    df = make_mixed_dataset(400, seed=7, regression=True)
    spec = DatasetSpec(**MIXED_SPEC_KW)
    gb = TabularSynthesizer(spec, _cfg()).fit(df, holdout_size=0.25)
    out = gb.sample(300, seed=0)
    lo, hi = gb._train_df["outcome"].min(), gb._train_df["outcome"].max()
    assert out["outcome"].between(lo, hi).all() and out.isna().sum().sum() == 0
    assert "out_of_fold_r2" in gb.fit_info["copula_target"]
    assert gb.evaluate(synthetic=out).metrics["tstr_r2"] is not None


def test_gradient_boosting_target_keeps_features_and_saves(fitted, tmp_path):
    a = fitted.sample(200, seed=4)
    b = fitted.with_generation()  # same model; chained step is deterministic given the seed
    assert a.equals(b.sample(200, seed=4))
    fitted.save(tmp_path / "gb")
    loaded = TabularSynthesizer.load(tmp_path / "gb")
    assert loaded.target_model is not None and loaded.sample(200, seed=4).equals(a)


def test_invalid_copula_target():
    with pytest.raises(ConfigError, match="copula_target"):
        SynthConfig().with_overrides(model={"copula_target": "xgb"}).validate()
