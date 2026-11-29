"""Behaviour introduced in 0.5.0: complete output, proxy-aware label repair, fairness-activity tracking, real-data
references limited to utility and fairness, anchor-sampler fallback, undefined DCR ratio."""

import numpy as np
import pandas as pd
import pytest

from fairprivsynth import ConfigError, DatasetSpec, SynthConfig, TabularSynthesizer
from fairprivsynth.datasets import MIXED_SPEC_KW, SAMPLE_SPEC, make_mixed_dataset, make_sample_dataset
from fairprivsynth.fairness.repair import quantile_align
from fairprivsynth.generation import resolve_generation
from fairprivsynth.training import fairness_activity
from fairprivsynth.variants import fairness_off, variant_config

FAST = dict(
    training={"epochs": 6, "auto_size": False, "batch_size": 64, "patience": 6},
    model={"latent_dim": 6, "hidden_dim": 32},
)
SHORT_RAMP = {"fairness": {"ramp_epochs": 2}}  # lets the active-fairness variants run in a 6-epoch test


def _fast(backend="vae", **extra):
    """FAST overrides with the requested backend (model sizes only matter for the VAE)."""
    model = dict(FAST["model"], backend=backend)
    return dict(training=FAST["training"], model=model, **extra)


@pytest.fixture(scope="module")
def sample_data():
    return make_sample_dataset(500, seed=4)


# ---------------------------------------------------------------- complete output
@pytest.mark.parametrize("backend", ["vae", "copula"])
def test_no_missing_values_in_output(backend):
    df = make_mixed_dataset(300, seed=5)
    assert df.isna().any().any()  # the input has gaps (numeric, categorical, ordinal)
    syn = TabularSynthesizer(
        DatasetSpec(**MIXED_SPEC_KW), SynthConfig(mode="both").with_overrides(**_fast(backend))
    ).fit(df)
    out = syn.sample(400, seed=0)
    assert out.isna().sum().sum() == 0
    assert not out.astype(str).isin(["__missing__", "nan", "None"]).any().any()


def test_restore_missingness_still_available():
    df = make_mixed_dataset(300, seed=5)
    syn = TabularSynthesizer(
        DatasetSpec(**MIXED_SPEC_KW),
        SynthConfig(mode="none").with_overrides(generation={"restore_missingness": True}, **FAST),
    ).fit(df)
    assert syn.effective_config.generation.restore_missingness


# ---------------------------------------------------------------- label repair
def test_quantile_align_equalises_groups():
    rng = np.random.default_rng(0)
    p = np.r_[rng.uniform(0.0, 0.5, 500), rng.uniform(0.5, 1.0, 500)]
    g = np.r_[np.zeros(500), np.ones(500)]
    full = quantile_align(p, g, 1.0)
    assert abs(full[g == 0].mean() - full[g == 1].mean()) < 0.01
    assert np.allclose(quantile_align(p, g, 0.0), p)
    half = quantile_align(p, g, 0.5)
    assert abs(half[g == 0].mean() - half[g == 1].mean()) < abs(p[g == 0].mean() - p[g == 1].mean())


@pytest.mark.parametrize("backend", ["vae", "copula"])
def test_proxy_repair_changes_only_labels(sample_data, backend):
    cfg = variant_config("vae", "both").with_overrides(**_fast(backend, **SHORT_RAMP))
    syn = TabularSynthesizer(SAMPLE_SPEC, cfg).fit(sample_data)
    rep_on = syn.sample(400, seed=3)
    rep_off = syn.with_generation(label_repair="none").sample(400, seed=3)
    feats = [c for c in sample_data.columns if c != "approved"]
    assert rep_on[feats].equals(rep_off[feats])
    assert syn.fit_info["last_label_repair"]["flipped_share"] > 0
    assert set(rep_on["approved"]) <= set(sample_data["approved"])


def test_proxy_repair_needs_binary_label():
    df = make_mixed_dataset(300, seed=1, regression=True)
    cfg = SynthConfig(mode="none").with_overrides(generation={"label_repair": "proxy"}, **FAST)
    with pytest.raises(ConfigError, match="binary"):
        TabularSynthesizer(DatasetSpec(**MIXED_SPEC_KW), cfg).fit(df)


def test_repair_survives_save_load(sample_data, tmp_path):
    syn = TabularSynthesizer(SAMPLE_SPEC, variant_config("vae", "both").with_overrides(**_fast(**SHORT_RAMP))).fit(
        sample_data
    )
    syn.save(tmp_path / "m")
    loaded = TabularSynthesizer.load(tmp_path / "m")
    assert loaded.label_repair is not None
    assert loaded.sample(200, seed=1).equals(syn.sample(200, seed=1))


def test_fairness_off_keeps_generation_fixes():
    cfg = fairness_off(variant_config("vae", "both"))
    assert cfg.fairness.strength == 0 and cfg.generation.label_repair == "proxy"
    assert cfg.generation.sensitive_strategy == "marginal"


# ---------------------------------------------------------------- fairness activity
def test_fairness_activity_status():
    cfg = SynthConfig(mode="fairness")
    f = cfg.fairness
    full = {"adv": f.w_adv, "mmd": f.w_mmd, "hsic": f.w_hsic}
    assert fairness_activity({"fairness_weights_at_best": full}, cfg)["status"] == "full"
    assert (
        fairness_activity({"fairness_weights_at_best": {k: 0.01 * v for k, v in full.items()}}, cfg)["status"]
        == "inactive"
    )
    assert (
        fairness_activity({"fairness_weights_at_best": {k: 0.5 * v for k, v in full.items()}}, cfg)["status"]
        == "partial"
    )
    assert fairness_activity({}, SynthConfig(mode="none"))["status"] == "off"


def test_inactive_warning_in_report(sample_data):
    syn = TabularSynthesizer(
        SAMPLE_SPEC,
        SynthConfig(mode="fairness").with_overrides(
            training={"epochs": 40, "auto_size": False, "patience": 3}, model={"latent_dim": 6, "hidden_dim": 32}
        ),
    ).fit(sample_data, holdout_size=0.2)
    rep = syn.evaluate()
    if syn.history["fairness_activity"]["status"] in ("inactive", "partial"):
        assert any("fairness losses enabled but" in w for w in rep.warnings)


# ---------------------------------------------------------------- report references
def test_reference_only_for_utility_and_fairness(sample_data):
    from fairprivsynth.evaluation.registry import METRICS

    syn = TabularSynthesizer(SAMPLE_SPEC, SynthConfig(mode="none").with_overrides(**FAST)).fit(
        sample_data, holdout_size=0.25
    )
    rep = syn.evaluate()
    assert rep.reference, "real-data utility/fairness values expected"
    assert {METRICS[k]["family"] for k in rep.reference} <= {"utility", "fairness"}
    assert "tstr_score" in rep.reference and "demographic_parity_diff" in rep.reference
    md = rep.to_markdown()
    assert "Real-data utility and fairness" in md and "trained on real data" in md


# ---------------------------------------------------------------- generation fixes
def test_anchor_sampler_falls_back_when_more_rows_than_bank():
    cfg = SynthConfig(mode="privacy")
    assert resolve_generation(cfg, 100, 50)["sampler"] == "anchor"
    r = resolve_generation(cfg, 100, 500)
    assert r["sampler"] == "interpolation" and "note" in r


def test_privacy_mode_without_exact_duplicates(sample_data):
    syn = TabularSynthesizer(SAMPLE_SPEC, SynthConfig(mode="privacy").with_overrides(**FAST)).fit(sample_data)
    out = syn.sample(3 * len(syn._train_df), seed=0)
    assert out.duplicated().mean() < 0.05


# ---------------------------------------------------------------- 0.5.2: marginal calibration, copula
def test_marginal_calibration_matches_training_marginals(sample_data):
    from scipy.stats import ks_2samp

    syn = TabularSynthesizer(SAMPLE_SPEC, SynthConfig(mode="none").with_overrides(**FAST)).fit(sample_data)
    plain = syn.sample(400, seed=2)
    cal = syn.with_generation(marginal_calibration=True).sample(400, seed=2)
    train = syn._train_df
    for col in syn.prep.numeric_cols:
        assert (
            ks_2samp(cal[col], train[col].dropna()).statistic
            <= ks_2samp(plain[col], train[col].dropna()).statistic + 1e-9
        )
        # order is kept: a larger decoded value never gets a smaller calibrated value (weakly monotone)
        p_, c_ = plain[col].to_numpy(float), cal[col].to_numpy(float)
        o = np.argsort(p_, kind="stable")
        strict = np.diff(p_[o]) > 0
        assert (np.diff(c_[o])[strict] >= 0).all()
    assert cal["age"].dtype.kind == "i" and cal.isna().sum().sum() == 0
    others = [c for c in sample_data.columns if c not in syn.prep.numeric_cols]
    assert cal[others].equals(plain[others])  # only numeric features change


def test_marginal_calibration_with_missing_values_and_save(tmp_path):
    df = make_mixed_dataset(300, seed=3)
    syn = TabularSynthesizer(
        DatasetSpec(**MIXED_SPEC_KW),
        SynthConfig(mode="both").with_overrides(generation={"marginal_calibration": True}, **FAST),
    ).fit(df)
    out = syn.sample(200, seed=1)
    assert out.isna().sum().sum() == 0
    syn.save(tmp_path / "m")
    assert TabularSynthesizer.load(tmp_path / "m").sample(200, seed=1).equals(out)


def test_copula_variant(sample_data):
    cfg = variant_config("copula", "both")
    assert cfg.model.backend == "copula" and cfg.model.copula_target == "gradient_boosting"
    assert cfg.generation.label_repair == "proxy" and cfg.generation.sensitive_strategy == "marginal"
    assert cfg.fairness.ramp_epochs is not None and cfg.fairness.strength == 1.0
    syn = TabularSynthesizer(
        SAMPLE_SPEC,
        cfg.with_overrides(training={"epochs": 8, "auto_size": False, "patience": 8}, fairness={"ramp_epochs": 2}),
    ).fit(sample_data)
    assert syn.history["fairness_activity"]["status"] == "full" and syn.target_model is not None
    assert syn.sample(100, seed=0).isna().sum().sum() == 0


def test_fixed_noise_matches_adaptive_average(sample_data):
    syn = TabularSynthesizer(SAMPLE_SPEC, SynthConfig(mode="privacy").with_overrides(**FAST)).fit(sample_data)
    ad = syn.with_privacy_noise(0.5)
    fx = syn.with_privacy_noise(0.5, noise_shape="fixed")
    a_scale, f_scale = ad.artifacts["noise_scale"].ravel(), fx.artifacts["noise_scale"].ravel()
    assert np.allclose(f_scale, a_scale.mean()) and a_scale.std() > 0
    assert fx.bank.noise_params["noise_shape"] == "fixed"
    with pytest.raises(ConfigError, match="noise_shape"):
        SynthConfig(mode="privacy").with_overrides(privacy={"noise_shape": "x"}).validate()


def test_marginal_calibration_breaks_ties_randomly_and_keeps_decimals():
    rng = np.random.default_rng(0)
    df = make_sample_dataset(400, seed=4)
    df["flag"] = (rng.random(len(df)) < 0.3).astype(int)  # a 0/1 column treated as numeric
    df["score"] = np.round(rng.normal(3.5, 0.4, len(df)), 2)  # two decimals
    syn = TabularSynthesizer(SAMPLE_SPEC, SynthConfig(mode="none").with_overrides(**FAST)).fit(df)
    prep = syn.prep
    assert prep.numeric_decimals["score"] == 2 and "flag" in prep.integer_cols
    # all values tied: which rows become 1 must not depend on their position in the table
    feats = pd.DataFrame({c: np.zeros(1000) for c in prep.numeric_cols})
    out = prep.calibrate_marginals(feats, rng=np.random.default_rng(1))
    ones = out["flag"].to_numpy() == 1
    assert 0.2 < ones.mean() < 0.4
    assert 0.5 * ones.mean() < ones[:500].mean() < 1.5 * ones.mean()  # not all at the end of the table
    cal = syn.with_generation(marginal_calibration=True).sample(300, seed=3)
    assert cal["flag"].dtype.kind == "i" and set(cal["flag"].unique()) <= {0, 1}
    assert np.allclose(cal["score"], cal["score"].round(2))


def test_marginal_calibration_ranks_unrounded_values():
    """A 0/1 column is ranked by the generator's unrounded output, so the rows turned into 1 are the ones the
    generator was closest to 1 for, not the last rows of the table."""
    rng = np.random.default_rng(0)
    df = make_sample_dataset(400, seed=5)
    df["flag"] = (rng.random(len(df)) < 0.3).astype(int)
    syn = TabularSynthesizer(SAMPLE_SPEC, SynthConfig(mode="none").with_overrides(**FAST)).fit(df)
    prep = syn.prep
    raw = pd.DataFrame({c: np.linspace(0.0, 0.45, 200) for c in prep.numeric_cols})  # all would round to 0
    out = prep.calibrate_marginals(raw)
    ones = out["flag"].to_numpy() == 1
    assert ones.any() and ones[-int(ones.sum()) :].all()  # exactly the largest raw values became 1
