"""s-conditioned decoder, sensitive-attribute sampling strategies, consistency metric and group-calibrated noise."""

import numpy as np
import pandas as pd
import pytest
import torch

from fairprivsynth import ConfigError, DatasetSpec, EvaluationConfig, SynthConfig, TabularSynthesizer
from fairprivsynth.generation import LatentBank, _sample_sensitive, sensitive_distribution
from fairprivsynth.models.vae import FairVAE
from fairprivsynth.privacy.group_calibration import calibrate_group_multipliers
from fairprivsynth.privacy.noise import TabularPrivacyModule

FAST = dict(
    training={"epochs": 30, "auto_size": False, "batch_size": 32, "patience": 30, "val_fraction": 0.15},
    model={"latent_dim": 6, "hidden_dim": 32},
)


def proxy_data(n=400, seed=0):
    """'code' is a perfect proxy of the sensitive attribute (like German Attribute9); label depends on x only."""
    rng = np.random.default_rng(seed)
    s = rng.choice(["f", "m"], n, p=[0.3, 0.7])
    x = rng.normal(size=n)
    code = np.where(s == "f", rng.choice(["F1", "F2"], n), rng.choice(["M1", "M2"], n))
    y = np.where(x + rng.normal(scale=0.5, size=n) > 0, "yes", "no")
    return pd.DataFrame({"x": x, "z2": rng.normal(size=n), "code": code, "s": s, "y": y})


SPEC = DatasetSpec(name="proxy", label="y", sensitive="s", min_group_count=10)


def test_conditioned_decoder_shapes_and_requires_s():
    m = FairVAE(5, 3, 2, 2, 16, decoder_conditions_on_s=True)
    x = torch.randn(4, 5)
    recon, *_ = m(x, y=torch.tensor([0, 1, 0, 1]), s=torch.tensor([0, 1, 1, 0]))
    assert recon.shape == (4, 5) and m.decoder[0].in_features == 3 + 2
    with pytest.raises(ValueError, match="pass s"):
        m.decode(torch.randn(2, 3))
    plain = FairVAE(5, 3, 2, 2, 16)
    assert plain.decoder[0].in_features == 3 and plain.decode(torch.randn(2, 3)).shape == (2, 5)


def test_sensitive_distributions_and_sampling():
    bank = LatentBank(np.zeros((10, 2)), np.array([0] * 6 + [1] * 4), np.array([0, 0, 0, 1, 1, 1, 0, 0, 0, 1]), False)
    d = sensitive_distribution(bank, 2, "classification", "marginal")
    assert np.allclose(d["marginal"], [0.6, 0.4])
    assert np.allclose(sensitive_distribution(bank, 2, "classification", "uniform")["marginal"], [0.5, 0.5])
    lc = sensitive_distribution(bank, 2, "classification", "label_conditional")
    assert np.allclose(lc["conditional"][0], [0.5, 0.5]) and np.allclose(lc["conditional"][1], [0.75, 0.25])
    rng = np.random.default_rng(0)
    y = np.array([1] * 20000)
    s = _sample_sensitive("label_conditional", lc, y, "classification", rng)
    assert abs(s.mean() - 0.25) < 0.02
    s2 = _sample_sensitive("marginal", d, y, "classification", rng)
    assert abs(s2.mean() - 0.4) < 0.02


def test_marginal_strategy_breaks_label_dependence_and_cond_decoder_keeps_proxies_consistent():
    df = proxy_data(500)
    ec = EvaluationConfig(n_bootstrap=0)
    base = SynthConfig(mode="fairness", random_state=0).with_overrides(**FAST)
    plain = TabularSynthesizer(SPEC, base).fit(df, holdout_size=0.25)
    cond = TabularSynthesizer(SPEC, base.with_overrides(model={"decoder_conditions_on_s": True})).fit(
        df, holdout_size=0.25
    )
    r_plain = plain.with_generation(sensitive_strategy="marginal").evaluate(config=ec)
    r_cond = cond.with_generation(sensitive_strategy="marginal").evaluate(config=ec)
    assert r_cond.fidelity["sensitive_consistency"]["real_holdout"] > 0.95  # 'code' determines s in real data
    assert r_cond.metrics["sensitive_consistency"] > r_plain.metrics["sensitive_consistency"] + 0.2
    assert any("decoder that does not see the sensitive" in w for w in r_plain.warnings)
    big = cond.with_generation(sensitive_strategy="marginal").sample(4000, seed=1)
    rate = (big["y"] == "yes").groupby(big["s"]).mean()
    assert abs(rate["f"] - rate["m"]) < 0.05  # label independent of s
    assert abs((big["s"] == "f").mean() - (df["s"] == "f").mean()) < 0.04


def test_with_generation_shares_model_and_save_load_conditioned(tmp_path):
    df = proxy_data(300, seed=1)
    cfg = (
        SynthConfig(mode="fairness", random_state=0)
        .with_overrides(**FAST)
        .with_overrides(model={"decoder_conditions_on_s": True})
    )
    syn = TabularSynthesizer(SPEC, cfg).fit(df)
    v = syn.with_generation(sensitive_strategy="uniform")
    assert v.model is syn.model and v.config.generation.sensitive_strategy == "uniform"
    assert syn.config.generation.sensitive_strategy == "anchor"
    v.save(str(tmp_path / "m"))
    re = TabularSynthesizer.load(str(tmp_path / "m"))
    assert re.model.decoder_conditions_on_s
    pd.testing.assert_frame_equal(v.sample(50, seed=4), re.sample(50, seed=4))


def test_noise_components_reproduce_mechanism_and_multipliers_scale_noise():
    z = np.random.default_rng(0).normal(size=(50, 4))
    mod = TabularPrivacyModule(k=5, target_sigma=0.3)
    zp, sc = mod.apply_bounded_noise(z, np.random.default_rng(1))
    zp1, sc1 = mod.apply_bounded_noise(z, np.random.default_rng(1), multipliers=np.ones(50))
    assert np.allclose(zp, zp1) and np.allclose(sc, sc1)
    mult = np.r_[np.full(25, 3.0), np.ones(25)]
    zp3, _ = mod.apply_bounded_noise(z, np.random.default_rng(1), multipliers=mult)
    assert np.allclose(zp3[:25] - z[:25], 3 * (zp[:25] - z[:25])) and np.allclose(zp3[25:], zp[25:])


def test_calibration_search_logic():
    groups = np.array([0] * 30 + [1] * 70)

    def exposure(mrow):  # group 0 exposure falls with its multiplier; group 1 fixed
        return {0: 0.6 - 0.05 * float(mrow[0]), 1: 0.45}

    out = calibrate_group_multipliers(groups, exposure, [1, 1.5, 2, 3, 4, 6], ["a", "b"])
    assert out["reference_group"] == "b" and out["multipliers"] == {"a": 3.0, "b": 1.0} and out["reached"]["a"]
    out2 = calibrate_group_multipliers(groups, lambda m: {0: 0.9, 1: 0.45}, [1, 2, 4], ["a", "b"])
    assert out2["multipliers"]["a"] == 4.0 and out2["reached"]["a"] is False


def test_group_calibration_config_validation_and_manual_application():
    with pytest.raises(ConfigError, match="needs privacy.enabled"):
        SynthConfig(mode="fairness").with_overrides(privacy={"group_calibration": "nn_ratio"}).validate()
    with pytest.raises(ConfigError, match="group_sigma_multipliers"):
        SynthConfig(mode="privacy").with_overrides(privacy={"group_calibration": "manual"}).validate()
    df = proxy_data(300, seed=2)
    syn = TabularSynthesizer(SPEC, SynthConfig(mode="privacy", random_state=0).with_overrides(**FAST)).fit(df)
    man = syn.with_privacy_noise(0.5, group_calibration="manual", group_sigma_multipliers={"f": 4.0})
    plain = syn.with_privacy_noise(0.5)
    sf = man.prep.transform_sensitive(man._train_df) == man.prep.sensitive_categories.index("f")
    disp_m = np.linalg.norm(man.bank.z - man.artifacts["z_raw"], axis=1)
    disp_p = np.linalg.norm(plain.bank.z - plain.artifacts["z_raw"], axis=1)
    assert np.allclose(disp_m[sf], 4 * disp_p[sf], rtol=1e-4) and np.allclose(disp_m[~sf], disp_p[~sf], rtol=1e-4)
    assert man.fit_info["group_calibration"]["multipliers"] == {"f": 4.0, "m": 1.0}
    with pytest.raises(ConfigError, match="unknown groups"):
        syn.with_privacy_noise(0.5, group_calibration="manual", group_sigma_multipliers={"x": 2.0})


def test_automatic_calibration_records_result():
    df = proxy_data(300, seed=3)
    syn = TabularSynthesizer(SPEC, SynthConfig(mode="privacy", random_state=0).with_overrides(**FAST)).fit(df)
    for method in ("nn_ratio", "val_auc"):
        v = syn.with_privacy_noise(0.3, group_calibration=method, calibration_grid=(1.0, 2.0, 4.0))
        gc = v.fit_info["group_calibration"]
        assert set(gc["multipliers"]) == {"f", "m"} and gc["measure"] in ("nn_ratio", "val_auc")
        assert gc["method"] == method and min(gc["multipliers"].values()) == 1.0


def test_calibration_without_two_defined_groups_returns_named_keys():
    out = calibrate_group_multipliers(np.array([0, 0, 1, 1]), lambda m: {0: 0.6, 1: None}, [1, 2], ["a", "b"])
    assert out["multipliers"] == {"a": 1.0, "b": 1.0} and out["reference_group"] is None
