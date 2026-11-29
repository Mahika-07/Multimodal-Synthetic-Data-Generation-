import pytest

from fairprivsynth import ConfigError, SynthConfig, apply_size_tier


@pytest.mark.parametrize(
    "mode,f,p", [("none", False, False), ("fairness", True, False), ("privacy", False, True), ("both", True, True)]
)
def test_modes_are_independent_flags(mode, f, p):
    c = SynthConfig.from_mode(mode)
    assert (c.fairness.enabled, c.privacy.enabled, c.mode) == (f, p, mode)


def test_json_roundtrip(tmp_path):
    c = SynthConfig.from_mode(
        "both", training={"epochs": 7}, evaluation={"classifiers": ("random_forest", "logistic_regression")}
    )
    c.save_json(str(tmp_path / "c.json"))
    assert SynthConfig.load_json(str(tmp_path / "c.json")) == c


def test_unknown_sampler_is_rejected():
    with pytest.raises(ConfigError):
        SynthConfig.from_mode("none", generation={"sampler": "nope"}).validate()


def test_unknown_option_rejected():
    with pytest.raises(ConfigError):
        SynthConfig().with_overrides(training={"nope": 1})


def test_size_tier_does_not_mutate():
    c = SynthConfig()
    before = c.to_dict()
    c2, tier = apply_size_tier(c, 50)
    assert tier == "Tiny" and c.to_dict() == before and c2.model.latent_dim == 10
