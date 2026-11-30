"""Mode-specific configuration validation: nothing is enabled, disabled or ignored silently."""
import numpy as np
import pandas as pd
import pytest

from fair_private_synthetic_images import (ConfigError, DatasetConfig, FairnessConfig, FairSyntheticGenerator, GenerationConfig, IntegrationConfig,
                                   LatentConfig, PrivacyConfig)
from fair_private_synthetic_images.toy import ToyDecoder, ToyImageEncoder


def test_defaults_are_valid():
    LatentConfig().validate(8)
    FairnessConfig().validate()
    PrivacyConfig().validate()
    PrivacyConfig.celeba_v2().validate()
    IntegrationConfig().validate()
    GenerationConfig().validate()


@pytest.mark.parametrize("kw,msg", [
    (dict(resolution=100), "divisible"), (dict(resolution=0), "> 0"), (dict(cfg_drop=1.0), "cfg_drop"), (dict(gen_channels=(30, 64)), "divisible"),
    (dict(feature_resolution=225), "feature_resolution"), (dict(enc_lr=-1.0), ">= 0")])
def test_latent_config_errors(kw, msg):
    with pytest.raises(ConfigError, match=msg):
        LatentConfig(**kw).validate(8)


@pytest.mark.parametrize("kw,msg", [(dict(lam_fair=-1), ">= 0"), (dict(lam_fair=0.0, lam_eo=0.0), "unregularised"),
                                    (dict(mmd_factors=()), "mmd_factors"), (dict(mmd_factors=(1.0, -1.0)), "mmd_factors")])
def test_fairness_config_errors(kw, msg):
    with pytest.raises(ConfigError, match=msg):
        FairnessConfig(**kw).validate()


@pytest.mark.parametrize("kw,msg", [(dict(attr_dim=128), "attr_dim"), (dict(min_images_per_identity=1), ">= 2"), (dict(split_input="x"), "split_input"),
                                    (dict(match_source="guess"), "match_source"), (dict(privacy_noise_std=-0.1), ">= 0"),
                                    (dict(preserve_columns=["a"], match_columns=["a", "b"]), "subset"), (dict(small_identities="ignore"), "small_identities"),
                                    (dict(val_fraction=1.0), "val_fraction")])
def test_privacy_config_errors(kw, msg):
    with pytest.raises(ConfigError, match=msg):
        PrivacyConfig(**kw).validate()


def test_privacy_presets_reproduce_the_two_notebooks():
    c, i = PrivacyConfig.celeba_v2(), PrivacyConfig.isic_v3()
    assert (c.split_input, c.z_util_dim, c.same_identity_swap, c.max_pos_weight, c.selection, c.privacy_noise_std, c.style_noise_std,
            c.train_noise_max, c.train_style_noise_max, c.match_source) == ("semantic", 64, False, 1.0, "v2", 0.75, 1.0, 1.25, 1.75, "predicted")
    assert (i.split_input, i.z_util_dim, i.same_identity_swap, i.w_same, i.max_pos_weight, i.selection, i.privacy_noise_std, i.style_noise_std) == \
           ("semantic+condition", 128, True, 2.0, 25.0, "v3", 0.5, 0.5)
    assert PrivacyConfig.celeba_v2(privacy_noise_std=0.3).privacy_noise_std == 0.3


def test_dataset_config_errors():
    with pytest.raises(ConfigError, match="metadata_path"):
        DatasetConfig(image_root="x").validate()
    with pytest.raises(ConfigError, match="class_folders"):
        DatasetConfig(image_root="x", layout="class_folders", sensitive_columns=["s"]).validate()
    with pytest.raises(ConfigError, match="not a string"):
        DatasetConfig(metadata_path="m.csv", sensitive_columns="sex").validate()
    with pytest.raises(ConfigError, match="twice"):
        DatasetConfig(metadata_path="m.csv", target_column="a", sensitive_columns=["a"]).validate()
    with pytest.raises(ConfigError, match="fraction"):
        DatasetConfig(metadata_path="m.csv", validation_fraction=0.6, test_fraction=0.5).validate()
    d = DatasetConfig(metadata_path=pd.DataFrame({"a": [1]}), sensitive_columns=["s1", "s2"]).to_dict()
    assert d["metadata_path"].startswith("<DataFrame") and d["sensitive_columns"] == ["s1", "s2"]


@pytest.mark.parametrize("kw,msg", [(dict(num_images=0), "> 0"), (dict(composition="balanced"), "composition"), (dict(composition="custom"), "custom_proportions"),
                                    (dict(composition="natural", custom_proportions={(0, 0): 1}), "refusing"), (dict(shortfall_policy="ignore"), "shortfall"),
                                    (dict(margin=0.5), "margin"), (dict(memorization_percentile=0), "memorization_percentile")])
def test_generation_config_errors(kw, msg):
    with pytest.raises(ConfigError, match=msg):
        GenerationConfig(**kw).validate()


def test_generation_defaults_follow_the_mode_and_never_enable_fairness_silently():
    g = GenerationConfig()
    assert (g.resolved("fairness", "latent_diffusion").composition, g.resolved("fairness", "latent_diffusion").quality_filter) == ("group_balanced", True)
    assert (g.resolved("none", "latent_diffusion").composition, g.resolved("none", "latent_diffusion").quality_filter) == ("natural", False)
    assert g.resolved("privacy", "pretrained_decoder").composition == "natural"
    for mode in ("none", "privacy"):
        with pytest.raises(ConfigError, match="fairness composition control"):
            GenerationConfig(composition="group_balanced").resolved(mode, "latent_diffusion" if mode == "none" else "pretrained_decoder")
    with pytest.raises(ConfigError, match="quality gates exist only"):
        GenerationConfig(quality_filter=True).resolved("privacy", "pretrained_decoder")
    assert g.composition is None  # resolved() returns a copy


def test_mode_is_required_and_validated():
    with pytest.raises(TypeError):
        FairSyntheticGenerator()  # no default mode
    with pytest.raises(ConfigError, match="no default"):
        FairSyntheticGenerator("fair")
    with pytest.raises(ConfigError, match="explicit backend"):
        FairSyntheticGenerator("none")
    with pytest.raises(ConfigError, match="not compatible"):
        FairSyntheticGenerator("fairness", backend="pretrained_decoder")
    with pytest.raises(ConfigError, match="fixed staged"):
        FairSyntheticGenerator("privacy_fairness", backend="latent_diffusion")


@pytest.mark.parametrize("mode,kw,name", [
    ("privacy", dict(fairness=FairnessConfig()), "fairness"), ("privacy", dict(latent=LatentConfig()), "latent"),
    ("fairness", dict(privacy=PrivacyConfig()), "privacy"), ("fairness", dict(decoder=ToyDecoder()), "decoder"),
    ("fairness", dict(semantic_encoder=ToyImageEncoder()), "semantic_encoder"), ("fairness", dict(integration=IntegrationConfig()), "integration"),
    ("privacy", dict(label_auditor=lambda x: x), "label_auditor"), ("none", dict(backend="pretrained_decoder", latent=LatentConfig()), "latent"),
    ("none", dict(backend="latent_diffusion", fairness=FairnessConfig()), "fairness"), ("none", dict(backend="latent_diffusion", decoder=ToyDecoder()), "decoder")])
def test_parameters_of_a_disabled_mechanism_are_rejected(mode, kw, name):
    with pytest.raises(ConfigError, match=f"{name} was given but is not used"):
        FairSyntheticGenerator(mode, **kw)


def test_defaults_used_are_recorded():
    g = FairSyntheticGenerator("privacy_fairness")
    assert {d.split(" =")[0] for d in g.defaults_used} == {"latent", "fairness", "privacy", "integration"}
    assert FairSyntheticGenerator("none", backend="pretrained_decoder").defaults_used == []


def test_roundtrip_dict():
    c = LatentConfig(resolution=64, gen_channels=(32, 64))
    assert LatentConfig.from_dict(c.to_dict()) == c
    p = PrivacyConfig(preserve_columns=["a", "b"], match_columns=["a"])
    assert PrivacyConfig.from_dict(p.to_dict()) == p
    with pytest.raises(ConfigError, match="unknown"):
        LatentConfig.from_dict({"resolutoin": 64})
    assert '"composition": null' in GenerationConfig().to_json()
