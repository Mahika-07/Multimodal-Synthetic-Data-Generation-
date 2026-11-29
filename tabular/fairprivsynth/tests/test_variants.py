"""Opt-in method variants: proportional anchors, fairness ramp horizon, auto checkpoint start.

The German loader test lives in ``tests/integration/test_german_loader.py`` (needs a local data file).
"""

import numpy as np
import pytest

from fairprivsynth import ConfigError, DatasetSpec, SynthConfig, TabularSynthesizer
from fairprivsynth.datasets import make_sample_dataset
from fairprivsynth.fairness.losses import AdaptiveFairnessScheduler
from fairprivsynth.generation import _proportional_counts, sample_anchor_indices
from fairprivsynth.variants import VARIANTS, variant_config

FAST = dict(
    training={"epochs": 40, "auto_size": False, "batch_size": 64, "patience": 3},
    model={"latent_dim": 6, "hidden_dim": 32},
)
SPEC = DatasetSpec(name="sample", label="approved", sensitive="sex")


def test_proportional_counts_sum_and_ratio():
    c = _proportional_counts(np.array([70.0, 20.0, 10.0]), 999)
    assert c.sum() == 999 and list(c) == [699, 200, 100]


def test_anchor_strategies():
    y, s = np.array([0] * 70 + [1] * 30), np.array([0, 1] * 50)
    rng = np.random.default_rng(0)
    assert y[sample_anchor_indices(y, s, 1000, rng, strategy="proportional")].mean() == pytest.approx(0.3)
    assert y[sample_anchor_indices(y, s, 1000, rng, strategy="balanced")].mean() == pytest.approx(0.5)
    with pytest.raises(ValueError):
        sample_anchor_indices(y, s, 10, rng, strategy="nope")


def test_default_balanced_path_unchanged():
    """The default must reproduce the original implementation's anchor draw exactly (same RNG calls)."""
    y, s = np.array([0] * 7 + [1] * 3), np.array([0, 1] * 5)
    a = sample_anchor_indices(y, s, 20, np.random.default_rng(3))
    rng = np.random.default_rng(3)
    buckets = [b for b in (np.where((y == yy) & (s == ss))[0] for yy in (0, 1) for ss in (0, 1)) if len(b)]
    exp = np.concatenate(
        [
            rng.choice(b, size=20 // len(buckets) + int(i < 20 % len(buckets)), replace=True)
            for i, b in enumerate(buckets)
        ]
    )
    rng.shuffle(exp)
    assert np.array_equal(a, exp)


def test_ramp_horizon():
    nb = AdaptiveFairnessScheduler(warmup=10, max_adv=1.0)
    rp = AdaptiveFairnessScheduler(warmup=10, max_adv=1.0, ramp_epochs=50)
    assert nb.weights(60, 350)["adv"] == pytest.approx((50 / 340) ** 2)
    assert rp.weights(60, 350)["adv"] == pytest.approx(1.0) and rp.weights(35, 350)["adv"] == pytest.approx(0.25)
    assert rp.weights(5, 350)["adv"] == 0


def test_auto_start_needs_ramp_and_selects_active_checkpoint():
    with pytest.raises(ConfigError, match="ramp_epochs"):
        SynthConfig(mode="fairness").with_overrides(training={"early_stopping_start_epoch": "auto"}).validate()
    cfg = (
        SynthConfig(mode="fairness", random_state=0)
        .with_overrides(**FAST)
        .with_overrides(fairness={"ramp_epochs": 10, "warmup": 5}, training={"early_stopping_start_epoch": "auto"})
    )
    syn = TabularSynthesizer(SPEC, cfg).fit(make_sample_dataset(300, seed=0))
    assert syn.history["best_epoch"] >= 15 and syn.history["fairness_weights_at_best"]["adv"] == pytest.approx(1.0)


def test_variants_change_only_their_options():
    base = SynthConfig(mode="both", seed=42).to_dict()
    for name in VARIANTS:
        d = variant_config(name, "both").to_dict()
        changed = {(sec, k) for sec in d if isinstance(d[sec], dict) for k in d[sec] if d[sec][k] != base[sec][k]}
        expected = {(sec, k) for sec, opts in VARIANTS[name].items() for k in opts}
        assert changed == expected


def test_proportional_generation_keeps_label_balance():
    df = make_sample_dataset(600, seed=2)
    cfg = (
        SynthConfig(mode="none", random_state=0)
        .with_overrides(**FAST)
        .with_overrides(generation={"anchor_strategy": "proportional", "label_strategy": "anchor"})
    )
    s = TabularSynthesizer(SPEC, cfg).fit(df).sample(2000)
    real = (df["approved"] == "yes").mean()
    assert abs((s["approved"] == "yes").mean() - real) < 0.05


def test_only_the_two_presets_exist_and_are_described():
    from fairprivsynth.variants import VARIANT_DESCRIPTIONS

    assert set(VARIANTS) == set(VARIANT_DESCRIPTIONS) == {"vae", "copula"}
    with pytest.raises(KeyError):
        variant_config("nope", "both")


def test_vae_and_copula_set_exactly_the_documented_options():
    assert VARIANTS["vae"] == {
        "generation": {"anchor_strategy": "proportional", "sensitive_strategy": "marginal", "label_repair": "proxy"},
        "fairness": {"ramp_epochs": 50},
        "training": {"early_stopping_start_epoch": "auto"},
        "model": {"decoder_conditions_on_s": True},
    }
    assert VARIANTS["copula"]["model"] == {"decoder_conditions_on_s": True, "backend": "copula"}


def test_cli_lists_variants(capsys):
    from fairprivsynth.cli import main

    main(["variants"])
    out = capsys.readouterr().out
    assert all(name in out for name in VARIANTS)


def test_loading_tolerates_config_options_unknown_to_this_release(tmp_path, caplog):
    import json
    import logging

    syn = TabularSynthesizer(SPEC, SynthConfig(mode="none", random_state=0).with_overrides(**FAST))
    syn.fit(make_sample_dataset(200, seed=3)).save(str(tmp_path / "m"))
    cfg_path = tmp_path / "m" / "config.json"
    d = json.loads(cfg_path.read_text())
    d["evaluation"]["option_from_another_release"] = True
    cfg_path.write_text(json.dumps(d))
    with caplog.at_level(logging.WARNING, logger="fairprivsynth"):
        loaded = TabularSynthesizer.load(str(tmp_path / "m"))
    assert "option_from_another_release" in caplog.text
    assert len(loaded.sample(10, seed=0)) == 10
    with pytest.raises(ConfigError):
        SynthConfig.from_dict(d)
