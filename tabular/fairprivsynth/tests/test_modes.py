"""Each mode switches exactly the intended mechanisms (complements test_mechanisms.py)."""

import pytest

from fairprivsynth import DatasetSpec, SynthConfig, TabularSynthesizer
from fairprivsynth.datasets import make_sample_dataset
from fairprivsynth.generation import resolve_generation

FAST = dict(
    training={"epochs": 4, "auto_size": False, "batch_size": 64, "patience": 4},
    model={"latent_dim": 6, "hidden_dim": 32},
)
SPEC = DatasetSpec(name="heart", label="approved", sensitive="sex")  # name selects the original's heart noise preset


@pytest.mark.parametrize(
    "mode,fair,priv",
    [("none", False, False), ("fairness", True, False), ("privacy", False, True), ("both", True, True)],
)
def test_mode_flags_and_behaviour(mode, fair, priv):
    cfg = SynthConfig(mode=mode, random_state=0).with_overrides(**FAST)
    assert (cfg.fairness.enabled, cfg.privacy.enabled, cfg.mode) == (fair, priv, mode)
    syn = TabularSynthesizer(SPEC, cfg).fit(make_sample_dataset(300, seed=0))
    assert syn.history["fairness_active"] is fair
    assert (syn.history["fairness_terms_computed"] > 0) is fair
    assert syn.bank.privatized is priv
    if priv:
        assert syn.bank.noise_params == {"target_sigma": 0.12, "k": 20}  # original per-dataset preset (heart)
        assert "latent_audit" in syn.artifacts
    gen = resolve_generation(syn.effective_config, len(syn.bank.z))
    # original generators: privacy-only = noised anchors + classifier labels; others = interpolation + hybrid labels
    assert gen == (
        {"sampler": "anchor", "label_strategy": "classifier"}
        if mode == "privacy"
        else {"sampler": "interpolation", "label_strategy": "hybrid"}
    )


def test_random_state_alias_and_mode_override():
    assert SynthConfig(random_state=5).seed == 5
    assert SynthConfig(mode="both").with_overrides(mode="none").mode == "none"


def test_legacy_compat_config():
    c = SynthConfig.legacy_compat("both")
    assert c.fairness.legacy_mmd_bandwidth and not c.generation.enforce_domain and c.evaluation.include_legacy_metrics


def test_inactive_fairness_is_detected_and_opt_in_start_epoch_works():
    from fairprivsynth import EvaluationConfig

    df = make_sample_dataset(300, seed=1)
    base = dict(
        training={"epochs": 30, "auto_size": False, "batch_size": 64, "patience": 3},
        model={"latent_dim": 6, "hidden_dim": 32},
    )
    syn = TabularSynthesizer(SPEC, SynthConfig(mode="fairness", random_state=0).with_overrides(**base)).fit(
        df, holdout_size=0.2
    )
    h = syn.history
    assert h["best_epoch"] is not None and isinstance(h["fairness_weights_at_best"], dict)
    rep = syn.evaluate(config=EvaluationConfig(n_bootstrap=0))
    inactive = max(h["fairness_weights_at_best"].values()) == 0
    assert inactive == any("INACTIVE" in w for w in rep.warnings)
    late = (
        SynthConfig(mode="fairness", random_state=0)
        .with_overrides(**base)
        .with_overrides(training={"early_stopping_start_epoch": 20})
    )
    s2 = TabularSynthesizer(SPEC, late).fit(df)
    assert s2.history["best_epoch"] >= 20 and max(s2.history["fairness_weights_at_best"].values()) > 0


def test_start_epoch_beyond_effective_epochs_raises():
    from fairprivsynth import ConfigError

    cfg = SynthConfig(mode="none").with_overrides(
        training={"epochs": 5, "auto_size": False, "early_stopping_start_epoch": 9}
    )
    with pytest.raises(ConfigError, match="effective epochs"):
        TabularSynthesizer(SPEC, cfg).fit(make_sample_dataset(120, seed=0))
