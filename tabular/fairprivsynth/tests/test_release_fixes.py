"""Regression tests for defects found and fixed while preparing the open-source release (0.6.0)."""

import json
import logging

import numpy as np
import pandas as pd
import pytest
from sklearn.neighbors import NearestNeighbors

from fairprivsynth import (
    ConfigError,
    DatasetSpec,
    FairnessConfig,
    SynthConfig,
    TabularSynthesizer,
    split_data,
)
from fairprivsynth.cli import main
from fairprivsynth.datasets import SAMPLE_SPEC, make_sample_dataset
from fairprivsynth.privacy.noise import TabularPrivacyModule

FAST = dict(training={"epochs": 4, "auto_size": False, "batch_size": 64}, model={"latent_dim": 4, "hidden_dim": 16})


@pytest.fixture(scope="module")
def small_df():
    return make_sample_dataset(240, seed=5)


# ----------------------------------------------------------------------------------------------- splitting
@pytest.mark.parametrize(
    "spec",
    [DatasetSpec(sensitive="sex"), DatasetSpec(label="approved"), DatasetSpec()],
    ids=["no-label", "no-sensitive", "no-roles"],
)
def test_split_data_without_label_or_sensitive(small_df, spec):
    split = split_data(small_df, spec, val_size=0.1, test_size=0.25, seed=0)
    split.assert_disjoint()
    assert sum(split.sizes().values()) == len(small_df)


def test_split_data_stratifies_on_the_available_role(small_df):
    split = split_data(small_df, DatasetSpec(sensitive="sex"), val_size=0.0, test_size=0.5, seed=1)
    share = lambda d: (d["sex"] == "Male").mean()
    assert abs(share(split.train) - share(split.test)) < 0.02


def test_split_data_invalid_sizes_raise_config_error(small_df):
    with pytest.raises(ConfigError, match="val_size"):
        split_data(small_df, SAMPLE_SPEC, val_size=0.6, test_size=0.5)


def test_compare_modes_runs_for_target_free_data(small_df):
    from fairprivsynth.benchmark import compare_modes

    res = compare_modes(
        small_df.drop(columns=["approved"]),
        DatasetSpec(sensitive="sex"),
        SynthConfig().with_overrides(**FAST, evaluation={"n_bootstrap": 0}),
        modes=("none",),
        seeds=(0,),
    )
    assert list(res.mean.index) == ["none"]


# ----------------------------------------------------------------------------------------------- config
def test_config_does_not_modify_caller_section_objects():
    fairness = FairnessConfig(enabled=False, strength=2.0)
    cfg = SynthConfig(mode="fairness", fairness=fairness)
    assert cfg.fairness.enabled and cfg.fairness.strength == 2.0
    assert fairness.enabled is False  # the caller's object is untouched


def test_with_overrides_rejects_non_field_names():
    with pytest.raises(ConfigError, match="unknown option"):
        SynthConfig().with_overrides(evaluation={"validate": 1})
    with pytest.raises(ConfigError, match="unknown config section"):
        SynthConfig().with_overrides(validate=1)
    assert callable(SynthConfig().evaluation.validate)


def test_from_dict_rejects_unknown_sections():
    d = SynthConfig().to_dict()
    d["traning"] = {"epochs": 3}
    with pytest.raises(ConfigError, match="traning"):
        SynthConfig.from_dict(d)
    assert SynthConfig.from_dict(SynthConfig(mode="both").to_dict()).mode == "both"


# ----------------------------------------------------------------------------------------------- synthesizer
def test_fit_sample_evaluate_do_not_modify_inputs(small_df):
    df = small_df.copy()
    holdout = make_sample_dataset(80, seed=9)
    before_df, before_holdout = df.copy(), holdout.copy()
    syn = TabularSynthesizer(SAMPLE_SPEC, SynthConfig(mode="both", seed=0), **FAST).fit(df)
    synthetic = syn.sample(60, seed=1)
    before_synth = synthetic.copy()
    syn.evaluate(holdout=holdout, synthetic=synthetic, config=syn.config.evaluation)
    pd.testing.assert_frame_equal(df, before_df)
    pd.testing.assert_frame_equal(holdout, before_holdout)
    pd.testing.assert_frame_equal(synthetic, before_synth)


@pytest.mark.parametrize("bad", [-0.1, 1.0, 1.5])
def test_fit_rejects_invalid_holdout_size(small_df, bad):
    with pytest.raises(ConfigError, match="holdout_size"):
        TabularSynthesizer(SAMPLE_SPEC, SynthConfig(seed=0), **FAST).fit(small_df, holdout_size=bad)


def test_load_rejects_non_model_directory(tmp_path):
    with pytest.raises(FileNotFoundError, match="not a saved FairPrivSynth model"):
        TabularSynthesizer.load(str(tmp_path))


def test_load_warns_about_version_mismatch_and_unverified_original(small_df, tmp_path, caplog):
    syn = TabularSynthesizer(SAMPLE_SPEC, SynthConfig(seed=0), **FAST).fit(small_df)
    syn.save(str(tmp_path / "m"))
    meta_path = tmp_path / "m" / "meta.json"
    meta = json.loads(meta_path.read_text())
    meta["version"] = "0.0.1"
    meta_path.write_text(json.dumps(meta))
    with caplog.at_level(logging.WARNING, logger="fairprivsynth"):
        loaded = TabularSynthesizer.load(str(tmp_path / "m"))
    assert "0.0.1" in caplog.text
    rep = loaded.evaluate(
        original=make_sample_dataset(80, seed=11), config=loaded.config.evaluation.__class__(n_bootstrap=0)
    )
    assert rep.protocol["name"] == "provided_original_unverified"
    assert any("not checked against the fitting rows" in w for w in rep.warnings)


# ----------------------------------------------------------------------------------------------- privacy
def _reference_adaptive_noise(z, k, sigma, rng):
    """Verbatim copy of the 0.5.3 ``apply_bounded_noise`` (no multipliers) used to pin the consolidated code."""
    nm = NearestNeighbors(n_neighbors=k)
    k = min(k, len(z))
    nm.set_params(n_neighbors=k)
    nm.fit(z)
    distances, _ = nm.kneighbors(z)
    local_density = np.mean(distances, axis=1).reshape(-1, 1)
    scale = np.clip(local_density, 0, np.percentile(local_density, 95)) * sigma
    noise = rng.normal(0.0, 1.0, size=z.shape) * scale
    return z + noise, scale


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_adaptive_noise_is_bit_identical_to_the_original_mechanism(seed):
    z = np.random.default_rng(seed).normal(size=(150, 5)).astype(np.float32)
    got = TabularPrivacyModule(k=10, target_sigma=0.12).apply_bounded_noise(z, np.random.default_rng(seed + 50))
    want = _reference_adaptive_noise(z, 10, 0.12, np.random.default_rng(seed + 50))
    assert np.array_equal(got[0], want[0]) and np.array_equal(got[1], want[1])


# ----------------------------------------------------------------------------------------------- loaders
def test_load_dataset_unknown_name_and_spec_copy(monkeypatch):
    from fairprivsynth import loaders

    with pytest.raises(ConfigError, match="unknown dataset"):
        loaders.load_dataset("not-a-dataset")
    monkeypatch.setitem(loaders.LOADERS, "heart", lambda: pd.DataFrame({"a": [1]}))  # no network in tests
    _, spec = loaders.load_dataset("heart")
    spec.positive_label = "changed"
    assert loaders.DATASET_SPECS["heart"].positive_label is None


# ----------------------------------------------------------------------------------------------- CLI
def test_cli_version(capsys):
    with pytest.raises(SystemExit) as e:
        main(["--version"])
    assert e.value.code == 0 and "fairprivsynth" in capsys.readouterr().out


def test_cli_missing_input_file_is_a_clean_error(tmp_path, capsys):
    with pytest.raises(SystemExit) as e:
        main(["profile", "--data", str(tmp_path / "missing.csv")])
    assert e.value.code == 3
    assert "data file not found" in capsys.readouterr().err


def test_cli_bad_json_file_is_a_clean_error(tmp_path, capsys, small_df):
    csv = tmp_path / "d.csv"
    small_df.to_csv(csv, index=False)
    bad = tmp_path / "t.json"
    bad.write_text("{not json")
    with pytest.raises(SystemExit) as e:
        main(["holdout", "--data", str(csv), "--label", "approved", "--thresholds", str(bad)])
    assert e.value.code == 3 and "not valid JSON" in capsys.readouterr().err


def test_cli_optimize_honours_seed_zero_and_lower_case_log_level(tmp_path, monkeypatch, small_df):
    import fairprivsynth.optimization as opt

    seen = {}

    class _Result:
        feasible, message = True, "ok"

        def to_json(self):
            return "{}"

    def fake_optimize(df, spec, cons, cfg, space, selection, seed):
        seen["seed"] = seed
        return _Result()

    monkeypatch.setattr(opt, "optimize", fake_optimize)
    csv, cons = tmp_path / "d.csv", tmp_path / "c.json"
    small_df.to_csv(csv, index=False)
    cons.write_text(json.dumps({"max_mean_ks": 0.5}))
    main(["optimize", "--data", str(csv), "--label", "approved", "--constraints", str(cons), "--seed", "0",
          "--log-level", "info", "--out", str(tmp_path / "o.json")])  # fmt: skip
    assert seen["seed"] == 0
