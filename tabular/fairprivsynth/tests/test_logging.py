"""Logging: logger names, levels, actionable warnings, no raw values in logs, CLI --log-level."""

import logging

import numpy as np
import pandas as pd
import pytest

from fairprivsynth import ConfigError, DatasetSpec, EvaluationConfig, NotFittedError, SynthConfig, TabularSynthesizer
from fairprivsynth.datasets import make_sample_dataset
from fairprivsynth.utils import LOGGER_NAME, setup_logging

FAST = dict(training={"epochs": 6, "auto_size": False, "batch_size": 64}, model={"latent_dim": 4, "hidden_dim": 16})
NO_BOOT = EvaluationConfig(n_bootstrap=0)
SPEC = DatasetSpec(name="sample", label="approved", sensitive="sex")


@pytest.fixture(autouse=True)
def clean_logger():
    """Leave the library logger as the test found it (setup_logging adds a handler and sets a level)."""
    lg = logging.getLogger(LOGGER_NAME)
    handlers, level = list(lg.handlers), lg.level
    yield
    lg.handlers[:] = handlers
    lg.setLevel(level)


def _fit(level, mode="fairness", caplog=None, df=None, **fit_kw):
    df = make_sample_dataset(240, seed=5) if df is None else df
    syn = TabularSynthesizer(SPEC, SynthConfig(mode=mode, seed=0), **FAST)
    with caplog.at_level(level, logger=LOGGER_NAME):
        syn.fit(df, **fit_kw)
    return syn


# ----------------------------------------------------------------------------- setup and levels
def test_setup_logging_is_idempotent_and_accepts_any_case():
    lg = logging.getLogger(LOGGER_NAME)
    setup_logging("debug")
    setup_logging("Warning")
    assert lg.level == logging.WARNING
    assert sum(getattr(h, "_fps_handler", False) for h in lg.handlers) == 1
    setup_logging(logging.INFO)
    assert lg.level == logging.INFO
    with pytest.raises(ValueError, match="unknown logging level"):
        setup_logging("LOUD")


def test_all_records_come_from_the_library_logger(caplog):
    _fit(logging.DEBUG, caplog=caplog, holdout_size=0.25)
    names = {r.name for r in caplog.records}
    assert names and all(n == LOGGER_NAME or n.startswith(LOGGER_NAME + ".") for n in names)


def test_info_messages_are_not_emitted_at_warning_level(caplog):
    _fit(logging.WARNING, caplog=caplog, holdout_size=0.25)
    assert not [r for r in caplog.records if r.levelno < logging.WARNING]


def test_debug_messages_are_not_emitted_at_info_level(caplog):
    _fit(logging.INFO, caplog=caplog)
    assert not [r for r in caplog.records if r.levelno < logging.INFO]
    text = caplog.text
    for expected in ("fit started", "training started", "up to 6 epochs", "device=cpu", "training finished",
                     "kept the model from epoch", "training took", "fit finished"):  # fmt: skip
        assert expected in text, expected


@pytest.mark.parametrize("backend", ["vae", "copula"])
def test_debug_shows_periodic_losses_with_components(caplog, backend):
    df = make_sample_dataset(240, seed=5)
    cfg = SynthConfig(mode="fairness", seed=0).with_overrides(
        model={"backend": backend}, training={"early_stopping_start_epoch": 3, "patience": 50}
    )
    syn = TabularSynthesizer(SPEC, cfg, **FAST)
    with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME):
        syn.fit(df)
    lines = [r.getMessage() for r in caplog.records if r.levelno == logging.DEBUG and "train loss" in r.getMessage()]
    # epoch 1 (before the early-stopping start epoch) and the last epoch; never every epoch
    assert lines[0].startswith(f"{backend.replace('vae', 'VAE')} epoch 1/6")
    assert lines[-1].startswith(f"{backend.replace('vae', 'VAE')} epoch 6/6")
    assert len(lines) == 2
    assert all(k in lines[0] for k in ("recon", "adversary", "MMD", "HSIC", "fairness weights"))


def test_mode_none_logs_no_fairness_components(caplog):
    df = make_sample_dataset(240, seed=5)
    syn = TabularSynthesizer(SPEC, SynthConfig(mode="none", seed=0), **FAST)
    with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME):
        syn.fit(df)
    lines = [r.getMessage() for r in caplog.records if "train loss" in r.getMessage()]
    assert lines and not any("adversary" in ln or "fairness weights" in ln for ln in lines)


# ----------------------------------------------------------------------------- behaviour is unchanged
def test_logging_level_does_not_change_training_or_sampling(caplog):
    out = []
    for level in (logging.DEBUG, logging.ERROR):
        syn = _fit(level, caplog=caplog)
        out.append((syn.history["train_loss"], syn.sample(50, seed=3)))
    assert out[0][0] == out[1][0]
    pd.testing.assert_frame_equal(out[0][1], out[1][1])


def test_exceptions_still_propagate_with_debug_logging(caplog):
    syn = TabularSynthesizer(SPEC, SynthConfig(mode="none", seed=0), **FAST)
    with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME):
        with pytest.raises(ConfigError):
            syn.fit(make_sample_dataset(100, seed=1), holdout_size=1.5)
        with pytest.raises(NotFittedError):
            syn.sample(10)
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]


# ----------------------------------------------------------------------------- warnings
def test_dropped_column_warning_says_what_to_do(caplog):
    df = make_sample_dataset(240, seed=5)
    df["mostly_empty"] = np.where(np.arange(len(df)) % 10 == 0, 1.0, np.nan)
    _fit(logging.WARNING, caplog=caplog, df=df)
    msg = " ".join(r.getMessage() for r in caplog.records if r.levelno == logging.WARNING)
    assert "'mostly_empty' dropped" in msg and "high_missing_threshold" in msg


def test_overlapping_holdout_warns_about_leakage(caplog):
    df = make_sample_dataset(240, seed=5)
    syn = TabularSynthesizer(SPEC, SynthConfig(mode="none", seed=0), **FAST).fit(df)
    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        syn.evaluate(holdout=df.head(80), config=NO_BOOT)
    assert any("also appear in the training rows" in r.getMessage() for r in caplog.records)


def test_missing_optional_dependencies_are_warned(caplog, monkeypatch):
    import fairprivsynth.evaluation.explain as ex
    import fairprivsynth.report_figures as rf

    monkeypatch.setattr(rf, "matplotlib_available", lambda: False)
    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        assert rf.resolve_figures_option("auto") is False
    assert "matplotlib is not installed" in caplog.text

    monkeypatch.setattr(ex, "shap_available", lambda: False)
    syn = _fit(logging.ERROR, mode="none", caplog=caplog, holdout_size=0.25)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        syn.evaluate(config=EvaluationConfig(n_bootstrap=0, explain=True))
    assert any("explanations skipped" in r.getMessage() for r in caplog.records)


def test_normal_runs_do_not_warn(caplog):
    df = make_sample_dataset(240, seed=5)
    syn = TabularSynthesizer(SPEC, SynthConfig(mode="none", seed=0), **FAST)
    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        syn.fit(df, holdout_size=0.25)
        syn.sample(20)
    assert not caplog.records


# ----------------------------------------------------------------------------- privacy of logs
def test_logs_do_not_contain_record_values(caplog, tmp_path):
    rng = np.random.default_rng(0)
    n = 240
    df = pd.DataFrame({
        "income": rng.normal(54321.987, 1000, n).round(3),
        "city": rng.choice(["SECRETCITY_A", "SECRETCITY_B"], n),
        "sex": rng.choice(["f", "m"], n),
        "approved": rng.integers(0, 2, n),
    })  # fmt: skip
    holdout = df.sample(60, random_state=1).copy()
    holdout.iloc[0, holdout.columns.get_loc("city")] = "SECRETCITY_UNSEEN"
    syn = TabularSynthesizer(DatasetSpec(name="p", label="approved", sensitive="sex"),
                             SynthConfig(mode="both", seed=0), **FAST)  # fmt: skip
    with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME):
        syn.fit(df)
        synthetic = syn.sample(100)
        syn.evaluate(holdout=holdout, config=NO_BOOT)
        syn.save(str(tmp_path / "m"))
    text = caplog.text
    assert "SECRETCITY" not in text
    values = [f"{v:.3f}" for v in pd.concat([df.income, synthetic.income]).head(50)]
    assert not any(v in text for v in values)


# ----------------------------------------------------------------------------- CLI
def test_cli_log_level(tmp_path, capsys):
    from fairprivsynth.cli import main

    csv = tmp_path / "d.csv"
    make_sample_dataset(120, seed=2).to_csv(csv, index=False)
    args = ["profile", "--data", str(csv), "--label", "approved", "--sensitive", "sex"]
    main(args + ["--log-level", "warning"])
    assert "INFO" not in capsys.readouterr().err
    logging.getLogger(LOGGER_NAME).handlers[:] = [
        h for h in logging.getLogger(LOGGER_NAME).handlers if not getattr(h, "_fps_handler", False)
    ]
    main(args + ["--log-level", "INFO"])
    assert "INFO fairprivsynth.profiling" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(args + ["--log-level", "LOUD"])
