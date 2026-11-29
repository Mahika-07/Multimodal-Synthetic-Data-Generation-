"""Report figures (real vs synthetic distributions, correlations, per-group fairness) and progress logging."""

import json
import logging
import sys
from pathlib import Path

import pytest

from fairprivsynth import DatasetSpec, EvaluationConfig, SynthConfig, TabularSynthesizer
from fairprivsynth.datasets import MIXED_SPEC_KW, make_mixed_dataset, make_sample_dataset

pytest.importorskip("matplotlib")

FAST = dict(training={"epochs": 5, "auto_size": False, "batch_size": 64}, model={"latent_dim": 4, "hidden_dim": 16})
NO_BOOT = EvaluationConfig(n_bootstrap=0)


@pytest.fixture(scope="module")
def mixed_report():
    syn = TabularSynthesizer(DatasetSpec(**MIXED_SPEC_KW), SynthConfig(mode="both", seed=0), **FAST)
    return syn.fit(make_mixed_dataset(300, seed=1), holdout_size=0.3).evaluate(config=NO_BOOT)


def test_save_writes_and_links_all_figures(mixed_report, tmp_path):
    paths = mixed_report.save(str(tmp_path / "rep"))
    assert set(paths["figures"]) == {"distributions", "correlations", "group_fairness", "membership_roc"}
    for p in paths["figures"].values():
        assert Path(p).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    md = Path(paths["markdown"]).read_text()
    assert "## 15. Figures" in md and "](rep_figures/distributions.png)" in md
    assert json.loads(Path(paths["json"]).read_text())["figures"]["distributions"] == "rep_figures/distributions.png"


def test_figures_can_be_switched_off(mixed_report, tmp_path):
    paths = mixed_report.save(str(tmp_path / "rep"), figures=False)
    assert paths["figures"] == {} and not (tmp_path / "rep_figures").exists()
    assert "Figures" not in Path(paths["markdown"]).read_text()


def test_auto_skips_and_true_raises_without_matplotlib(mixed_report, tmp_path, monkeypatch):
    import fairprivsynth.report_figures as rf

    monkeypatch.setattr(rf, "matplotlib_available", lambda: False)
    assert mixed_report.save(str(tmp_path / "a"), figures="auto")["figures"] == {}
    with pytest.raises(ImportError, match="plots"):
        mixed_report.save(str(tmp_path / "b"), figures=True)


def test_figures_do_not_touch_the_global_pyplot_backend(mixed_report, tmp_path):
    import matplotlib

    before = matplotlib.get_backend()
    had_pyplot = "matplotlib.pyplot" in sys.modules
    mixed_report.save(str(tmp_path / "rep"))
    assert matplotlib.get_backend() == before
    assert ("matplotlib.pyplot" in sys.modules) == had_pyplot


def test_target_free_and_regression_reports_get_the_applicable_figures(tmp_path):
    reg = make_mixed_dataset(240, seed=2, regression=True)
    syn = TabularSynthesizer(DatasetSpec(**MIXED_SPEC_KW), SynthConfig(seed=0), **FAST).fit(reg, holdout_size=0.3)
    figs = syn.evaluate(config=NO_BOOT).save(str(tmp_path / "reg"))["figures"]
    assert "distributions" in figs and "group_fairness" not in figs  # no per-group classifier rates for regression
    sample_data = make_sample_dataset(240, seed=3).drop(columns=["approved"])
    syn = TabularSynthesizer(DatasetSpec(sensitive="sex"), SynthConfig(seed=0), **FAST).fit(
        sample_data, holdout_size=0.3
    )
    assert "distributions" in syn.evaluate(config=NO_BOOT).save(str(tmp_path / "free"))["figures"]


def test_cv_report_pools_folds_into_its_figures(tmp_path):
    syn = TabularSynthesizer(DatasetSpec(name="sample", label="approved", sensitive="sex"), SynthConfig(seed=0), **FAST)
    df = make_sample_dataset(200, seed=4)
    cv = syn.evaluate_cv(df, n_splits=2, config=NO_BOOT)
    data = cv.pooled_plot_data()
    assert len(data["holdout"]) == len(df)  # every real row exactly once
    paths = cv.save(str(tmp_path / "cv"))
    assert "distributions" in paths["figures"]
    assert "](cv_figures/distributions.png)" in Path(paths["markdown"]).read_text()


def test_fit_and_evaluate_log_progress_and_warnings(caplog):
    df = make_sample_dataset(240, seed=5)
    syn = TabularSynthesizer(DatasetSpec(name="sample", label="approved", sensitive="sex"),
                             SynthConfig(mode="fairness", seed=0), **FAST)  # fmt: skip
    with caplog.at_level(logging.INFO, logger="fairprivsynth"):
        syn.fit(df, holdout_size=0.25).evaluate(config=NO_BOOT)
    text = caplog.text
    for expected in ("fit started", "reserved 60 held-out rows", "training finished", "fit finished",
                     "evaluation started", "evaluation finished"):  # fmt: skip
        assert expected in text, expected
    if syn.history["fairness_activity"]["status"] in ("inactive", "partial"):
        assert any(r.levelno == logging.WARNING and "fairness losses are" in r.getMessage() for r in caplog.records)


def test_cli_writes_figures_unless_disabled(tmp_path):
    from fairprivsynth.cli import main

    csv = tmp_path / "d.csv"
    make_sample_dataset(200, seed=6).to_csv(csv, index=False)
    common = ["--data", str(csv), "--label", "approved", "--sensitive", "sex", "--set", "training.epochs=4",
              "--set", "training.auto_size=false", "--set", "evaluation.n_bootstrap=0"]  # fmt: skip
    main(["holdout", *common, "--out", str(tmp_path / "with")])
    main(["holdout", *common, "--out", str(tmp_path / "without"), "--no-figures"])
    assert (tmp_path / "with_figures" / "distributions.png").exists()
    assert not (tmp_path / "without_figures").exists()


def test_membership_roc_matches_reported_aucs(mixed_report):
    from sklearn.metrics import roc_auc_score

    raw = mixed_report.raw["mia"]
    assert roc_auc_score(raw["member"], raw["score"]) == pytest.approx(mixed_report.metrics["mia_auc"])
    by_group = mixed_report.raw["mia_by_group"]
    per = mixed_report.privacy["empirical"]["membership_inference_by_group"]["per_group"]
    for g, row in per.items():
        if row["auc"] is not None:
            sel = by_group["group"] == g
            assert roc_auc_score(by_group["member"][sel], by_group["score"][sel]) == pytest.approx(row["auc"])


def test_noise_tradeoff_section_and_figure(tmp_path):
    syn = TabularSynthesizer(DatasetSpec(name="sample", label="approved", sensitive="sex"),
                             SynthConfig(mode="both", seed=0), **FAST)  # fmt: skip
    syn.fit(make_sample_dataset(240, seed=8), holdout_size=0.3)
    rep = syn.evaluate(config=NO_BOOT, noise_levels=[0.0, 0.5])
    t = rep.noise_tradeoff
    current = t["current_target_sigma"]
    assert [r["target_sigma"] for r in t["rows"]] == sorted({0.0, 0.5, current})
    assert all(r["mia_auc"] is not None and r["tstr_score"] is not None for r in t["rows"])
    # the fitted model's own level, re-noised, reproduces the main evaluation
    same = next(r for r in t["rows"] if r["target_sigma"] == current)
    assert same["mia_auc"] == pytest.approx(rep.metrics["mia_auc"])
    paths = rep.save(str(tmp_path / "rep"))
    assert "noise_tradeoff" in paths["figures"]
    md = Path(paths["markdown"]).read_text()
    assert "## 15. Privacy-noise trade-off" in md and "## 16. Figures" in md
    assert json.loads(Path(paths["json"]).read_text())["noise_tradeoff"]["rows"]


def test_noise_tradeoff_is_skipped_with_a_reason_when_impossible(tmp_path):
    spec = DatasetSpec(name="sample", label="approved", sensitive="sex")
    syn = TabularSynthesizer(spec, SynthConfig(mode="privacy", seed=0), **FAST)
    syn.fit(make_sample_dataset(240, seed=9), holdout_size=0.3)
    syn.save(str(tmp_path / "m"))
    loaded = TabularSynthesizer.load(str(tmp_path / "m"))
    rep = loaded.evaluate(holdout=make_sample_dataset(80, seed=10), config=NO_BOOT, noise_levels=True)
    assert "not in memory" in rep.noise_tradeoff["skipped"]
    assert "Not computed" in rep.to_markdown()


def test_noise_tradeoff_rejects_negative_levels():
    from fairprivsynth.evaluation.tradeoff import noise_tradeoff
    from fairprivsynth.exceptions import ConfigError

    syn = TabularSynthesizer(DatasetSpec(label="approved", sensitive="sex"), SynthConfig(seed=0), **FAST)
    syn.fit(make_sample_dataset(200, seed=11), holdout_size=0.25)
    with pytest.raises(ConfigError):
        noise_tradeoff(syn, [-0.1, 0.5])


def test_cli_noise_levels_option(tmp_path):
    from fairprivsynth.cli import _noise_levels, main
    from fairprivsynth.exceptions import ConfigError

    assert _noise_levels(None) is None and _noise_levels("default") is True
    assert _noise_levels("0, 0.1,1") == [0.0, 0.1, 1.0]
    for bad in ("a,b", "-1", ""):
        with pytest.raises(ConfigError):
            _noise_levels(bad)
    csv = tmp_path / "d.csv"
    make_sample_dataset(200, seed=12).to_csv(csv, index=False)
    main(["holdout", "--data", str(csv), "--label", "approved", "--sensitive", "sex", "--mode", "both",
          "--set", "training.epochs=4", "--set", "training.auto_size=false", "--set", "evaluation.n_bootstrap=0",
          "--noise-levels", "0,1", "--out", str(tmp_path / "r")])  # fmt: skip
    assert (tmp_path / "r_figures" / "noise_tradeoff.png").exists()
    assert (tmp_path / "r_figures" / "tradeoff_curves.png").exists()


def test_tradeoff_curves_figure(tmp_path):
    from fairprivsynth.report_figures import plot_tradeoff_curves

    rows = [
        {"target_sigma": s, "tstr_score": 0.8 - s / 10, "mia_auc": 0.6 - s / 20,
         "demographic_parity_diff": 0.2 - s / 10, "equalized_odds_diff": None}
        for s in (0.0, 0.1, 0.5)
    ]  # fmt: skip
    t = {"rows": rows, "reference": {"tstr_score": 0.85, "demographic_parity_diff": 0.25},
         "current_target_sigma": 0.1}  # fmt: skip
    out = plot_tradeoff_curves(t, str(tmp_path / "c.png"))
    assert out and (tmp_path / "c.png").stat().st_size > 0
    assert plot_tradeoff_curves({"rows": rows[:1]}, str(tmp_path / "x.png")) is None  # one level: nothing to draw
    no_util = [{**r, "tstr_score": None} for r in rows]
    assert plot_tradeoff_curves({"rows": no_util}, str(tmp_path / "y.png")) is None
    assert plot_tradeoff_curves({"skipped": "reason"}, str(tmp_path / "z.png")) is None
