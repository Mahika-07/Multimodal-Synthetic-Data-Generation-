"""Run folders, the plain-English and technical reports, the central metric explanations and model reuse."""

import hashlib
import json
import os
import re
from pathlib import Path

import pytest

from fairprivsynth import (
    DatasetSpec,
    EvaluationConfig,
    SynthConfig,
    TabularSynthesizer,
    run_experiment,
    sample_from_saved_model,
    save_experiment,
)
from fairprivsynth.datasets import MIXED_SPEC_KW, SAMPLE_COLUMN_DESCRIPTIONS, make_mixed_dataset, make_sample_dataset
from fairprivsynth.evaluation.registry import METRICS
from fairprivsynth.evaluation.thresholds import check_thresholds
from fairprivsynth.reporting import assess, documented_metrics, explain, prepare_run_dir
from fairprivsynth.reporting.explanations import FIGURES, compare_with_reference, fmt_num

pytest.importorskip("matplotlib")

FAST = {"training": {"epochs": 12, "auto_size": False, "batch_size": 64}, "model": {"latent_dim": 6, "hidden_dim": 24}}
SAMPLE = DatasetSpec(name="sample", label="approved", sensitive="sex")
THRESHOLDS = {"max_mean_ks": 0.9, "min_tstr_score": 0.99, "max_mia_advantage": 1.0, "max_ftu": 0.5}
FIG_RE = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    out = tmp_path_factory.mktemp("runs") / "basic"
    df = make_sample_dataset(500, seed=0)
    res = run_experiment(df, SAMPLE, SynthConfig(mode="both", seed=1).with_overrides(**FAST), out_dir=str(out),
                         name="unit test run", n_synthetic=300, sample_seed=2, thresholds=THRESHOLDS,
                         column_descriptions=SAMPLE_COLUMN_DESCRIPTIONS, verbose=False)  # fmt: skip
    return res, df


def _read(res, name):
    return Path(res.out_dir, name).read_text()


# ------------------------------------------------------------------ folder layout and figures
def test_run_folder_contains_every_output(run):
    res, _ = run
    names = set(os.listdir(res.out_dir))
    assert {"synthetic.csv", "model", "experiment_report.md", "technical_report.md", "visualizations",
            "evaluation_report.json"} <= names  # fmt: skip
    assert len(Path(res.out_dir, "synthetic.csv").read_text().strip().splitlines()) == 301
    assert {"meta.json", "preprocessor.joblib", "bank.npz"} <= set(os.listdir(Path(res.out_dir, "model")))
    assert sorted(os.listdir(Path(res.out_dir, "visualizations"))) == sorted(
        ["distributions.png", "correlations.png", "group_fairness.png", "membership_roc.png"])  # fmt: skip


def test_both_reports_embed_the_same_existing_figures_with_relative_paths(run):
    res, _ = run
    human, tech = FIG_RE.findall(_read(res, "experiment_report.md")), FIG_RE.findall(_read(res, "technical_report.md"))
    assert human and sorted(human) == sorted(tech)
    for rel in human:
        assert rel.startswith("visualizations/") and not os.path.isabs(rel)
        assert Path(res.out_dir, rel).is_file()
    js = json.loads(_read(res, "evaluation_report.json"))
    assert sorted(js["figures"].values()) == sorted(human)


def test_runs_are_never_silently_overwritten(tmp_path):
    first = prepare_run_dir(str(tmp_path / "exp"))
    Path(first, "synthetic.csv").write_text("x")
    second = prepare_run_dir(str(tmp_path / "exp"))
    assert second == str(tmp_path / "exp_2") and Path(first, "synthetic.csv").read_text() == "x"
    Path(second, "a").write_text("y")
    assert prepare_run_dir(str(tmp_path / "exp")) == str(tmp_path / "exp_3")
    assert prepare_run_dir(str(tmp_path / "exp"), overwrite=True) == str(tmp_path / "exp")
    assert not Path(first, "synthetic.csv").exists()


# ------------------------------------------------------------------ human report
def test_experiment_report_has_every_section_and_plain_explanations(run):
    res, _ = run
    md = _read(res, "experiment_report.md")
    for letter, title in zip("ABCDEFGHIJKL", ["Experiment overview", "Understanding your dataset",
                                                "Understanding the generation process", "Data quality and similarity",
                                                "Usefulness of synthetic data", "Fairness evaluation",
                                                "Privacy evaluation", "Understanding the visualizations",
                                                "Acceptance criteria", "Confidence intervals", "Conclusion",
                                                "Generated files"]):  # fmt: skip
        assert f"## {letter}. {title}" in md, title
    for k in ("mean_ks", "tstr_score", "demographic_parity_diff", "mia_auc", "exact_row_match_rate"):
        assert explain(k).plain in md
    assert "A smaller synthetic fairness gap does not automatically mean that the generated data is better" in md
    for s in ("Warnings and unavailable metrics", "Important interpretation", "Fairness compared with real data"):
        assert s not in md
    assert SAMPLE_COLUMN_DESCRIPTIONS["hours"] in md


def test_report_values_match_the_evaluation_report(run):
    res, _ = run
    r = res.report
    md, tech = _read(res, "experiment_report.md"), _read(res, "technical_report.md")
    for k in ("mean_ks", "tstr_score", "mia_auc", "equalized_odds_diff"):
        assert f"(`{k}`): **{fmt_num(r.metrics[k], 4)}**" in md
    for a in r.acceptance:
        assert f"| {a['constraint']} |" in md and f"**{a['status']}**" in md
    assert f"**{r.acceptance_overall}**" in md
    assert "| Synthetic records generated | 300 |" in md
    assert f"best validation loss: {fmt_num(res.synthesizer.history['best_val_loss'], 4)}" in tech
    act = res.synthesizer.history["fairness_activity"]
    assert f"**{act['status']}**" in tech


def test_unavailable_metrics_are_na_with_reason_and_never_pass(run):
    res, _ = run
    r = res.report
    assert r.metrics["ftu"] is None and "ftu" in r.unavailable
    md = _read(res, "experiment_report.md")
    row = next(a for a in r.acceptance if a["metric"] == "ftu")
    assert row["status"] == "NOT_EVALUATED" and r.acceptance_overall != "PASS"
    assert "| max_ftu | FTU (counterfactual flip) | N/A |" in md
    assert "never counted as passed" in md


def test_partial_and_inactive_fairness_are_explained_from_training_history(run):
    from fairprivsynth.reporting.experiment_report import ExperimentReportBuilder

    res, _ = run
    md = _read(res, "experiment_report.md")
    act = res.synthesizer.history["fairness_activity"]
    if act["status"] == "partial":
        assert f"retained only {100 * act['share']:.0f}% of their configured strength" in md
    from fairprivsynth.reporting.outputs import RunContext, synthesizer_info

    info = synthesizer_info(res.synthesizer, res.report)
    info["history"] = dict(info["history"], fairness_activity={"status": "inactive", "share": 0.01, "best_epoch": 3})
    ctx = RunContext("x", "training", "now", 300, info, {})
    text = "\n".join(ExperimentReportBuilder(res.report, ctx).generation())
    assert "effectively **inactive**" in text and "round 3" in text


def test_threshold_boundary_counts_as_pass():
    rows = check_thresholds({"mean_ks": 0.25, "tstr_score": 0.6}, {"max_mean_ks": 0.25, "min_tstr_score": 0.6})
    assert [r["status"] for r in rows] == ["PASS", "PASS"]


# ------------------------------------------------------------------ technical report
def test_technical_report_sections_and_numbered_figures(run):
    res, _ = run
    tech = _read(res, "technical_report.md")
    for letter, title in zip("ABCDEFGHIJKLMNOP", ("Executive summary", "Dataset profile and inferred schema",
                  "Data splits and preprocessing",
                  "Model configuration and reproducibility", "Training information", "Real-data utility and fairness",
                  "Complete synthetic-data metrics", "Fidelity comparison", "Utility comparison", "Fairness comparison",
                  "Privacy evaluation", "Per-column results", "Acceptance threshold checks",
                  "Confidence intervals and variability", "Final technical conclusion", "Figures")):  # fmt: skip
        assert re.search(rf"^## {letter}\. {re.escape(title)}$", tech, re.M), title
    assert not re.search(r"^## Q\.", tech, re.M)
    for i, name in enumerate(["distributions", "correlations", "group_fairness", "membership_roc"], start=1):
        assert f"**Figure {i}. {FIGURES[name]['title']}**" in tech
    # every metric row of the existing evaluation report is preserved
    for line in res.report.markdown_sections()[5][2]:
        assert line in tech


# ------------------------------------------------------------------ central explanations
def test_every_metric_is_documented():
    assert documented_metrics() == set(METRICS)
    for k in METRICS:
        e = explain(k)
        assert e.plain and e.baseline and e.task and e.limits and e.display_name and e.preferred


def test_every_reported_metric_has_an_explanation(run):
    res, _ = run
    assert set(res.report.metrics) <= documented_metrics()


def test_comparisons_follow_metric_direction_without_thresholds():
    assert "smaller" in compare_with_reference("demographic_parity_diff", 0.05, 0.10)
    assert "larger" in compare_with_reference("disparate_impact_ratio", 0.6, 0.9)  # further from parity
    assert "better" in compare_with_reference("tstr_score", 0.8, 0.7)
    assert compare_with_reference("tstr_score", None, 0.7) is None and fmt_num(None) == "N/A"


def test_verdicts_use_only_thresholds_references_and_chance(run):
    res, _ = run
    v = assess(res.report)
    assert v["usefulness"].verdict == "Does not meet your usefulness thresholds"  # min_tstr_score=0.99
    assert v["similarity"].verdict == "Meets your similarity thresholds"
    rep = res.synthesizer.evaluate(synthetic=res.synthetic, config=EvaluationConfig(n_bootstrap=0))
    assert assess(rep)["similarity"].verdict == "Measured (no similarity threshold set)"


# ------------------------------------------------------------------ reuse without retraining
def _hash_dir(d):
    return {f: hashlib.sha256(Path(d, f).read_bytes()).hexdigest() for f in sorted(os.listdir(d))}


def test_sampling_from_a_saved_model_does_not_retrain_or_touch_the_model(run, tmp_path, monkeypatch):
    import fairprivsynth.synthesizer as synth_mod
    import fairprivsynth.training as training

    res, df = run
    model_dir = res.paths["model"]
    before = _hash_dir(model_dir)

    def boom(*a, **k):
        raise AssertionError("training was called")

    monkeypatch.setattr(TabularSynthesizer, "fit", boom)
    for name in ("train_vae", "train_copula"):
        if hasattr(training, name):
            monkeypatch.setattr(training, name, boom)
        if hasattr(synth_mod, name):
            monkeypatch.setattr(synth_mod, name, boom)
    s = sample_from_saved_model(model_dir, 120, seed=5, out_dir=str(tmp_path / "resample"), verbose=False)
    assert _hash_dir(model_dir) == before
    assert s.report is None and len(s.synthetic) == 120
    assert set(os.listdir(s.out_dir)) == {"synthetic.csv", "experiment_report.md", "technical_report.md"}
    md = Path(s.out_dir, "experiment_report.md").read_text()
    assert md.startswith("# Sampling report") and "without training it again" in md
    assert "Not evaluated" in md and not FIG_RE.findall(md)
    assert "(`mia_auc`)" not in md  # no invented attack metric
    tech = Path(s.out_dir, "technical_report.md").read_text()
    assert "loaded; not retrained" in tech and "NOT_EVALUATED" in tech
    # a different seed gives new records; the same seed reproduces them
    again = sample_from_saved_model(model_dir, 120, seed=5, out_dir=str(tmp_path / "resample"), verbose=False)
    assert again.out_dir.endswith("resample_2") and again.synthetic.equals(s.synthetic)


def test_sampling_with_real_data_evaluates_without_attacks(run, tmp_path):
    res, _ = run
    fresh = make_sample_dataset(200, seed=77)  # never used for training
    s = sample_from_saved_model(res.paths["model"], 200, seed=1, out_dir=str(tmp_path / "eval"), real_data=fresh,
                                verbose=False)  # fmt: skip
    assert s.report.metrics["mia_auc"] is None and "mia_auc" in s.report.unavailable
    assert "membership_roc.png" not in os.listdir(Path(s.out_dir, "visualizations"))
    assert "privacy attacks need the original training records" in Path(s.out_dir, "experiment_report.md").read_text()


# ------------------------------------------------------------------ backends, tasks, protocols
def test_copula_regression_and_cross_validation(tmp_path):
    cfg = SynthConfig(mode="fairness", seed=0).with_overrides(model={"backend": "copula"}, **{
        "training": {"epochs": 10, "auto_size": False}})  # fmt: skip
    df = make_mixed_dataset(300, seed=1, regression=True)
    res = run_experiment(df, DatasetSpec(**MIXED_SPEC_KW), cfg, out_dir=str(tmp_path / "reg"), cv_folds=2,
                         verbose=False)  # fmt: skip
    figs = set(os.listdir(Path(res.out_dir, "visualizations")))
    assert "group_fairness.png" not in figs and "distributions.png" in figs  # no per-group classifier rates
    md = Path(res.out_dir, "experiment_report.md").read_text()
    assert "factor Gaussian copula" in md and "(`tstr_rmse`)" in md and "(`tstr_score`)" not in md
    assert "### Results across cross-validation folds" in md
    assert Path(res.out_dir, "cv_report.md").is_file()
    assert "Cross-validation summary" in Path(res.out_dir, "technical_report.md").read_text()
    loaded = TabularSynthesizer.load(res.paths["model"])
    assert loaded.effective_config.model.backend == "copula" and len(loaded.sample(10, seed=0)) == 10


def test_target_free_data_reports_usefulness_and_fairness_as_not_evaluated(tmp_path):
    df = make_sample_dataset(300, seed=3).drop(columns=["approved"])
    res = run_experiment(df, DatasetSpec(sensitive="sex"), SynthConfig(mode="privacy", seed=0).with_overrides(**FAST),
                         out_dir=str(tmp_path / "free"), figures=False, verbose=False)  # fmt: skip
    md = Path(res.out_dir, "experiment_report.md").read_text()
    assert "visualizations" not in os.listdir(res.out_dir) and "No figures were generated" in md
    assert re.search(r"## E\. Usefulness of synthetic data\n\nNot evaluated", md)
    assert re.search(r"## F\. Fairness evaluation\n\nNot evaluated", md)


def test_reports_list_columns_dropped_for_missing_values(tmp_path):
    """Regression (v13): a column dropped for missing values (kind None) crashed the plain-English report."""
    import numpy as np

    df = make_sample_dataset(300, seed=5)
    df["mostly_empty"] = np.where(np.arange(len(df)) % 5 == 0, 1.0, np.nan)
    res = run_experiment(df, SAMPLE, SynthConfig(mode="none", seed=0).with_overrides(**FAST),
                         out_dir=str(tmp_path / "sparse"), figures=False, verbose=False)  # fmt: skip
    md = Path(res.out_dir, "experiment_report.md").read_text()
    assert re.search(r"\| `mostly_empty` \| Not used \(dropped\) \| - \| \d+ \| .*high_missing_threshold", md)
    assert "Columns dropped: `mostly_empty`" in md
    tech = Path(res.out_dir, "technical_report.md").read_text()
    assert "| mostly_empty | excluded | - |" in tech and "None" not in tech.split("mostly_empty", 1)[1][:30]


def test_save_experiment_for_a_noised_copy(run, tmp_path):
    res, df = run
    noisy = res.synthesizer.with_privacy_noise(target_sigma=0.5)
    syn = noisy.sample(150, seed=1)
    out = save_experiment(noisy, syn, noisy.evaluate(synthetic=syn, config=EvaluationConfig(n_bootstrap=0)),
                          str(tmp_path / "noisy"), data=df, verbose=False)  # fmt: skip
    md = Path(out.out_dir, "experiment_report.md").read_text()
    assert "noise level 0.500" in md
    assert out.report.confidence_intervals.get("tstr") is None  # n_bootstrap=0: no TSTR intervals, none invented
    assert "(model trained on synthetic data)" not in md


def test_console_summary_is_derived_from_results(run):
    res, _ = run
    s = res.summary
    assert "FAIRPRIVSYNTH — EXPERIMENT COMPLETE" in s and "Synthetic records generated: 300" in s
    assert f"Overall acceptance: {res.report.acceptance_overall}" in s
    for v in res.verdicts.values():
        assert v.verdict in s


def test_cli_run_and_resample(tmp_path):
    from fairprivsynth.cli import main

    csv = tmp_path / "d.csv"
    make_sample_dataset(250, seed=4).to_csv(csv, index=False)
    out = tmp_path / "cli_run"
    main(["run", "--data", str(csv), "--label", "approved", "--sensitive", "sex", "--set", "training.epochs=6",
          "--set", "training.auto_size=false", "--set", "evaluation.n_bootstrap=0", "--n", "100", "--out", str(out),
          "--no-figures"])  # fmt: skip
    assert {"synthetic.csv", "model", "experiment_report.md", "technical_report.md"} <= set(os.listdir(out))
    main(["resample", "--model", str(out / "model"), "--n", "40", "--seed", "3"])
    assert (tmp_path / "cli_run_sampling" / "synthetic.csv").is_file()


def test_reports_guide_documents_every_metric():
    from pathlib import Path

    from fairprivsynth.evaluation.registry import REPORT_HIDDEN

    text = (Path(__file__).resolve().parents[1] / "docs" / "reports.md").read_text()
    missing = [k for k in METRICS if k not in REPORT_HIDDEN and f"`{k}`" not in text]
    assert not missing, missing
    assert not [k for k in REPORT_HIDDEN if f"`{k}`" in text]


def test_reports_leave_out_hidden_metrics(run):
    from fairprivsynth.evaluation.registry import REPORT_HIDDEN

    res, _ = run
    thresholded = {a["metric"] for a in res.report.acceptance}  # a threshold the user set is still reported
    for name in ("experiment_report.md", "technical_report.md"):
        text = _read(res, name)
        for k in REPORT_HIDDEN - thresholded:
            assert f"`{k}`" not in text and f"| {METRICS[k]['label']} |" not in text, (name, k)
        assert "Latent-noise audit" not in text and "Latent noise audit" not in text
