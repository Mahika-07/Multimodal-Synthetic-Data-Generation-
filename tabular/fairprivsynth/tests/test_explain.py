"""SHAP explanations of an evaluation (EvaluationConfig.explain): exactness, privacy of the output, integration."""

import json
import os
import re
from pathlib import Path

import numpy as np
import pytest

from fairprivsynth import DatasetSpec, EvaluationConfig, TabularSynthesizer, run_experiment
from fairprivsynth.config import ConfigError
from fairprivsynth.datasets import make_sample_dataset
from fairprivsynth.variants import variant_config

pytest.importorskip("shap")

SAMPLE = DatasetSpec(name="sample", label="approved", sensitive="sex")
REG = DatasetSpec(name="sample_reg", label="score", sensitive="sex")
QUICK = {
    "training": {"epochs": 20, "auto_size": False, "early_stopping_start_epoch": 8},
    "fairness": {"ramp_epochs": 5},
}
EXPLAIN = EvaluationConfig(explain=True, n_bootstrap=0)


def _fit(spec=SAMPLE, backend="copula", mode="both", n=600, seed=0, **over):
    cfg = variant_config(backend, mode, seed=seed).with_overrides(**{**QUICK, **over})
    return TabularSynthesizer(spec, cfg).fit(make_sample_dataset(n, seed=seed), holdout_size=0.25)


@pytest.fixture(scope="module")
def clf_run():
    syn = _fit()
    return syn, syn.evaluate(config=EXPLAIN)


def test_all_parts_are_computed_and_json_serialisable(clf_run):
    _, rep = clf_run
    e = rep.explanations
    assert e["status"] == "computed"
    assert e["utility"]["status"] == e["privacy"]["status"] == e["generator"]["status"] == "computed"
    assert e["fairness"]["proxies"]["status"] == e["fairness"]["gap"]["status"] == "computed"
    assert json.loads(rep.to_json())["explanations"]["utility"]["columns"]


@pytest.mark.parametrize("classifier", ["random_forest", "logistic_regression", "gradient_boosting"])
def test_gap_decomposition_is_exact_for_classification(classifier):
    syn = _fit()
    ec = EvaluationConfig(explain=True, n_bootstrap=0, classifiers=(classifier,), primary_classifier=classifier)
    rep = syn.evaluate(config=ec)
    models, X = rep.raw["models"], rep.raw["models"]["X_test"]
    groups = syn._holdout_df[SAMPLE.sensitive].astype(str).to_numpy()
    comp = rep.explanations["fairness"]["gap"]["comparisons"][0]
    pos = syn.prep.label_categories.index(rep.meta["positive_label"])
    for side, model in (("synthetic", models["tstr"]), ("real", models["trtr"])):
        col = list(model.classes_).index(pos)
        if classifier == "random_forest":
            out = model.predict_proba(X)[:, col]
        else:  # log-odds of the positive class
            out = model.decision_function(X) * (1 if col == 1 else -1)
        actual = out[groups == comp["group"]].mean() - out[groups == comp["reference"]].mean()
        assert comp["total"][side] == pytest.approx(actual, abs=1e-6)
        assert sum(r[side] for r in comp["columns"]) == pytest.approx(actual, abs=1e-6)  # few columns: all listed


def test_gap_decomposition_matches_prediction_mean_gap_for_regression():
    syn = _fit(REG, generation={"label_repair": "none"})
    rep = syn.evaluate(config=EXPLAIN)
    comp = rep.explanations["fairness"]["gap"]["comparisons"][0]
    assert abs(comp["total"]["synthetic"]) == pytest.approx(rep.metrics["prediction_mean_gap"], abs=1e-6)
    assert abs(comp["total"]["real"]) == pytest.approx(rep.reference["prediction_mean_gap"], abs=1e-6)
    assert rep.explanations["utility"]["importance_units"] == "target units"


def test_utility_shares_sum_to_one_over_all_columns(clf_run):
    syn, rep = clf_run
    u = rep.explanations["utility"]
    n_cols = len(set(syn.prep.numeric_cols) | set(syn.prep.ordinal_maps) | set(syn.prep.categorical_maps))
    assert len(u["columns"]) == min(n_cols, 15)
    if n_cols <= 15:
        assert sum(c["real_share"] for c in u["columns"]) == pytest.approx(1.0)
        assert sum(c["synthetic_share"] for c in u["columns"]) == pytest.approx(1.0)
    assert -1 <= u["rank_correlation"] <= 1 and 0 <= u["top5_overlap"] <= 5


def test_a_planted_proxy_is_found():
    df = make_sample_dataset(700, seed=3)
    rng = np.random.default_rng(0)
    df["badge"] = np.where(df["sex"].astype(str) == df["sex"].astype(str).iloc[0], 1.0, 0.0) + rng.normal(
        0, 0.2, len(df)
    )
    cfg = variant_config("copula", "none", seed=0).with_overrides(**QUICK)
    syn = TabularSynthesizer(SAMPLE, cfg).fit(df, holdout_size=0.25)
    p = syn.evaluate(config=EXPLAIN).explanations["fairness"]["proxies"]
    assert max(p["columns"], key=lambda c: c["real"])["column"] == "badge"
    assert p["balanced_accuracy_on_holdout"]["real"] > 0.9


def test_privacy_output_is_aggregate_only_and_detects_copies(clf_run):
    syn, rep = clf_run
    pv = rep.explanations["privacy"]
    for k in ("share_closer_to_synthetic_members", "share_closer_to_synthetic_nonmembers"):
        assert 0 <= pv[k] <= 1
    lo, hi = pv["share_difference_ci95"]
    assert lo <= pv["share_difference"] <= hi
    n = pv["n_members"]
    flat = json.dumps(pv)
    assert not any(isinstance(v, list) and len(v) >= min(n, 20) for v in _walk(pv)), "per-record lists stored"
    assert "index" not in flat
    copies = syn._train_df.sample(300, random_state=0)  # synthetic data that copies training rows
    leak = syn.evaluate(synthetic=copies, config=EXPLAIN).explanations["privacy"]
    assert leak["members_closer_than_nonmembers"] and leak["share_closer_to_synthetic_members"] > 0.6


def _walk(d):
    if isinstance(d, dict):
        for v in d.values():
            yield v
            yield from _walk(v)
    elif isinstance(d, list):
        for v in d:
            yield from _walk(v)


def test_generator_structure_for_a_factor_copula_and_not_for_the_vae():
    syn = _fit(model={"copula_factors": 3})
    gen = syn.evaluate(config=EXPLAIN).explanations["generator"]
    assert gen["status"] == "computed" and gen["n_factors"] == 3 and not gen["full_rank"]
    diffs = [abs(p["model"] - p["real"]) for p in gen["pairs"]]
    assert diffs == sorted(diffs, reverse=True)
    assert all(0 <= c["shared_share"] <= 1 + 1e-9 for c in gen["columns"])
    assert not any(c["column"].endswith("(missing)") for c in gen["columns"])  # restore_missingness is off
    assert gen["factors"] and all(abs(x["loading"]) >= 0.2 for f in gen["factors"] for x in f["loadings"])
    vae = _fit(backend="vae", mode="none").evaluate(config=EXPLAIN).explanations["generator"]
    assert vae["status"] == "not_applicable"


def test_not_computed_in_cross_validation_folds():
    syn = TabularSynthesizer(SAMPLE, variant_config("copula", "none", seed=0).with_overrides(**QUICK))
    cv = syn.evaluate_cv(make_sample_dataset(400, seed=1), n_splits=2, config=EXPLAIN, progress=False)
    assert len(cv.fold_reports) == 2 and all(f.explanations is None for f in cv.fold_reports)


def test_missing_shap_is_reported_and_leaves_the_report_unchanged(monkeypatch):
    import fairprivsynth.evaluation.explain as ex

    monkeypatch.setattr(ex, "shap_available", lambda: False)
    rep = _fit(mode="none").evaluate(config=EXPLAIN)
    assert rep.explanations["status"] == "not_available" and "pip install" in rep.explanations["reason"]


def test_config_validation():
    with pytest.raises(ConfigError):
        EvaluationConfig(explain_max_rows=5).validate()
    with pytest.raises(ConfigError):
        EvaluationConfig(explain="yes").validate()


def test_run_folder_reports_and_figures(tmp_path):
    pytest.importorskip("matplotlib")
    res = run_experiment(make_sample_dataset(500, seed=2), SAMPLE,
                         variant_config("copula", "both", seed=0).with_overrides(**QUICK),
                         out_dir=str(tmp_path / "run"), explain=True, verbose=False)  # fmt: skip
    md = Path(res.out_dir, "experiment_report.md").read_text()
    letters = re.findall(r"^## ([A-Z])\. (.+)$", md, re.M)
    assert [t for _, t in letters][7:9] == ["Why these results: explanations", "Understanding the visualizations"]
    assert "".join(L for L, _ in letters) == "ABCDEFGHIJKLM"
    for sub in ("What the prediction models rely on", "Where the differences between groups come from",
                "Which records sit closest to the synthetic data", "What the generator learned"):  # fmt: skip
        assert f"### {sub}" in md
    tech = Path(res.out_dir, "technical_report.md").read_text()
    assert re.search(r"^## [A-Z]\. Explanations of the results$", tech, re.M)
    vis = set(os.listdir(Path(res.out_dir, "visualizations")))
    assert {"explain_utility.png", "explain_fairness.png", "explain_privacy.png", "explain_generator.png"} <= vis
    for name in ("explain_utility", "explain_fairness", "explain_privacy", "explain_generator"):
        assert f"visualizations/{name}.png" in md and f"visualizations/{name}.png" in tech
    assert json.loads(Path(res.out_dir, "evaluation_report.json").read_text())["explanations"]["status"] == "computed"


def test_without_explain_nothing_changes(tmp_path):
    res = run_experiment(make_sample_dataset(400, seed=2), SAMPLE,
                         variant_config("copula", "none", seed=0).with_overrides(**QUICK),
                         out_dir=str(tmp_path / "plain"), figures=False, verbose=False)  # fmt: skip
    md = Path(res.out_dir, "experiment_report.md").read_text()
    assert "explanations" not in md.lower() and "## H. Understanding the visualizations" in md
    assert res.report.explanations is None


def test_cli_explain_flag(tmp_path):
    pytest.importorskip("matplotlib")
    from fairprivsynth.cli import main

    csv = tmp_path / "d.csv"
    make_sample_dataset(300, seed=4).to_csv(csv, index=False)
    out = tmp_path / "cli"
    main(["run", "--data", str(csv), "--label", "approved", "--sensitive", "sex", "--set", "training.epochs=6",
          "--set", "training.auto_size=false", "--set", "evaluation.n_bootstrap=0", "--n", "150", "--explain",
          "--out", str(out)])  # fmt: skip
    assert "Why these results: explanations" in (out / "experiment_report.md").read_text()
