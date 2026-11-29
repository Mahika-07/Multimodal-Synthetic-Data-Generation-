import json
from pathlib import Path

import numpy as np
import pytest

from fairprivsynth import DatasetSpec, EvaluationConfig, SynthConfig, TabularSynthesizer
from fairprivsynth.datasets import MIXED_SPEC_KW, make_mixed_dataset, make_sample_dataset

FAST = dict(
    training={"epochs": 3, "auto_size": False, "batch_size": 64, "patience": 3},
    model={"latent_dim": 6, "hidden_dim": 32},
)


@pytest.fixture(scope="module")
def cv_report():
    df = make_sample_dataset(300, seed=2)
    syn = TabularSynthesizer(
        DatasetSpec(label="approved", sensitive="sex", min_group_count=15),
        SynthConfig(mode="both", random_state=3).with_overrides(**FAST),
    )
    rep = syn.evaluate_cv(
        df,
        n_splits=3,
        random_state=3,
        config=EvaluationConfig(n_bootstrap=0, thresholds={"max_mean_ks": 0.9, "min_tstr_score": 0.99}),
    )
    return syn, rep


def test_cv_independent_models_disjoint_folds(cv_report):
    syn, rep = cv_report
    assert not syn.is_fitted  # template untouched
    te = [set(t) for t in rep.protocol["test_indices"]]
    assert (
        len(te) == 3
        and set().union(*te) == set(range(300))
        and all(not (a & b) for i, a in enumerate(te) for b in te[i + 1 :])
    )
    assert [f["seed"] for f in rep.folds] == [3, 4, 5]
    assert all(f["n_train"] + f["n_test"] == 300 for f in rep.folds)
    assert len({id(r) for r in rep.fold_reports}) == 3


def test_cv_aggregation(cv_report):
    _, rep = cv_report
    a = rep.aggregate["mean_ks"]
    vals = [f["metrics"]["mean_ks"] for f in rep.folds]
    assert (
        a["n_valid"] == 3
        and a["mean"] == pytest.approx(np.mean(vals))
        and a["std"] == pytest.approx(np.std(vals, ddof=1))
    )
    assert rep.aggregate_reference["tstr_score"]["n_valid"] == 3
    st = {r["constraint"]: r["status"] for r in rep.acceptance}
    assert st == {"max_mean_ks": "PASS", "min_tstr_score": "FAIL"}


def test_cv_undefined_metric_counts_invalid_folds_not_zero():
    df = make_sample_dataset(240, seed=4)
    syn = TabularSynthesizer(
        DatasetSpec(label="approved", sensitive="sex", min_group_count=500),  # no group large enough
        SynthConfig(mode="none").with_overrides(**FAST),
    )
    rep = syn.evaluate_cv(df, n_splits=3, config=EvaluationConfig(n_bootstrap=0))
    a = rep.aggregate["demographic_parity_diff"]
    assert a["n_valid"] == 0 and a["mean"] is None and a["values"] == [None, None, None]
    assert set(rep.unavailable["demographic_parity_diff"]) == {0, 1, 2}


def test_cv_report_files(cv_report, tmp_path):
    _, rep = cv_report
    p = rep.save(str(tmp_path / "cv"))
    d = json.loads(Path(p["json"]).read_text())
    assert d["report_type"] == "cross_validation" and d["protocol"]["n_splits"] == 3
    assert "Per-fold values" in Path(p["markdown"]).read_text()


def test_cv_mixed_type_dataset():
    df = make_mixed_dataset(300, seed=6)
    syn = TabularSynthesizer(DatasetSpec(**MIXED_SPEC_KW), SynthConfig(mode="fairness").with_overrides(**FAST))
    rep = syn.evaluate_cv(df, n_splits=3, random_state=1, config=EvaluationConfig(n_bootstrap=0))
    assert rep.protocol["strategy"] in ("joint", "target") and rep.aggregate["mean_tvd"]["n_valid"] == 3
    assert rep.aggregate["tstr_score"]["n_valid"] == 3
