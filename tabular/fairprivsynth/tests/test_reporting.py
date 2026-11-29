import json

import numpy as np
import pytest

from fairprivsynth import DatasetSpec, EvaluationConfig, SynthConfig, TabularSynthesizer
from fairprivsynth.datasets import make_sample_dataset
from fairprivsynth.utils import to_jsonable

FAST = dict(
    training={"epochs": 3, "auto_size": False, "batch_size": 64, "patience": 3},
    model={"latent_dim": 6, "hidden_dim": 32},
)


@pytest.fixture(scope="module")
def report():
    df = make_sample_dataset(400, seed=5)
    syn = TabularSynthesizer(
        DatasetSpec(name="sample", label="approved", sensitive="sex"),
        SynthConfig(mode="both", random_state=0).with_overrides(**FAST),
    ).fit(df, holdout_size=0.25)
    return syn.evaluate(
        config=EvaluationConfig(
            n_bootstrap=20, thresholds={"max_mean_ks": 0.9, "min_tstr_score": 0.99, "max_mia_auc_group_gap": 1.0}
        )
    )


def test_markdown_has_all_sections(report):
    md = report.to_markdown()
    for i, title in enumerate(
        [
            "Executive summary",
            "Dataset profile",
            "Data splits",
            "Model configuration",
            "Real-data utility and fairness",
            "Synthetic-data metrics",
            "Fidelity comparison",
            "Utility comparison",
            "Fairness comparison",
            "Privacy evaluation",
            "Per-column",
            "Acceptance threshold",
            "Confidence intervals",
            "Final conclusion",
        ],
        1,
    ):
        assert f"## {i}. {title}" in md
    assert "| Metric | Real data | Synthetic | Difference | Target | Status |" in md
    assert "| Metric | Synthetic | Target | Status |" in md  # fidelity / privacy: no real-data column


def test_json_is_strict_and_complete(report):
    s = report.to_json()
    d = json.loads(s, parse_constant=lambda c: pytest.fail(f"non-strict JSON constant {c}"))
    for key in (
        "meta",
        "configuration",
        "reproducibility",
        "metrics",
        "reference",
        "metric_definitions",
        "thresholds",
        "acceptance",
        "confidence_intervals",
        "warnings",
        "unavailable",
        "comparison",
    ):
        assert key in d
    assert d["reproducibility"]["environment"]["torch"] and d["reproducibility"]["seed"] == 0
    st = {a["constraint"]: a["status"] for a in d["acceptance"]}
    assert st["max_mean_ks"] == "PASS" and st["min_tstr_score"] == "FAIL"
    assert d["acceptance_overall"] == "FAIL"


def test_to_jsonable_handles_special_values():
    out = to_jsonable(
        {
            "a": np.float32(1.5),
            "b": float("nan"),
            "c": np.array([1, 2]),
            "d": np.int64(3),
            "e": float("inf"),
            "f": np.bool_(True),
            1: (1, 2),
        }
    )
    assert out == {"a": 1.5, "b": None, "c": [1, 2], "d": 3, "e": None, "f": True, "1": [1, 2]}
    json.dumps(out, allow_nan=False)


def test_comparison_rows_have_original_and_synthetic(report):
    rows = {r["metric"]: r for r in report.comparison_rows()}
    # real-data values exist for utility and fairness only (0.5.0); fidelity/privacy rows carry the synthetic value
    assert rows["mean_ks"]["original_reference"] is None and rows["mean_ks"]["synthetic"] is not None
    assert rows["tstr_score"]["original_reference"] is not None and rows["tstr_score"]["synthetic"] is not None
    assert rows["tstr_score"]["difference"] == pytest.approx(
        rows["tstr_score"]["synthetic"] - rows["tstr_score"]["original_reference"]
    )
    assert rows["mia_auc"]["original_reference"] is None
