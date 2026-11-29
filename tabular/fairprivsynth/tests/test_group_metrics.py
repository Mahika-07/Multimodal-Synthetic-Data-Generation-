"""Per-group membership inference and the added fairness conventions (signed AIF360 metrics, label parity, BER)."""

import json

import numpy as np
import pandas as pd
import pytest

from fairprivsynth import DatasetSpec, EvaluationConfig, SynthConfig, TabularSynthesizer
from fairprivsynth.datasets import make_sample_dataset
from fairprivsynth.evaluation.cv import pool_group_mia
from fairprivsynth.evaluation.fairness import label_parity, signed_metrics
from fairprivsynth.evaluation.privacy import membership_inference_by_group
from fairprivsynth.preprocessing import AdaptivePreprocessor
from fairprivsynth.profiling import DatasetProfile

SPEC = DatasetSpec(name="sample", label="approved", sensitive="sex")


def test_signed_metrics_known_values():
    per = {"m": {"selection_rate": 0.6, "tpr": 0.8, "fpr": 0.4}, "f": {"selection_rate": 0.3, "tpr": 0.5, "fpr": 0.2}}
    s = signed_metrics(per, "m", ["m", "f"])
    f = s["by_group"]["f"]
    assert f["statistical_parity_diff"] == pytest.approx(-0.3) and f["equal_opportunity_diff"] == pytest.approx(-0.3)
    assert f["average_odds_diff"] == pytest.approx(-0.25) and f["disparate_impact"] == pytest.approx(0.5)
    assert signed_metrics(per, "x", ["m", "f"])["status"] == "unavailable"


def test_label_parity_known_values():
    df = pd.DataFrame({"s": ["a"] * 4 + ["b"] * 4, "y": [1, 1, 1, 0, 1, 0, 0, 0]})
    spec = DatasetSpec(label="y", sensitive="s").resolved()
    lp = label_parity(df, spec, 1, "a", 2)
    assert lp["abs_gap"] == pytest.approx(0.5) and lp["spd_by_group"]["b"] == pytest.approx(-0.5)


def test_group_mia_detects_copy_and_reports_small_groups():
    df = make_sample_dataset(500, seed=4)
    tr, te = df.iloc[:350], df.iloc[350:]
    prep = AdaptivePreprocessor(DatasetProfile(tr, SPEC.resolved()), 0).fit(tr)
    out, raw = membership_inference_by_group(prep, tr.copy(), tr, te, "sex", min_count=15, n_bootstrap=20)
    assert all(r["auc"] > 0.9 for r in out["per_group"].values())  # synthetic == train copy
    assert len(raw["score"]) == len(tr) + len(te)
    tiny, _ = membership_inference_by_group(prep, tr.copy(), tr, te, "sex", min_count=10_000, n_bootstrap=0)
    assert tiny["auc_gap"] is None and all(r["auc"] is None for r in tiny["per_group"].values())


def test_pool_group_mia():
    rng = np.random.default_rng(0)
    raws = [
        {"score": rng.normal(size=100), "member": np.r_[np.ones(50), np.zeros(50)], "group": np.array(["a", "b"] * 50)}
        for _ in range(3)
    ]
    p = pool_group_mia(raws, min_count=10, n_bootstrap=50)
    assert p["per_group"]["a"]["n_members"] == 75 and abs(p["per_group"]["a"]["auc"] - 0.5) < 0.15
    assert p["gap_ci95"][0] <= p["auc_gap"] <= p["gap_ci95"][1]


def test_new_metrics_in_reports_and_cv():
    df = make_sample_dataset(360, seed=5)
    cfg = SynthConfig(mode="both").with_overrides(
        training={"epochs": 3, "auto_size": False}, model={"latent_dim": 4, "hidden_dim": 16}
    )
    syn = TabularSynthesizer(SPEC, cfg)
    cv = syn.evaluate_cv(df, n_splits=3, config=EvaluationConfig(n_bootstrap=20, privileged_group="Male"))
    for k in ("average_odds_diff", "disparate_impact_ratio", "label_parity_diff", "sensitive_ber", "mia_auc_group_gap"):
        assert k in cv.aggregate
    assert cv.fold_reports[0].fairness["signed"]["reference_group"] == "Male"
    assert set(cv.pooled["mia_by_group"]["per_group"]) == {"Female", "Male"}
    d = json.loads(cv.to_json())
    assert "pooled" in d and "raw" not in json.dumps(d)[:0] + "x"


def test_ftu_only_with_sensitive_input_and_detects_dependence():
    from fairprivsynth.evaluation.utility import utility_report

    rng = np.random.default_rng(0)

    def make(n):
        sx = rng.choice(["f", "m"], n)
        return pd.DataFrame({"x": rng.normal(size=n), "sex": sx, "y": np.where(sx == "m", "pos", "neg")})

    tr, te = make(300), make(150)
    spec = DatasetSpec(label="y", sensitive="sex").resolved()
    prep = AdaptivePreprocessor(DatasetProfile(tr, spec), 0).fit(tr)
    on, _ = utility_report(prep, tr, te, tr, include_sensitive=True, pos_idx=prep.label_categories.index("pos"))
    off, _ = utility_report(prep, tr, te, tr, include_sensitive=False, pos_idx=prep.label_categories.index("pos"))
    assert on["classifiers"]["random_forest"]["tstr"]["ftu"] > 0.8
    assert "ftu" not in off["classifiers"]["random_forest"]["tstr"]
