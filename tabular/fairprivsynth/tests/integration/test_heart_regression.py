"""Regression against the original research implementation's Heart setup (slow integration test; needs a local UCI file).

Set FAIRPRIVSYNTH_HEART=/path/to/processed.cleveland.data (or put it at data/heart_cleveland.data).
No experimental metric values are hard-coded as expected outputs; the assertions check the protocol (data shape,
fold structure, size tier, presets, original generators) and loose sanity bounds that any working model meets.
"""

import pytest

from fairprivsynth import DatasetSpec, EvaluationConfig, SynthConfig, TabularSynthesizer
from fairprivsynth.loaders import load_heart_file

pytestmark = [pytest.mark.slow, pytest.mark.integration]
SPEC = DatasetSpec(name="heart", label="target", sensitive="sex", min_group_count=20)


def test_heart_loader_matches_uci(heart_path):
    df = load_heart_file(heart_path)
    assert df.shape == (303, 14) and df["target"].value_counts().to_dict() == {"0": 164, "1": 139}
    assert df["ca"].isna().sum() == 4 and df["thal"].isna().sum() == 2


def test_heart_5fold_reference_protocol(heart_path):
    df = load_heart_file(heart_path)
    syn = TabularSynthesizer(SPEC, SynthConfig.legacy_compat("both", seed=42).with_overrides(training={"epochs": 40}))
    rep = syn.evaluate_cv(
        df,
        n_splits=5,
        random_state=42,
        stratify="target",
        config=EvaluationConfig(include_legacy_metrics=True, n_bootstrap=0),
    )
    assert [f["n_test"] for f in rep.folds] == [61, 61, 61, 60, 60]  # original implementation's StratifiedKFold(5, 42)
    tiers = {r.meta["tier"] for r in rep.fold_reports}
    assert tiers == {"Small"}  # original size-tier rule
    fr = rep.fold_reports[0]
    assert fr.configuration["effective"]["privacy"]["enabled"] and fr.configuration["resolved_generation"] == {
        "sampler": "interpolation",
        "label_strategy": "hybrid",
    }
    assert 0.55 < rep.aggregate_legacy["utility.tstr_accuracy"]["mean"] <= 1.0  # better than majority (0.54)
    assert rep.aggregate["mia_auc"]["n_valid"] == 5
