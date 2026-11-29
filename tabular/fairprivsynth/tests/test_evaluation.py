import numpy as np
import pandas as pd
import pytest

from fairprivsynth import DatasetProfile, FairPrivSynthesizer
from fairprivsynth.evaluation.fairness import group_stats
from fairprivsynth.evaluation.fidelity import categorical_distance, fidelity_report
from fairprivsynth.evaluation.privacy import attribute_inference, membership_inference, nn_disclosure
from fairprivsynth.evaluation.validity import validity_report
from fairprivsynth.preprocessing import AdaptivePreprocessor


@pytest.fixture
def prep(sample_split, spec):
    return AdaptivePreprocessor(DatasetProfile(sample_split.train, spec)).fit(sample_split.train)


def test_group_stats_known_values():
    y_true = np.array([1, 1, 0, 0, 1, 1, 0, 0])
    y_pred = np.array([1, 1, 1, 0, 1, 0, 0, 0])
    g = np.array(["a"] * 4 + ["b"] * 4)
    r = group_stats(y_true, y_pred, g, 1, min_count=2)
    assert r["per_group"]["a"]["selection_rate"] == 0.75 and r["per_group"]["b"]["selection_rate"] == 0.25
    assert r["demographic_parity_diff"] == pytest.approx(0.5)
    assert r["equal_opportunity_diff"] == pytest.approx(0.5)  # tpr 1.0 vs 0.5
    assert r["equalized_odds_diff"] == pytest.approx(0.5)  # max(tpr gap .5, fpr gap .5)
    assert r["disparate_impact_ratio"] == pytest.approx(1 / 3)


def test_group_stats_excludes_small_groups_and_handles_single_group():
    r = group_stats([1, 0, 1, 0, 1], [1, 0, 1, 0, 1], ["a", "a", "a", "a", "b"], 1, min_count=3)
    assert r["excluded_groups"] == ["b"] and r["demographic_parity_diff"] is None


def test_fidelity_identical_vs_shifted(prep, sample_split, spec):
    same = fidelity_report(sample_split.test, sample_split.test, prep, spec)
    assert same["mean_ks"] == 0 and same["mean_tvd"] == 0 and same["correlation_difference"] == 0
    shifted = sample_split.test.copy()
    shifted["hours"] = shifted["hours"] + 30
    shifted["occupation"] = "clerk"
    bad = fidelity_report(sample_split.test, shifted, prep, spec)
    assert bad["ks_statistics"]["hours"] > 0.9 and bad["categorical"]["occupation"]["tvd"] > 0.4


def test_categorical_distance_bounds():
    a, b = pd.Series(["x"] * 10), pd.Series(["y"] * 10)
    d = categorical_distance(a, b)
    assert d["tvd"] == 1.0 and d["js_distance"] == pytest.approx(1.0)


def test_mia_detects_memorisation_and_not_independent_data(prep, sample_split, spec):
    train, test = sample_split.train, sample_split.test
    leak = membership_inference(prep, train.copy(), train, test, n_bootstrap=30)  # synthetic == train copy
    assert leak["auc"] > 0.9 and leak["significant_above_chance"]
    from fairprivsynth.datasets import make_sample_dataset

    indep = make_sample_dataset(len(train), seed=99)
    clean = membership_inference(prep, indep, train, test, n_bootstrap=30)
    assert abs(clean["auc"] - 0.5) < 0.12
    assert "error" in membership_inference(prep, indep, train, None)


def test_nn_disclosure_flags_exact_copies(prep, sample_split):
    r = nn_disclosure(prep, sample_split.train.copy(), sample_split.train, sample_split.test)
    assert (
        r["exact_row_match_rate"] == 1.0
        and r["frac_synth_within_1e-6_of_train"] == 1.0
        and r["dcr_ratio_vs_holdout"] < 1e-3
    )


def test_aia_returns_gap_and_baseline(prep, sample_split):
    r = attribute_inference(prep, sample_split.train, sample_split.train, sample_split.test, n_bootstrap=20)
    assert r["member_gap"] > 0.05  # attacker trained on the members themselves
    assert 0 <= r["majority_baseline"] <= 1


def test_validity_detects_invalid_values(prep, sample_split, spec):
    bad = sample_split.test.copy()
    bad.loc[bad.index[0], "occupation"] = "wizard"
    bad.loc[bad.index[1], "age"] = 500
    bad = bad.drop(columns=["region"])
    v = validity_report(sample_split.train, bad, prep, spec)
    assert not v["schema"]["consistent"] and "region" in v["schema"]["missing_columns"]
    assert v["categories"]["n_invalid_values_by_column"]["occupation"] == 1
    assert "age" in v["domain"]["violations"] and v["valid_row_fraction"] < 1


def test_generated_data_is_valid_and_schema_consistent(sample_split, spec, fast):
    syn = FairPrivSynthesizer(spec, mode="none", **fast).fit(sample_split.train)
    v = validity_report(sample_split.train, syn.sample(200), syn.prep, spec)
    assert v["schema"]["consistent"] and v["categories"]["valid"] and v["valid_row_fraction"] == 1.0


def test_full_report_structure(sample_split, spec, fast):
    syn = FairPrivSynthesizer(spec, mode="both", **fast).fit(sample_split.train)
    rep = syn.evaluate(sample_split.test, classifiers=["random_forest", "logistic_regression"])
    d = rep.to_dict()
    for k in ("fidelity", "utility", "fairness", "privacy", "validity"):
        assert d[k]
    assert (
        set(d["utility"]["classifiers"]) == {"random_forest", "logistic_regression"}
        and "across_classifiers" in d["utility"]
    )
    assert set(d["privacy"]) == {"empirical"}
    assert d["fairness"]["headline"]["equalized_odds_diff"] is not None and d["fairness"]["subgroups"]
    assert "membership_inference" in d["privacy"]["empirical"] and "latent_noise_audit" in d["privacy"]["empirical"]


def test_privacy_section_has_attack_results_in_every_mode(sample_split, spec, fast):
    for mode in ("none", "fairness", "privacy", "both"):
        rep = FairPrivSynthesizer(spec, mode=mode, **fast).fit(sample_split.train).evaluate(sample_split.test)
        assert set(rep.privacy) == {"empirical"} and rep.headline()["mia_auc"] is not None


def test_evaluate_without_train_skips_attacks(sample_split, spec, fast, tmp_path):
    syn = FairPrivSynthesizer(spec, mode="none", **fast).fit(sample_split.train)
    syn.save(str(tmp_path / "m"))
    rep = FairPrivSynthesizer.load(str(tmp_path / "m")).evaluate(sample_split.test)
    assert "skipped" in rep.privacy["empirical"]
