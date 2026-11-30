import numpy as np
import pytest
import torch
import scipy.linalg

from fair_private_synthetic_images import audit_composition, bootstrap_ci, evaluate_predictions, fairness_metrics, fidelity_report, paired_bootstrap
from fair_private_synthetic_images.evaluation.fairness import confusion_by_group, demographic_parity_gap, equalized_odds_gap, leakage_given_target
from fair_private_synthetic_images.evaluation.quality import frechet_distance, kid, prdc

S = np.array([0, 0, 0, 0, 1, 1, 1, 1]); Y = np.array([1, 1, 0, 0, 1, 1, 0, 0]); P = np.array([1, 0, 0, 1, 1, 1, 1, 0])


def test_hand_computed_example():
    m = fairness_metrics(Y, P, S, y_score=P.astype(float))
    for k, v in {"TPR S=0": .5, "TPR S=1": 1.0, "FPR S=0": .5, "FPR S=1": .5, "TPR_gap": .5, "FPR_gap": 0.0, "EO_gap": .5, "DP_gap": .25,
                 "TPR_diff_10": .5, "FPR_diff_10": 0.0}.items():
        assert m[k] == pytest.approx(v), k
    assert (m["TP S=0"], m["FN S=0"], m["FP S=0"], m["TN S=0"]) == (1, 1, 1, 1) and (m["TP S=1"], m["FN S=1"], m["FP S=1"], m["TN S=1"]) == (2, 0, 1, 1)
    assert demographic_parity_gap(P, S) == pytest.approx(.25) and equalized_odds_gap(Y, P, S) == pytest.approx(.5)
    cm = confusion_by_group(Y, P, S)
    assert cm.loc["All", ["TN", "FP", "FN", "TP"]].tolist() == [2, 2, 1, 3] and cm.loc["S=1", "TPR"] == 1.0


def test_zero_denominator_is_nan_not_zero():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0])  # group 1 has no positives
    m = fairness_metrics(y, P, S, y_score=P.astype(float))
    assert np.isnan(m["TPR S=1"]) and np.isnan(m["TPR_gap"]) and np.isnan(m["EO_gap"]) and not np.isnan(m["FPR_gap"]) and m["n_pos S=1"] == 0


def test_missing_group_and_single_class():
    m = fairness_metrics(Y, P, np.zeros(8, int), y_score=P.astype(float))
    assert m["n S=1"] == 0 and np.isnan(m["EO_gap"]) and np.isnan(m["DP_gap"]) and not np.isnan(m["AUROC"])
    m1 = fairness_metrics(np.ones(8, int), P, S, y_score=P.astype(float))
    assert np.isnan(m1["AUROC"]) and np.isnan(m1["bal_acc"])


def test_constant_classifier_has_zero_eo_and_half_balanced_accuracy():
    m = fairness_metrics(Y, np.ones(8, int), S)
    assert m["EO_gap"] == 0 and m["bal_acc"] == pytest.approx(.5) and m["TPR S=0"] == m["FPR S=1"] == 1.0


def test_non_binary_labels_rejected_not_miscounted():
    with pytest.raises(ValueError, match="0/1"):
        fairness_metrics(2 * Y - 1, P, S)
    with pytest.raises(ValueError, match="0/1"):
        fairness_metrics(Y, P, 2 * S - 1)


def test_custom_group_names_in_keys():
    m = fairness_metrics(Y, P, S, group_names=("Female", "Male"))
    assert m["TPR Male"] == 1.0 and "FPR Female" in m and m["n Female"] == 4


def test_evaluate_predictions_accepts_scores_or_hard_labels():
    scores = np.array([.9, .2, .1, .8, .7, .6, .9, .3])
    a = evaluate_predictions(Y, scores, S)
    b = evaluate_predictions(Y, (scores > .5).astype(int), S)
    assert a["EO_gap"] == b["EO_gap"] and not np.isnan(a["AUROC"]) and np.isnan(b["AUROC"])
    assert evaluate_predictions(Y, scores, S, threshold=0.95)["TPR S=1"] == 0.0


def test_bootstrap_counts_undefined_replicates_and_is_deterministic():
    rng = np.random.default_rng(0)
    s = np.r_[np.zeros(60, int), np.ones(6, int)]; y = np.r_[rng.integers(0, 2, 60), [1, 0, 0, 0, 0, 0]]; Pm = rng.random((2, 66))
    t = paired_bootstrap(Pm, Pm[::-1], y, s, ["EO_gap", "bal_acc"], n_boot=60)
    assert t.loc["EO_gap", "% undefined replicates"] > 0
    c1 = bootstrap_ci(Pm[0], y, s, ["EO_gap"], n_boot=40, seed=1); c2 = bootstrap_ci(Pm[0], y, s, ["EO_gap"], n_boot=40, seed=1)
    assert c1.equals(c2)
    with pytest.raises(ValueError):
        paired_bootstrap(Pm, Pm[:1], y, s, ["EO_gap"])


def test_audit_composition_with_pluggable_auditor():
    t = np.array([0, 0, 1, 1] * 5); s = np.array([0, 1, 0, 1] * 5)
    imgs = torch.zeros((20, 3, 4, 4), dtype=torch.uint8)
    perfect = lambda x: np.stack([t[:len(x)], s[:len(x)]], 1) if len(x) == 20 else None
    out = audit_composition(perfect, imgs, t, s)
    assert out["joint_agreement"] == 1.0 and out["observed_cell_shares"] == out["intended_cell_shares"] == [.25] * 4
    flip_s = lambda x: np.stack([t, 1 - s], 1)
    out = audit_composition(flip_s, imgs, t, s)
    assert out["sensitive_agreement"] == 0.0 and out["target_agreement"] == 1.0
    with pytest.raises(ValueError, match="shape"):
        audit_composition(lambda x: np.zeros((len(x), 3)), imgs, t, s)


def test_frechet_distance_known_values_and_scipy_agreement():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(4000, 5)); b = rng.normal(size=(4000, 5)) + 2.0
    assert frechet_distance(a, a) == pytest.approx(0, abs=1e-8)
    assert frechet_distance(a, b) == pytest.approx(5 * 4.0, rel=0.05)  # shift of 2 in 5 dims -> |mu|^2 = 20, same covariances
    x, y = rng.normal(size=(300, 6)), rng.normal(size=(300, 6)) * 1.5
    s1, s2 = np.cov(x, rowvar=False), np.cov(y, rowvar=False)
    cm = scipy.linalg.sqrtm(s1 @ s2)
    ref = float((x.mean(0) - y.mean(0)) @ (x.mean(0) - y.mean(0)) + np.trace(s1) + np.trace(s2) - 2 * np.trace(cm).real)
    assert frechet_distance(x, y) == pytest.approx(ref, rel=1e-6)
    # rank-deficient covariances (n < d) do not crash
    assert np.isfinite(frechet_distance(rng.normal(size=(10, 30)), rng.normal(size=(10, 30))))


def test_kid_prdc_sanity():
    rng = np.random.default_rng(0)
    a, b, far = rng.normal(size=(300, 8)), rng.normal(size=(300, 8)), rng.normal(size=(300, 8)) + 5
    k_same, _ = kid(a, b, subsets=20, subset_size=100); k_far, _ = kid(a, far, subsets=20, subset_size=100)
    assert k_far > 10 * max(abs(k_same), 1e-6)
    same, diff = prdc(a, b), prdc(a, far)
    assert same["precision"] > .8 and same["recall"] > .8 and diff["precision"] < .05 and diff["coverage"] < .05
    rep = fidelity_report(a, b, kid_subset_size=100)
    assert {"frechet_distance", "kid", "precision", "recall", "density", "coverage", "n_real"} <= set(rep)
    with pytest.raises(ValueError):
        prdc(a[:3], b)


def test_leakage_given_target():
    rng = np.random.default_rng(0)
    n = 600; y = rng.integers(0, 2, n); s = rng.integers(0, 2, n)
    z_leaky = np.c_[s + .1 * rng.normal(size=n), rng.normal(size=n)]
    z_clean = rng.normal(size=(n, 2))
    half = n // 2
    leaky = leakage_given_target(z_leaky[:half], s[:half], y[:half], z_leaky[half:], s[half:], y[half:])
    clean = leakage_given_target(z_clean[:half], s[:half], y[:half], z_clean[half:], s[half:], y[half:])
    assert leaky["leakage|y"] > .9 and abs(clean["leakage|y"] - .5) < .1
    # an evaluation split with a single sensitive group is undefined, not 0.5
    assert np.isnan(leakage_given_target(z_clean, s, y, z_clean[:5], np.zeros(5, int), y[:5])["leakage"])


def test_fidelity_metrics_reject_samples_too_small_for_a_covariance():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="at least 2 samples"):
        frechet_distance(rng.normal(size=(1, 4)), rng.normal(size=(50, 4)))
