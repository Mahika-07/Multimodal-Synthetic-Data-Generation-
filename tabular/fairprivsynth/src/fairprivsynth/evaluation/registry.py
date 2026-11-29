"""Metric registry: what each reported number means, which way is better, who is compared with whom.

Used to populate the "metric definitions and directions" part of the JSON / Markdown reports so that no number
appears without its definition.  ``samples`` states the two samples a two-sample statistic compares.
"""

from __future__ import annotations

LOWER, HIGHER, NEAR = "lower_is_better", "higher_is_better", "closer_to_target_is_better"

METRICS: dict = {
    # ---- fidelity
    "mean_ks": dict(
        family="fidelity",
        label="Mean KS",
        direction=LOWER,
        range="[0,1]",
        definition="Mean over numeric columns of the two-sample Kolmogorov-Smirnov statistic.",
        samples="synthetic sample vs HELD-OUT real sample (NaNs dropped per column)",
        reference="mean KS between the real TRAIN split and the real HELD-OUT split (sampling noise floor)",
    ),
    "max_ks": dict(
        family="fidelity",
        label="Max KS",
        direction=LOWER,
        range="[0,1]",
        definition="Largest per-column KS statistic.",
        samples="synthetic vs held-out real",
        reference="same statistic, real train vs real held-out",
    ),
    "mean_tvd": dict(
        family="fidelity",
        label="Mean TVD",
        direction=LOWER,
        range="[0,1]",
        definition="Mean over categorical columns (incl. label and sensitive attribute) of the total "
        "variation distance between category frequency vectors.",
        samples="synthetic vs held-out real",
        reference="real train vs real held-out",
    ),
    "correlation_difference": dict(
        family="fidelity",
        label="Correlation difference",
        direction=LOWER,
        range="[0,2]",
        definition="Mean absolute difference of the upper-triangle Pearson correlation "
        "matrices of the numeric columns.",
        samples="synthetic vs held-out real",
        reference="real train vs real held-out",
    ),
    "cramers_v_difference": dict(
        family="fidelity",
        label="Cramer's V difference",
        direction=LOWER,
        range="[0,1]",
        definition="Mean absolute difference of pairwise bias-corrected Cramer's V between categorical columns.",
        samples="synthetic vs held-out real",
        reference="real train vs real held-out",
    ),
    "missingness_pattern_tvd": dict(
        family="fidelity",
        label="Missingness-pattern TVD",
        direction=LOWER,
        range="[0,1]",
        definition="Total variation distance between the distributions of row-level "
        "missing-value patterns (which columns are NaN together).",
        samples="synthetic vs held-out real",
        reference="real train vs real held-out",
    ),
    "valid_row_fraction": dict(
        family="fidelity",
        label="Valid-row fraction",
        direction=HIGHER,
        range="[0,1]",
        definition="Fraction of synthetic rows with no category outside the fit-time domain "
        "and no numeric value outside the fit-time range / declared constraints.",
        samples="synthetic only (checked against the training-fit schema)",
        reference=None,
    ),
    "sensitive_consistency": dict(
        family="fidelity",
        label="Sensitive-attribute consistency",
        direction=NEAR,
        range="[0,1]",
        definition="accuracy, on synthetic rows, of a random forest trained on REAL training "
        "rows to predict the sensitive attribute from the other columns; low "
        "values mean proxies contradict the sensitive value.",
        samples="model fit on real train; scored on synthetic rows",
        reference="same model scored on real held-out rows",
        target="close to the reference",
    ),
    "synthetic_duplicate_rate": dict(
        family="fidelity",
        label="Synthetic duplicate-row rate",
        direction=NEAR,
        range="[0,1]",
        definition="Fraction of synthetic rows that duplicate an earlier synthetic row.",
        samples="synthetic only",
        reference="duplicate-row rate of the real training data",
    ),
    "exact_row_match_rate": dict(
        family="privacy",
        label="Exact row-match rate",
        direction=LOWER,
        range="[0,1]",
        definition="Fraction of synthetic rows identical to a real TRAINING row (floats rounded to 6 decimals).",
        samples="synthetic vs real train",
        reference="fraction of real HELD-OUT rows identical to a training row (natural duplicates)",
    ),
    # ---- utility
    "tstr_score": dict(
        family="utility",
        label="TSTR accuracy",
        direction=HIGHER,
        range="[0,1]",
        definition="Accuracy on held-out real data of a classifier trained on synthetic data "
        "(same classifier, hyper-parameters and encoding as TRTR).",
        samples="train: synthetic; test: held-out real",
        reference="TRTR accuracy (train: real train)",
    ),
    "tstr_f1_macro": dict(
        family="utility",
        label="TSTR macro-F1",
        direction=HIGHER,
        range="[0,1]",
        definition="Macro-averaged F1 of the TSTR classifier on held-out real data.",
        samples="train: synthetic; test: held-out real",
        reference="TRTR macro-F1",
    ),
    "tstr_roc_auc": dict(
        family="utility",
        label="TSTR ROC-AUC",
        direction=HIGHER,
        range="[0,1]",
        definition="ROC-AUC of the TSTR classifier on held-out real data (undefined if the "
        "held-out set lacks a class).",
        samples="train: synthetic; test: held-out real",
        reference="TRTR ROC-AUC",
    ),
    "tstr_drop": dict(
        family="utility",
        label="TRTR - TSTR accuracy",
        direction=LOWER,
        range="[-1,1]",
        definition="Accuracy lost by training on synthetic instead of real data.",
        samples="both evaluated on the same held-out real data",
        reference=None,
    ),
    "tstr_rmse": dict(
        family="utility",
        label="TSTR RMSE",
        direction=LOWER,
        range=">=0",
        definition="RMSE (original units) of a regressor trained on synthetic data, on held-out real data.",
        samples="train: synthetic; test: held-out real",
        reference="TRTR RMSE",
    ),
    "tstr_mae": dict(
        family="utility",
        label="TSTR MAE",
        direction=LOWER,
        range=">=0",
        definition="MAE (original units) of a regressor trained on synthetic data, on held-out real data.",
        samples="train: synthetic; test: held-out real",
        reference="TRTR MAE",
    ),
    "tstr_r2": dict(
        family="utility",
        label="TSTR R^2",
        direction=HIGHER,
        range="<=1",
        definition="Coefficient of determination of a regressor trained on synthetic data, on held-out real data.",
        samples="train: synthetic; test: held-out real",
        reference="TRTR R^2",
    ),
    # ---- fairness
    "demographic_parity_diff": dict(
        family="fairness",
        label="Demographic-parity gap",
        direction=LOWER,
        range="[0,1]",
        definition="max - min over sensitive groups of the rate of positive predictions "
        "(one-vs-rest for the positive label); groups below the size threshold "
        "are excluded.",
        samples="predictions of the TSTR classifier on held-out real data",
        reference="same gap for the TRTR classifier (the 'original' gap)",
    ),
    "equal_opportunity_diff": dict(
        family="fairness",
        label="Equal-opportunity gap",
        direction=LOWER,
        range="[0,1]",
        definition="max - min over groups of the true-positive rate.",
        samples="TSTR classifier on held-out real data",
        reference="TRTR classifier",
    ),
    "equalized_odds_diff": dict(
        family="fairness",
        label="Equalized-odds gap",
        direction=LOWER,
        range="[0,1]",
        definition="max(TPR gap, FPR gap) over groups.",
        samples="TSTR classifier on held-out real data",
        reference="TRTR classifier",
    ),
    "average_odds_diff": dict(
        family="fairness",
        label="Average-odds difference |AOD|",
        direction=LOWER,
        range="[0,1]",
        definition="|0.5*((FPR_g - FPR_ref) + (TPR_g - TPR_ref))| for the worst non-reference "
        "group (AIF360 convention; signed values in fairness.signed).",
        samples="TSTR classifier on held-out real data",
        reference="TRTR classifier",
    ),
    "disparate_impact_ratio": dict(
        family="fairness",
        label="Disparate-impact ratio",
        direction=NEAR,
        range="[0,1]",
        definition="min / max selection rate over eligible groups (1 = parity; the 'four-fifths rule' flags < 0.8).",
        samples="TSTR classifier on held-out real data",
        reference="TRTR classifier",
        target="1",
    ),
    "equalized_odds_ratio": dict(
        family="fairness",
        label="Equalized-odds ratio",
        direction=NEAR,
        range="[0,1]",
        definition="min(TPR ratio, FPR ratio), each min/max over eligible groups (fairlearn equalized_odds_ratio).",
        samples="TSTR classifier on held-out real data",
        reference="TRTR classifier",
        target="1",
    ),
    "ftu": dict(
        family="fairness",
        label="FTU (counterfactual flip)",
        direction=LOWER,
        range="[0,1]",
        definition="mean over held-out rows of the change in predicted positive probability when only the "
        "sensitive input is switched between groups (DECAF's FTU). Only defined when the model sees "
        "the sensitive attribute (utility_includes_sensitive=True).",
        samples="TSTR classifier on held-out real data",
        reference="TRTR classifier",
    ),
    "label_parity_diff": dict(
        family="fairness",
        label="Label parity gap (data-level)",
        direction=LOWER,
        range="[0,1]",
        definition="max - min over groups of P(label = positive | group) computed directly on the "
        "table, no classifier (TabFairGAN-style discrimination score, absolute).",
        samples="synthetic table",
        reference="same on the real held-out table",
    ),
    "sensitive_ber": dict(
        family="fairness",
        label="Sensitive-attribute BER (data-level)",
        direction=HIGHER,
        range="[0, 1-1/k]",
        definition="balanced error rate of a random forest predicting the sensitive attribute from "
        "all other columns, 3-fold CV within the table (task-agnostic independence, as in "
        "FLIP); 0.5 for two groups = unpredictable.",
        samples="synthetic table",
        reference="same on the real held-out table",
    ),
    "group_mean_gap": dict(
        family="fairness",
        label="Group-mean gap (regression)",
        direction=LOWER,
        range=">=0",
        definition="(max - min of group means of the target) / std of the target, on synthetic data.",
        samples="synthetic data",
        reference="same quantity on the held-out real data",
    ),
    "prediction_mean_gap": dict(
        family="fairness",
        label="Prediction-mean gap (regression)",
        direction=LOWER,
        range=">=0",
        definition="(max - min over sensitive groups of the mean prediction) / std of the real "
        "held-out target, for a regressor trained on synthetic data and applied to "
        "held-out real rows (regression analogue of the demographic-parity gap).",
        samples="train: synthetic; test: held-out real",
        reference="same quantity for the TRTR regressor",
    ),
    "group_mae_gap": dict(
        family="fairness",
        label="Group MAE gap (regression)",
        direction=LOWER,
        range=">=0",
        definition="(max - min over sensitive groups of the mean absolute error) / std of the real "
        "held-out target, TSTR regressor on held-out real rows (error-rate parity).",
        samples="train: synthetic; test: held-out real",
        reference="same quantity for the TRTR regressor",
    ),
    # ---- privacy
    "mia_auc": dict(
        family="privacy",
        label="MIA AUC",
        direction=NEAR,
        range="[0,1]",
        definition="AUC of a distance-to-closest-synthetic-record membership attack. Members = real rows "
        "the generator was fit on; non-members = held-out real rows. 0.5 = chance.",
        samples="members (train) vs non-members (held-out), scored against the synthetic set",
        reference=None,
        target="0.5 (chance); a low value is NOT proof of privacy",
    ),
    "mia_advantage": dict(
        family="privacy",
        label="MIA advantage",
        direction=LOWER,
        range="[0,1]",
        definition="max(0, 2*AUC - 1) of the attack above.",
        samples="as MIA AUC",
        reference=None,
    ),
    "mia_auc_deviation": dict(
        family="privacy",
        label="|MIA AUC - 0.5|",
        direction=LOWER,
        range="[0,0.5]",
        definition="Distance of the attack AUC from chance (two-sided).",
        samples="as MIA AUC",
        reference=None,
    ),
    "mia_auc_group_gap": dict(
        family="privacy",
        label="MIA AUC gap between groups",
        direction=LOWER,
        range="[0,1]",
        definition="max - min over sensitive groups of the membership-attack AUC computed within "
        "each group (members of g vs non-members of g); per-group AUCs and CIs in "
        "privacy.empirical.membership_inference_by_group.",
        samples="members vs non-members, by group",
        reference=None,
        target="0 (equal privacy risk across groups)",
    ),
    "aia_member_gap": dict(
        family="privacy",
        label="Attribute-inference member gap",
        direction=LOWER,
        range="[-1,1]",
        definition="Accuracy (attacker trained on SYNTHETIC data predicting the sensitive attribute) "
        "on members minus on non-members.",
        samples="members vs non-members",
        reference=None,
    ),
    "dcr_ratio_vs_holdout": dict(
        family="privacy",
        label="DCR ratio (synthetic / held-out)",
        direction=HIGHER,
        range=">=0",
        definition="Median distance synthetic->train divided by median distance "
        "held-out real->train. Values < 1: synthetic rows sit closer to training "
        "rows than unseen real rows do.",
        samples="synthetic vs held-out, both to train",
        reference=None,
        target="~1 or above",
    ),
}

FAMILY_ORDER = ["fidelity", "utility", "fairness", "privacy"]

# Metrics that are computed and kept in the JSON results but not shown in the Markdown reports.
REPORT_HIDDEN = frozenset(
    {
        "cramers_v_difference",
        "missingness_pattern_tvd",
        "valid_row_fraction",
        "synthetic_duplicate_rate",
        "average_odds_diff",
        "disparate_impact_ratio",
        "equalized_odds_ratio",
        "ftu",
        "sensitive_ber",
        "dcr_ratio_vs_holdout",
    }
)


def describe(key: str) -> dict:
    """Definition, direction and family of a headline metric key (from :data:`METRICS`)."""
    return dict(METRICS.get(key, {"family": "other", "label": key, "direction": None, "definition": "", "samples": ""}))
