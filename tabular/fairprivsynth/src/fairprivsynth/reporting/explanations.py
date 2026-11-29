"""Central, plain-English documentation of every metric, figure and concept used in the reports.

The technical definition, direction and reference of each metric live in
:data:`fairprivsynth.evaluation.registry.METRICS`. This module adds the plain-English layer used by the
human-readable report: what the metric measures in everyday words, which direction is preferable, what it is compared
with, which tasks it applies to and what it cannot tell you. :func:`explain` merges both layers.

Nothing here contains a threshold: whether a value is "good enough" is decided only by thresholds the user supplies
(``EvaluationConfig.thresholds``) or by comparison with the real-data reference measured in the same run.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..evaluation.registry import HIGHER, LOWER, METRICS, NEAR
from ..report_figures import FIGURE_CAPTIONS as FIGURE_CAPTIONS_EXPLAIN

#: Tasks a metric applies to.
ANY, CLASSIFICATION, REGRESSION = "any task", "classification targets", "regression targets"

#: Plain-English layer of every metric in :data:`~fairprivsynth.evaluation.registry.METRICS`.
#: ``plain``: what it is, for a reader without a statistics background. ``baseline``: what the value is compared
#: with. ``task``: when it is computed. ``limits``: what it cannot tell you.
PLAIN: dict = {
    # ---- fidelity
    "mean_ks": dict(
        plain="How different the numeric columns of the synthetic data are from the same columns in real records "
        "that the generator never saw. For each numeric column it takes the largest gap between the two "
        "cumulative distributions (0 = identical, 1 = completely separate), then averages over the columns.",
        baseline="No fixed reference; compare with a threshold you set or with other runs on the same data.",
        task=ANY,
        limits="Looks at one column at a time, so it says nothing about relationships between columns. Small "
        "held-out sets make it noisy.",
    ),
    "max_ks": dict(
        plain="The KS distance of the single worst-matching numeric column.",
        baseline="No fixed reference; the per-column table shows which column it is.",
        task=ANY,
        limits="One column only; a single unusual column can dominate it.",
    ),
    "mean_tvd": dict(
        plain="How different the category frequencies are between synthetic and unseen real records, averaged over "
        "the category columns (including the label and the sensitive attribute). A value of 0.05 means that, on "
        "average, 5% of the records would have to change category to make the two match.",
        baseline="No fixed reference.",
        task=ANY,
        limits="One column at a time; rare categories carry little weight.",
    ),
    "correlation_difference": dict(
        plain="How well the relationships between numeric columns are kept: the average absolute difference between "
        "the correlation of every pair of numeric columns in the real and in the synthetic data.",
        baseline="No fixed reference.",
        task=ANY,
        limits="Only linear relationships between numeric columns; undefined with fewer than two numeric columns.",
    ),
    "cramers_v_difference": dict(
        plain="The same idea as the correlation difference, for pairs of category columns (Cramér's V measures how "
        "strongly two category columns are associated).",
        baseline="No fixed reference.",
        task=ANY,
        limits="Pairs only; noisy for columns with many rare categories.",
    ),
    "missingness_pattern_tvd": dict(
        plain="Whether values are missing in the same way: it compares how often each combination of missing "
        "columns occurs in the real and the synthetic rows.",
        baseline="No fixed reference; 0 when neither table has missing values.",
        task=ANY,
        limits="Only the pattern of missing values, not the values themselves.",
    ),
    "valid_row_fraction": dict(
        plain="The share of synthetic rows that are valid: every category is one seen in training and every number "
        "is inside the range seen in training (or inside the bounds you declared).",
        baseline="1.0 means every row is valid.",
        task=ANY,
        limits="A valid row can still be unrealistic; this only checks ranges and categories.",
    ),
    "sensitive_consistency": dict(
        plain="Whether the sensitive attribute fits the rest of each synthetic row. A model trained on real records "
        "predicts the sensitive attribute from the other columns; this is its accuracy on the synthetic rows.",
        baseline="The same model's accuracy on unseen real rows; values close to it mean the synthetic rows are as "
        "consistent as real ones.",
        task="data with a sensitive attribute",
        limits="Much lower than the real value means proxies contradict the group; much higher means the group is "
        "easier to guess than in real data.",
    ),
    "synthetic_duplicate_rate": dict(
        plain="The share of synthetic rows that repeat an earlier synthetic row exactly.",
        baseline="How often rows repeat in the real training data.",
        task=ANY,
        limits="Repeats are normal for tables with few, coarse columns.",
    ),
    # ---- utility
    "tstr_score": dict(
        plain="Usefulness for prediction: a model is trained on the synthetic data and tested on real records that "
        "were set aside (Train on Synthetic, Test on Real, TSTR). This is the share of those real records it "
        "predicts correctly.",
        baseline="The same model trained on the real training records (TRTR) and tested on the same set-aside records.",
        task=CLASSIFICATION,
        limits="Depends on the model type used for evaluation; accuracy can look good on imbalanced labels even "
        "when the minority class is predicted poorly (see macro-F1).",
    ),
    "tstr_f1_macro": dict(
        plain="Like TSTR accuracy, but every class counts equally, so poor predictions of a rare class are not "
        "hidden by good predictions of a common one.",
        baseline="TRTR macro-F1.",
        task=CLASSIFICATION,
        limits="Same model dependence as TSTR accuracy.",
    ),
    "tstr_roc_auc": dict(
        plain="How well the model trained on synthetic data ranks real records from most to least likely to be "
        "positive. 0.5 is guessing, 1.0 is a perfect ranking.",
        baseline="TRTR ROC-AUC.",
        task=CLASSIFICATION,
        limits="Undefined when the set-aside records contain only one class.",
    ),
    "tstr_drop": dict(
        plain="Accuracy lost by training on synthetic instead of real data (TRTR accuracy minus TSTR accuracy). "
        "Negative means the synthetic-trained model did better.",
        baseline="0 = no loss.",
        task=CLASSIFICATION,
        limits="Differences smaller than the confidence intervals are not meaningful.",
    ),
    "tstr_rmse": dict(
        plain="Typical prediction error, in the target's own units, of a model trained on synthetic data and tested "
        "on set-aside real records (large errors count more).",
        baseline="TRTR RMSE.",
        task=REGRESSION,
        limits="Depends on the scale of the target.",
    ),
    "tstr_mae": dict(
        plain="Average absolute prediction error, in the target's units, of the synthetic-trained model on real "
        "records.",
        baseline="TRTR MAE.",
        task=REGRESSION,
        limits="Depends on the scale of the target.",
    ),
    "tstr_r2": dict(
        plain="Share of the variation of the target that the synthetic-trained model explains on real records "
        "(1 = perfect, 0 = no better than always predicting the average).",
        baseline="TRTR R².",
        task=REGRESSION,
        limits="Can be negative when the model is worse than predicting the average.",
    ),
    # ---- fairness
    "demographic_parity_diff": dict(
        plain="Difference between groups in how often the model predicts the positive outcome (for example, "
        "approval). 0 means every group receives positive predictions at the same rate.",
        baseline="The same gap for the model trained on real data (the original gap).",
        task=CLASSIFICATION + " with a sensitive attribute",
        limits="Ignores whether predictions are correct; groups can differ for legitimate reasons.",
    ),
    "equal_opportunity_diff": dict(
        plain="Difference between groups in how often truly positive records are recognised as positive (the "
        "true-positive rate). 0 means qualified people in every group are recognised equally often.",
        baseline="The same gap for the real-data model.",
        task=CLASSIFICATION + " with a sensitive attribute",
        limits="Only looks at truly positive records.",
    ),
    "equalized_odds_diff": dict(
        plain="The larger of two gaps between groups: in true-positive rates and in false-positive rates (how often "
        "truly negative records are wrongly predicted positive).",
        baseline="The same gap for the real-data model.",
        task=CLASSIFICATION + " with a sensitive attribute",
        limits="Driven by the worse of the two rates; small groups make it noisy.",
    ),
    "average_odds_diff": dict(
        plain="The average of the false-positive-rate gap and the true-positive-rate gap between the worst group "
        "and the reference group (shown as an absolute value).",
        baseline="The same value for the real-data model.",
        task=CLASSIFICATION + " with a sensitive attribute",
        limits="Gaps in opposite directions can cancel out.",
    ),
    "disparate_impact_ratio": dict(
        plain="The lowest group's positive-prediction rate divided by the highest group's. 1 means equal rates; "
        "lower values mean one group receives positive predictions less often.",
        baseline="The same ratio for the real-data model; 1 is parity.",
        task=CLASSIFICATION + " with a sensitive attribute",
        limits="A ratio, so it is unstable when positive predictions are rare.",
    ),
    "equalized_odds_ratio": dict(
        plain="The ratio version of the equalized-odds gap: the smaller of the true-positive-rate ratio and the "
        "false-positive-rate ratio between groups. 1 means parity.",
        baseline="The same ratio for the real-data model; 1 is parity.",
        task=CLASSIFICATION + " with a sensitive attribute",
        limits="Unstable when one of the rates is close to 0.",
    ),
    "ftu": dict(
        plain="How much the model's prediction changes when only the sensitive attribute of a record is switched "
        "(for example, from one sex to the other) and everything else stays the same.",
        baseline="The same value for the real-data model.",
        task=CLASSIFICATION + " when the sensitive attribute is a model input",
        limits="Only computed when the evaluation model is allowed to see the sensitive attribute "
        "(EvaluationConfig(utility_includes_sensitive=True)); proxies of the attribute are not switched.",
    ),
    "label_parity_diff": dict(
        plain="Difference between groups in how often the positive label appears in the table itself, without any "
        "model.",
        baseline="The same gap in the real set-aside records.",
        task=CLASSIFICATION + " with a sensitive attribute",
        limits="A smaller gap than in real data means the synthetic data differ from reality in this respect, "
        "which may or may not be intended.",
    ),
    "sensitive_ber": dict(
        plain="How hard it is to guess a record's group from its other columns: the balanced error rate of a model "
        "that tries. Higher means harder to guess; 0.5 for two groups means pure guessing.",
        baseline="The same value on the real set-aside records.",
        task="data with a sensitive attribute",
        limits="A model-based estimate; a stronger model might guess better.",
    ),
    "group_mean_gap": dict(
        plain="Difference between groups in the average value of the target in the synthetic table, in units of "
        "the target's spread.",
        baseline="The same gap in the real set-aside records.",
        task=REGRESSION + " with a sensitive attribute",
        limits="Groups can differ for legitimate reasons.",
    ),
    "prediction_mean_gap": dict(
        plain="Difference between groups in the average prediction of a model trained on synthetic data and applied "
        "to real records, in units of the target's spread.",
        baseline="The same gap for the model trained on real data.",
        task=REGRESSION + " with a sensitive attribute",
        limits="Ignores whether predictions are correct.",
    ),
    "group_mae_gap": dict(
        plain="Difference between groups in the average prediction error of the synthetic-trained model, in units "
        "of the target's spread.",
        baseline="The same gap for the model trained on real data.",
        task=REGRESSION + " with a sensitive attribute",
        limits="Small groups make it noisy.",
    ),
    # ---- privacy
    "exact_row_match_rate": dict(
        plain="The share of synthetic rows that are exact copies of a real training record.",
        baseline="How often unseen real records happen to be identical to a training record.",
        task=ANY,
        limits="Near-copies are not counted.",
    ),
    "mia_auc": dict(
        plain="Success of a membership-inference attack: an attacker holding the synthetic data tries to tell "
        "whether a real record was used to train the generator, guessing 'yes' when the record has a very close "
        "synthetic look-alike. 0.5 is the same as random guessing; higher values mean the attack separates "
        "training records from unseen records more successfully.",
        baseline="0.5 (random guessing).",
        task=ANY,
        limits="One attack on one split and seed.",
    ),
    "mia_advantage": dict(
        plain="The membership attack's success above random guessing, on a 0 to 1 scale: 2 × AUC − 1, with values "
        "below 0 shown as 0.",
        baseline="0 = no advantage over guessing.",
        task=ANY,
        limits="As MIA AUC.",
    ),
    "mia_auc_deviation": dict(
        plain="How far the attack AUC is from 0.5 in either direction. An AUC well below 0.5 is also unusual: it "
        "means unseen records look more like the synthetic data than training records do.",
        baseline="0 = exactly at chance.",
        task=ANY,
        limits="As MIA AUC.",
    ),
    "mia_auc_group_gap": dict(
        plain="Whether some groups are more exposed than others: the same membership attack is run within each "
        "group, and this is the difference between the highest and the lowest group result.",
        baseline="0 = equal exposure across groups.",
        task="data with a sensitive attribute",
        limits="Group results on small groups are noisy; see their confidence intervals.",
    ),
    "aia_member_gap": dict(
        plain="An attacker trains a model on the synthetic data to guess the sensitive attribute of real people. "
        "This is how much better the guess is for people who were in the training data than for people who were "
        "not. A clearly positive gap suggests that the synthetic data reveal something about specific "
        "individuals.",
        baseline="0 = no difference between training and unseen records.",
        task="data with a sensitive attribute",
        limits="Noisy on small data (see the confidence interval).",
    ),
    "dcr_ratio_vs_holdout": dict(
        plain="Distance to closest record: how close synthetic rows sit to their nearest real training record, "
        "compared with how close unseen real records sit to their nearest training record (median distances). "
        "Below 1 means synthetic rows are closer to training records than new real records would be.",
        baseline="1 = synthetic rows are as far from training records as unseen real records are.",
        task=ANY,
        limits="Unreliable when the data contain many duplicate rows.",
    ),
}

#: Diagnostics reported in the privacy section that are not headline metrics.
DIAGNOSTICS: dict = {
    "aia_advantage_over_baseline": dict(
        label="Attribute-inference advantage over baseline",
        plain="How much better the attribute-inference attacker guesses the sensitive attribute of unseen real "
        "records than always guessing the most common group. This is ordinary statistical inference from the "
        "data, not a sign that particular individuals leak.",
    ),
    "latent_noise_audit": dict(
        label="Latent-noise audit",
        plain="A check carried over from the original research implementation: a classifier tries to tell each "
        "training record's internal code from its own noised copy. It describes the noise, and it is not a "
        "membership attack.",
    ),
}

#: Plain-English explanations of recurring concepts.
CONCEPTS: dict = {
    "tstr": "TSTR (Train on Synthetic, Test on Real): a prediction model is trained using the synthetic data and "
    "evaluated on real records that were not used to train the generator.",
    "trtr": "TRTR (Train on Real, Test on Real): the same type of model trained on the real training records and "
    "evaluated on the same real records. It is the reference for what the real data allow.",
    "holdout": "Held-out records are real records set aside before training. The generator never sees them, so they "
    "show how the synthetic data compare with new, unseen real data.",
    "confidence_interval": "Confidence intervals provide a range of values that helps show how much an evaluation "
    "result may vary because of the limited number of records being tested.",
    "bootstrap": "Bootstrap: the evaluation records are resampled many times with replacement and the metric is "
    "recomputed each time; the interval covers the middle share of those results.",
    "sensitive_attribute": "The sensitive attribute is the column describing the groups that fairness is measured "
    "across (for example sex or race).",
    "target": "The target (label) is the column a downstream model would predict.",
    "fairness_activity": "Fairness losses are extra training penalties that discourage the generator from encoding "
    "the sensitive attribute. They can be switched on in the configuration and still have little effect if the "
    "model that training keeps was saved before they reached full strength.",
    "latent_noise": "The adaptive latent noise adds random noise to the internal codes the generator uses to create "
    "new rows, with more noise for records that are easier to single out.",
    "empirical_privacy": "These are empirical privacy evaluations: they report how specific attacks performed on "
    "this dataset, split and seed.",
    "fairness_tradeoff": "A smaller synthetic fairness gap does not automatically mean that the generated data is "
    "better. Utility, fidelity and other fairness measures must also be considered.",
    "fidelity_scope": "Each similarity metric looks at a different aspect of the data (single columns, pairs of "
    "columns, missing values, validity); no single metric establishes overall data quality.",
}

#: Explanations of the report figures, for beginners (``plain``) and for technical readers (``technical``).
FIGURES: dict = {
    "distributions": dict(
        title="Distribution comparison",
        plain="This graph compares the distribution of each column in the original and synthetic datasets. For "
        "numerical columns, it shows whether values follow similar patterns. For categorical columns, it compares "
        "how frequently each category appears. When the synthetic distribution closely follows the held-out real "
        "distribution, it suggests that the generator has preserved similar statistical patterns. Large "
        "differences indicate that certain features may not have been reproduced as accurately.",
        how_to_read="Each small panel is one column. Orange (filled) shows the synthetic records, the solid blue "
        "outline shows real records set aside for evaluation and the dashed outline shows the real training "
        "records. For number columns the horizontal axis shows the values and the vertical axis how common they "
        "are; for category columns each pair of bars shows the share of one category. The number in each panel "
        "title is that column's KS (numbers) or TVD (categories) distance from the held-out records: smaller "
        "means a closer match.",
        technical="Per column: numeric columns as density histograms on shared bins (synthetic filled, real "
        "held-out solid step, real train dashed step); categorical columns as grouped bars of category shares "
        "('(missing)' last, rare categories pooled as '(other)' beyond the panel limit). Panel titles carry the "
        "two-sample KS statistic or TVD against the held-out rows, the same values as the per-column table. "
        "Columns beyond the panel limit are omitted.",
        metrics=("mean_ks", "max_ks", "mean_tvd"),
    ),
    "correlations": dict(
        title="Correlation comparison",
        plain="This graph compares relationships between numerical features in the real and synthetic datasets. "
        "For example, it helps identify whether two variables that increase together in the original dataset also "
        "maintain a similar relationship in the generated dataset. Larger differences indicate that certain "
        "relationships may not have been preserved.",
        how_to_read="The left and middle squares show, for every pair of number columns, how strongly they move "
        "together in the real held-out records and in the synthetic records (red: rise together, blue: one rises "
        "as the other falls, pale: unrelated). The right square shows the size of the difference between the two; "
        "darker cells mark relationships the synthetic data did not keep.",
        technical="Pearson correlation matrices of the non-constant numeric columns for the real held-out and the "
        "synthetic rows, and the absolute element-wise difference. The mean of the upper triangle of the "
        "difference matrix is the correlation difference metric.",
        metrics=("correlation_difference",),
    ),
    "group_fairness": dict(
        title="Group fairness comparison",
        plain="This graph compares prediction outcomes across sensitive groups for models trained on real data and "
        "synthetic data. It displays selection rates, true-positive rates and false-positive rates for each group. "
        "Differences between groups help identify disparities in model outcomes.",
        how_to_read="There is one panel per rate. The selection rate is how often a group receives the positive "
        "prediction; the true-positive rate is how often truly positive records are recognised; the "
        "false-positive rate is how often truly negative records are wrongly predicted positive. Blue bars come "
        "from the model trained on real data, orange bars from the model trained on synthetic data, both tested "
        "on the same real held-out records. The height difference between groups for one colour is the fairness "
        "gap of that model.",
        technical="Per-group selection rate, TPR and FPR of the primary classifier for TRTR and TSTR, both scored "
        "on the held-out real rows. Max − min of selection rates is the demographic-parity gap; of TPRs the "
        "equal-opportunity gap; max(TPR gap, FPR gap) the equalized-odds gap.",
        metrics=("demographic_parity_diff", "equal_opportunity_diff", "equalized_odds_diff"),
    ),
    "membership_roc": dict(
        title="Membership inference ROC",
        plain="This graph shows how successfully an attacker can distinguish records used during generator "
        "training from records that were not used. A curve close to the diagonal represents performance close to "
        "random guessing. A curve further above the diagonal indicates a more successful attack. The "
        "group-specific curves help identify whether certain groups have greater exposure than others.",
        how_to_read="The horizontal axis (false-positive rate) is the share of unseen records the attacker wrongly "
        "flags as training records; the vertical axis (true-positive rate) is the share of real training records "
        "it correctly flags. Each curve shows all possible trade-offs of the attack. The black curve covers all "
        "records, the coloured curves one group each, and the dashed diagonal is random guessing. The right panel "
        "zooms into the region with few false alarms, where an attacker could single out individual records "
        "with high confidence.",
        technical="ROC curves of the distance-to-closest-synthetic-record attack (score = −distance in the encoded "
        "feature + label + sensitive space) on equal-size samples of members (training rows) and non-members "
        "(held-out rows), overall and within each sensitive group with enough members and non-members; linear "
        "and log-log axes. Legend AUCs equal mia_auc and the per-group AUCs of the report.",
        metrics=("mia_auc", "mia_auc_group_gap"),
    ),
    "noise_tradeoff": dict(
        title="Privacy-noise trade-off",
        plain="This graph shows what happens when more noise is added to the fitted model: how the attack success, "
        "the usefulness of the synthetic data, the fairness gaps and the similarity to real data change.",
        how_to_read="The horizontal axis is the noise level. Each panel shows one quantity; dotted lines show the "
        "model trained on real data and the dash-dotted line marks the noise level of your model.",
        technical="The fitted model's latent bank re-noised at each target_sigma without retraining and evaluated "
        "on the same held-out rows with the same seed (no bootstrap).",
        metrics=("mia_auc", "tstr_score", "demographic_parity_diff", "mean_ks"),
    ),
    "tradeoff_curves": dict(
        title="Trade-off curves",
        plain="This graph shows the same noise levels as the previous one, but as trade-offs: how much usefulness "
        "you give up for more privacy (left) and how usefulness and the fairness gaps move together (right).",
        how_to_read="Each point is one noise level, labelled with its value; the circled point is your model. Higher "
        "points are more useful. Points further left are safer (left panel) or fairer (right panel), so the best "
        "points sit up and to the left. A flat line means more noise costs little usefulness. The dotted line and "
        "the stars show the model trained on real data.",
        technical=FIGURE_CAPTIONS_EXPLAIN["tradeoff_curves"],
        metrics=("tstr_score", "mia_auc", "demographic_parity_diff", "equalized_odds_diff"),
    ),
    "explain_utility": dict(
        title="What the prediction models rely on",
        plain="This graph shows which columns the prediction models use most: one model trained on the synthetic "
        "data and the same kind of model trained on the real data. When both rely on the same columns, the "
        "synthetic data kept the patterns that matter for prediction.",
        how_to_read="Each row is a column. The blue bar is its share of the real-data model's importance, the orange "
        "bar its share for the synthetic-data model. A long blue bar with a short orange one marks a pattern the "
        "synthetic data did not keep; the reverse marks a column the synthetic-data model leans on more than it "
        "should.",
        technical=FIGURE_CAPTIONS_EXPLAIN["explain_utility"],
        metrics=("tstr_score",),
    ),
    "explain_fairness": dict(
        title="Where the group differences come from",
        plain="The left panel shows which columns give away a record's group (for example sex): such columns are "
        "called proxies, and a model can treat groups differently through them even if it never sees the group "
        "itself. The right panel splits the difference between two groups in the model's average prediction into "
        "the part each column contributes.",
        how_to_read="Left: longer bars mean the column reveals the group more; compare the blue (real data) and "
        "orange (synthetic data) bars to see whether the synthetic data weakened a proxy. Right: bars to the right "
        "push the first group's average prediction up compared with the reference group, bars to the left push it "
        "down; the bars of one colour add up to the total in the title.",
        technical=FIGURE_CAPTIONS_EXPLAIN["explain_fairness"],
        metrics=(),
    ),
    "explain_privacy": dict(
        title="Which records sit closest to the synthetic data",
        plain="This graph looks for signs that the synthetic data copied real people. For each real record it checks "
        "whether its nearest synthetic record is closer than its nearest real record, and which kinds of records "
        "this happens to most. Only totals are shown, never individual records.",
        how_to_read="Left: the share of records whose closest neighbour is a synthetic row. If training records show "
        "a clearly higher share than held-out records, the synthetic data sits unusually close to the people it was "
        "trained on. Right: the columns that best explain how close a training record is to the synthetic data; "
        "the R² in the title says how much they explain (near 0 means closeness is not tied to any column).",
        technical=FIGURE_CAPTIONS_EXPLAIN["explain_privacy"],
        metrics=("mia_auc",),
    ),
    "explain_generator": dict(
        title="Relationships learned by the generator",
        plain="This graph looks inside the trained generator. It shows the pairs of columns whose relationship the "
        "generator changed most compared with the real data and, for a model with a limited number of factors, "
        "which columns it links least to the others.",
        how_to_read="Left: for each pair, the blue bar is how strongly the two columns move together in the real data "
        "and the orange bar in the generator. Right: a short bar means the generator draws that column almost "
        "independently of all others, so its relationships with other columns are lost.",
        technical=FIGURE_CAPTIONS_EXPLAIN["explain_generator"],
        metrics=("correlation_difference",),
    ),
}


@dataclass(frozen=True)
class MetricExplanation:
    """Everything known about one metric: technical (registry) and plain-English (this module) layers."""

    key: str
    display_name: str
    family: str
    direction: str | None
    definition: str
    samples: str
    reference: str | None
    target: str | None
    value_range: str | None
    plain: str
    baseline: str
    task: str
    limits: str

    @property
    def preferred(self) -> str:
        """Which values are generally preferable, in words."""
        if self.direction == NEAR:
            t = _target_value(self)
            return (f"Values closer to {t:g} are generally preferable." if t is not None
                    else "Values close to the reference value are generally preferable.")  # fmt: skip
        return {
            LOWER: "Lower values are generally preferable.",
            HIGHER: "Higher values are generally preferable.",
        }.get(self.direction, "No preferred direction.")


def documented_metrics() -> set:
    """Keys of every metric with a plain-English explanation."""
    return set(PLAIN)


def explain(key: str) -> MetricExplanation:
    """Merged explanation of a headline metric key.

    Raises:
        KeyError: For a key that is neither in the registry nor documented here.
    """
    reg, pl = METRICS[key], PLAIN[key]
    return MetricExplanation(
        key=key,
        display_name=reg["label"],
        family=reg["family"],
        direction=reg.get("direction"),
        definition=reg.get("definition", ""),
        samples=reg.get("samples", ""),
        reference=reg.get("reference"),
        target=reg.get("target"),
        value_range=reg.get("range"),
        plain=pl["plain"],
        baseline=pl["baseline"],
        task=pl["task"],
        limits=pl["limits"],
    )


def _target_value(e: MetricExplanation) -> float | None:
    """Numeric target of a 'closer to target' metric (1 for ratios, 0.5 for AUC), when the registry names one."""
    if e.target is None:
        return None
    head = e.target.split()[0].lstrip("~")
    try:
        return float(head)
    except ValueError:
        return None


def compare_with_reference(key: str, value, reference) -> str | None:
    """One sentence comparing a synthetic value with its real-data reference, in the metric's direction.

    Returns ``None`` when either value is missing or the direction is undefined. Uses no thresholds: it only says
    whether the synthetic value is better, worse or equal in the metric's own direction.
    """
    if value is None or reference is None:
        return None
    e = explain(key)
    v, r = float(value), float(reference)
    if abs(v - r) < 1e-12:
        return f"The synthetic-data result equals the real-data reference ({fmt_num(r)})."
    if e.direction == LOWER:
        better = v < r
    elif e.direction == HIGHER:
        better = v > r
    elif e.direction == NEAR and _target_value(e) is not None:
        t = _target_value(e)
        better = abs(v - t) < abs(r - t)
    elif e.direction == NEAR:  # "close to the reference": closeness is the only question
        return f"The synthetic-data result is {fmt_num(v)}, compared with {fmt_num(r)} on real data."
    else:
        return None
    if e.family == "fairness":
        word = "smaller" if better else "larger"
        return (
            f"The synthetic-data result is {fmt_num(v)}, compared with {fmt_num(r)} for the real-data reference: "
            f"the measured disparity is {word} ({'a decrease' if better else 'an increase'} of "
            f"{fmt_num(abs(v - r))})."
        )
    return (
        f"The synthetic-data result is {fmt_num(v)}, compared with {fmt_num(r)} for the real-data reference, "
        f"which is {'better' if better else 'worse'} in this metric's direction by {fmt_num(abs(v - r))}."
    )


def fmt_num(v, nd: int = 3) -> str:
    """Format a number for prose (``N/A`` for missing values; never 0 for a missing value)."""
    if v is None:
        return "N/A"
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    if f != f:
        return "N/A"
    if abs(f) >= 1000:
        return f"{f:,.0f}"
    return f"{f:.{nd}f}"
