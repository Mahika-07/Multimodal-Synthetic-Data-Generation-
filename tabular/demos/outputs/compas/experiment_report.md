# Experiment report: COMPAS recidivism (copula, fairness + privacy)

## A. Experiment overview

| Item | Value |
|---|---|
| Experiment name | COMPAS recidivism (copula, fairness + privacy) |
| Dataset | compas |
| Date and time | 2026-11-29 13:11:03 (UTC+0530) |
| Generation backend | factor Gaussian copula generator (a statistical model) |
| Operating mode | Fairness + privacy |
| Original records | 7,214 |
| Synthetic records generated | 5,771 |
| Records used to train the generator | 4,905 |
| Records used to choose the final model (validation) | 866 |
| Records reserved for evaluation | 1,443 |
| Columns | 14 |
| Execution status | Completed: model trained, 5,771 records generated, evaluation completed |

Your experiment generated 5,771 artificial records using FairPrivSynth and the factor Gaussian copula generator (a statistical model). These records were created to resemble the 7,214 original records and to preserve their statistical properties and usefulness, while attempting to reduce differences in outcomes between the groups of `race` and to reduce the risk of revealing information about individual records. None of the synthetic rows is meant to be a copy of a real record.

## B. Understanding your dataset

| Column | Role | Data type | Missing values | Description |
|---|---|---|---|---|
| `sex` | Feature (categorical) | text | 0 | Categorical; 2 categories |
| `age` | Feature (numerical) | whole numbers | 0 | Numerical; integer-valued, range 18, 96 |
| `race` | Sensitive attribute (groups compared for fairness) | categories | 0 | Categorical; groups African-American, other |
| `juv_fel_count` | Feature (numerical) | whole numbers | 0 | Numerical; integer-valued, range 0, 20 |
| `decile_score` | Feature (numerical) | whole numbers | 0 | Numerical; integer-valued, range 1, 10 |
| `juv_misd_count` | Feature (numerical) | whole numbers | 0 | Numerical; integer-valued, range 0, 13 |
| `juv_other_count` | Feature (numerical) | whole numbers | 0 | Numerical; integer-valued, range 0, 9 |
| `priors_count` | Feature (numerical) | whole numbers | 0 | Numerical; integer-valued, range 0, 38 |
| `days_b_screening_arrest` | Feature (numerical) | decimal numbers | 307 | Numerical; integer-valued, range -414, 1057, has missing values |
| `c_days_from_compas` | Feature (numerical) | decimal numbers | 22 | Numerical; integer-valued, range 0, 9485, has missing values |
| `c_charge_degree` | Feature (categorical) | text | 0 | Categorical; 2 categories |
| `c_charge_desc` | Feature (categorical) | text | 0 | Categorical; 28 categories |
| `two_year_recid` | Target (the column a model would predict) | categories | 0 | Categorical target with values 0, 1 |
| `days_in_jail` | Feature (numerical) | decimal numbers | 307 | Numerical; integer-valued, range -1, 749, has missing values |

Descriptions come from the dataset's metadata when it was provided; otherwise they only restate the column type and the range or categories found in the data.

**Target:** `two_year_recid` is the column a prediction model learns to predict (classification). It is used to measure how useful the synthetic data are for prediction. The positive outcome is `1`.

**Sensitive attribute:** `race` (groups African-American, other). The sensitive attribute is the column describing the groups that fairness is measured across (for example sex or race).

**Dataset dimensions**

- Original dataset: 7,214 rows × 14 columns.
- Rows used: 7,214; rows dropped: none.
- Columns dropped: none.
- Constant columns (the same value in every row, kept as-is): none.
- Missing values: 0.7% of all training cells; 4.2% of training rows have at least one missing value. The generator learns where values tend to be missing.

## C. Understanding the generation process

**How the generator learned**

A statistical model (factor Gaussian copula) learned how the values of each column are distributed and how the columns move together. New rows are drawn with the same patterns. The target column is predicted from the other columns of each new row by a separate gradient-boosting model.
Training ran for 98 rounds (epochs) over the training records. The model from round 62 was kept, because it fitted the validation records best. Training stopped early at round 97 because the model had stopped improving.

**Fairness mechanisms**

Fairness losses are extra training penalties that discourage the generator from encoding the sensitive attribute. They can be switched on in the configuration and still have little effect if the model that training keeps was saved before they reached full strength.

They were configured and **fully active** in the kept model (100% of their configured strength).

**Privacy mechanisms**

The adaptive latent noise adds random noise to the internal codes the generator uses to create new rows, with more noise for records that are easier to single out. It was applied once, after training, with noise level 0.160 (`target_sigma`), based on each record's 10 nearest neighbours.

**How synthetic rows were created**

- Sampling (`jitter`): new rows are drawn from the copula around the codes of training records; labels come from the gradient-boosting model.
- Group and label mix (`proportional`): synthetic rows keep the real proportions of labels and groups.
- Group of each row (`marginal`): each synthetic row's group is drawn at random in the real group proportions.

**Steps applied after generation**

- Label debiasing (`label_repair=proxy`, strength 0.5): some synthetic labels were adjusted so that they depend less on the group and on columns that reveal it.
- Range check: values are kept inside the ranges and categories seen in the training data.

## D. Data quality and similarity

These measures compare the synthetic records with real records that were set aside and never shown to the generator. Each similarity metric looks at a different aspect of the data (single columns, pairs of columns, missing values, validity); no single metric establishes overall data quality.

**Mean KS** (`mean_ks`): **0.0262**

- What it measures: How different the numeric columns of the synthetic data are from the same columns in real records that the generator never saw. For each numeric column it takes the largest gap between the two cumulative distributions (0 = identical, 1 = completely separate), then averages over the columns.
- Direction: Lower values are generally preferable.
- Compared with: No fixed reference; compare with a threshold you set or with other runs on the same data.
- Your threshold: <= 0.1000 → **PASS**.
- Keep in mind: Looks at one column at a time, so it says nothing about relationships between columns. Small held-out sets make it noisy.

**Max KS** (`max_ks`): **0.0531**

- What it measures: The KS distance of the single worst-matching numeric column.
- Direction: Lower values are generally preferable.
- Compared with: No fixed reference; the per-column table shows which column it is.
- Keep in mind: One column only; a single unusual column can dominate it.

**Mean TVD** (`mean_tvd`): **0.0279**

- What it measures: How different the category frequencies are between synthetic and unseen real records, averaged over the category columns (including the label and the sensitive attribute). A value of 0.05 means that, on average, 5% of the records would have to change category to make the two match.
- Direction: Lower values are generally preferable.
- Compared with: No fixed reference.
- Keep in mind: One column at a time; rare categories carry little weight.

**Correlation difference** (`correlation_difference`): **0.0755**

- What it measures: How well the relationships between numeric columns are kept: the average absolute difference between the correlation of every pair of numeric columns in the real and in the synthetic data.
- Direction: Lower values are generally preferable.
- Compared with: No fixed reference.
- Keep in mind: Only linear relationships between numeric columns; undefined with fewer than two numeric columns.

**Sensitive-attribute consistency** (`sensitive_consistency`): **0.5309**

- What it measures: Whether the sensitive attribute fits the rest of each synthetic row. A model trained on real records predicts the sensitive attribute from the other columns; this is its accuracy on the synthetic rows.
- Direction: Values close to the reference value are generally preferable.
- Compared with: The same model's accuracy on unseen real rows; values close to it mean the synthetic rows are as consistent as real ones. The synthetic-data result is 0.531, compared with 0.627 on real data.
- Keep in mind: Much lower than the real value means proxies contradict the group; much higher means the group is easier to guess than in real data.

**Per-column results**

Smaller numbers mean the column was reproduced more closely. KS is used for number columns, TVD for category columns.

| Column | Measure | Value |
|---|---|---|
| `age` | KS | 0.0420 |
| `juv_fel_count` | KS | 0.0092 |
| `decile_score` | KS | 0.0143 |
| `juv_misd_count` | KS | 0.0048 |
| `juv_other_count` | KS | 0.0147 |
| `priors_count` | KS | 0.0225 |
| `days_b_screening_arrest` | KS | 0.0531 |
| `c_days_from_compas` | KS | 0.0279 |
| `days_in_jail` | KS | 0.0472 |
| `sex` | TVD | 0.0252 |
| `c_charge_degree` | TVD | 0.0274 |
| `c_charge_desc` | TVD | 0.0557 |
| `race` | TVD | 0.0010 |
| `two_year_recid` | TVD | 0.0304 |

The least closely reproduced column is `c_charge_desc` (0.0557).

## E. Usefulness of synthetic data

TSTR (Train on Synthetic, Test on Real): a prediction model is trained using the synthetic data and evaluated on real records that were not used to train the generator.

TRTR (Train on Real, Test on Real): the same type of model trained on the real training records and evaluated on the same real records. It is the reference for what the real data allow.

| Measure | Trained on synthetic data | Trained on real data | Your threshold |
|---|---|---|---|
| Accuracy | 0.6542 | 0.6715 | no threshold |
| Macro-F1 | 0.6513 | 0.6658 | no threshold |
| ROC-AUC | 0.6891 | 0.7387 | no threshold |
| Accuracy lost (TRTR minus TSTR) | 0.0173 | — | <= 0.1000 → **PASS** |

**TSTR accuracy** (`tstr_score`): **0.6542**

- What it measures: Usefulness for prediction: a model is trained on the synthetic data and tested on real records that were set aside (Train on Synthetic, Test on Real, TSTR). This is the share of those real records it predicts correctly.
- Direction: Higher values are generally preferable.
- Compared with: The same model trained on the real training records (TRTR) and tested on the same set-aside records. The synthetic-data result is 0.654, compared with 0.672 for the real-data reference, which is worse in this metric's direction by 0.017.
- Keep in mind: Depends on the model type used for evaluation; accuracy can look good on imbalanced labels even when the minority class is predicted poorly (see macro-F1).

**TSTR macro-F1** (`tstr_f1_macro`): **0.6513**

- What it measures: Like TSTR accuracy, but every class counts equally, so poor predictions of a rare class are not hidden by good predictions of a common one.
- Direction: Higher values are generally preferable.
- Compared with: TRTR macro-F1. The synthetic-data result is 0.651, compared with 0.666 for the real-data reference, which is worse in this metric's direction by 0.015.
- Keep in mind: Same model dependence as TSTR accuracy.

**TSTR ROC-AUC** (`tstr_roc_auc`): **0.6891**

- What it measures: How well the model trained on synthetic data ranks real records from most to least likely to be positive. 0.5 is guessing, 1.0 is a perfect ranking.
- Direction: Higher values are generally preferable.
- Compared with: TRTR ROC-AUC. The synthetic-data result is 0.689, compared with 0.739 for the real-data reference, which is worse in this metric's direction by 0.050.
- Keep in mind: Undefined when the set-aside records contain only one class.

**TRTR - TSTR accuracy** (`tstr_drop`): **0.0173**

- What it measures: Accuracy lost by training on synthetic instead of real data (TRTR accuracy minus TSTR accuracy). Negative means the synthetic-trained model did better.
- Direction: Lower values are generally preferable.
- Compared with: 0 = no loss.
- Keep in mind: Differences smaller than the confidence intervals are not meaningful.

**In short:** Close to the real-data reference. TSTR accuracy: synthetic-trained model 0.654, real-trained model 0.672. The real-data value lies inside the synthetic result's confidence interval.

The sensitive attribute was not given to these prediction models as an input (same for both models).

## F. Fairness evaluation

Fairness is measured in two ways. **Model-level** measures train a prediction model on the synthetic data, apply it to the real held-out records and compare its results between groups; the reference is the same model trained on real data. **Data-level** measures look at the synthetic table directly; the reference is the real held-out table. Different measures capture different kinds of disparity, so they can move in different directions.

| Measure | Synthetic | Real-data reference | Disparity | Your threshold |
|---|---|---|---|---|
| Demographic-parity gap | 0.2149 | 0.2210 | decreased | <= 0.2000 → **FAIL** |
| Equal-opportunity gap | 0.1815 | 0.1901 | decreased | no threshold |
| Equalized-odds gap | 0.1815 | 0.1901 | decreased | no threshold |
| Label parity gap (data-level) | 0.0253 | 0.1307 | decreased | no threshold |

**Demographic-parity gap** (`demographic_parity_diff`): **0.2149**

- What it measures: Difference between groups in how often the model predicts the positive outcome (for example, approval). 0 means every group receives positive predictions at the same rate.
- Direction: Lower values are generally preferable.
- Compared with: The same gap for the model trained on real data (the original gap). The synthetic-data result is 0.215, compared with 0.221 for the real-data reference: the measured disparity is smaller (a decrease of 0.006).
- Keep in mind: Ignores whether predictions are correct; groups can differ for legitimate reasons.

**Equal-opportunity gap** (`equal_opportunity_diff`): **0.1815**

- What it measures: Difference between groups in how often truly positive records are recognised as positive (the true-positive rate). 0 means qualified people in every group are recognised equally often.
- Direction: Lower values are generally preferable.
- Compared with: The same gap for the real-data model. The synthetic-data result is 0.181, compared with 0.190 for the real-data reference: the measured disparity is smaller (a decrease of 0.009).
- Keep in mind: Only looks at truly positive records.

**Equalized-odds gap** (`equalized_odds_diff`): **0.1815**

- What it measures: The larger of two gaps between groups: in true-positive rates and in false-positive rates (how often truly negative records are wrongly predicted positive).
- Direction: Lower values are generally preferable.
- Compared with: The same gap for the real-data model. The synthetic-data result is 0.181, compared with 0.190 for the real-data reference: the measured disparity is smaller (a decrease of 0.009).
- Keep in mind: Driven by the worse of the two rates; small groups make it noisy.

**Label parity gap (data-level)** (`label_parity_diff`): **0.0253**

- What it measures: Difference between groups in how often the positive label appears in the table itself, without any model.
- Direction: Lower values are generally preferable.
- Compared with: The same gap in the real set-aside records. The synthetic-data result is 0.025, compared with 0.131 for the real-data reference: the measured disparity is smaller (a decrease of 0.105).
- Keep in mind: A smaller gap than in real data means the synthetic data differ from reality in this respect, which may or may not be intended.

**Results per group, model trained on synthetic data** (tested on the real held-out records)

| Group | Records | Truly positive | Selection rate | True-positive rate | False-positive rate | Accuracy |
|---|---|---|---|---|---|---|
| African-American | 739 | 380 | 0.563 | 0.700 | 0.418 | 0.643 |
| other | 704 | 270 | 0.348 | 0.519 | 0.242 | 0.666 |

**Results per group, model trained on real data** (tested on the real held-out records)

| Group | Records | Truly positive | Selection rate | True-positive rate | False-positive rate | Accuracy |
|---|---|---|---|---|---|---|
| African-American | 739 | 380 | 0.526 | 0.679 | 0.365 | 0.658 |
| other | 704 | 270 | 0.305 | 0.489 | 0.191 | 0.686 |

*Selection rate* is how often a group receives the positive prediction. The *true-positive rate* is how often truly positive records are recognised, and the *false-positive rate* how often truly negative records are wrongly predicted positive. *Truly positive* counts the records whose real label is positive.

**In short:** Does not meet your fairness thresholds. Failed threshold(s): Demographic-parity gap.

A smaller synthetic fairness gap does not automatically mean that the generated data is better. Utility, fidelity and other fairness measures must also be considered.

## G. Privacy evaluation

Privacy is assessed by attacking the synthetic data. Members are the real records used to train the generator; non-members are the real held-out records it never saw.

### Membership inference attack

Membership inference tests whether an attacker can determine whether a particular record was included in the original dataset used to train the generator. An AUC of 0.5 represents random guessing. Higher values indicate that the attack can distinguish training records from unseen records more successfully. A value closer to 0.5 generally indicates less attack success in this evaluation.

**MIA AUC** (`mia_auc`): **0.5208**

- What it measures: Success of a membership-inference attack: an attacker holding the synthetic data tries to tell whether a real record was used to train the generator, guessing 'yes' when the record has a very close synthetic look-alike. 0.5 is the same as random guessing; higher values mean the attack separates training records from unseen records more successfully.
- Direction: Values closer to 0.5 are generally preferable.
- Compared with: 0.5 (random guessing).
- Based on 1443 members and 1443 non-members; 95% interval 0.499 to 0.540, which includes 0.5: the attack is not distinguishable from guessing here.
- Your threshold: <= 0.6000 → **PASS**.
- Keep in mind: One attack on one split and seed.

**MIA advantage** (`mia_advantage`): **0.0417**

- What it measures: The membership attack's success above random guessing, on a 0 to 1 scale: 2 × AUC − 1, with values below 0 shown as 0.
- Direction: Lower values are generally preferable.
- Compared with: 0 = no advantage over guessing.
- Calculated as max(0, 2 × 0.521 − 1) = 0.042.
- Keep in mind: As MIA AUC.

**|MIA AUC - 0.5|** (`mia_auc_deviation`): **0.0208**

- What it measures: How far the attack AUC is from 0.5 in either direction. An AUC well below 0.5 is also unusual: it means unseen records look more like the synthetic data than training records do.
- Direction: Lower values are generally preferable.
- Compared with: 0 = exactly at chance.
- Keep in mind: As MIA AUC.

**MIA AUC gap between groups** (`mia_auc_group_gap`): **0.0432**

- What it measures: Whether some groups are more exposed than others: the same membership attack is run within each group, and this is the difference between the highest and the lowest group result.
- Direction: Lower values are generally preferable.
- Compared with: 0 = equal exposure across groups.
- Per group: African-American AUC 0.530; other AUC 0.487. Most exposed group: African-American.
- Keep in mind: Group results on small groups are noisy; see their confidence intervals.

### Attribute inference

This evaluation examines whether an attacker can infer a sensitive attribute using the released synthetic dataset. The member gap compares attack performance on records that were used to train the generator against records that were not used. A larger positive gap means the attacker does noticeably better on the people whose records trained the generator, which points to information about specific individuals leaking into the synthetic data.

**Attribute-inference member gap** (`aia_member_gap`): **0.0043**

- What it measures: An attacker trains a model on the synthetic data to guess the sensitive attribute of real people. This is how much better the guess is for people who were in the training data than for people who were not. A clearly positive gap suggests that the synthetic data reveal something about specific individuals.
- Direction: Lower values are generally preferable.
- Compared with: 0 = no difference between training and unseen records.
- Accuracy on members 0.564, on non-members 0.559; 95% interval -0.028 to 0.032.
- Keep in mind: Noisy on small data (see the confidence interval).

**Attribute-inference advantage over baseline**: **0.0471** (always guessing the most common group would be right 0.512 of the time). How much better the attribute-inference attacker guesses the sensitive attribute of unseen real records than always guessing the most common group. This is ordinary statistical inference from the data, not a sign that particular individuals leak.

### Exact copies

This metric checks whether any synthetic record is an exact copy of a real training record.

**Exact row-match rate** (`exact_row_match_rate`): **0.0000**

- What it measures: The share of synthetic rows that are exact copies of a real training record.
- Direction: Lower values are generally preferable.
- Compared with: How often unseen real records happen to be identical to a training record.
- Keep in mind: Near-copies are not counted.

**In short:** Attack not distinguishable from random guessing. Membership-attack AUC 0.521 (95% interval 0.499 to 0.540); 0.5 is random guessing. This holds for this attack on this split only.

## H. Understanding the visualizations

Every figure below was generated from this experiment's data. Figures that need data this run does not have are left out rather than drawn empty.

### 1. Distribution comparison

![Distribution comparison](visualizations/distributions.png)

This graph compares the distribution of each column in the original and synthetic datasets. For numerical columns, it shows whether values follow similar patterns. For categorical columns, it compares how frequently each category appears. When the synthetic distribution closely follows the held-out real distribution, it suggests that the generator has preserved similar statistical patterns. Large differences indicate that certain features may not have been reproduced as accurately.

**How to read it:** Each small panel is one column. Orange (filled) shows the synthetic records, the solid blue outline shows real records set aside for evaluation and the dashed outline shows the real training records. For number columns the horizontal axis shows the values and the vertical axis how common they are; for category columns each pair of bars shows the share of one category. The number in each panel title is that column's KS (numbers) or TVD (categories) distance from the held-out records: smaller means a closer match.

**In this experiment:** `race` matches most closely (0.0010) and `c_charge_desc` least closely (0.0557).

### 2. Correlation comparison

![Correlation comparison](visualizations/correlations.png)

This graph compares relationships between numerical features in the real and synthetic datasets. For example, it helps identify whether two variables that increase together in the original dataset also maintain a similar relationship in the generated dataset. Larger differences indicate that certain relationships may not have been preserved.

**How to read it:** The left and middle squares show, for every pair of number columns, how strongly they move together in the real held-out records and in the synthetic records (red: rise together, blue: one rises as the other falls, pale: unrelated). The right square shows the size of the difference between the two; darker cells mark relationships the synthetic data did not keep.

**In this experiment:** The average difference between the real and synthetic correlations is 0.075; the largest for a single pair is 0.303.

### 3. Group fairness comparison

![Group fairness comparison](visualizations/group_fairness.png)

This graph compares prediction outcomes across sensitive groups for models trained on real data and synthetic data. It displays selection rates, true-positive rates and false-positive rates for each group. Differences between groups help identify disparities in model outcomes.

**How to read it:** There is one panel per rate. The selection rate is how often a group receives the positive prediction; the true-positive rate is how often truly positive records are recognised; the false-positive rate is how often truly negative records are wrongly predicted positive. Blue bars come from the model trained on real data, orange bars from the model trained on synthetic data, both tested on the same real held-out records. The height difference between groups for one colour is the fairness gap of that model.

**In this experiment:** The gap in selection rates between groups is 0.215 for the synthetic-trained model and 0.221 for the real-trained model.

### 4. Membership inference ROC

![Membership inference ROC](visualizations/membership_roc.png)

This graph shows how successfully an attacker can distinguish records used during generator training from records that were not used. A curve close to the diagonal represents performance close to random guessing. A curve further above the diagonal indicates a more successful attack. The group-specific curves help identify whether certain groups have greater exposure than others.

**How to read it:** The horizontal axis (false-positive rate) is the share of unseen records the attacker wrongly flags as training records; the vertical axis (true-positive rate) is the share of real training records it correctly flags. Each curve shows all possible trade-offs of the attack. The black curve covers all records, the coloured curves one group each, and the dashed diagonal is random guessing. The right panel zooms into the region with few false alarms, where an attacker could single out individual records with high confidence.

**In this experiment:** The overall curve has an AUC of 0.521 and the group AUCs differ by 0.043.

### 5. Privacy-noise trade-off

![Privacy-noise trade-off](visualizations/noise_tradeoff.png)

This graph shows what happens when more noise is added to the fitted model: how the attack success, the usefulness of the synthetic data, the fairness gaps and the similarity to real data change.

**How to read it:** The horizontal axis is the noise level. Each panel shows one quantity; dotted lines show the model trained on real data and the dash-dotted line marks the noise level of your model.

**In this experiment:** From noise level 0.00 to 1.00, the attack AUC goes from 0.541 to 0.515 and the TSTR score from 0.656 to 0.631.

### 6. Trade-off curves

![Trade-off curves](visualizations/tradeoff_curves.png)

This graph shows the same noise levels as the previous one, but as trade-offs: how much usefulness you give up for more privacy (left) and how usefulness and the fairness gaps move together (right).

**How to read it:** Each point is one noise level, labelled with its value; the circled point is your model. Higher points are more useful. Points further left are safer (left panel) or fairer (right panel), so the best points sit up and to the left. A flat line means more noise costs little usefulness. The dotted line and the stars show the model trained on real data.

**In this experiment:** Going from the lowest to the highest noise level changes the TSTR score by -0.025, the attack AUC by -0.026 and the demographic-parity gap by +0.024.


## I. Acceptance criteria and overall assessment

- **Synthetic data generation:** succeeded (5,771 records).
- **Evaluation:** completed.
- **Acceptance criteria:** **FAIL**

| Constraint | Metric | Actual value | Required value | Margin | Result | Explanation |
|---|---|---|---|---|---|---|
| max_mean_ks | Mean KS | 0.0262 | <= 0.1000 | 0.0738 | **PASS** | at or below the maximum |
| max_tstr_drop | TRTR - TSTR accuracy | 0.0173 | <= 0.1000 | 0.0827 | **PASS** | at or below the maximum |
| max_demographic_parity_diff | Demographic-parity gap | 0.2149 | <= 0.2000 | -0.0149 | **FAIL** | above the maximum |
| max_mia_auc | MIA AUC | 0.5208 | <= 0.6000 | 0.0792 | **PASS** | at or below the maximum |

The experiment did not pass because Demographic-parity gap (`max_demographic_parity_diff`) failed. A metric that is unavailable is never counted as passed.

The margin is the distance to the required value; a negative margin means the requirement was missed by that amount.

## J. Confidence intervals and variability

Confidence intervals provide a range of values that helps show how much an evaluation result may vary because of the limited number of records being tested.

- Confidence level: 95%.
- Bootstrap resamples: 200. Bootstrap: the evaluation records are resampled many times with replacement and the metric is recomputed each time; the interval covers the middle share of those results.
- Records evaluated: 1443 held-out real records.

| Measure | Range |
|---|---|
| Accuracy (model trained on synthetic data) | 0.631 to 0.680 |
| Macro-F1 (model trained on synthetic data) | 0.630 to 0.676 |
| Demographic-parity gap (model trained on synthetic data) | 0.165 to 0.267 |
| Equal-opportunity gap (model trained on synthetic data) | 0.096 to 0.268 |
| Equalized-odds gap (model trained on synthetic data) | 0.152 to 0.270 |
| Accuracy (model trained on real data) | 0.649 to 0.692 |
| Macro-F1 (model trained on real data) | 0.645 to 0.685 |
| Demographic-parity gap (model trained on real data) | 0.184 to 0.266 |
| Equal-opportunity gap (model trained on real data) | 0.125 to 0.270 |
| Equalized-odds gap (model trained on real data) | 0.156 to 0.270 |
| MIA AUC | 0.499 to 0.540 |
| Attribute-inference member gap | -0.028 to 0.032 |

**Included:** variation from the limited number of evaluation records (resampling the held-out records, or the members and non-members of the attack).

**Not included:** variation from training the generator again, from a different random split, or from a different evaluation model. To see that, repeat the experiment with several seeds or use cross-validation (`run_experiment(..., cv_folds=5)`).

### Results across cross-validation folds

The whole process (training the generator and evaluating it) was repeated 5 times, each time holding out a different part of the data. The spread across these repeats shows how much the results depend on which records were used for training, which the single-run intervals above do not show.

| Measure | Average over folds | Spread (std) | Real-data reference (average) | Folds with a value |
|---|---|---|---|---|
| Mean KS | 0.0328 | 0.0032 | N/A | 5/5 |
| Max KS | 0.0601 | 0.0027 | N/A | 5/5 |
| Mean TVD | 0.0289 | 0.0049 | N/A | 5/5 |
| Correlation difference | 0.0593 | 0.0069 | N/A | 5/5 |
| Sensitive-attribute consistency | 0.5433 | 0.0044 | N/A | 5/5 |
| Exact row-match rate | 0.0000 | 0.0000 | N/A | 5/5 |
| TSTR accuracy | 0.6485 | 0.0141 | 0.6712 | 5/5 |
| TSTR macro-F1 | 0.6435 | 0.0128 | 0.6659 | 5/5 |
| TSTR ROC-AUC | 0.6950 | 0.0082 | 0.7288 | 5/5 |
| TRTR - TSTR accuracy | 0.0227 | 0.0112 | N/A | 5/5 |
| Demographic-parity gap | 0.1942 | 0.0227 | 0.2046 | 5/5 |
| Equal-opportunity gap | 0.1803 | 0.0445 | 0.1693 | 5/5 |
| Equalized-odds gap | 0.1861 | 0.0414 | 0.1779 | 5/5 |
| Label parity gap (data-level) | 0.0577 | 0.0263 | 0.1306 | 5/5 |
| MIA AUC | 0.5074 | 0.0056 | N/A | 5/5 |
| MIA advantage | 0.0147 | 0.0112 | N/A | 5/5 |
| |MIA AUC - 0.5| | 0.0074 | 0.0056 | N/A | 5/5 |
| MIA AUC gap between groups | 0.0154 | 0.0126 | N/A | 5/5 |
| Attribute-inference member gap | -0.0044 | 0.0233 | N/A | 5/5 |

Acceptance judged on the fold averages: **PASS**.

The cross-validation report (`cv_report.md`) has every fold's numbers.

## K. Conclusion and recommendations

Against the configured acceptance thresholds, this synthetic dataset received a **FAIL** result.

| Area | Assessment | Basis |
|---|---|---|
| Similarity | Meets your similarity thresholds | 1 threshold(s) passed. Mean KS 0.026, Mean TVD 0.028. |
| Usefulness | Close to the real-data reference | TSTR accuracy: synthetic-trained model 0.654, real-trained model 0.672. The real-data value lies inside the synthetic result's confidence interval. |
| Fairness | Does not meet your fairness thresholds | Failed threshold(s): Demographic-parity gap. |
| Privacy | Attack not distinguishable from random guessing | Membership-attack AUC 0.521 (95% interval 0.499 to 0.540); 0.5 is random guessing. This holds for this attack on this split only. |

**Main strengths:** similarity: meets your similarity thresholds; usefulness: close to the real-data reference; privacy: attack not distinguishable from random guessing.

**Main weaknesses:** fairness: does not meet your fairness thresholds.

**Recommended next steps:**

1. Compare fairness settings (for example the `vae` and `copula` presets, or label debiasing) and look at which measures moved.
2. Repeat the experiment with several seeds or with cross-validation before relying on these numbers: a single split on a small dataset can change noticeably between runs.

This conclusion is generated from the measured results of this run and applies to this dataset, split and seed.

## L. Generated files

| File | Purpose |
|---|---|
| `synthetic.csv` | the generated synthetic records (one row per record, same columns as the input) |
| `model/` | the trained model and everything needed to generate more records later without the original data: `TabularSynthesizer.load(...)` |
| `experiment_report.md` | the plain-English report of this run |
| `technical_report.md` | the technical report: every number, setting and definition |
| `evaluation_report.json` | the same results in machine-readable JSON |
| `cv_report.md / cv_report.json` | per-fold cross-validation results |
| `visualizations/` | the figures embedded in both reports (`distributions.png`, `correlations.png`, `group_fairness.png`, `membership_roc.png`, `noise_tradeoff.png`, `tradeoff_curves.png`) |

The saved model contains information derived from the training data (for example value ranges, categories and an internal code for every training record). Store and share it as carefully as the original data. Only load model folders from sources you trust.
