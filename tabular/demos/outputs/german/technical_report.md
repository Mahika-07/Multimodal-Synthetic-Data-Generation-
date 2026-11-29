# Technical report: German credit (copula, fairness + privacy)

Generated 2026-11-29 13:00:31 (UTC+0530) by fairprivsynth 0.6.0.

Protocol: **fit_holdout**. rows reserved by fit(holdout_size=...) and never used for fitting

## A. Executive summary

- Real training rows: 680; held-out real rows: 200; synthetic rows: 1000; target type: classification.
- Acceptance: **PASS** (4 pass, 0 fail, 0 not evaluated)
- Mean KS: synthetic 0.07314
- TSTR accuracy: synthetic 0.72 vs real data 0.755
- TSTR ROC-AUC: synthetic 0.7563 vs real data 0.7808
- Demographic-parity gap: synthetic 0.01029 vs real data 0.09701
- Equalized-odds gap: synthetic 0.03 vs real data 0.1124
- MIA AUC: synthetic 0.5141

Single-split numbers are noisy on small data; one run does not establish reliable performance.

## B. Dataset profile and inferred schema

| column | role | kind | missing (train) | notes |
|---|---|---|---:|---|
| checking_status | feature | categorical | 0 | 4 categories |
| duration | feature | continuous | 0 | integer-valued, range [4, 72] |
| credit_history | feature | categorical | 0 | 5 categories |
| purpose | feature | categorical | 0 | 10 categories |
| credit_amount | feature | continuous | 0 | integer-valued, range [250, 15945] |
| savings | feature | categorical | 0 | 5 categories |
| employment | feature | categorical | 0 | 5 categories |
| installment_rate | feature | continuous | 0 | integer-valued, range [1, 4] |
| personal_status_sex | feature | categorical | 0 | 4 categories |
| other_debtors | feature | categorical | 0 | 3 categories |
| residence_since | feature | continuous | 0 | integer-valued, range [1, 4] |
| property | feature | categorical | 0 | 4 categories |
| age | feature | continuous | 0 | integer-valued, range [19, 75] |
| other_installment_plans | feature | categorical | 0 | 3 categories |
| housing | feature | categorical | 0 | 3 categories |
| existing_credits | feature | continuous | 0 | integer-valued, range [1, 4] |
| job | feature | categorical | 0 | 4 categories |
| num_dependents | feature | continuous | 0 | integer-valued, range [1, 2] |
| telephone | feature | categorical | 0 | 2 categories |
| foreign_worker | feature | categorical | 0 | 2 categories |
| credit | label | target (classification) | 0 |  |
| sex | sensitive | categorical | 0 | groups ['female', 'male'] |

Rows in: 1000, used: 1000. Rows dropped: none. Columns dropped: none. Constant columns: none.

## C. Data splits and preprocessing

- **train**: real rows the generator was fit on (privacy members, TRTR training data)
- **holdout**: real rows never seen by the generator (fidelity reference, TSTR/TRTR test set, MIA non-members)
- **synthetic**: rows sampled from the fitted generator
- split: `{"test_size": 0.2, "random_state": 123, "strategy": "joint", "reason": "joint stratification", "n_train": 800, "n_test": 200, "expected_n_test": 200}`
- Preprocessing (imputer, scalers, category maps, ranges) is fit on the training rows only; held-out rows are only transformed.

## D. Model configuration and reproducibility

- mode `both`, seed 123, size tier `Medium`
- generator: factor Gaussian copula, k=24 factors
- training: epochs=220, batch_size=64, lr=0.001, patience=45, val_fraction=0.15
- fairness: {'enabled': True, 'w_adv': 1.0, 'w_mmd': 2.0, 'w_hsic': 1.0, 'strength': 1.0, 'warmup': None, 'legacy_mmd_bandwidth': False, 'ramp_epochs': 50}
- privacy: {'enabled': True, 'target_sigma': 0.16, 'k': None, 'group_calibration': 'none', 'noise_shape': 'adaptive', 'group_sigma_multipliers': None, 'calibration_grid': (1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 8.0)}
- generation: {'sampler': 'auto', 'noise_scale': 0.08, 'label_strategy': 'auto', 'k_neighbors': 10, 'anchor_strategy': 'proportional', 'sensitive_strategy': 'marginal', 'enforce_domain': True, 'restore_missingness': False, 'marginal_calibration': False, 'label_repair': 'proxy', 'label_repair_strength': 1.0}
- training: 111 epochs run, early stop at 110, best validation loss 0.03184
- fairness losses (adversary + MMD + HSIC) in the selected checkpoint: **full** (100% of full strength at epoch 65)
- package 0.6.0; python 3.13.3; torch 2.15.0; device cpu

## E. Training information

- epochs run: 111 (configured: 220)
- selected checkpoint (best validation loss): epoch 65
- best validation loss: 0.0318
- early stopping: stopped at epoch 110; checkpoints eligible from epoch 60
- training time: 2.9014 s
- validation rows: 120 (internal split of the training rows)
- fairness activity in the selected checkpoint: **full**, share 1.0000 of full strength
- fairness weights at the selected epoch: {'adv': 1.0, 'mmd': 2.0, 'hsic': 1.0}; full weights: {'adv': 1.0, 'mmd': 2.0, 'hsic': 1.0}
- fairness loss terms computed during training: 1221

Loss history (sampled epochs):

| epoch | training loss | validation loss |
|---:|---:|---:|
| 1 | 0.0011 | 0.0001 |
| 12 | 0.0013 | 0.0000 |
| 23 | 0.0291 | 0.0004 |
| 34 | 0.1237 | 0.0141 |
| 45 | 0.3590 | 0.0178 |
| 56 | 0.5732 | 0.0374 |
| 67 | 0.7111 | 0.0337 |
| 78 | 0.9170 | 0.0674 |
| 89 | 0.8674 | 0.0704 |
| 100 | 1.0113 | 0.1228 |
| 111 | 0.9745 | 0.1325 |

Training warnings:

- none

## F. Real-data utility and fairness

The same utility and fairness metrics computed on REAL data: the TRTR model (same learner, trained on the real training rows, scored on the held-out rows) for model-level metrics, and the real held-out table for data-level fairness. Fidelity and privacy metrics are properties of the synthetic data and have no real-data value.

| metric | real data | what the real-data value is |
|---|---:|---|
| TSTR accuracy | 0.755 | TRTR accuracy (train: real train) |
| TSTR macro-F1 | 0.6618 | TRTR macro-F1 |
| TSTR ROC-AUC | 0.7808 | TRTR ROC-AUC |
| Demographic-parity gap | 0.09701 | same gap for the TRTR classifier (the 'original' gap) |
| Equal-opportunity gap | 0.055 | TRTR classifier |
| Equalized-odds gap | 0.1124 | TRTR classifier |
| Label parity gap (data-level) | 0.07948 | same on the real held-out table |

## G. Complete synthetic-data metrics

| metric | synthetic | samples compared |
|---|---:|---|
| Mean KS | 0.07314 | synthetic sample vs HELD-OUT real sample (NaNs dropped per column) |
| Max KS | 0.144 | synthetic vs held-out real |
| Mean TVD | 0.05087 | synthetic vs held-out real |
| Correlation difference | 0.0897 | synthetic vs held-out real |
| Sensitive-attribute consistency | 0.741 | model fit on real train; scored on synthetic rows |
| TSTR accuracy | 0.72 | train: synthetic; test: held-out real |
| TSTR macro-F1 | 0.5781 | train: synthetic; test: held-out real |
| TSTR ROC-AUC | 0.7563 | train: synthetic; test: held-out real |
| TRTR - TSTR accuracy | 0.035 | both evaluated on the same held-out real data |
| Demographic-parity gap | 0.01029 | predictions of the TSTR classifier on held-out real data |
| Equal-opportunity gap | 0.03 | TSTR classifier on held-out real data |
| Equalized-odds gap | 0.03 | TSTR classifier on held-out real data |
| Label parity gap (data-level) | 0.009763 | synthetic table |
| Exact row-match rate | 0 | synthetic vs real train |
| MIA AUC | 0.5141 | members (train) vs non-members (held-out), scored against the synthetic set |
| MIA advantage | 0.0283 | as MIA AUC |
| |MIA AUC - 0.5| | 0.01415 | as MIA AUC |
| MIA AUC gap between groups | 0.0228 | members vs non-members, by group |
| Attribute-inference member gap | -0.01618 | members vs non-members |

## H. Fidelity comparison

| Metric | Synthetic | Target | Status |
|---|---:|---|---|
| Mean KS | 0.07314 | <= 0.1 | PASS |
| Max KS | 0.144 | - | no threshold |
| Mean TVD | 0.05087 | - | no threshold |
| Correlation difference | 0.0897 | - | no threshold |
| Sensitive-attribute consistency | 0.741 | close to the reference | no threshold |

## I. Utility comparison

| Metric | Real data | Synthetic | Difference | Target | Status |
|---|---:|---:|---:|---|---|
| TSTR accuracy | 0.755 | 0.72 | -0.035 | - | no threshold |
| TSTR macro-F1 | 0.6618 | 0.5781 | -0.08372 | - | no threshold |
| TSTR ROC-AUC | 0.7808 | 0.7563 | -0.02452 | - | no threshold |
| TRTR - TSTR accuracy | N/A | 0.035 | N/A | <= 0.1 | PASS |

Sensitive attribute used as a model input: **no** (EvaluationConfig.utility_includes_sensitive; same setting for TSTR and TRTR).

Class distribution: {"real_test": {"bad": 0.3, "good": 0.7}, "synthetic": {"bad": 0.284, "good": 0.716}, "real_train": {"bad": 0.3, "good": 0.7}}

## J. Fairness comparison

| Metric | Real data | Synthetic | Difference | Target | Status |
|---|---:|---:|---:|---|---|
| Demographic-parity gap | 0.09701 | 0.01029 | -0.08672 | <= 0.15 | PASS |
| Equal-opportunity gap | 0.055 | 0.03 | -0.025 | - | no threshold |
| Equalized-odds gap | 0.1124 | 0.03 | -0.08244 | - | no threshold |
| Label parity gap (data-level) | 0.07948 | 0.009763 | -0.06971 | - | no threshold |

- demographic_parity_diff: synthetic gap 0.010 vs original 0.097 -> decreased
- equal_opportunity_diff: synthetic gap 0.030 vs original 0.055 -> decreased
- equalized_odds_diff: synthetic gap 0.030 vs original 0.112 -> decreased

Per-group, classifier trained on synthetic data (scored on held-out real data):

| group | n | positives | selection rate | TPR | FPR | accuracy |
|---|---:|---:|---:|---:|---:|---:|
| female | 62 | 40 | 0.8871 | 0.95 | 0.7727 | 0.6935 |
| male | 138 | 100 | 0.8768 | 0.92 | 0.7632 | 0.7319 |

Per-group, classifier trained on real data (scored on held-out real data):

| group | n | positives | selection rate | TPR | FPR | accuracy |
|---|---:|---:|---:|---:|---:|---:|
| female | 62 | 40 | 0.7581 | 0.875 | 0.5455 | 0.7258 |
| male | 138 | 100 | 0.8551 | 0.93 | 0.6579 | 0.7681 |

A smaller synthetic gap does not by itself mean the data are better: check utility and fidelity alongside it.

## K. Privacy evaluation

| Metric | Synthetic | Target | Status |
|---|---:|---|---|
| Exact row-match rate | 0 | - | no threshold |
| MIA AUC | 0.5141 | <= 0.6 | PASS |
| MIA advantage | 0.0283 | - | no threshold |
| |MIA AUC - 0.5| | 0.01415 | - | no threshold |
| MIA AUC gap between groups | 0.0228 | 0 (equal privacy risk across groups) | no threshold |
| Attribute-inference member gap | -0.01618 | - | no threshold |

Threat model and attack definitions:

- **adversary**: holds the released synthetic table (black box on the generator) and, for the membership attack, candidate real records
- **membership_inference**: score = -(distance of a candidate record to its closest synthetic record) in the encoded feature+label+sensitive space; members = real rows the generator was fit on, non-members = real rows it never saw (held-out fold); equal-size random subsamples; no attack training, so no leakage between attack fitting and evaluation. AUC 0.5 = chance; advantage = max(0, 2*AUC-1). Direction: lower advantage / AUC closer to 0.5 is better.
- **attribute_inference**: random-forest attacker trained ONLY on synthetic rows to predict the sensitive attribute; member_gap = accuracy on members - accuracy on non-members (individual-level leakage signal); advantage_over_baseline is plain statistical inference, not a breach by itself.
- **nearest_neighbour**: distance to closest training record: synthetic vs held-out real; exact matches counted on rounded values.
- **limits**: estimates are noisy on small data (see CIs)

### Privacy-noise trade-off

| target_sigma | mia_auc | mia_auc_group_gap | tstr_score | demographic_parity_diff | equalized_odds_diff | mean_ks | mean_tvd |
|---|---|---|---|---|---|---|---|
| real-data reference | — | — | 0.755 | 0.097 | 0.112 | — | — |
| 0 | 0.621 | 0.043 | 0.720 | 0.028 | 0.045 | 0.062 | 0.059 |
| 0.05 | 0.616 | 0.064 | 0.680 | 0.016 | 0.029 | 0.060 | 0.057 |
| 0.1 | 0.551 | 0.005 | 0.705 | 0.076 | 0.165 | 0.064 | 0.050 |
| **0.16** (fitted model's level) | 0.527 | 0.017 | 0.730 | 0.021 | 0.015 | 0.069 | 0.056 |
| 0.25 | 0.528 | 0.017 | 0.695 | 0.043 | 0.065 | 0.090 | 0.089 |
| 0.5 | 0.499 | 0.001 | 0.775 | 0.009 | 0.050 | 0.196 | 0.219 |
| 1 | 0.492 | 0.042 | 0.680 | 0.089 | 0.175 | 0.315 | 0.368 |

Each level re-noises the fitted model's latent bank (no retraining) and is evaluated on the same held-out rows with the same seed, without bootstrap intervals.

## L. Per-column results

| column | KS (synthetic vs held-out) | TVD (synthetic vs held-out) |
|---|---:|---:|
| duration | 0.091 | |
| credit_amount | 0.097 | |
| installment_rate | 0.144 | |
| residence_since | 0.023 | |
| age | 0.091 | |
| existing_credits | 0.035 | |
| num_dependents | 0.031 | |
| checking_status | | 0.022 |
| credit_history | | 0.046 |
| purpose | | 0.124 |
| savings | | 0.054 |
| employment | | 0.081 |
| personal_status_sex | | 0.004 |
| other_debtors | | 0.079 |
| property | | 0.074 |
| other_installment_plans | | 0.065 |
| housing | | 0.063 |
| job | | 0.063 |
| telephone | | 0.029 |
| foreign_worker | | 0.025 |
| sex | | 0.018 |
| credit | | 0.016 |

## M. Acceptance threshold checks

| constraint | metric | value | threshold | margin | status | reason |
|---|---|---:|---:|---:|---|---|
| max_mean_ks | mean_ks | 0.07314 | 0.1 | 0.02686 | **PASS** |  |
| max_tstr_drop | tstr_drop | 0.035 | 0.1 | 0.065 | **PASS** |  |
| max_demographic_parity_diff | demographic_parity_diff | 0.01029 | 0.15 | 0.1397 | **PASS** |  |
| max_mia_auc | mia_auc | 0.5141 | 0.6 | 0.08585 | **PASS** |  |

Overall: **PASS**. A metric that is unavailable is NOT_EVALUATED, never PASS.

## N. Confidence intervals and variability

- TSTR: accuracy [0.6499, 0.785]; f1_macro [0.5046, 0.6563]; demographic_parity_diff [0.003132, 0.1034]; equal_opportunity_diff [0.002602, 0.1111]; equalized_odds_diff [0.01489, 0.2668] (percentile bootstrap over 200 held-out rows, 200 resamples, level 0.95; test-set sampling noise only (generator and classifier are not retrained))
- TRTR: accuracy [0.6899, 0.82]; f1_macro [0.5812, 0.7298]; demographic_parity_diff [0.008749, 0.2241]; equal_opportunity_diff [0.002759, 0.1744]; equalized_odds_diff [0.02275, 0.3895] (percentile bootstrap over 200 held-out rows, 200 resamples, level 0.95; test-set sampling noise only (generator and classifier are not retrained))
- mia_auc: [0.4599, 0.5696] (bootstrap over members/non-members, 95%)
- aia_member_gap: [-0.06503, 0.04592] (bootstrap, 95%)
- Variation from retraining the generator is not captured by these intervals: use `evaluate_cv` and repeated seeds.

## O. Final technical conclusion

Against the supplied thresholds the synthetic data are **PASS**. Relative to the original-data reference the synthetic data are worse on: TSTR accuracy, TSTR macro-F1, TSTR ROC-AUC. At least as good as the reference on: Demographic-parity gap, Equal-opportunity gap, Equalized-odds gap, Label parity gap (data-level). Privacy numbers are attack results. These conclusions hold for this split and seed only.

## P. Figures

**Figure 1. Distribution comparison**

![Distribution comparison](visualizations/distributions.png)

Per column: numeric columns as density histograms on shared bins (synthetic filled, real held-out solid step, real train dashed step); categorical columns as grouped bars of category shares ('(missing)' last, rare categories pooled as '(other)' beyond the panel limit). Panel titles carry the two-sample KS statistic or TVD against the held-out rows, the same values as the per-column table. Columns beyond the panel limit are omitted.

Related metrics: Mean KS = 0.0731; Max KS = 0.1440; Mean TVD = 0.0509.

**Figure 2. Correlation comparison**

![Correlation comparison](visualizations/correlations.png)

Pearson correlation matrices of the non-constant numeric columns for the real held-out and the synthetic rows, and the absolute element-wise difference. The mean of the upper triangle of the difference matrix is the correlation difference metric.

Related metrics: Correlation difference = 0.0897.

**Figure 3. Group fairness comparison**

![Group fairness comparison](visualizations/group_fairness.png)

Per-group selection rate, TPR and FPR of the primary classifier for TRTR and TSTR, both scored on the held-out real rows. Max − min of selection rates is the demographic-parity gap; of TPRs the equal-opportunity gap; max(TPR gap, FPR gap) the equalized-odds gap.

Related metrics: Demographic-parity gap = 0.0103; Equal-opportunity gap = 0.0300; Equalized-odds gap = 0.0300.

**Figure 4. Membership inference ROC**

![Membership inference ROC](visualizations/membership_roc.png)

ROC curves of the distance-to-closest-synthetic-record attack (score = −distance in the encoded feature + label + sensitive space) on equal-size samples of members (training rows) and non-members (held-out rows), overall and within each sensitive group with enough members and non-members; linear and log-log axes. Legend AUCs equal mia_auc and the per-group AUCs of the report.

Related metrics: MIA AUC = 0.5141; MIA AUC gap between groups = 0.0228.

**Figure 5. Privacy-noise trade-off**

![Privacy-noise trade-off](visualizations/noise_tradeoff.png)

The fitted model's latent bank re-noised at each target_sigma without retraining and evaluated on the same held-out rows with the same seed (no bootstrap).

Related metrics: MIA AUC = 0.5141; TSTR accuracy = 0.7200; Demographic-parity gap = 0.0103; Mean KS = 0.0731.

**Figure 6. Trade-off curves**

![Trade-off curves](visualizations/tradeoff_curves.png)

The same noise sweep drawn as trade-off curves: the TSTR score of the downstream model against the membership-attack AUC (left) and against the demographic-parity and equalized-odds gaps (right), one point per noise multiplier (labelled on the first curve; the equalized-odds curve is dashed), joined in order of the multiplier. The circled point is the fitted model's own level. Dotted line (left) and stars (right): the model trained on real data.

Related metrics: TSTR accuracy = 0.7200; MIA AUC = 0.5141; Demographic-parity gap = 0.0103; Equalized-odds gap = 0.0300.


## Generated files

- `synthetic.csv`: the generated synthetic records (one row per record, same columns as the input)
- `model/`: the trained model and everything needed to generate more records later without the original data: `TabularSynthesizer.load(...)`
- `experiment_report.md`: the plain-English report of this run
- `technical_report.md`: the technical report: every number, setting and definition
- `evaluation_report.json`: the same results in machine-readable JSON
- `visualizations/`: the figures embedded in both reports (`distributions.png`, `correlations.png`, `group_fairness.png`, `membership_roc.png`, `noise_tradeoff.png`, `tradeoff_curves.png`)
