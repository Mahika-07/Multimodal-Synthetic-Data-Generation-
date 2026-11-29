# Technical report: COMPAS recidivism (copula, fairness + privacy)

Generated 2026-11-29 13:11:03 (UTC+0530) by fairprivsynth 0.6.0.

Protocol: **fit_holdout**. rows reserved by fit(holdout_size=...) and never used for fitting

## A. Executive summary

- Real training rows: 4905; held-out real rows: 1443; synthetic rows: 5771; target type: classification.
- Acceptance: **FAIL** (3 pass, 1 fail, 0 not evaluated)
- Mean KS: synthetic 0.0262
- TSTR accuracy: synthetic 0.6542 vs real data 0.6715
- TSTR ROC-AUC: synthetic 0.6891 vs real data 0.7387
- Demographic-parity gap: synthetic 0.2149 vs real data 0.221
- Equalized-odds gap: synthetic 0.1815 vs real data 0.1901
- MIA AUC: synthetic 0.5208

Single-split numbers are noisy on small data; one run does not establish reliable performance.

## B. Dataset profile and inferred schema

| column | role | kind | missing (train) | notes |
|---|---|---|---:|---|
| sex | feature | categorical | 0 | 2 categories |
| age | feature | continuous | 0 | integer-valued, range [18, 96] |
| race | sensitive | categorical | 0 | groups ['African-American', 'other'] |
| juv_fel_count | feature | continuous | 0 | integer-valued, range [0, 20] |
| decile_score | feature | continuous | 0 | integer-valued, range [1, 10] |
| juv_misd_count | feature | continuous | 0 | integer-valued, range [0, 13] |
| juv_other_count | feature | continuous | 0 | integer-valued, range [0, 9] |
| priors_count | feature | continuous | 0 | integer-valued, range [0, 38] |
| days_b_screening_arrest | feature | continuous | 0.042 | integer-valued, range [-414, 1057], missing-indicator |
| c_days_from_compas | feature | continuous | 0.002854 | integer-valued, range [0, 9485], missing-indicator |
| c_charge_degree | feature | categorical | 0 | 2 categories |
| c_charge_desc | feature | categorical | 0 | 28 categories |
| two_year_recid | label | target (classification) | 0 |  |
| days_in_jail | feature | continuous | 0.042 | integer-valued, range [-1, 749], missing-indicator |

Rows in: 7214, used: 7214. Rows dropped: none. Columns dropped: none. Constant columns: none.

## C. Data splits and preprocessing

- **train**: real rows the generator was fit on (privacy members, TRTR training data)
- **holdout**: real rows never seen by the generator (fidelity reference, TSTR/TRTR test set, MIA non-members)
- **synthetic**: rows sampled from the fitted generator
- split: `{"test_size": 0.2, "random_state": 42, "strategy": "joint", "reason": "joint stratification", "n_train": 5771, "n_test": 1443, "expected_n_test": 1443}`
- Preprocessing (imputer, scalers, category maps, ranges) is fit on the training rows only; held-out rows are only transformed.

## D. Model configuration and reproducibility

- mode `both`, seed 42, size tier `Large`
- generator: factor Gaussian copula, k=24 factors
- training: epochs=150, batch_size=128, lr=0.001, patience=35, val_fraction=0.15
- fairness: {'enabled': True, 'w_adv': 1.0, 'w_mmd': 2.0, 'w_hsic': 1.0, 'strength': 1.0, 'warmup': None, 'legacy_mmd_bandwidth': False, 'ramp_epochs': 50}
- privacy: {'enabled': True, 'target_sigma': 0.16, 'k': None, 'group_calibration': 'none', 'noise_shape': 'adaptive', 'group_sigma_multipliers': None, 'calibration_grid': (1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 8.0)}
- generation: {'sampler': 'auto', 'noise_scale': 0.08, 'label_strategy': 'auto', 'k_neighbors': 10, 'anchor_strategy': 'proportional', 'sensitive_strategy': 'marginal', 'enforce_domain': True, 'restore_missingness': False, 'marginal_calibration': False, 'label_repair': 'proxy', 'label_repair_strength': 0.5}
- training: 98 epochs run, early stop at 97, best validation loss 0.01667
- fairness losses (adversary + MMD + HSIC) in the selected checkpoint: **full** (100% of full strength at epoch 62)
- package 0.6.0; python 3.13.3; torch 2.15.0; device cpu

## E. Training information

- epochs run: 98 (configured: 150)
- selected checkpoint (best validation loss): epoch 62
- best validation loss: 0.0167
- early stopping: stopped at epoch 97; checkpoints eligible from epoch 60
- training time: 12.1253 s
- validation rows: 866 (internal split of the training rows)
- fairness activity in the selected checkpoint: **full**, share 1.0000 of full strength
- fairness weights at the selected epoch: {'adv': 1.0, 'mmd': 2.0, 'hsic': 1.0}; full weights: {'adv': 1.0, 'mmd': 2.0, 'hsic': 1.0}
- fairness loss terms computed during training: 3822

Loss history (sampled epochs):

| epoch | training loss | validation loss |
|---:|---:|---:|
| 1 | 0.0010 | 0.0000 |
| 10 | 0.0007 | 0.0000 |
| 19 | 0.0190 | 0.0000 |
| 28 | 0.0796 | 0.0002 |
| 37 | 0.1828 | 0.0012 |
| 46 | 0.3259 | 0.0027 |
| 55 | 0.5279 | 0.0086 |
| 64 | 0.6961 | 0.0211 |
| 73 | 1.0200 | 0.3016 |
| 82 | 0.7212 | 0.0420 |
| 91 | 0.8138 | 0.0649 |
| 98 | 0.7525 | 0.0560 |

Training warnings:

- none

## F. Real-data utility and fairness

The same utility and fairness metrics computed on REAL data: the TRTR model (same learner, trained on the real training rows, scored on the held-out rows) for model-level metrics, and the real held-out table for data-level fairness. Fidelity and privacy metrics are properties of the synthetic data and have no real-data value.

| metric | real data | what the real-data value is |
|---|---:|---|
| TSTR accuracy | 0.6715 | TRTR accuracy (train: real train) |
| TSTR macro-F1 | 0.6658 | TRTR macro-F1 |
| TSTR ROC-AUC | 0.7387 | TRTR ROC-AUC |
| Demographic-parity gap | 0.221 | same gap for the TRTR classifier (the 'original' gap) |
| Equal-opportunity gap | 0.1901 | TRTR classifier |
| Equalized-odds gap | 0.1901 | TRTR classifier |
| Label parity gap (data-level) | 0.1307 | same on the real held-out table |

## G. Complete synthetic-data metrics

| metric | synthetic | samples compared |
|---|---:|---|
| Mean KS | 0.0262 | synthetic sample vs HELD-OUT real sample (NaNs dropped per column) |
| Max KS | 0.05306 | synthetic vs held-out real |
| Mean TVD | 0.02792 | synthetic vs held-out real |
| Correlation difference | 0.07549 | synthetic vs held-out real |
| Sensitive-attribute consistency | 0.5309 | model fit on real train; scored on synthetic rows |
| TSTR accuracy | 0.6542 | train: synthetic; test: held-out real |
| TSTR macro-F1 | 0.6513 | train: synthetic; test: held-out real |
| TSTR ROC-AUC | 0.6891 | train: synthetic; test: held-out real |
| TRTR - TSTR accuracy | 0.01733 | both evaluated on the same held-out real data |
| Demographic-parity gap | 0.2149 | predictions of the TSTR classifier on held-out real data |
| Equal-opportunity gap | 0.1815 | TSTR classifier on held-out real data |
| Equalized-odds gap | 0.1815 | TSTR classifier on held-out real data |
| Label parity gap (data-level) | 0.0253 | synthetic table |
| Exact row-match rate | 0 | synthetic vs real train |
| MIA AUC | 0.5208 | members (train) vs non-members (held-out), scored against the synthetic set |
| MIA advantage | 0.04167 | as MIA AUC |
| |MIA AUC - 0.5| | 0.02083 | as MIA AUC |
| MIA AUC gap between groups | 0.04316 | members vs non-members, by group |
| Attribute-inference member gap | 0.004255 | members vs non-members |

## H. Fidelity comparison

| Metric | Synthetic | Target | Status |
|---|---:|---|---|
| Mean KS | 0.0262 | <= 0.1 | PASS |
| Max KS | 0.05306 | - | no threshold |
| Mean TVD | 0.02792 | - | no threshold |
| Correlation difference | 0.07549 | - | no threshold |
| Sensitive-attribute consistency | 0.5309 | close to the reference | no threshold |

## I. Utility comparison

| Metric | Real data | Synthetic | Difference | Target | Status |
|---|---:|---:|---:|---|---|
| TSTR accuracy | 0.6715 | 0.6542 | -0.01733 | - | no threshold |
| TSTR macro-F1 | 0.6658 | 0.6513 | -0.01451 | - | no threshold |
| TSTR ROC-AUC | 0.7387 | 0.6891 | -0.04963 | - | no threshold |
| TRTR - TSTR accuracy | N/A | 0.01733 | N/A | <= 0.1 | PASS |

Sensitive attribute used as a model input: **no** (EvaluationConfig.utility_includes_sensitive; same setting for TSTR and TRTR).

Class distribution: {"real_test": {"0": 0.5495495495495496, "1": 0.45045045045045046}, "synthetic": {"0": 0.5191474614451568, "1": 0.48085253855484317}, "real_train": {"0": 0.5492354740061162, "1": 0.4507645259938838}}

## J. Fairness comparison

| Metric | Real data | Synthetic | Difference | Target | Status |
|---|---:|---:|---:|---|---|
| Demographic-parity gap | 0.221 | 0.2149 | -0.006078 | <= 0.2 | FAIL |
| Equal-opportunity gap | 0.1901 | 0.1815 | -0.008577 | - | no threshold |
| Equalized-odds gap | 0.1901 | 0.1815 | -0.008577 | - | no threshold |
| Label parity gap (data-level) | 0.1307 | 0.0253 | -0.1054 | - | no threshold |

- demographic_parity_diff: synthetic gap 0.215 vs original 0.221 -> decreased
- equal_opportunity_diff: synthetic gap 0.181 vs original 0.190 -> decreased
- equalized_odds_diff: synthetic gap 0.181 vs original 0.190 -> decreased

Per-group, classifier trained on synthetic data (scored on held-out real data):

| group | n | positives | selection rate | TPR | FPR | accuracy |
|---|---:|---:|---:|---:|---:|---:|
| African-American | 739 | 380 | 0.5629 | 0.7 | 0.4178 | 0.6428 |
| other | 704 | 270 | 0.348 | 0.5185 | 0.2419 | 0.6662 |

Per-group, classifier trained on real data (scored on held-out real data):

| group | n | positives | selection rate | TPR | FPR | accuracy |
|---|---:|---:|---:|---:|---:|---:|
| African-American | 739 | 380 | 0.5264 | 0.6789 | 0.3649 | 0.6576 |
| other | 704 | 270 | 0.3054 | 0.4889 | 0.1912 | 0.6861 |

A smaller synthetic gap does not by itself mean the data are better: check utility and fidelity alongside it.

## K. Privacy evaluation

| Metric | Synthetic | Target | Status |
|---|---:|---|---|
| Exact row-match rate | 0 | - | no threshold |
| MIA AUC | 0.5208 | <= 0.6 | PASS |
| MIA advantage | 0.04167 | - | no threshold |
| |MIA AUC - 0.5| | 0.02083 | - | no threshold |
| MIA AUC gap between groups | 0.04316 | 0 (equal privacy risk across groups) | no threshold |
| Attribute-inference member gap | 0.004255 | - | no threshold |

Threat model and attack definitions:

- **adversary**: holds the released synthetic table (black box on the generator) and, for the membership attack, candidate real records
- **membership_inference**: score = -(distance of a candidate record to its closest synthetic record) in the encoded feature+label+sensitive space; members = real rows the generator was fit on, non-members = real rows it never saw (held-out fold); equal-size random subsamples; no attack training, so no leakage between attack fitting and evaluation. AUC 0.5 = chance; advantage = max(0, 2*AUC-1). Direction: lower advantage / AUC closer to 0.5 is better.
- **attribute_inference**: random-forest attacker trained ONLY on synthetic rows to predict the sensitive attribute; member_gap = accuracy on members - accuracy on non-members (individual-level leakage signal); advantage_over_baseline is plain statistical inference, not a breach by itself.
- **nearest_neighbour**: distance to closest training record: synthetic vs held-out real; exact matches counted on rounded values.
- **limits**: estimates are noisy on small data (see CIs)

### Privacy-noise trade-off

| target_sigma | mia_auc | mia_auc_group_gap | tstr_score | demographic_parity_diff | equalized_odds_diff | mean_ks | mean_tvd |
|---|---|---|---|---|---|---|---|
| real-data reference | — | — | 0.672 | 0.221 | 0.190 | — | — |
| 0 | 0.541 | 0.044 | 0.656 | 0.216 | 0.198 | 0.019 | 0.015 |
| 0.05 | 0.525 | 0.042 | 0.655 | 0.198 | 0.173 | 0.021 | 0.016 |
| 0.1 | 0.520 | 0.048 | 0.667 | 0.198 | 0.164 | 0.020 | 0.022 |
| **0.16** (fitted model's level) | 0.512 | 0.039 | 0.669 | 0.196 | 0.171 | 0.030 | 0.031 |
| 0.25 | 0.507 | 0.039 | 0.666 | 0.229 | 0.194 | 0.054 | 0.050 |
| 0.5 | 0.499 | 0.037 | 0.680 | 0.252 | 0.222 | 0.135 | 0.110 |
| 1 | 0.515 | 0.042 | 0.631 | 0.240 | 0.209 | 0.246 | 0.191 |

Each level re-noises the fitted model's latent bank (no retraining) and is evaluated on the same held-out rows with the same seed, without bootstrap intervals.

## L. Per-column results

| column | KS (synthetic vs held-out) | TVD (synthetic vs held-out) |
|---|---:|---:|
| age | 0.04198 | |
| juv_fel_count | 0.009186 | |
| decile_score | 0.01428 | |
| juv_misd_count | 0.00484 | |
| juv_other_count | 0.01474 | |
| priors_count | 0.02253 | |
| days_b_screening_arrest | 0.05306 | |
| c_days_from_compas | 0.02793 | |
| days_in_jail | 0.04725 | |
| sex | | 0.02516 |
| c_charge_degree | | 0.02744 |
| c_charge_desc | | 0.05566 |
| race | | 0.0009509 |
| two_year_recid | | 0.0304 |

## M. Acceptance threshold checks

| constraint | metric | value | threshold | margin | status | reason |
|---|---|---:|---:|---:|---|---|
| max_mean_ks | mean_ks | 0.0262 | 0.1 | 0.0738 | **PASS** |  |
| max_tstr_drop | tstr_drop | 0.01733 | 0.1 | 0.08267 | **PASS** |  |
| max_demographic_parity_diff | demographic_parity_diff | 0.2149 | 0.2 | -0.01491 | **FAIL** |  |
| max_mia_auc | mia_auc | 0.5208 | 0.6 | 0.07917 | **PASS** |  |

Overall: **FAIL**. A metric that is unavailable is NOT_EVALUATED, never PASS.

## N. Confidence intervals and variability

- TSTR: accuracy [0.6313, 0.6799]; f1_macro [0.6299, 0.6765]; demographic_parity_diff [0.1648, 0.2671]; equal_opportunity_diff [0.09578, 0.2685]; equalized_odds_diff [0.1521, 0.2697] (percentile bootstrap over 1443 held-out rows, 200 resamples, level 0.95; test-set sampling noise only (generator and classifier are not retrained))
- TRTR: accuracy [0.6493, 0.6916]; f1_macro [0.6453, 0.6851]; demographic_parity_diff [0.1842, 0.2664]; equal_opportunity_diff [0.1249, 0.2698]; equalized_odds_diff [0.1557, 0.2698] (percentile bootstrap over 1443 held-out rows, 200 resamples, level 0.95; test-set sampling noise only (generator and classifier are not retrained))
- mia_auc: [0.4989, 0.5401] (bootstrap over members/non-members, 95%)
- aia_member_gap: [-0.02755, 0.03167] (bootstrap, 95%)
- Variation from retraining the generator is not captured by these intervals: use `evaluate_cv` and repeated seeds.

### Cross-validation summary

Protocol: cross_validation, 5 folds, stratification `None`; one independent model per fold (seed + fold). Full per-fold results: `cv_report.md` / `cv_report.json`.

| metric | mean | std | valid folds | real-data mean | mean difference |
|---|---:|---:|---:|---:|---:|
| Mean KS | 0.0328 | 0.0032 | 5/5 | N/A | N/A |
| Max KS | 0.0601 | 0.0027 | 5/5 | N/A | N/A |
| Mean TVD | 0.0289 | 0.0049 | 5/5 | N/A | N/A |
| Correlation difference | 0.0593 | 0.0069 | 5/5 | N/A | N/A |
| Sensitive-attribute consistency | 0.5433 | 0.0044 | 5/5 | N/A | N/A |
| Exact row-match rate | 0.0000 | 0.0000 | 5/5 | N/A | N/A |
| TSTR accuracy | 0.6485 | 0.0141 | 5/5 | 0.6712 | -0.0227 |
| TSTR macro-F1 | 0.6435 | 0.0128 | 5/5 | 0.6659 | -0.0224 |
| TSTR ROC-AUC | 0.6950 | 0.0082 | 5/5 | 0.7288 | -0.0338 |
| TRTR - TSTR accuracy | 0.0227 | 0.0112 | 5/5 | N/A | N/A |
| Demographic-parity gap | 0.1942 | 0.0227 | 5/5 | 0.2046 | -0.0104 |
| Equal-opportunity gap | 0.1803 | 0.0445 | 5/5 | 0.1693 | 0.0110 |
| Equalized-odds gap | 0.1861 | 0.0414 | 5/5 | 0.1779 | 0.0082 |
| Label parity gap (data-level) | 0.0577 | 0.0263 | 5/5 | 0.1306 | -0.0729 |
| MIA AUC | 0.5074 | 0.0056 | 5/5 | N/A | N/A |
| MIA advantage | 0.0147 | 0.0112 | 5/5 | N/A | N/A |
| |MIA AUC - 0.5| | 0.0074 | 0.0056 | 5/5 | N/A | N/A |
| MIA AUC gap between groups | 0.0154 | 0.0126 | 5/5 | N/A | N/A |
| Attribute-inference member gap | -0.0044 | 0.0233 | 5/5 | N/A | N/A |

Acceptance on fold means: **PASS**.

## O. Final technical conclusion

Against the supplied thresholds the synthetic data are **FAIL**. Relative to the original-data reference the synthetic data are worse on: TSTR accuracy, TSTR macro-F1, TSTR ROC-AUC. At least as good as the reference on: Demographic-parity gap, Equal-opportunity gap, Equalized-odds gap, Label parity gap (data-level). Privacy numbers are attack results. These conclusions hold for this split and seed only.

## P. Figures

**Figure 1. Distribution comparison**

![Distribution comparison](visualizations/distributions.png)

Per column: numeric columns as density histograms on shared bins (synthetic filled, real held-out solid step, real train dashed step); categorical columns as grouped bars of category shares ('(missing)' last, rare categories pooled as '(other)' beyond the panel limit). Panel titles carry the two-sample KS statistic or TVD against the held-out rows, the same values as the per-column table. Columns beyond the panel limit are omitted.

Related metrics: Mean KS = 0.0262; Max KS = 0.0531; Mean TVD = 0.0279.

**Figure 2. Correlation comparison**

![Correlation comparison](visualizations/correlations.png)

Pearson correlation matrices of the non-constant numeric columns for the real held-out and the synthetic rows, and the absolute element-wise difference. The mean of the upper triangle of the difference matrix is the correlation difference metric.

Related metrics: Correlation difference = 0.0755.

**Figure 3. Group fairness comparison**

![Group fairness comparison](visualizations/group_fairness.png)

Per-group selection rate, TPR and FPR of the primary classifier for TRTR and TSTR, both scored on the held-out real rows. Max − min of selection rates is the demographic-parity gap; of TPRs the equal-opportunity gap; max(TPR gap, FPR gap) the equalized-odds gap.

Related metrics: Demographic-parity gap = 0.2149; Equal-opportunity gap = 0.1815; Equalized-odds gap = 0.1815.

**Figure 4. Membership inference ROC**

![Membership inference ROC](visualizations/membership_roc.png)

ROC curves of the distance-to-closest-synthetic-record attack (score = −distance in the encoded feature + label + sensitive space) on equal-size samples of members (training rows) and non-members (held-out rows), overall and within each sensitive group with enough members and non-members; linear and log-log axes. Legend AUCs equal mia_auc and the per-group AUCs of the report.

Related metrics: MIA AUC = 0.5208; MIA AUC gap between groups = 0.0432.

**Figure 5. Privacy-noise trade-off**

![Privacy-noise trade-off](visualizations/noise_tradeoff.png)

The fitted model's latent bank re-noised at each target_sigma without retraining and evaluated on the same held-out rows with the same seed (no bootstrap).

Related metrics: MIA AUC = 0.5208; TSTR accuracy = 0.6542; Demographic-parity gap = 0.2149; Mean KS = 0.0262.

**Figure 6. Trade-off curves**

![Trade-off curves](visualizations/tradeoff_curves.png)

The same noise sweep drawn as trade-off curves: the TSTR score of the downstream model against the membership-attack AUC (left) and against the demographic-parity and equalized-odds gaps (right), one point per noise multiplier (labelled on the first curve; the equalized-odds curve is dashed), joined in order of the multiplier. The circled point is the fitted model's own level. Dotted line (left) and stars (right): the model trained on real data.

Related metrics: TSTR accuracy = 0.6542; MIA AUC = 0.5208; Demographic-parity gap = 0.2149; Equalized-odds gap = 0.1815.


## Generated files

- `synthetic.csv`: the generated synthetic records (one row per record, same columns as the input)
- `model/`: the trained model and everything needed to generate more records later without the original data: `TabularSynthesizer.load(...)`
- `experiment_report.md`: the plain-English report of this run
- `technical_report.md`: the technical report: every number, setting and definition
- `evaluation_report.json`: the same results in machine-readable JSON
- `cv_report.md / cv_report.json`: per-fold cross-validation results
- `visualizations/`: the figures embedded in both reports (`distributions.png`, `correlations.png`, `group_fairness.png`, `membership_roc.png`, `noise_tradeoff.png`, `tradeoff_curves.png`)
