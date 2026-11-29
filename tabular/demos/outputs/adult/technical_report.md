# Technical report: Adult income (copula, fairness + privacy)

Generated 2026-11-26 14:11:53 (UTC+0530) by fairprivsynth 0.6.0.

Protocol: **fit_holdout**. rows reserved by fit(holdout_size=...) and never used for fitting

## A. Executive summary

- Real training rows: 6800; held-out real rows: 2000; synthetic rows: 8000; target type: classification.
- Acceptance: **PASS** (4 pass, 0 fail, 0 not evaluated)
- Mean KS: synthetic 0.02496
- TSTR accuracy: synthetic 0.84 vs real data 0.8505
- TSTR ROC-AUC: synthetic 0.8736 vs real data 0.8877
- Demographic-parity gap: synthetic 0.1113 vs real data 0.1811
- Equalized-odds gap: synthetic 0.06678 vs real data 0.09941
- MIA AUC: synthetic 0.4851

Single-split numbers are noisy on small data; one run does not establish reliable performance.

## B. Dataset profile and inferred schema

| column | role | kind | missing (train) | notes |
|---|---|---|---:|---|
| age | feature | continuous | 0 | integer-valued, range [17, 90] |
| workclass | feature | categorical | 0.05544 | 9 categories, missing-indicator |
| fnlwgt | feature | continuous | 0 | integer-valued, range [13769, 1.26834e+06] |
| education | feature | categorical | 0 | 16 categories |
| education-num | feature | continuous | 0 | integer-valued, range [1, 16] |
| marital-status | feature | categorical | 0 | 7 categories |
| occupation | feature | categorical | 0.05559 | 15 categories, missing-indicator |
| relationship | feature | categorical | 0 | 6 categories |
| race | feature | categorical | 0 | 5 categories |
| sex | sensitive | categorical | 0 | groups ['Female', 'Male'] |
| capital-gain | feature | continuous | 0 | integer-valued, range [0, 99999] |
| capital-loss | feature | continuous | 0 | integer-valued, range [0, 4356] |
| hours-per-week | feature | continuous | 0 | integer-valued, range [1, 99] |
| native-country | feature | categorical | 0.02029 | 41 categories, missing-indicator |
| income | label | target (classification) | 0 |  |

Rows in: 10000, used: 10000. Rows dropped: none. Columns dropped: none. Constant columns: none.

## C. Data splits and preprocessing

- **train**: real rows the generator was fit on (privacy members, TRTR training data)
- **holdout**: real rows never seen by the generator (fidelity reference, TSTR/TRTR test set, MIA non-members)
- **synthetic**: rows sampled from the fitted generator
- split: `{"test_size": 0.2, "random_state": 42, "strategy": "joint", "reason": "joint stratification", "n_train": 8000, "n_test": 2000, "expected_n_test": 2000}`
- Preprocessing (imputer, scalers, category maps, ranges) is fit on the training rows only; held-out rows are only transformed.

## D. Model configuration and reproducibility

- mode `both`, seed 42, size tier `Large`
- generator: factor Gaussian copula, k=24 factors
- training: epochs=150, batch_size=128, lr=0.001, patience=35, val_fraction=0.15
- fairness: {'enabled': True, 'w_adv': 1.0, 'w_mmd': 2.0, 'w_hsic': 1.0, 'strength': 1.0, 'warmup': None, 'legacy_mmd_bandwidth': False, 'ramp_epochs': 50}
- privacy: {'enabled': True, 'target_sigma': 0.16, 'k': None, 'group_calibration': 'none', 'noise_shape': 'adaptive', 'group_sigma_multipliers': None, 'calibration_grid': (1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 8.0)}
- generation: {'sampler': 'auto', 'noise_scale': 0.08, 'label_strategy': 'auto', 'k_neighbors': 10, 'anchor_strategy': 'proportional', 'sensitive_strategy': 'marginal', 'enforce_domain': True, 'restore_missingness': False, 'marginal_calibration': False, 'label_repair': 'proxy', 'label_repair_strength': 1.0}
- training: 97 epochs run, early stop at 96, best validation loss 0.05123
- fairness losses (adversary + MMD + HSIC) in the selected checkpoint: **full** (100% of full strength at epoch 61)
- package 0.6.0; python 3.13.3; torch 2.15.0; device cpu

## E. Training information

- epochs run: 97 (configured: 150)
- selected checkpoint (best validation loss): epoch 61
- best validation loss: 0.0512
- early stopping: stopped at epoch 96; checkpoints eligible from epoch 60
- training time: 16.9678 s
- validation rows: 1200 (internal split of the training rows)
- fairness activity in the selected checkpoint: **full**, share 1.0000 of full strength
- fairness weights at the selected epoch: {'adv': 1.0, 'mmd': 2.0, 'hsic': 1.0}; full weights: {'adv': 1.0, 'mmd': 2.0, 'hsic': 1.0}
- fairness loss terms computed during training: 5238

Loss history (sampled epochs):

| epoch | training loss | validation loss |
|---:|---:|---:|
| 1 | 0.0011 | 0.0000 |
| 10 | 0.0008 | 0.0000 |
| 19 | 0.0117 | 0.0000 |
| 28 | 0.0504 | 0.0007 |
| 37 | 0.2105 | 0.0212 |
| 46 | 0.3856 | 0.0273 |
| 55 | 0.6388 | 0.0720 |
| 64 | 0.8619 | 0.0807 |
| 73 | 0.8579 | 0.0774 |
| 82 | 0.8837 | 0.1137 |
| 91 | 0.8559 | 0.0818 |
| 97 | 0.8369 | 0.0827 |

Training warnings:

- none

## F. Real-data utility and fairness

The same utility and fairness metrics computed on REAL data: the TRTR model (same learner, trained on the real training rows, scored on the held-out rows) for model-level metrics, and the real held-out table for data-level fairness. Fidelity and privacy metrics are properties of the synthetic data and have no real-data value.

| metric | real data | what the real-data value is |
|---|---:|---|
| TSTR accuracy | 0.8505 | TRTR accuracy (train: real train) |
| TSTR macro-F1 | 0.7806 | TRTR macro-F1 |
| TSTR ROC-AUC | 0.8877 | TRTR ROC-AUC |
| Demographic-parity gap | 0.1811 | same gap for the TRTR classifier (the 'original' gap) |
| Equal-opportunity gap | 0.09941 | TRTR classifier |
| Equalized-odds gap | 0.09941 | TRTR classifier |
| Label parity gap (data-level) | 0.1951 | same on the real held-out table |

## G. Complete synthetic-data metrics

| metric | synthetic | samples compared |
|---|---:|---|
| Mean KS | 0.02496 | synthetic sample vs HELD-OUT real sample (NaNs dropped per column) |
| Max KS | 0.03325 | synthetic vs held-out real |
| Mean TVD | 0.04665 | synthetic vs held-out real |
| Correlation difference | 0.02251 | synthetic vs held-out real |
| Sensitive-attribute consistency | 0.5901 | model fit on real train; scored on synthetic rows |
| TSTR accuracy | 0.84 | train: synthetic; test: held-out real |
| TSTR macro-F1 | 0.761 | train: synthetic; test: held-out real |
| TSTR ROC-AUC | 0.8736 | train: synthetic; test: held-out real |
| TRTR - TSTR accuracy | 0.0105 | both evaluated on the same held-out real data |
| Demographic-parity gap | 0.1113 | predictions of the TSTR classifier on held-out real data |
| Equal-opportunity gap | 0.06678 | TSTR classifier on held-out real data |
| Equalized-odds gap | 0.06678 | TSTR classifier on held-out real data |
| Label parity gap (data-level) | 0.02989 | synthetic table |
| Exact row-match rate | 0 | synthetic vs real train |
| MIA AUC | 0.4851 | members (train) vs non-members (held-out), scored against the synthetic set |
| MIA advantage | 0 | as MIA AUC |
| |MIA AUC - 0.5| | 0.01493 | as MIA AUC |
| MIA AUC gap between groups | 0.01254 | members vs non-members, by group |
| Attribute-inference member gap | -0.01503 | members vs non-members |

## H. Fidelity comparison

| Metric | Synthetic | Target | Status |
|---|---:|---|---|
| Mean KS | 0.02496 | <= 0.1 | PASS |
| Max KS | 0.03325 | - | no threshold |
| Mean TVD | 0.04665 | - | no threshold |
| Correlation difference | 0.02251 | - | no threshold |
| Sensitive-attribute consistency | 0.5901 | close to the reference | no threshold |

## I. Utility comparison

| Metric | Real data | Synthetic | Difference | Target | Status |
|---|---:|---:|---:|---|---|
| TSTR accuracy | 0.8505 | 0.84 | -0.0105 | - | no threshold |
| TSTR macro-F1 | 0.7806 | 0.761 | -0.01961 | - | no threshold |
| TSTR ROC-AUC | 0.8877 | 0.8736 | -0.01409 | - | no threshold |
| TRTR - TSTR accuracy | N/A | 0.0105 | N/A | <= 0.1 | PASS |

Sensitive attribute used as a model input: **no** (EvaluationConfig.utility_includes_sensitive; same setting for TSTR and TRTR).

Class distribution: {"real_test": {"<=50K": 0.761, ">50K": 0.239}, "synthetic": {"<=50K": 0.73575, ">50K": 0.26425}, "real_train": {"<=50K": 0.7605882352941177, ">50K": 0.23941176470588235}}

## J. Fairness comparison

| Metric | Real data | Synthetic | Difference | Target | Status |
|---|---:|---:|---:|---|---|
| Demographic-parity gap | 0.1811 | 0.1113 | -0.06986 | <= 0.15 | PASS |
| Equal-opportunity gap | 0.09941 | 0.06678 | -0.03264 | - | no threshold |
| Equalized-odds gap | 0.09941 | 0.06678 | -0.03264 | - | no threshold |
| Label parity gap (data-level) | 0.1951 | 0.02989 | -0.1652 | - | no threshold |

- demographic_parity_diff: synthetic gap 0.111 vs original 0.181 -> decreased
- equal_opportunity_diff: synthetic gap 0.067 vs original 0.099 -> decreased
- equalized_odds_diff: synthetic gap 0.067 vs original 0.099 -> decreased

Per-group, classifier trained on synthetic data (scored on held-out real data):

| group | n | positives | selection rate | TPR | FPR | accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Female | 663 | 72 | 0.1116 | 0.6111 | 0.05076 | 0.9125 |
| Male | 1337 | 406 | 0.2229 | 0.5443 | 0.08271 | 0.804 |

Per-group, classifier trained on real data (scored on held-out real data):

| group | n | positives | selection rate | TPR | FPR | accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Female | 663 | 72 | 0.07541 | 0.5139 | 0.022 | 0.9276 |
| Male | 1337 | 406 | 0.2565 | 0.6133 | 0.101 | 0.8123 |

A smaller synthetic gap does not by itself mean the data are better: check utility and fidelity alongside it.

## K. Privacy evaluation

| Metric | Synthetic | Target | Status |
|---|---:|---|---|
| Exact row-match rate | 0 | - | no threshold |
| MIA AUC | 0.4851 | <= 0.6 | PASS |
| MIA advantage | 0 | - | no threshold |
| |MIA AUC - 0.5| | 0.01493 | - | no threshold |
| MIA AUC gap between groups | 0.01254 | 0 (equal privacy risk across groups) | no threshold |
| Attribute-inference member gap | -0.01503 | - | no threshold |

Threat model and attack definitions:

- **adversary**: holds the released synthetic table (black box on the generator) and, for the membership attack, candidate real records
- **membership_inference**: score = -(distance of a candidate record to its closest synthetic record) in the encoded feature+label+sensitive space; members = real rows the generator was fit on, non-members = real rows it never saw (held-out fold); equal-size random subsamples; no attack training, so no leakage between attack fitting and evaluation. AUC 0.5 = chance; advantage = max(0, 2*AUC-1). Direction: lower advantage / AUC closer to 0.5 is better.
- **attribute_inference**: random-forest attacker trained ONLY on synthetic rows to predict the sensitive attribute; member_gap = accuracy on members - accuracy on non-members (individual-level leakage signal); advantage_over_baseline is plain statistical inference, not a breach by itself.
- **nearest_neighbour**: distance to closest training record: synthetic vs held-out real; exact matches counted on rounded values.
- **limits**: estimates are noisy on small data (see CIs)

### Privacy-noise trade-off

| target_sigma | mia_auc | mia_auc_group_gap | tstr_score | demographic_parity_diff | equalized_odds_diff | mean_ks | mean_tvd |
|---|---|---|---|---|---|---|---|
| real-data reference | — | — | 0.851 | 0.181 | 0.099 | — | — |
| 0 | 0.503 | 0.014 | 0.841 | 0.105 | 0.038 | 0.019 | 0.037 |
| 0.05 | 0.501 | 0.023 | 0.835 | 0.081 | 0.151 | 0.020 | 0.039 |
| 0.1 | 0.492 | 0.013 | 0.836 | 0.088 | 0.071 | 0.022 | 0.040 |
| **0.16** (fitted model's level) | 0.492 | 0.013 | 0.833 | 0.094 | 0.112 | 0.029 | 0.046 |
| 0.25 | 0.489 | 0.009 | 0.838 | 0.069 | 0.159 | 0.045 | 0.063 |
| 0.5 | 0.479 | 0.005 | 0.835 | 0.081 | 0.181 | 0.107 | 0.149 |
| 1 | 0.474 | 0.004 | 0.829 | 0.049 | 0.163 | 0.222 | 0.310 |

Each level re-noises the fitted model's latent bank (no retraining) and is evaluated on the same held-out rows with the same seed, without bootstrap intervals.

## L. Per-column results

| column | KS (synthetic vs held-out) | TVD (synthetic vs held-out) |
|---|---:|---:|
| age | 0.03175 | |
| fnlwgt | 0.03325 | |
| education-num | 0.02525 | |
| capital-gain | 0.02575 | |
| capital-loss | 0.019 | |
| hours-per-week | 0.01475 | |
| workclass | | 0.056 |
| education | | 0.04538 |
| marital-status | | 0.017 |
| occupation | | 0.1035 |
| relationship | | 0.06025 |
| race | | 0.03338 |
| native-country | | 0.07362 |
| sex | | 0.0055 |
| income | | 0.02525 |

## M. Acceptance threshold checks

| constraint | metric | value | threshold | margin | status | reason |
|---|---|---:|---:|---:|---|---|
| max_mean_ks | mean_ks | 0.02496 | 0.1 | 0.07504 | **PASS** |  |
| max_tstr_drop | tstr_drop | 0.0105 | 0.1 | 0.0895 | **PASS** |  |
| max_demographic_parity_diff | demographic_parity_diff | 0.1113 | 0.15 | 0.03873 | **PASS** |  |
| max_mia_auc | mia_auc | 0.4851 | 0.6 | 0.1149 | **PASS** |  |

Overall: **PASS**. A metric that is unavailable is NOT_EVALUATED, never PASS.

## N. Confidence intervals and variability

- TSTR: accuracy [0.823, 0.855]; f1_macro [0.7386, 0.7823]; demographic_parity_diff [0.07506, 0.1384]; equal_opportunity_diff [0.003587, 0.1918]; equalized_odds_diff [0.02186, 0.1918] (percentile bootstrap over 2000 held-out rows, 200 resamples, level 0.95; test-set sampling noise only (generator and classifier are not retrained))
- TRTR: accuracy [0.834, 0.866]; f1_macro [0.7588, 0.802]; demographic_parity_diff [0.1562, 0.2118]; equal_opportunity_diff [0.01217, 0.2225]; equalized_odds_diff [0.06343, 0.2225] (percentile bootstrap over 2000 held-out rows, 200 resamples, level 0.95; test-set sampling noise only (generator and classifier are not retrained))
- mia_auc: [0.4694, 0.502] (bootstrap over members/non-members, 95%)
- aia_member_gap: [-0.03439, 0.005973] (bootstrap, 95%)
- Variation from retraining the generator is not captured by these intervals: use `evaluate_cv` and repeated seeds.

### Cross-validation summary

Protocol: cross_validation, 5 folds, stratification `None`; one independent model per fold (seed + fold). Full per-fold results: `cv_report.md` / `cv_report.json`.

| metric | mean | std | valid folds | real-data mean | mean difference |
|---|---:|---:|---:|---:|---:|
| Mean KS | 0.0245 | 0.0029 | 5/5 | N/A | N/A |
| Max KS | 0.0455 | 0.0143 | 5/5 | N/A | N/A |
| Mean TVD | 0.0479 | 0.0041 | 5/5 | N/A | N/A |
| Correlation difference | 0.0333 | 0.0066 | 5/5 | N/A | N/A |
| Sensitive-attribute consistency | 0.6203 | 0.0424 | 5/5 | N/A | N/A |
| Exact row-match rate | 0.0000 | 0.0000 | 5/5 | N/A | N/A |
| TSTR accuracy | 0.8415 | 0.0110 | 5/5 | 0.8538 | -0.0123 |
| TSTR macro-F1 | 0.7532 | 0.0177 | 5/5 | 0.7852 | -0.0320 |
| TSTR ROC-AUC | 0.8788 | 0.0101 | 5/5 | 0.9010 | -0.0222 |
| TRTR - TSTR accuracy | 0.0123 | 0.0050 | 5/5 | N/A | N/A |
| Demographic-parity gap | 0.0969 | 0.0219 | 5/5 | 0.1867 | -0.0898 |
| Equal-opportunity gap | 0.0613 | 0.0518 | 5/5 | 0.1384 | -0.0771 |
| Equalized-odds gap | 0.0649 | 0.0484 | 5/5 | 0.1390 | -0.0742 |
| Label parity gap (data-level) | 0.0373 | 0.0240 | 5/5 | 0.1946 | -0.1573 |
| MIA AUC | 0.5080 | 0.0176 | 5/5 | N/A | N/A |
| MIA advantage | 0.0245 | 0.0193 | 5/5 | N/A | N/A |
| |MIA AUC - 0.5| | 0.0164 | 0.0072 | 5/5 | N/A | N/A |
| MIA AUC gap between groups | 0.0090 | 0.0088 | 5/5 | N/A | N/A |
| Attribute-inference member gap | -0.0034 | 0.0043 | 5/5 | N/A | N/A |

Acceptance on fold means: **PASS**.

## O. Final technical conclusion

Against the supplied thresholds the synthetic data are **PASS**. Relative to the original-data reference the synthetic data are worse on: TSTR accuracy, TSTR macro-F1, TSTR ROC-AUC. At least as good as the reference on: Demographic-parity gap, Equal-opportunity gap, Equalized-odds gap, Label parity gap (data-level). Privacy numbers are attack results. These conclusions hold for this split and seed only.

## P. Figures

**Figure 1. Distribution comparison**

![Distribution comparison](visualizations/distributions.png)

Per column: numeric columns as density histograms on shared bins (synthetic filled, real held-out solid step, real train dashed step); categorical columns as grouped bars of category shares ('(missing)' last, rare categories pooled as '(other)' beyond the panel limit). Panel titles carry the two-sample KS statistic or TVD against the held-out rows, the same values as the per-column table. Columns beyond the panel limit are omitted.

Related metrics: Mean KS = 0.0250; Max KS = 0.0333; Mean TVD = 0.0467.

**Figure 2. Correlation comparison**

![Correlation comparison](visualizations/correlations.png)

Pearson correlation matrices of the non-constant numeric columns for the real held-out and the synthetic rows, and the absolute element-wise difference. The mean of the upper triangle of the difference matrix is the correlation difference metric.

Related metrics: Correlation difference = 0.0225.

**Figure 3. Group fairness comparison**

![Group fairness comparison](visualizations/group_fairness.png)

Per-group selection rate, TPR and FPR of the primary classifier for TRTR and TSTR, both scored on the held-out real rows. Max − min of selection rates is the demographic-parity gap; of TPRs the equal-opportunity gap; max(TPR gap, FPR gap) the equalized-odds gap.

Related metrics: Demographic-parity gap = 0.1113; Equal-opportunity gap = 0.0668; Equalized-odds gap = 0.0668.

**Figure 4. Membership inference ROC**

![Membership inference ROC](visualizations/membership_roc.png)

ROC curves of the distance-to-closest-synthetic-record attack (score = −distance in the encoded feature + label + sensitive space) on equal-size samples of members (training rows) and non-members (held-out rows), overall and within each sensitive group with enough members and non-members; linear and log-log axes. Legend AUCs equal mia_auc and the per-group AUCs of the report.

Related metrics: MIA AUC = 0.4851; MIA AUC gap between groups = 0.0125.

**Figure 5. Privacy-noise trade-off**

![Privacy-noise trade-off](visualizations/noise_tradeoff.png)

The fitted model's latent bank re-noised at each target_sigma without retraining and evaluated on the same held-out rows with the same seed (no bootstrap).

Related metrics: MIA AUC = 0.4851; TSTR accuracy = 0.8400; Demographic-parity gap = 0.1113; Mean KS = 0.0250.

**Figure 6. Trade-off curves**

![Trade-off curves](visualizations/tradeoff_curves.png)

The same noise sweep drawn as trade-off curves: the TSTR score of the downstream model against the membership-attack AUC (left) and against the demographic-parity and equalized-odds gaps (right), one point per noise multiplier (labelled on the first curve; the equalized-odds curve is dashed), joined in order of the multiplier. The circled point is the fitted model's own level. Dotted line (left) and stars (right): the model trained on real data.

Related metrics: TSTR accuracy = 0.8400; MIA AUC = 0.4851; Demographic-parity gap = 0.1113; Equalized-odds gap = 0.0668.


## Generated files

- `synthetic.csv`: the generated synthetic records (one row per record, same columns as the input)
- `model/`: the trained model and everything needed to generate more records later without the original data: `TabularSynthesizer.load(...)`
- `experiment_report.md`: the plain-English report of this run
- `technical_report.md`: the technical report: every number, setting and definition
- `evaluation_report.json`: the same results in machine-readable JSON
- `cv_report.md / cv_report.json`: per-fold cross-validation results
- `visualizations/`: the figures embedded in both reports (`distributions.png`, `correlations.png`, `group_fairness.png`, `membership_roc.png`, `noise_tradeoff.png`, `tradeoff_curves.png`)
