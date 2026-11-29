# Technical report: Cirrhosis (copula, fairness + privacy)

Generated 2026-11-26 15:34:43 (UTC+0530) by fairprivsynth 0.6.0.

Protocol: **fit_holdout**. rows reserved by fit(holdout_size=...) and never used for fitting

## A. Executive summary

- Real training rows: 283; held-out real rows: 84; synthetic rows: 334; target type: classification.
- Acceptance: **PASS** (4 pass, 0 fail, 0 not evaluated)
- Mean KS: synthetic 0.1034
- TSTR accuracy: synthetic 0.7381 vs real data 0.7381
- TSTR ROC-AUC: synthetic 0.823 vs real data 0.8732
- Demographic-parity gap: synthetic 0.1867 vs real data 0.5333
- Equalized-odds gap: synthetic 0.2292 vs real data 0.4792
- MIA AUC: synthetic 0.5179

Single-split numbers are noisy on small data; one run does not establish reliable performance.

## B. Dataset profile and inferred schema

| column | role | kind | missing (train) | notes |
|---|---|---|---:|---|
| Drug | feature | categorical | 0.2367 | 3 categories, missing-indicator |
| Age | feature | continuous | 0 | integer-valued, range [9598, 28018] |
| Sex | sensitive | categorical | 0 | groups ['female', 'male'] |
| Ascites | feature | categorical | 0.2367 | 3 categories, missing-indicator |
| Hepatomegaly | feature | categorical | 0.2367 | 3 categories, missing-indicator |
| Spiders | feature | categorical | 0.2367 | 3 categories, missing-indicator |
| Edema | feature | categorical | 0 | 3 categories |
| Bilirubin | feature | continuous | 0 | range [0.3, 28] |
| Cholesterol | feature | continuous | 0.3004 | integer-valued, range [120, 1775], missing-indicator |
| Albumin | feature | continuous | 0 | range [2.1, 4.4] |
| Copper | feature | continuous | 0.2438 | integer-valued, range [4, 588], missing-indicator |
| Alk_Phos | feature | continuous | 0.2367 | range [289, 12258.8], missing-indicator |
| SGOT | feature | continuous | 0.2367 | range [28.38, 457.25], missing-indicator |
| Tryglicerides | feature | continuous | 0.3039 | integer-valued, range [33, 598], missing-indicator |
| Platelets | feature | continuous | 0.02827 | integer-valued, range [62, 518], missing-indicator |
| Prothrombin | feature | continuous | 0.003534 | range [9.1, 18], missing-indicator |
| Stage | feature | ordinal | 0.01767 | levels ['1.0', '2.0', '3.0', '4.0'], missing-indicator |
| died | label | target (classification) | 0 |  |

Rows in: 418, used: 418. Rows dropped: none. Columns dropped: none. Constant columns: none.

## C. Data splits and preprocessing

- **train**: real rows the generator was fit on (privacy members, TRTR training data)
- **holdout**: real rows never seen by the generator (fidelity reference, TSTR/TRTR test set, MIA non-members)
- **synthetic**: rows sampled from the fitted generator
- split: `{"test_size": 0.2, "random_state": 42, "strategy": "joint", "reason": "joint stratification", "n_train": 334, "n_test": 84, "expected_n_test": 84}`
- Preprocessing (imputer, scalers, category maps, ranges) is fit on the training rows only; held-out rows are only transformed.

## D. Model configuration and reproducibility

- mode `both`, seed 42, size tier `Small`
- generator: factor Gaussian copula, k=24 factors
- training: epochs=350, batch_size=16, lr=0.001, patience=60, val_fraction=0.15
- fairness: {'enabled': True, 'w_adv': 1.0, 'w_mmd': 2.0, 'w_hsic': 1.0, 'strength': 1.0, 'warmup': None, 'legacy_mmd_bandwidth': False, 'ramp_epochs': 50}
- privacy: {'enabled': True, 'target_sigma': 0.16, 'k': None, 'group_calibration': 'none', 'noise_shape': 'adaptive', 'group_sigma_multipliers': None, 'calibration_grid': (1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 8.0)}
- generation: {'sampler': 'auto', 'noise_scale': 0.08, 'label_strategy': 'auto', 'k_neighbors': 10, 'anchor_strategy': 'proportional', 'sensitive_strategy': 'marginal', 'enforce_domain': True, 'restore_missingness': True, 'marginal_calibration': True, 'label_repair': 'proxy', 'label_repair_strength': 1.0}
- training: 121 epochs run, early stop at 120, best validation loss 0.1818
- fairness losses (adversary + MMD + HSIC) in the selected checkpoint: **full** (100% of full strength at epoch 60)
- package 0.6.0; python 3.13.3; torch 2.15.0; device cpu

## E. Training information

- epochs run: 121 (configured: 350)
- selected checkpoint (best validation loss): epoch 60
- best validation loss: 0.1818
- early stopping: stopped at epoch 120; checkpoints eligible from epoch 60
- training time: 3.8725 s
- validation rows: 51 (internal split of the training rows)
- fairness activity in the selected checkpoint: **full**, share 1.0000 of full strength
- fairness weights at the selected epoch: {'adv': 1.0, 'mmd': 2.0, 'hsic': 1.0}; full weights: {'adv': 1.0, 'mmd': 2.0, 'hsic': 1.0}
- fairness loss terms computed during training: 2178

Loss history (sampled epochs):

| epoch | training loss | validation loss |
|---:|---:|---:|
| 1 | 0.0014 | 0.0002 |
| 13 | 0.0034 | 0.0000 |
| 25 | 0.0694 | 0.0005 |
| 37 | 0.2030 | 0.0044 |
| 49 | 0.6153 | 0.0556 |
| 61 | 1.2811 | 0.1818 |
| 73 | 1.3836 | 0.2100 |
| 85 | 1.5472 | 0.2720 |
| 97 | 1.6236 | 0.2811 |
| 109 | 1.6949 | 0.3420 |
| 121 | 2.0392 | 0.4828 |

Training warnings:

- none

## F. Real-data utility and fairness

The same utility and fairness metrics computed on REAL data: the TRTR model (same learner, trained on the real training rows, scored on the held-out rows) for model-level metrics, and the real held-out table for data-level fairness. Fidelity and privacy metrics are properties of the synthetic data and have no real-data value.

| metric | real data | what the real-data value is |
|---|---:|---|
| TSTR accuracy | 0.7381 | TRTR accuracy (train: real train) |
| TSTR macro-F1 | 0.6792 | TRTR macro-F1 |
| TSTR ROC-AUC | 0.8732 | TRTR ROC-AUC |
| Demographic-parity gap | 0.5333 | same gap for the TRTR classifier (the 'original' gap) |
| Equal-opportunity gap | 0.4667 | TRTR classifier |
| Equalized-odds gap | 0.4792 | TRTR classifier |
| Label parity gap (data-level) | 0.1956 | same on the real held-out table |

## G. Complete synthetic-data metrics

| metric | synthetic | samples compared |
|---|---:|---|
| Mean KS | 0.1034 | synthetic sample vs HELD-OUT real sample (NaNs dropped per column) |
| Max KS | 0.1679 | synthetic vs held-out real |
| Mean TVD | 0.08111 | synthetic vs held-out real |
| Correlation difference | 0.1475 | synthetic vs held-out real |
| Sensitive-attribute consistency | 0.9162 | model fit on real train; scored on synthetic rows |
| TSTR accuracy | 0.7381 | train: synthetic; test: held-out real |
| TSTR macro-F1 | 0.6707 | train: synthetic; test: held-out real |
| TSTR ROC-AUC | 0.823 | train: synthetic; test: held-out real |
| TRTR - TSTR accuracy | 0 | both evaluated on the same held-out real data |
| Demographic-parity gap | 0.1867 | predictions of the TSTR classifier on held-out real data |
| Equal-opportunity gap | 0.02963 | TSTR classifier on held-out real data |
| Equalized-odds gap | 0.2292 | TSTR classifier on held-out real data |
| Label parity gap (data-level) | 0.2155 | synthetic table |
| Exact row-match rate | 0 | synthetic vs real train |
| MIA AUC | 0.5179 | members (train) vs non-members (held-out), scored against the synthetic set |
| MIA advantage | 0.03571 | as MIA AUC |
| |MIA AUC - 0.5| | 0.01786 | as MIA AUC |
| MIA AUC gap between groups | 0.04962 | members vs non-members, by group |
| Attribute-inference member gap | 0.01174 | members vs non-members |

## H. Fidelity comparison

| Metric | Synthetic | Target | Status |
|---|---:|---|---|
| Mean KS | 0.1034 | <= 0.15 | PASS |
| Max KS | 0.1679 | - | no threshold |
| Mean TVD | 0.08111 | - | no threshold |
| Correlation difference | 0.1475 | - | no threshold |
| Sensitive-attribute consistency | 0.9162 | close to the reference | no threshold |

## I. Utility comparison

| Metric | Real data | Synthetic | Difference | Target | Status |
|---|---:|---:|---:|---|---|
| TSTR accuracy | 0.7381 | 0.7381 | 0 | - | no threshold |
| TSTR macro-F1 | 0.6792 | 0.6707 | -0.008461 | - | no threshold |
| TSTR ROC-AUC | 0.8732 | 0.823 | -0.05018 | - | no threshold |
| TRTR - TSTR accuracy | N/A | 0 | N/A | <= 0.1 | PASS |

Sensitive attribute used as a model input: **no** (EvaluationConfig.utility_includes_sensitive; same setting for TSTR and TRTR).

Class distribution: {"real_test": {"no": 0.6190476190476191, "yes": 0.38095238095238093}, "synthetic": {"no": 0.6616766467065869, "yes": 0.3383233532934132}, "real_train": {"no": 0.6148409893992933, "yes": 0.38515901060070673}}

## J. Fairness comparison

| Metric | Real data | Synthetic | Difference | Target | Status |
|---|---:|---:|---:|---|---|
| Demographic-parity gap | 0.5333 | 0.1867 | -0.3467 | <= 0.4 | PASS |
| Equal-opportunity gap | 0.4667 | 0.02963 | -0.437 | - | no threshold |
| Equalized-odds gap | 0.4792 | 0.2292 | -0.25 | - | no threshold |
| Label parity gap (data-level) | 0.1956 | 0.2155 | 0.0199 | - | no threshold |

- demographic_parity_diff: synthetic gap 0.187 vs original 0.533 -> decreased
- equal_opportunity_diff: synthetic gap 0.030 vs original 0.467 -> decreased
- equalized_odds_diff: synthetic gap 0.229 vs original 0.479 -> decreased

Per-group, classifier trained on synthetic data (scored on held-out real data):

| group | n | positives | selection rate | TPR | FPR | accuracy |
|---|---:|---:|---:|---:|---:|---:|
| female | 75 | 27 | 0.1467 | 0.3704 | 0.02083 | 0.76 |
| male | 9 | 5 | 0.3333 | 0.4 | 0.25 | 0.5556 |

Per-group, classifier trained on real data (scored on held-out real data):

| group | n | positives | selection rate | TPR | FPR | accuracy |
|---|---:|---:|---:|---:|---:|---:|
| female | 75 | 27 | 0.1333 | 0.3333 | 0.02083 | 0.7467 |
| male | 9 | 5 | 0.6667 | 0.8 | 0.5 | 0.6667 |

A smaller synthetic gap does not by itself mean the data are better: check utility and fidelity alongside it.

## K. Privacy evaluation

| Metric | Synthetic | Target | Status |
|---|---:|---|---|
| Exact row-match rate | 0 | - | no threshold |
| MIA AUC | 0.5179 | <= 0.6 | PASS |
| MIA advantage | 0.03571 | - | no threshold |
| |MIA AUC - 0.5| | 0.01786 | - | no threshold |
| MIA AUC gap between groups | 0.04962 | 0 (equal privacy risk across groups) | no threshold |
| Attribute-inference member gap | 0.01174 | - | no threshold |

Threat model and attack definitions:

- **adversary**: holds the released synthetic table (black box on the generator) and, for the membership attack, candidate real records
- **membership_inference**: score = -(distance of a candidate record to its closest synthetic record) in the encoded feature+label+sensitive space; members = real rows the generator was fit on, non-members = real rows it never saw (held-out fold); equal-size random subsamples; no attack training, so no leakage between attack fitting and evaluation. AUC 0.5 = chance; advantage = max(0, 2*AUC-1). Direction: lower advantage / AUC closer to 0.5 is better.
- **attribute_inference**: random-forest attacker trained ONLY on synthetic rows to predict the sensitive attribute; member_gap = accuracy on members - accuracy on non-members (individual-level leakage signal); advantage_over_baseline is plain statistical inference, not a breach by itself.
- **nearest_neighbour**: distance to closest training record: synthetic vs held-out real; exact matches counted on rounded values.
- **limits**: estimates are noisy on small data (see CIs)

### Privacy-noise trade-off

| target_sigma | mia_auc | mia_auc_group_gap | tstr_score | demographic_parity_diff | equalized_odds_diff | mean_ks | mean_tvd |
|---|---|---|---|---|---|---|---|
| real-data reference | — | — | 0.738 | 0.533 | 0.479 | — | — |
| 0 | 0.483 | 0.083 | 0.726 | 0.067 | 0.125 | 0.103 | 0.066 |
| 0.05 | 0.514 | 0.094 | 0.750 | 0.369 | 0.393 | 0.103 | 0.070 |
| 0.1 | 0.517 | 0.092 | 0.750 | 0.218 | 0.438 | 0.103 | 0.078 |
| **0.16** (fitted model's level) | 0.507 | 0.006 | 0.726 | 0.244 | 0.438 | 0.103 | 0.077 |
| 0.25 | 0.535 | 0.102 | 0.738 | 0.400 | 0.375 | 0.103 | 0.122 |
| 0.5 | 0.468 | 0.010 | 0.714 | 0.302 | 0.375 | 0.103 | 0.209 |
| 1 | 0.518 | 0.014 | 0.714 | 0.276 | 0.354 | 0.103 | 0.293 |

Each level re-noises the fitted model's latent bank (no retraining) and is evaluated on the same held-out rows with the same seed, without bootstrap intervals.

## L. Per-column results

| column | KS (synthetic vs held-out) | TVD (synthetic vs held-out) |
|---|---:|---:|
| Age | 0.0839 | |
| Bilirubin | 0.1619 | |
| Cholesterol | 0.1679 | |
| Albumin | 0.07435 | |
| Copper | 0.0642 | |
| Alk_Phos | 0.1374 | |
| SGOT | 0.1061 | |
| Tryglicerides | 0.1028 | |
| Platelets | 0.07775 | |
| Prothrombin | 0.0577 | |
| Drug | | 0.0946 |
| Ascites | | 0.06209 |
| Hepatomegaly | | 0.1537 |
| Spiders | | 0.07906 |
| Edema | | 0.06915 |
| Stage | | 0.1243 |
| Sex | | 0.02331 |
| died | | 0.04263 |

## M. Acceptance threshold checks

| constraint | metric | value | threshold | margin | status | reason |
|---|---|---:|---:|---:|---|---|
| max_mean_ks | mean_ks | 0.1034 | 0.15 | 0.0466 | **PASS** |  |
| max_tstr_drop | tstr_drop | 0 | 0.1 | 0.1 | **PASS** |  |
| max_demographic_parity_diff | demographic_parity_diff | 0.1867 | 0.4 | 0.2133 | **PASS** |  |
| max_mia_auc | mia_auc | 0.5179 | 0.6 | 0.08214 | **PASS** |  |

Overall: **PASS**. A metric that is unavailable is NOT_EVALUATED, never PASS.

## N. Confidence intervals and variability

- TSTR: accuracy [0.6429, 0.8336]; f1_macro [0.5578, 0.7725]; demographic_parity_diff [0.007879, 0.5404]; equal_opportunity_diff [0.008074, 0.6103]; equalized_odds_diff [0.04142, 0.7542] (percentile bootstrap over 84 held-out rows, 200 resamples, level 0.95; test-set sampling noise only (generator and classifier are not retrained))
- TRTR: accuracy [0.6429, 0.822]; f1_macro [0.5714, 0.7819]; demographic_parity_diff [0.209, 0.8234]; equal_opportunity_diff [0.05133, 0.7931]; equalized_odds_diff [0.2311, 1] (percentile bootstrap over 84 held-out rows, 200 resamples, level 0.95; test-set sampling noise only (generator and classifier are not retrained))
- mia_auc: [0.4332, 0.6148] (bootstrap over members/non-members, 95%)
- aia_member_gap: [-0.06821, 0.07965] (bootstrap, 95%)
- Variation from retraining the generator is not captured by these intervals: use `evaluate_cv` and repeated seeds.

### Cross-validation summary

Protocol: cross_validation, 5 folds, stratification `None`; one independent model per fold (seed + fold). Full per-fold results: `cv_report.md` / `cv_report.json`.

| metric | mean | std | valid folds | real-data mean | mean difference |
|---|---:|---:|---:|---:|---:|
| Mean KS | 0.1104 | 0.0056 | 5/5 | N/A | N/A |
| Max KS | 0.1592 | 0.0241 | 5/5 | N/A | N/A |
| Mean TVD | 0.0632 | 0.0177 | 5/5 | N/A | N/A |
| Correlation difference | 0.1640 | 0.0255 | 5/5 | N/A | N/A |
| Sensitive-attribute consistency | 0.9115 | 0.0128 | 5/5 | N/A | N/A |
| Exact row-match rate | 0.0000 | 0.0000 | 5/5 | N/A | N/A |
| TSTR accuracy | 0.7441 | 0.0125 | 5/5 | 0.7535 | -0.0095 |
| TSTR macro-F1 | 0.7168 | 0.0095 | 5/5 | 0.7271 | -0.0103 |
| TSTR ROC-AUC | 0.7868 | 0.0396 | 5/5 | 0.8172 | -0.0304 |
| TRTR - TSTR accuracy | 0.0095 | 0.0425 | 5/5 | N/A | N/A |
| Demographic-parity gap | 0.2345 | 0.1553 | 5/5 | 0.1448 | 0.0896 |
| Equal-opportunity gap | 0.1889 | 0.1464 | 5/5 | 0.2322 | -0.0433 |
| Equalized-odds gap | 0.3191 | 0.1372 | 5/5 | 0.3428 | -0.0238 |
| Label parity gap (data-level) | 0.1072 | 0.1382 | 5/5 | 0.1781 | -0.0709 |
| MIA AUC | 0.5283 | 0.0436 | 5/5 | N/A | N/A |
| MIA advantage | 0.0672 | 0.0731 | 5/5 | N/A | N/A |
| |MIA AUC - 0.5| | 0.0389 | 0.0318 | 5/5 | N/A | N/A |
| MIA AUC gap between groups | 0.1173 | 0.0575 | 5/5 | N/A | N/A |
| Attribute-inference member gap | 0.0090 | 0.0162 | 5/5 | N/A | N/A |

Acceptance on fold means: **PASS**.

## O. Final technical conclusion

Against the supplied thresholds the synthetic data are **PASS**. Relative to the original-data reference the synthetic data are worse on: TSTR macro-F1, TSTR ROC-AUC, Label parity gap (data-level). At least as good as the reference on: TSTR accuracy, Demographic-parity gap, Equal-opportunity gap, Equalized-odds gap. Privacy numbers are attack results. These conclusions hold for this split and seed only.

## P. Figures

**Figure 1. Distribution comparison**

![Distribution comparison](visualizations/distributions.png)

Per column: numeric columns as density histograms on shared bins (synthetic filled, real held-out solid step, real train dashed step); categorical columns as grouped bars of category shares ('(missing)' last, rare categories pooled as '(other)' beyond the panel limit). Panel titles carry the two-sample KS statistic or TVD against the held-out rows, the same values as the per-column table. Columns beyond the panel limit are omitted.

Related metrics: Mean KS = 0.1034; Max KS = 0.1679; Mean TVD = 0.0811.

**Figure 2. Correlation comparison**

![Correlation comparison](visualizations/correlations.png)

Pearson correlation matrices of the non-constant numeric columns for the real held-out and the synthetic rows, and the absolute element-wise difference. The mean of the upper triangle of the difference matrix is the correlation difference metric.

Related metrics: Correlation difference = 0.1475.

**Figure 3. Group fairness comparison**

![Group fairness comparison](visualizations/group_fairness.png)

Per-group selection rate, TPR and FPR of the primary classifier for TRTR and TSTR, both scored on the held-out real rows. Max − min of selection rates is the demographic-parity gap; of TPRs the equal-opportunity gap; max(TPR gap, FPR gap) the equalized-odds gap.

Related metrics: Demographic-parity gap = 0.1867; Equal-opportunity gap = 0.0296; Equalized-odds gap = 0.2292.

**Figure 4. Membership inference ROC**

![Membership inference ROC](visualizations/membership_roc.png)

ROC curves of the distance-to-closest-synthetic-record attack (score = −distance in the encoded feature + label + sensitive space) on equal-size samples of members (training rows) and non-members (held-out rows), overall and within each sensitive group with enough members and non-members; linear and log-log axes. Legend AUCs equal mia_auc and the per-group AUCs of the report.

Related metrics: MIA AUC = 0.5179; MIA AUC gap between groups = 0.0496.

**Figure 5. Privacy-noise trade-off**

![Privacy-noise trade-off](visualizations/noise_tradeoff.png)

The fitted model's latent bank re-noised at each target_sigma without retraining and evaluated on the same held-out rows with the same seed (no bootstrap).

Related metrics: MIA AUC = 0.5179; TSTR accuracy = 0.7381; Demographic-parity gap = 0.1867; Mean KS = 0.1034.

**Figure 6. Trade-off curves**

![Trade-off curves](visualizations/tradeoff_curves.png)

The same noise sweep drawn as trade-off curves: the TSTR score of the downstream model against the membership-attack AUC (left) and against the demographic-parity and equalized-odds gaps (right), one point per noise multiplier (labelled on the first curve; the equalized-odds curve is dashed), joined in order of the multiplier. The circled point is the fitted model's own level. Dotted line (left) and stars (right): the model trained on real data.

Related metrics: TSTR accuracy = 0.7381; MIA AUC = 0.5179; Demographic-parity gap = 0.1867; Equalized-odds gap = 0.2292.


## Generated files

- `synthetic.csv`: the generated synthetic records (one row per record, same columns as the input)
- `model/`: the trained model and everything needed to generate more records later without the original data: `TabularSynthesizer.load(...)`
- `experiment_report.md`: the plain-English report of this run
- `technical_report.md`: the technical report: every number, setting and definition
- `evaluation_report.json`: the same results in machine-readable JSON
- `cv_report.md / cv_report.json`: per-fold cross-validation results
- `visualizations/`: the figures embedded in both reports (`distributions.png`, `correlations.png`, `group_fairness.png`, `membership_roc.png`, `noise_tradeoff.png`, `tradeoff_curves.png`)
