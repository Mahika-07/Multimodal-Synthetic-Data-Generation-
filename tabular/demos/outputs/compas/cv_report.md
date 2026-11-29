# Cross-validation report: `compas` (mode `both`)

Protocol: **5-fold cross-validation**, joint (joint stratification), random_state 42. Each fold fits an independent model on that fold's training rows only and is evaluated on that fold's held-out rows.

## 1. Executive summary

- Acceptance (judged on fold means): **PASS**
- Mean KS: synthetic 0.03282 +- 0.003216 (5/5 valid folds)
- TSTR accuracy: synthetic 0.6485 +- 0.01406 (5/5 valid folds); real data 0.6712
- TSTR ROC-AUC: synthetic 0.695 +- 0.00823 (5/5 valid folds); real data 0.7288
- Demographic-parity gap: synthetic 0.1942 +- 0.0227 (5/5 valid folds); real data 0.2046
- Equalized-odds gap: synthetic 0.1861 +- 0.04139 (5/5 valid folds); real data 0.1779
- MIA AUC: synthetic 0.5074 +- 0.005609 (5/5 valid folds)
- Fairness losses (adversary + MMD + HSIC) in the selected checkpoints: fold 0: full (100%), fold 1: full (100%), fold 2: full (100%), fold 3: full (100%), fold 4: full (100%)

## 2. Folds

| fold | train rows | held-out rows | model epochs run | acceptance |
|---:|---:|---:|---:|---|
| 0 | 5771 | 1443 | 110 | FAIL |
| 1 | 5771 | 1443 | 101 | PASS |
| 2 | 5771 | 1443 | 96 | FAIL |
| 3 | 5771 | 1443 | 98 | PASS |
| 4 | 5772 | 1442 | 108 | FAIL |

## 3. Aggregate comparison (mean +- std across folds)

### Fidelity

| Metric | Synthetic | Valid folds | 95% interval (synthetic) |
|---|---:|---:|---|
| Mean KS | 0.03282 +- 0.003216 | 5/5 | [0.02882, 0.03681] |
| Max KS | 0.06009 +- 0.002742 | 5/5 | [0.05668, 0.06349] |
| Mean TVD | 0.02886 +- 0.004945 | 5/5 | [0.02272, 0.035] |
| Correlation difference | 0.05926 +- 0.006924 | 5/5 | [0.05066, 0.06786] |
| Sensitive-attribute consistency | 0.5433 +- 0.004384 | 5/5 | [0.5378, 0.5487] |

### Utility

| Metric | Real data | Synthetic | Difference | Valid folds | 95% interval (synthetic) |
|---|---:|---:|---:|---:|---|
| TSTR accuracy | 0.6712 +- 0.007589 | 0.6485 +- 0.01406 | -0.02273 | 5/5 | [0.631, 0.6659] |
| TSTR macro-F1 | 0.6659 +- 0.00743 | 0.6435 +- 0.01278 | -0.02239 | 5/5 | [0.6277, 0.6594] |
| TSTR ROC-AUC | 0.7288 +- 0.005176 | 0.695 +- 0.00823 | -0.03381 | 5/5 | [0.6848, 0.7052] |
| TRTR - TSTR accuracy | N/A +- N/A | 0.02273 +- 0.01119 | N/A | 5/5 | [0.008839, 0.03663] |

### Fairness

| Metric | Real data | Synthetic | Difference | Valid folds | 95% interval (synthetic) |
|---|---:|---:|---:|---:|---|
| Demographic-parity gap | 0.2046 +- 0.02135 | 0.1942 +- 0.0227 | -0.01044 | 5/5 | [0.166, 0.2223] |
| Equal-opportunity gap | 0.1693 +- 0.01879 | 0.1803 +- 0.04449 | 0.01096 | 5/5 | [0.125, 0.2355] |
| Equalized-odds gap | 0.1779 +- 0.01481 | 0.1861 +- 0.04139 | 0.00821 | 5/5 | [0.1347, 0.2375] |
| Label parity gap (data-level) | 0.1306 +- 0.0002608 | 0.05765 +- 0.02628 | -0.07295 | 5/5 | [0.02502, 0.09029] |

### Privacy

| Metric | Synthetic | Valid folds | 95% interval (synthetic) |
|---|---:|---:|---|
| Exact row-match rate | 0 +- 0 | 5/5 | [0, 0] |
| MIA AUC | 0.5074 +- 0.005609 | 5/5 | [0.5004, 0.5143] |
| MIA advantage | 0.0147 +- 0.01122 | 5/5 | [0.0007719, 0.02863] |
| |MIA AUC - 0.5| | 0.007351 +- 0.005609 | 5/5 | [0.000386, 0.01432] |
| MIA AUC gap between groups | 0.01543 +- 0.01259 | 5/5 | [-0.0002002, 0.03106] |
| Attribute-inference member gap | -0.004413 +- 0.02334 | 5/5 | [-0.03339, 0.02456] |

Interval method: 95% t-interval mean +- t(n_valid-1) * sd / sqrt(n_valid) over valid folds. Folds overlap in training data, so fold values are correlated and this interval is optimistic (too narrow).

## 4. Per-fold values

| metric | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 |
|---|---:|---:|---:|---:|---:|
| mean_ks | 0.03241 | 0.03546 | 0.02869 | 0.03098 | 0.03653 |
| max_ks | 0.06313 | 0.05742 | 0.05722 | 0.06024 | 0.06243 |
| mean_tvd | 0.02907 | 0.03735 | 0.02562 | 0.02645 | 0.02581 |
| correlation_difference | 0.05249 | 0.07032 | 0.06095 | 0.05743 | 0.0551 |
| sensitive_consistency | 0.5418 | 0.5472 | 0.5368 | 0.5431 | 0.5475 |
| exact_row_match_rate | 0 | 0 | 0 | 0 | 0 |
| tstr_score | 0.6473 | 0.6424 | 0.6729 | 0.6417 | 0.638 |
| tstr_f1_macro | 0.6438 | 0.6388 | 0.665 | 0.6382 | 0.6317 |
| tstr_roc_auc | 0.6887 | 0.6977 | 0.7053 | 0.6985 | 0.6848 |
| tstr_drop | 0.03049 | 0.0194 | 0.004851 | 0.03257 | 0.02635 |
| demographic_parity_diff | 0.2097 | 0.1973 | 0.2027 | 0.1544 | 0.2067 |
| equal_opportunity_diff | 0.2502 | 0.1927 | 0.1506 | 0.1366 | 0.1712 |
| equalized_odds_diff | 0.2502 | 0.1927 | 0.1721 | 0.1366 | 0.1789 |
| label_parity_diff | 0.0571 | 0.09149 | 0.03885 | 0.0745 | 0.02633 |
| mia_auc | 0.5141 | 0.5008 | 0.5049 | 0.5123 | 0.5046 |
| mia_advantage | 0.02826 | 0.001677 | 0.009787 | 0.02451 | 0.00927 |
| mia_auc_deviation | 0.01413 | 0.0008385 | 0.004893 | 0.01225 | 0.004635 |
| mia_auc_group_gap | 0.01242 | 0.03348 | 0.005057 | 0.003596 | 0.02261 |
| aia_member_gap | 0.00646 | -0.00393 | 0.01942 | -0.001122 | -0.0429 |

## 5b. Membership-attack AUC by sensitive group (pooled over folds)

Every real row is a non-member exactly once (its own held-out fold); members are pooled over folds. Scores are distances to each fold's own synthetic data.

| group | members | non-members | AUC | 95% CI |
|---|---:|---:|---:|---|
| African-American | 12560 | 3696 | 0.5025 | [0.4929, 0.5136] |
| other | 11966 | 3518 | 0.5024 | [0.4891, 0.5118] |

Gap [np.str_('African-American'), np.str_('other')]: 0.0001116; 95% CI of the signed difference [-0.013749511932753004, 0.017806560298401712] -> not significant.

## 6. Acceptance thresholds (judged on fold means)

| constraint | mean | threshold | valid folds | folds satisfying | status | reason |
|---|---:|---:|---:|---:|---|---|
| max_mean_ks | 0.03282 | 0.1 | 5/5 | 5 | **PASS** |  |
| max_tstr_drop | 0.02273 | 0.1 | 5/5 | 5 | **PASS** |  |
| max_demographic_parity_diff | 0.1942 | 0.2 | 5/5 | 2 | **PASS** |  |
| max_mia_auc | 0.5074 | 0.6 | 5/5 | 5 | **PASS** |  |

## 7. Evaluation configuration

```json
{
  "protocol": {
    "name": "cross_validation",
    "n_splits": 5,
    "random_state": 42,
    "strategy": "joint",
    "reason": "joint stratification",
    "splitter": "StratifiedKFold",
    "shuffle": true,
    "fold_sizes": [
      {
        "train": 5771,
        "test": 1443
      },
      {
        "train": 5771,
        "test": 1443
      },
      {
        "train": 5771,
        "test": 1443
      },
      {
        "train": 5771,
        "test": 1443
      },
      {
        "train": 5772,
        "test": 1442
      }
    ],
    "ci_level": 0.95,
    "seed_per_fold": "model seed = sample seed = evaluation seed = 42 + fold",
    "n_synthetic_per_fold": "len(fold-train)",
    "test_indices": [
      [
        2,
        13,
        22,
        24,
        27,
        33,
        44,
        45,
        47,
        51,
        52,
        55,
        62,
        69,
        70,
        72,
        74,
        75,
        79,
        92,
        93,
        98,
        103,
        111,
        116,
        119,
        134,
        142,
        145,
        146,
        161,
        163,
        168,
        173,
        174,
        178,
        179,
        181,
        185,
        186,
        188,
        189,
        191,
        195,
        200,
        202,
        206,
        208,
        211,
        220,
        226,
        228,
        242,
        245,
        248,
        249,
        254,
        256,
        261,
        263,
        267,
        268,
        270,
        273,
        280,
        281,
        282,
        286,
        287,
        304,
        311,
        313,
        314,
        315,
        316,
        318,
        320,
        322,
        324,
        329,
        333,
        340,
        342,
        345,
        356,
        359,
        360,
        361,
        373,
        383,
        389,
        395,
        397,
        411,
        412,
        413,
        414,
        416,
        420,
        421,
        422,
        425,
        436,
        442,
        445,
        451,
        463,
        465,
        470,
        471,
        473,
        478,
        488,
        493,
        498,
        500,
        511,
        516,
        526,
        527,
        529,
        537,
        550,
        566,
        577,
        581,
        585,
        587,
        591,
        594,
        602,
        604,
        607,
        609,
        613,
        617,
        626,
        629,
        634,
        635,
        636,
        639,
        641,
        658,
        659,
        668,
        670,
        678,
        684,
        685,
        691,
        695,
        712,
        717,
        721,
        726,
        727,
        740,
        746,
        752,
        756,
        761,
        765,
        766,
        768,
        777,
        784,
        790,
        791,
        797,
        799,
        804,
        810,
        811,
        812,
        814,
        822,
        823,
        830,
        835,
        838,
        843,
        845,
        846,
        847,
        858,
        859,
        869,
        872,
        881,
        882,
        888,
        900,
        909,
        911,
        918,
        922,
        925,
        932,
        934,
        936,
        938,
        946,
        949,
        969,
        970,
        975,
        976,
        978,
        979,
        981,
        982,
        984,
        993,
        999,
        1012,
        1013,
        1014,
        1018,
        1019,
        1023,
        1038,
        1040,
        1044,
        1055,
        1057,
        1064,
        1066,
        1070,
        1073,
        1076,
        1079,
        1084,
        1088,
        1092,
        1100,
        1105,
        1115,
        1116,
        1123,
        1124,
        1132,
        1138,
        1140,
        1144,
        1153,
        1167,
        1172,
        1177,
        1180,
        1189,
   
```
