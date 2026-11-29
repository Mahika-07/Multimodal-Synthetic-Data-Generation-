# Cross-validation report: `adult` (mode `both`)

Protocol: **5-fold cross-validation**, joint (joint stratification), random_state 42. Each fold fits an independent model on that fold's training rows only and is evaluated on that fold's held-out rows.

## 1. Executive summary

- Acceptance (judged on fold means): **PASS**
- Mean KS: synthetic 0.02453 +- 0.002902 (5/5 valid folds)
- TSTR accuracy: synthetic 0.8415 +- 0.01096 (5/5 valid folds); real data 0.8538
- TSTR ROC-AUC: synthetic 0.8788 +- 0.0101 (5/5 valid folds); real data 0.901
- Demographic-parity gap: synthetic 0.09686 +- 0.0219 (5/5 valid folds); real data 0.1867
- Equalized-odds gap: synthetic 0.06485 +- 0.0484 (5/5 valid folds); real data 0.139
- MIA AUC: synthetic 0.508 +- 0.01758 (5/5 valid folds)
- Fairness losses (adversary + MMD + HSIC) in the selected checkpoints: fold 0: full (100%), fold 1: full (100%), fold 2: full (100%), fold 3: full (100%), fold 4: full (100%)

## 2. Folds

| fold | train rows | held-out rows | model epochs run | acceptance |
|---:|---:|---:|---:|---|
| 0 | 8000 | 2000 | 96 | PASS |
| 1 | 8000 | 2000 | 101 | PASS |
| 2 | 8000 | 2000 | 102 | PASS |
| 3 | 8000 | 2000 | 98 | PASS |
| 4 | 8000 | 2000 | 97 | PASS |

## 3. Aggregate comparison (mean +- std across folds)

### Fidelity

| Metric | Synthetic | Valid folds | 95% interval (synthetic) |
|---|---:|---:|---|
| Mean KS | 0.02453 +- 0.002902 | 5/5 | [0.02093, 0.02813] |
| Max KS | 0.04555 +- 0.01431 | 5/5 | [0.02779, 0.06331] |
| Mean TVD | 0.04787 +- 0.004137 | 5/5 | [0.04273, 0.053] |
| Correlation difference | 0.03327 +- 0.006613 | 5/5 | [0.02506, 0.04148] |
| Sensitive-attribute consistency | 0.6203 +- 0.0424 | 5/5 | [0.5677, 0.673] |

### Utility

| Metric | Real data | Synthetic | Difference | Valid folds | 95% interval (synthetic) |
|---|---:|---:|---:|---:|---|
| TSTR accuracy | 0.8538 +- 0.00633 | 0.8415 +- 0.01096 | -0.0123 | 5/5 | [0.8279, 0.8551] |
| TSTR macro-F1 | 0.7852 +- 0.01013 | 0.7532 +- 0.01766 | -0.03202 | 5/5 | [0.7313, 0.7751] |
| TSTR ROC-AUC | 0.901 +- 0.00644 | 0.8788 +- 0.0101 | -0.02215 | 5/5 | [0.8663, 0.8914] |
| TRTR - TSTR accuracy | N/A +- N/A | 0.0123 +- 0.005045 | N/A | 5/5 | [0.006036, 0.01856] |

### Fairness

| Metric | Real data | Synthetic | Difference | Valid folds | 95% interval (synthetic) |
|---|---:|---:|---:|---:|---|
| Demographic-parity gap | 0.1867 +- 0.01111 | 0.09686 +- 0.0219 | -0.08984 | 5/5 | [0.06967, 0.124] |
| Equal-opportunity gap | 0.1384 +- 0.05917 | 0.06126 +- 0.05176 | -0.0771 | 5/5 | [-0.00301, 0.1255] |
| Equalized-odds gap | 0.139 +- 0.05815 | 0.06485 +- 0.0484 | -0.07416 | 5/5 | [0.004754, 0.125] |
| Label parity gap (data-level) | 0.1946 +- 0.000809 | 0.03728 +- 0.024 | -0.1573 | 5/5 | [0.007478, 0.06707] |

### Privacy

| Metric | Synthetic | Valid folds | 95% interval (synthetic) |
|---|---:|---:|---|
| Exact row-match rate | 0 +- 0 | 5/5 | [0, 0] |
| MIA AUC | 0.508 +- 0.01758 | 5/5 | [0.4862, 0.5299] |
| MIA advantage | 0.02446 +- 0.01926 | 5/5 | [0.000543, 0.04837] |
| |MIA AUC - 0.5| | 0.01642 +- 0.007244 | 5/5 | [0.007429, 0.02542] |
| MIA AUC gap between groups | 0.008998 +- 0.008797 | 5/5 | [-0.001925, 0.01992] |
| Attribute-inference member gap | -0.003418 +- 0.00429 | 5/5 | [-0.008745, 0.001909] |

Interval method: 95% t-interval mean +- t(n_valid-1) * sd / sqrt(n_valid) over valid folds. Folds overlap in training data, so fold values are correlated and this interval is optimistic (too narrow).

## 4. Per-fold values

| metric | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 |
|---|---:|---:|---:|---:|---:|
| mean_ks | 0.02796 | 0.02342 | 0.02685 | 0.02371 | 0.02071 |
| max_ks | 0.03837 | 0.035 | 0.07063 | 0.04213 | 0.04162 |
| mean_tvd | 0.05029 | 0.05046 | 0.05125 | 0.04153 | 0.04581 |
| correlation_difference | 0.02924 | 0.03607 | 0.03207 | 0.04304 | 0.02592 |
| sensitive_consistency | 0.6512 | 0.591 | 0.6621 | 0.6354 | 0.562 |
| exact_row_match_rate | 0 | 0 | 0 | 0 | 0 |
| tstr_score | 0.828 | 0.8355 | 0.853 | 0.8385 | 0.8525 |
| tstr_f1_macro | 0.7323 | 0.7492 | 0.7659 | 0.7425 | 0.776 |
| tstr_roc_auc | 0.8655 | 0.8767 | 0.8858 | 0.8747 | 0.8915 |
| tstr_drop | 0.018 | 0.017 | 0.007 | 0.0115 | 0.008 |
| demographic_parity_diff | 0.09492 | 0.1008 | 0.1216 | 0.06193 | 0.105 |
| equal_opportunity_diff | 0.03852 | 0.04078 | 0.0167 | 0.1495 | 0.06074 |
| equalized_odds_diff | 0.03852 | 0.04078 | 0.03469 | 0.1495 | 0.06074 |
| label_parity_diff | 0.006142 | 0.06185 | 0.03595 | 0.02255 | 0.05989 |
| mia_auc | 0.5075 | 0.5148 | 0.479 | 0.5261 | 0.5128 |
| mia_advantage | 0.01491 | 0.02967 | 0 | 0.05213 | 0.02557 |
| mia_auc_deviation | 0.007454 | 0.01483 | 0.02097 | 0.02607 | 0.01279 |
| mia_auc_group_gap | 0.0089 | 0.02296 | 0.003226 | 2.958e-05 | 0.00987 |
| aia_member_gap | 0.001853 | 0.0002059 | -0.008118 | -0.004559 | -0.006471 |

## 5b. Membership-attack AUC by sensitive group (pooled over folds)

Every real row is a non-member exactly once (its own held-out fold); members are pooled over folds. Scores are distances to each fold's own synthetic data.

| group | members | non-members | AUC | 95% CI |
|---|---:|---:|---:|---|
| Female | 8355 | 3315 | 0.5073 | [0.4963, 0.5188] |
| Male | 16645 | 6685 | 0.5073 | [0.4979, 0.5164] |

Gap [np.str_('Female'), np.str_('Male')]: 2.671e-05; 95% CI of the signed difference [-0.013169050065253025, 0.013314403332706792] -> not significant.

## 6. Acceptance thresholds (judged on fold means)

| constraint | mean | threshold | valid folds | folds satisfying | status | reason |
|---|---:|---:|---:|---:|---|---|
| max_mean_ks | 0.02453 | 0.1 | 5/5 | 5 | **PASS** |  |
| max_tstr_drop | 0.0123 | 0.1 | 5/5 | 5 | **PASS** |  |
| max_demographic_parity_diff | 0.09686 | 0.15 | 5/5 | 5 | **PASS** |  |
| max_mia_auc | 0.508 | 0.6 | 5/5 | 5 | **PASS** |  |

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
        "train": 8000,
        "test": 2000
      },
      {
        "train": 8000,
        "test": 2000
      },
      {
        "train": 8000,
        "test": 2000
      },
      {
        "train": 8000,
        "test": 2000
      },
      {
        "train": 8000,
        "test": 2000
      }
    ],
    "ci_level": 0.95,
    "seed_per_fold": "model seed = sample seed = evaluation seed = 42 + fold",
    "n_synthetic_per_fold": "len(fold-train)",
    "test_indices": [
      [
        2,
        5,
        7,
        18,
        23,
        24,
        27,
        34,
        38,
        42,
        46,
        49,
        53,
        55,
        61,
        67,
        77,
        85,
        96,
        97,
        101,
        108,
        118,
        126,
        127,
        129,
        135,
        142,
        147,
        150,
        152,
        153,
        174,
        179,
        180,
        189,
        191,
        196,
        197,
        199,
        200,
        209,
        215,
        220,
        222,
        234,
        235,
        245,
        248,
        250,
        254,
        255,
        258,
        268,
        276,
        278,
        287,
        288,
        291,
        295,
        297,
        299,
        301,
        316,
        319,
        320,
        325,
        329,
        336,
        344,
        349,
        351,
        354,
        356,
        363,
        368,
        374,
        378,
        381,
        387,
        389,
        390,
        391,
        392,
        393,
        396,
        400,
        406,
        413,
        421,
        426,
        427,
        433,
        434,
        437,
        443,
        444,
        445,
        447,
        448,
        449,
        462,
        464,
        469,
        474,
        479,
        481,
        482,
        486,
        489,
        493,
        494,
        499,
        500,
        508,
        510,
        514,
        520,
        526,
        527,
        531,
        535,
        536,
        537,
        538,
        540,
        549,
        554,
        561,
        565,
        568,
        569,
        571,
        578,
        583,
        585,
        594,
        597,
        608,
        609,
        612,
        625,
        639,
        641,
        643,
        645,
        647,
        661,
        663,
        668,
        672,
        673,
        678,
        684,
        686,
        691,
        706,
        711,
        724,
        732,
        735,
        738,
        739,
        746,
        749,
        751,
        760,
        761,
        780,
        793,
        794,
        795,
        798,
        810,
        815,
        819,
        820,
        822,
        824,
        828,
        839,
        842,
        846,
        856,
        858,
        860,
        865,
        868,
        884,
        901,
        906,
        911,
        913,
        914,
        918,
        925,
        929,
        933,
        939,
        942,
        946,
        947,
        961,
        966,
        971,
        987,
        995,
        998,
        1000,
        1001,
        1006,
        1010,
        1026,
        1030,
        1034,
        1035,
        1038,
        1039,
        1044,
        1045,
        1052,
        1055,
        1063,
        1067,
        1075,
        1078,
        1080,
        1083,
        1088,
        1089,
        1097,
        1104,
        1109,
        1111,
        1121,
        1128,
        1130,
        1135,
        1141,
        1142,
        1145,
        1146,
        1148,
        1158,
        1162,
        1164,
        1171,
        1176,
        1177,
        1180,
        11
```
