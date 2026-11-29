# Cross-validation report: `heart` (mode `both`)

Protocol: **5-fold cross-validation**, joint (joint stratification), random_state 42. Each fold fits an independent model on that fold's training rows only and is evaluated on that fold's held-out rows.

## 1. Executive summary

- Acceptance (judged on fold means): **PASS**
- Mean KS: synthetic 0.1143 +- 0.01931 (5/5 valid folds)
- TSTR accuracy: synthetic 0.7823 +- 0.03062 (5/5 valid folds); real data 0.8052
- TSTR ROC-AUC: synthetic 0.862 +- 0.03905 (5/5 valid folds); real data 0.8891
- Demographic-parity gap: synthetic 0.1628 +- 0.09556 (5/5 valid folds); real data 0.2609
- Equalized-odds gap: synthetic 0.1594 +- 0.06691 (5/5 valid folds); real data 0.1424
- MIA AUC: synthetic 0.5618 +- 0.04046 (5/5 valid folds)
- Fairness losses (adversary + MMD + HSIC) in the selected checkpoints: fold 0: full (100%), fold 1: full (100%), fold 2: full (100%), fold 3: full (100%), fold 4: full (100%)

## 2. Folds

| fold | train rows | held-out rows | model epochs run | acceptance |
|---:|---:|---:|---:|---|
| 0 | 242 | 61 | 121 | PASS |
| 1 | 242 | 61 | 121 | FAIL |
| 2 | 242 | 61 | 121 | FAIL |
| 3 | 243 | 60 | 127 | FAIL |
| 4 | 243 | 60 | 121 | PASS |

## 3. Aggregate comparison (mean +- std across folds)

### Fidelity

| Metric | Synthetic | Valid folds | 95% interval (synthetic) |
|---|---:|---:|---|
| Mean KS | 0.1143 +- 0.01931 | 5/5 | [0.09033, 0.1383] |
| Max KS | 0.1895 +- 0.05755 | 5/5 | [0.1181, 0.261] |
| Mean TVD | 0.0612 +- 0.01294 | 5/5 | [0.04513, 0.07727] |
| Correlation difference | 0.1658 +- 0.03829 | 5/5 | [0.1182, 0.2133] |
| Sensitive-attribute consistency | 0.6146 +- 0.04351 | 5/5 | [0.5606, 0.6686] |

### Utility

| Metric | Real data | Synthetic | Difference | Valid folds | 95% interval (synthetic) |
|---|---:|---:|---:|---:|---|
| TSTR accuracy | 0.8052 +- 0.03407 | 0.7823 +- 0.03062 | -0.02295 | 5/5 | [0.7443, 0.8203] |
| TSTR macro-F1 | 0.8038 +- 0.03398 | 0.7793 +- 0.02906 | -0.02449 | 5/5 | [0.7432, 0.8154] |
| TSTR ROC-AUC | 0.8891 +- 0.02198 | 0.862 +- 0.03905 | -0.02714 | 5/5 | [0.8135, 0.9105] |
| TRTR - TSTR accuracy | N/A +- N/A | 0.02295 +- 0.04475 | N/A | 5/5 | [-0.03261, 0.07851] |

### Fairness

| Metric | Real data | Synthetic | Difference | Valid folds | 95% interval (synthetic) |
|---|---:|---:|---:|---:|---|
| Demographic-parity gap | 0.2609 +- 0.06242 | 0.1628 +- 0.09556 | -0.09808 | 5/5 | [0.04416, 0.2815] |
| Equal-opportunity gap | 0.0298 +- 0.01798 | 0.1311 +- 0.09563 | 0.1013 | 5/5 | [0.01233, 0.2498] |
| Equalized-odds gap | 0.1424 +- 0.07635 | 0.1594 +- 0.06691 | 0.01698 | 5/5 | [0.07631, 0.2425] |
| Label parity gap (data-level) | 0.2955 +- 0.01062 | 0.06751 +- 0.03824 | -0.228 | 5/5 | [0.02003, 0.115] |

### Privacy

| Metric | Synthetic | Valid folds | 95% interval (synthetic) |
|---|---:|---:|---|
| Exact row-match rate | 0 +- 0 | 5/5 | [0, 0] |
| MIA AUC | 0.5618 +- 0.04046 | 5/5 | [0.5115, 0.612] |
| MIA advantage | 0.1235 +- 0.08092 | 5/5 | [0.02307, 0.224] |
| |MIA AUC - 0.5| | 0.06177 +- 0.04046 | 5/5 | [0.01153, 0.112] |
| MIA AUC gap between groups | 0.07223 +- 0.07318 | 5/5 | [-0.01863, 0.1631] |
| Attribute-inference member gap | -0.001382 +- 0.06526 | 5/5 | [-0.08241, 0.07965] |

Interval method: 95% t-interval mean +- t(n_valid-1) * sd / sqrt(n_valid) over valid folds. Folds overlap in training data, so fold values are correlated and this interval is optimistic (too narrow).

## 4. Per-fold values

| metric | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 |
|---|---:|---:|---:|---:|---:|
| mean_ks | 0.1143 | 0.0953 | 0.09872 | 0.1436 | 0.1196 |
| max_ks | 0.1937 | 0.1735 | 0.1431 | 0.2862 | 0.1512 |
| mean_tvd | 0.0551 | 0.05551 | 0.05622 | 0.05484 | 0.08434 |
| correlation_difference | 0.1587 | 0.1158 | 0.2223 | 0.174 | 0.1581 |
| sensitive_consistency | 0.5744 | 0.5702 | 0.6116 | 0.6667 | 0.6502 |
| exact_row_match_rate | 0 | 0 | 0 | 0 | 0 |
| tstr_score | 0.8033 | 0.7377 | 0.7705 | 0.8167 | 0.7833 |
| tstr_f1_macro | 0.7967 | 0.7371 | 0.7704 | 0.8141 | 0.7783 |
| tstr_roc_auc | 0.8371 | 0.842 | 0.8728 | 0.9258 | 0.832 |
| tstr_drop | 0.01639 | 0.03279 | 0.06557 | -0.05 | 0.05 |
| demographic_parity_diff | 0.1416 | 0.0122 | 0.2598 | 0.2246 | 0.1759 |
| equal_opportunity_diff | 0.1478 | 0.2727 | 0.02609 | 0.06087 | 0.1478 |
| equalized_odds_diff | 0.1478 | 0.2727 | 0.1333 | 0.09524 | 0.1478 |
| label_parity_diff | 0.06759 | 0.1059 | 0.03382 | 0.1053 | 0.02494 |
| mia_auc | 0.5912 | 0.6001 | 0.5039 | 0.5367 | 0.5769 |
| mia_advantage | 0.1825 | 0.2002 | 0.007794 | 0.07333 | 0.1539 |
| mia_auc_deviation | 0.09124 | 0.1001 | 0.003897 | 0.03667 | 0.07694 |
| mia_auc_group_gap | 0.001571 | 0.001606 | 0.1754 | 0.08553 | 0.09703 |
| aia_member_gap | 0.02583 | 0.006717 | -0.02295 | 0.08026 | -0.09676 |

## 5b. Membership-attack AUC by sensitive group (pooled over folds)

Every real row is a non-member exactly once (its own held-out fold); members are pooled over folds. Scores are distances to each fold's own synthetic data.

| group | members | non-members | AUC | 95% CI |
|---|---:|---:|---:|---|
| female | 330 | 97 | 0.5475 | [0.4899, 0.5967] |
| male | 697 | 206 | 0.5746 | [0.5298, 0.6081] |

Gap [np.str_('male'), np.str_('female')]: 0.02711; 95% CI of the signed difference [-0.03682577236342421, 0.09505435620069885] -> not significant.

## 6. Acceptance thresholds (judged on fold means)

| constraint | mean | threshold | valid folds | folds satisfying | status | reason |
|---|---:|---:|---:|---:|---|---|
| max_mean_ks | 0.1143 | 0.12 | 5/5 | 4 | **PASS** |  |
| max_tstr_drop | 0.02295 | 0.1 | 5/5 | 5 | **PASS** |  |
| max_demographic_parity_diff | 0.1628 | 0.2 | 5/5 | 3 | **PASS** |  |
| max_mia_auc | 0.5618 | 0.6 | 5/5 | 4 | **PASS** |  |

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
        "train": 242,
        "test": 61
      },
      {
        "train": 242,
        "test": 61
      },
      {
        "train": 242,
        "test": 61
      },
      {
        "train": 243,
        "test": 60
      },
      {
        "train": 243,
        "test": 60
      }
    ],
    "ci_level": 0.95,
    "seed_per_fold": "model seed = sample seed = evaluation seed = 42 + fold",
    "n_synthetic_per_fold": "len(fold-train)",
    "test_indices": [
      [
        1,
        2,
        11,
        13,
        19,
        21,
        23,
        27,
        32,
        39,
        41,
        43,
        47,
        50,
        53,
        66,
        80,
        87,
        90,
        93,
        97,
        98,
        101,
        115,
        121,
        127,
        133,
        134,
        140,
        142,
        143,
        147,
        150,
        154,
        156,
        167,
        170,
        185,
        188,
        199,
        205,
        207,
        209,
        217,
        222,
        223,
        233,
        238,
        244,
        247,
        254,
        264,
        267,
        269,
        272,
        282,
        290,
        295,
        296,
        299,
        301
      ],
      [
        3,
        14,
        22,
        25,
        29,
        33,
        42,
        46,
        60,
        63,
        64,
        65,
        67,
        76,
        78,
        85,
        112,
        113,
        118,
        119,
        122,
        124,
        128,
        131,
        139,
        146,
        149,
        152,
        160,
        162,
        168,
        169,
        172,
        174,
        175,
        177,
        195,
        201,
        203,
        206,
        216,
        218,
        219,
        227,
        234,
        237,
        243,
        250,
        252,
        253,
        257,
        259,
        263,
        268,
        270,
        271,
        274,
        280,
        287,
        294,
        297
      ],
      [
        0,
        4,
        5,
        6,
        12,
        15,
        16,
        18,
        20,
        36,
        38,
        44,
        49,
        54,
        55,
        56,
        68,
        70,
        72,
        73,
        77,
        79,
        91,
        99,
        100,
        102,
        104,
        105,
        114,
        125,
        129,
        132,
        135,
        136,
        138,
        144,
        145,
        151,
        158,
        171,
        176,
        178,
        182,
        189,
        192,
        202,
        208,
        210,
        213,
        225,
        229,
        232,
        241,
        246,
        248,
        255,
        258,
        279,
        291,
        292,
        302
      ],
      [
        7,
        8,
        9,
        10,
        17,
        26,
        30,
        31,
        35,
        37,
        45,
        51,
        52,
        58,
        69,
        74,
        82,
        83,
        84,
        89,
        92,
        106,
        107,
        108,
        110,
        117,
        137,
        141,
        148,
        153,
        157,
        165,
        173,
        180,
        181,
        183,
        186,
        197,
        198,
        204,
        215,
        220,
        221,
        224,
        228,
        230,
        236,
        239,
        240,
        242,
        260,
        261,
        262,
        265,
        266,
        285,
        286,
        288,
        289,
        300
      ],
      [
        24,
        28,
        34,
        40,
        48,
        57,
        59,
        61,
        62,
        71,
        75,
        81,
        86,
        
```
