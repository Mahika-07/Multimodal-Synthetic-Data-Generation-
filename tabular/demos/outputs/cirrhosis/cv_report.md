# Cross-validation report: `cirrhosis` (mode `both`)

Protocol: **5-fold cross-validation**, joint (joint stratification), random_state 42. Each fold fits an independent model on that fold's training rows only and is evaluated on that fold's held-out rows.

## 1. Executive summary

- Acceptance (judged on fold means): **PASS**
- Mean KS: synthetic 0.1104 +- 0.00559 (5/5 valid folds)
- TSTR accuracy: synthetic 0.7441 +- 0.01248 (5/5 valid folds); real data 0.7535
- TSTR ROC-AUC: synthetic 0.7868 +- 0.03955 (5/5 valid folds); real data 0.8172
- Demographic-parity gap: synthetic 0.2345 +- 0.1553 (5/5 valid folds); real data 0.1448
- Equalized-odds gap: synthetic 0.3191 +- 0.1372 (5/5 valid folds); real data 0.3428
- MIA AUC: synthetic 0.5283 +- 0.04362 (5/5 valid folds)
- Fairness losses (adversary + MMD + HSIC) in the selected checkpoints: fold 0: full (100%), fold 1: full (100%), fold 2: full (100%), fold 3: full (100%), fold 4: full (100%)

## 2. Folds

| fold | train rows | held-out rows | model epochs run | acceptance |
|---:|---:|---:|---:|---|
| 0 | 334 | 84 | 121 | PASS |
| 1 | 334 | 84 | 121 | PASS |
| 2 | 334 | 84 | 126 | PASS |
| 3 | 335 | 83 | 128 | PASS |
| 4 | 335 | 83 | 125 | FAIL |

## 3. Aggregate comparison (mean +- std across folds)

### Fidelity

| Metric | Synthetic | Valid folds | 95% interval (synthetic) |
|---|---:|---:|---|
| Mean KS | 0.1104 +- 0.00559 | 5/5 | [0.1034, 0.1173] |
| Max KS | 0.1592 +- 0.02405 | 5/5 | [0.1293, 0.1891] |
| Mean TVD | 0.06316 +- 0.01771 | 5/5 | [0.04117, 0.08515] |
| Correlation difference | 0.164 +- 0.02547 | 5/5 | [0.1323, 0.1956] |
| Sensitive-attribute consistency | 0.9115 +- 0.01285 | 5/5 | [0.8955, 0.9274] |

### Utility

| Metric | Real data | Synthetic | Difference | Valid folds | 95% interval (synthetic) |
|---|---:|---:|---:|---:|---|
| TSTR accuracy | 0.7535 +- 0.03868 | 0.7441 +- 0.01248 | -0.009466 | 5/5 | [0.7286, 0.7596] |
| TSTR macro-F1 | 0.7271 +- 0.04452 | 0.7168 +- 0.009511 | -0.01032 | 5/5 | [0.705, 0.7286] |
| TSTR ROC-AUC | 0.8172 +- 0.04086 | 0.7868 +- 0.03955 | -0.03037 | 5/5 | [0.7377, 0.8359] |
| TRTR - TSTR accuracy | N/A +- N/A | 0.009466 +- 0.04248 | N/A | 5/5 | [-0.04328, 0.06221] |

### Fairness

| Metric | Real data | Synthetic | Difference | Valid folds | 95% interval (synthetic) |
|---|---:|---:|---:|---:|---|
| Demographic-parity gap | 0.1448 +- 0.1742 | 0.2345 +- 0.1553 | 0.08963 | 5/5 | [0.0416, 0.4273] |
| Equal-opportunity gap | 0.2322 +- 0.1059 | 0.1889 +- 0.1464 | -0.04328 | 5/5 | [0.007126, 0.3707] |
| Equalized-odds gap | 0.3428 +- 0.1839 | 0.3191 +- 0.1372 | -0.02376 | 5/5 | [0.1487, 0.4894] |
| Label parity gap (data-level) | 0.1781 +- 0.02207 | 0.1072 +- 0.1382 | -0.07095 | 5/5 | [-0.06441, 0.2788] |

### Privacy

| Metric | Synthetic | Valid folds | 95% interval (synthetic) |
|---|---:|---:|---|
| Exact row-match rate | 0 +- 0 | 5/5 | [0, 0] |
| MIA AUC | 0.5283 +- 0.04362 | 5/5 | [0.4741, 0.5825] |
| MIA advantage | 0.06722 +- 0.07309 | 5/5 | [-0.02352, 0.158] |
| |MIA AUC - 0.5| | 0.03893 +- 0.03176 | 5/5 | [-0.0005039, 0.07837] |
| MIA AUC gap between groups | 0.1173 +- 0.05745 | 5/5 | [0.04593, 0.1886] |
| Attribute-inference member gap | 0.009009 +- 0.01618 | 5/5 | [-0.01108, 0.02909] |

Interval method: 95% t-interval mean +- t(n_valid-1) * sd / sqrt(n_valid) over valid folds. Folds overlap in training data, so fold values are correlated and this interval is optimistic (too narrow).

## 4. Per-fold values

| metric | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 |
|---|---:|---:|---:|---:|---:|
| mean_ks | 0.1093 | 0.1148 | 0.1014 | 0.1153 | 0.1111 |
| max_ks | 0.1544 | 0.1813 | 0.1217 | 0.1791 | 0.1595 |
| mean_tvd | 0.08498 | 0.07802 | 0.0576 | 0.04297 | 0.05224 |
| correlation_difference | 0.1944 | 0.1858 | 0.1435 | 0.1366 | 0.1595 |
| sensitive_consistency | 0.9072 | 0.9251 | 0.9251 | 0.8985 | 0.9015 |
| exact_row_match_rate | 0 | 0 | 0 | 0 | 0 |
| tstr_score | 0.7262 | 0.75 | 0.7381 | 0.747 | 0.759 |
| tstr_f1_macro | 0.704 | 0.7162 | 0.7188 | 0.7145 | 0.7305 |
| tstr_roc_auc | 0.8164 | 0.8179 | 0.7218 | 0.7984 | 0.7797 |
| tstr_drop | 0.05952 | 0.04762 | -0.03571 | 0 | -0.0241 |
| demographic_parity_diff | 0.1244 | 0.04444 | 0.3467 | 0.2333 | 0.4234 |
| equal_opportunity_diff | 0.02857 | 0.3714 | 0.2074 | 0.05556 | 0.2815 |
| equalized_odds_diff | 0.07979 | 0.3714 | 0.3333 | 0.3958 | 0.4149 |
| label_parity_diff | 0.01416 | 0.03638 | 0.3499 | 0.087 | 0.04856 |
| mia_auc | 0.4983 | 0.5869 | 0.5492 | 0.4751 | 0.532 |
| mia_advantage | 0 | 0.1738 | 0.09836 | 0 | 0.06402 |
| mia_auc_deviation | 0.001701 | 0.08688 | 0.04918 | 0.02489 | 0.03201 |
| mia_auc_group_gap | 0.08447 | 0.1131 | 0.06538 | 0.214 | 0.1094 |
| aia_member_gap | 0.001136 | 0.02364 | 0.001136 | -0.009248 | 0.02838 |

## 5b. Membership-attack AUC by sensitive group (pooled over folds)

Every real row is a non-member exactly once (its own held-out fold); members are pooled over folds. Scores are distances to each fold's own synthetic data.

| group | members | non-members | AUC | 95% CI |
|---|---:|---:|---:|---|
| female | 1267 | 374 | 0.5371 | [0.5048, 0.5671] |
| male | 150 | 44 | 0.6321 | [0.5525, 0.7232] |

Gap [np.str_('male'), np.str_('female')]: 0.09505; 95% CI of the signed difference [0.013611378479066197, 0.1934751669628173] -> significant.

## 6. Acceptance thresholds (judged on fold means)

| constraint | mean | threshold | valid folds | folds satisfying | status | reason |
|---|---:|---:|---:|---:|---|---|
| max_mean_ks | 0.1104 | 0.15 | 5/5 | 5 | **PASS** |  |
| max_tstr_drop | 0.009466 | 0.1 | 5/5 | 5 | **PASS** |  |
| max_demographic_parity_diff | 0.2345 | 0.4 | 5/5 | 4 | **PASS** |  |
| max_mia_auc | 0.5283 | 0.6 | 5/5 | 5 | **PASS** |  |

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
        "train": 334,
        "test": 84
      },
      {
        "train": 334,
        "test": 84
      },
      {
        "train": 334,
        "test": 84
      },
      {
        "train": 335,
        "test": 83
      },
      {
        "train": 335,
        "test": 83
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
        20,
        27,
        29,
        36,
        41,
        45,
        48,
        49,
        53,
        57,
        63,
        71,
        74,
        78,
        81,
        86,
        99,
        105,
        108,
        111,
        121,
        123,
        125,
        134,
        139,
        147,
        149,
        158,
        166,
        169,
        170,
        174,
        175,
        178,
        181,
        182,
        183,
        186,
        189,
        190,
        194,
        198,
        199,
        207,
        210,
        215,
        223,
        225,
        227,
        229,
        240,
        241,
        247,
        248,
        254,
        275,
        276,
        290,
        293,
        303,
        304,
        325,
        346,
        350,
        351,
        353,
        354,
        355,
        364,
        372,
        375,
        378,
        382,
        383,
        384,
        399,
        400,
        402,
        407,
        411,
        412
      ],
      [
        15,
        19,
        23,
        25,
        26,
        35,
        38,
        42,
        46,
        52,
        65,
        67,
        69,
        72,
        73,
        80,
        85,
        88,
        93,
        94,
        96,
        100,
        101,
        107,
        116,
        122,
        130,
        133,
        138,
        141,
        142,
        144,
        150,
        153,
        155,
        172,
        173,
        176,
        184,
        191,
        192,
        205,
        209,
        218,
        219,
        221,
        226,
        228,
        233,
        236,
        246,
        249,
        250,
        251,
        257,
        265,
        268,
        274,
        279,
        280,
        281,
        286,
        287,
        291,
        294,
        295,
        311,
        315,
        316,
        330,
        337,
        340,
        341,
        344,
        349,
        352,
        362,
        371,
        373,
        376,
        385,
        393,
        395,
        401
      ],
      [
        9,
        10,
        21,
        22,
        31,
        32,
        39,
        56,
        59,
        66,
        68,
        70,
        75,
        79,
        87,
        90,
        98,
        102,
        106,
        110,
        114,
        117,
        118,
        127,
        128,
        129,
        131,
        132,
        135,
        137,
        146,
        148,
        154,
        161,
        162,
        165,
        179,
        188,
        193,
        195,
        203,
        208,
        217,
        220,
        224,
        234,
        237,
        238,
        243,
        244,
        256,
        270,
        271,
        272,
        278,
        283,
        288,
        296,
        299,
        302,
        307,
        310,
        320,
        326,
        327,
        328,
        332,
        333,
        338,
        339,
        343,
        356,
        360,
        369,
        381,
        389,
        390,
        394,
        398,
        404,
        408,
        409,
        414,
        417
      ],
      [
        0,
        3,
        4,
```
