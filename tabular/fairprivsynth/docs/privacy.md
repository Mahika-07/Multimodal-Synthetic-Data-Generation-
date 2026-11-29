# Privacy

**Type: concepts, then technical reference.** This page explains how synthetic data relate to privacy, what
FairPrivSynth's privacy mechanism (the *adaptive latent noise*) does, how privacy is measured, and how to read the
results. [Technical details](#technical-details) has the formulas.

> **No privacy guarantee.** The adaptive latent noise is a heuristic that reduces how closely synthetic records follow
> individual training records. It is **not** differential privacy and gives no formal guarantee. The built-in attacks
> measure particular risks on a particular split; passing them does not prove that the data are anonymous.

## Privacy and synthetic data

Removing names from a table does not make it anonymous: a rare combination such as "age 87, postcode X, rare
diagnosis" can identify a person. Synthetic data avoid copying real rows, but they are produced by a model trained on
real rows, and a model can **memorise**: a synthetic row may end up almost identical to a real person's row, or the
synthetic data may reveal whether someone's record was used. Synthetic data therefore reduce, but do not remove,
privacy risk. Three questions matter:

* **Membership:** can someone tell whether a particular person's record was in the training data? (Knowing that
  someone is in a hospital's cancer registry already discloses something.)
* **Attributes:** can someone learn a sensitive property of a person from the synthetic data, beyond what is
  generally true for people like them?
* **Near copies:** do synthetic rows reproduce real rows exactly or almost exactly?

## The adaptive latent noise, intuitively

Turned on by the modes `"privacy"` and `"both"` (`privacy.enabled=True`); available for both backends and combinable
with the fairness penalties.

**Latent representation.** Both generators summarise each training record in a short list of numbers, its *latent
code* ([backends.md](backends.md)). Synthetic rows are made by decoding codes near the stored codes of the training
records (the *latent bank*). If the stored codes are exact, synthetic rows can land very close to real records.

**Latent noise.** After training, FairPrivSynth adds random noise **once** to every stored code. The synthetic rows
are generated from these blurred codes, so they follow the training records less precisely.

**Adaptive.** The amount of noise differs between records. A record in a crowded region (many similar records) is
already hard to single out, so it gets little noise; an unusual record (few similar ones), the kind that is easiest
to identify, gets more. Each record's noise is proportional to its average distance to its **`k` nearest
neighbouring records** in code space: `privacy.k` is that neighbourhood size (default 10), and the multiplier
`privacy.target_sigma` sets the overall level (default 0.05, or a preset for the benchmark dataset names).

**The trade-off.** Noise moves synthetic rows away from the real records they came from. That is the point for
privacy, but it also blurs real patterns, so fidelity and usefulness usually decrease as the noise grows. How much
depends on the data. Measure it on yours without retraining:

```python
from fairprivsynth import DatasetSpec, SynthConfig, TabularSynthesizer
from fairprivsynth.datasets import make_sample_dataset

df = make_sample_dataset(n=800, seed=0)
spec = DatasetSpec(label="approved", sensitive="sex")
syn = TabularSynthesizer(spec, SynthConfig(mode="privacy", random_state=0)).fit(df, holdout_size=0.25)
report = syn.evaluate(noise_levels=[0, 0.1, 0.5, 1.0])         # re-noises the stored codes; no retraining
for row in report.noise_tradeoff["rows"]:
    print(row["target_sigma"], round(row["mia_auc"], 3), round(row["tstr_score"], 3), round(row["mean_ks"], 3))
```

**Output** (noise level, membership-attack AUC, TSTR accuracy, mean KS):

```text
0.0 0.64 0.7 0.118
0.05 0.642 0.695 0.115
0.1 0.64 0.67 0.113
0.5 0.515 0.705 0.122
1.0 0.535 0.635 0.125
```

Each line is one noise level; the fitted model's own level (here the default 0.05) is always included. In this run
the attack drops to near guessing from level 0.5 on, while accuracy and fidelity move only a little; at 1.0 accuracy
falls. These are single-split numbers on 800 rows, so differences of a few hundredths are noise. On other data the
curve can look very different. `syn.with_privacy_noise(target_sigma=0.5)` returns a copy re-noised at a chosen level. Both need the
training rows in memory, so they are not available after loading a saved model.

**Options.** `privacy.group_calibration` multiplies the noise per sensitive group, so that no group is estimated to
be more exposed than the least exposed one (`"manual"` with your own multipliers, or `"nn_ratio"` / `"val_auc"` to
search them on training-side data). `privacy.noise_shape="fixed"` gives every record the same, average noise: an
experimental control to compare adaptive with uniform noise, not a recommended setting.

### What the noise does not cover

The noise is applied to the stored codes only. These parts come from the training rows **without** noise:

* with the default `generation.sensitive_strategy="anchor"`, each synthetic row copies the sensitive value of the
  training record it was generated from, and with the `hybrid` / `anchor` label strategies possibly its label
  (`sensitive_strategy="marginal"`, used by the `vae` and `copula` presets, draws the sensitive value instead);
* preprocessing statistics (category lists, ranges, quantiles) and the copula's empirical marginals;
* the copula backend's chained target model and its residual pool, and the label-repair group classifier.

Rare categories and extreme values seen in training can therefore appear in the synthetic data even with noise
([data.md](data.md#missing-values-constant-columns-and-rare-categories)).

## How privacy is measured

Every evaluation attacks the synthetic data. **Members** are the training rows; **non-members** are held-out real
rows the generator never saw. If an attack cannot tell the two apart, it found no sign that the synthetic data reveal
which people were used.

* **Membership inference attack (MIA).** For each candidate person, the attacker finds the closest synthetic row and
  guesses "was in the training data" when it is very close. The **AUC** (area under the ROC curve) scores how well
  this separates members from non-members: **0.5 is guessing**, 1.0 a perfect attack. The **advantage**
  `max(0, 2·AUC − 1)` rescales it from 0 (guessing) to 1. The attack is also run within each sensitive group to see
  whether some groups are more exposed.
* **Attribute inference.** The attacker trains a model on the synthetic data to guess the sensitive attribute of real
  people. Guessing well for everyone is ordinary statistics (the data reveal what is typical). What matters is the
  **member gap**: how much better the guess is for people who *were* in the training data than for people who were
  not. A clearly positive gap suggests individual information leaked.
* **Nearest-record disclosure.** Distances from each synthetic row to its closest training record, compared with the
  distances of unseen real rows to the training records. Synthetic rows that sit much closer to training records than
  unseen real people do are a warning sign of near copies. The numbers are in the `nn_disclosure` part of the JSON
  report.
* **Exact row matching.** The share of synthetic rows that are identical to a training row
  (`exact_row_match_rate`). Compare it with how often real rows duplicate each other: in data with many identical
  rows, matches can happen by chance.

### Interpreting privacy results

* **AUC near 0.5 with a confidence interval that includes 0.5**: this attack could not distinguish members on this
  split. It does **not** prove privacy: a stronger attack, another split or another seed may succeed, and an attack
  that singles out a few people can hide inside an average near 0.5. The report's ROC figure shows the low
  false-alarm region where such cases would appear.
* **AUC clearly above 0.5** (interval above 0.5): synthetic rows sit closer to training records than to unseen ones.
  Consider more noise (`target_sigma`), drawing the sensitive value (`sensitive_strategy="marginal"`), fewer
  generated rows, or not releasing the data.
* **AUC clearly below 0.5** is unusual: unseen records look more like the synthetic data than training records do.
  It is reported as `mia_auc_deviation`.
* **Small data make the attacks noisy.** With 50 members and 50 non-members the AUC's interval is about ±0.1. Use
  cross-validation and several seeds ([cross_validation.md](cross_validation.md)).
* Read privacy together with fidelity and usefulness: perfectly private noise is useless data.

## Limitations

* **Not differential privacy**, no formal guarantee; the noise level is a tuning parameter, not a privacy budget.
* **The attacks are a sample of possible attacks**, run on one split. Linkage with outside data, attacks with
  knowledge of the generator, and attacks on the saved model are not tested.
* **Parts of the pipeline are not noised** (above), including copied sensitive values with the default strategy.
* **The saved model is sensitive** (below).
* **Small groups** (rare categories, small sensitive groups) are both harder to protect and harder to measure.

## Saved models and privacy

A saved model directory contains information derived from the training data: the latent bank (one latent per
training record, with that record's real label and sensitive value; noised latents when the adaptive noise is on),
preprocessing statistics (category lists, ranges, quantiles), the copula's empirical marginals (sorted training
values), and the label-repair and chained-target models. Treat a saved model like the training data and share the
synthetic CSV, not the model. Joblib files are pickles: only load directories you trust. See
[saving_and_loading.md](saving_and_loading.md).

## Responsible use

Sensitive attributes (sex, race, health status, ...) are processed as data. Using them to measure or reduce
disparities requires collecting and handling them, which carries legal and ethical obligations that the library
cannot assess. Check the legal basis for processing them, document the purpose, and do not release synthetic data
derived from personal data without an assessment of re-identification risk that goes beyond the built-in attacks.

---

## Technical details

### Adaptive latent noise

After training, every training record is encoded to its latent mean `z_i`, and Gaussian noise is added once:
`z̃_i = z_i + N(0, s_i² I)` with `s_i = σ · min(d_i, P95(d))`, where `d_i` is the mean distance of `z_i` to its `k`
nearest latent neighbours (itself included, as in the original implementation), σ = `privacy.target_sigma` and
`k` = `privacy.k`. Records in sparse regions of the latent space receive more noise. Synthetic rows are generated
from these noised latents (the latent bank), which is noised once at fit time and never re-noised, because averaging
independent re-noisings of the same records would weaken the noise. Implementation: `fairprivsynth/privacy/noise.py`.

**Presets.** `target_sigma=None` / `k=None` use a preset when `DatasetSpec.name` is one of the benchmark datasets
(`PRIVACY_PRESETS`): adult and compas σ 0.05, k 10; german 0.09, 15; heart 0.12, 20; cirrhosis 0.15, 25.
Any other name uses σ 0.05, k 10. The presets were chosen for those datasets; they are not recommendations
for other data.

**Fixed noise.** `noise_shape="fixed"` sets every `s_i` to the mean of the adaptive scales (an ablation control; not
combinable with group calibration).

**Group calibration.** `group_calibration` multiplies each `s_i` by a factor for the record's sensitive group:
`"manual"` uses `group_sigma_multipliers` (missing groups 1); `"nn_ratio"` and `"val_auc"` search factors from
`calibration_grid` on training-side data only, so that no group is estimated to be more exposed than the least exposed
one. It is not part of either preset: in the authors' 3-seed study it did not beat uniform noise at matched utility.

**Generation-time noise** (`generation.noise_scale`) is separate: drawn fresh for every synthetic row by the
`interpolation` and `jitter` samplers ([methodology.md](methodology.md#6-generation-generationpy)). It varies the
output but, because it is fresh each time, it is not a privacy mechanism.

### Privacy evaluation

Every evaluation runs a set of attacks on one dataset, split and seed (`fairprivsynth/evaluation/privacy.py`).

**Threat model.** The adversary holds the released synthetic table (no access to the generator) and, for membership
inference, candidate real records. Members are the training rows; non-members are held-out real rows the generator
never saw. Without held-out rows (or, after `load`, without `train=`), no attack is run and the report says so.

| Metric | Attack / diagnostic | Reading |
|---|---|---|
| `mia_auc`, `mia_advantage` | Distance-to-closest-record membership inference: score = −(distance of a candidate record to its closest synthetic record) in the encoded feature + label + sensitive space; equal-size random samples of members and non-members; nothing is trained, so there is no attack-training leakage. Bootstrap 95% CI | AUC 0.5 = chance; `advantage = max(0, 2·AUC − 1)`; `significant_above_chance` only when the CI excludes 0.5 |
| `mia_auc_group_gap` | The same attack within each sensitive group | unequal exposure across groups |
| `aia_member_gap` | Attribute inference: a random forest trained only on synthetic rows predicts the sensitive attribute; accuracy on members minus accuracy on non-members (bootstrap CI) | > 0 suggests record-level leakage; accuracy above the majority baseline alone is ordinary statistical inference |
| `exact_row_match_rate` | Share of synthetic rows equal to a training row (floats rounded to 6 decimals) | compare with how often real rows duplicate each other |

**Nearest-record diagnostics** (`report.privacy["empirical"]["nn_disclosure"]`): median and 5th-percentile distance
from synthetic rows to their closest training record, the median leave-one-out distance between training records,
the median distance from held-out rows to the training records, and the share of synthetic rows within 1e-6 of a
training record, all in the same encoded space as the membership attack.

Saved reports include the membership-attack ROC curves, overall and per sensitive group
([evaluation.md](evaluation.md#figures)). Estimates on small data are noisy (see the confidence intervals). Results
apply to the evaluated split and seed; use cross-validation and several seeds for stable numbers.
