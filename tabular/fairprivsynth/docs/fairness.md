# Fairness

**Type: concepts, then technical reference.** This page explains what fairness means for synthetic data, what
FairPrivSynth's fairness mechanisms do and how fairness is measured. The [technical details](#technical-details) give
the exact losses, schedules and metric conventions.

> FairPrivSynth provides mechanisms that **encourage** synthetic data, and models trained on them, to depend less on a
> sensitive attribute, and metrics that **measure** the resulting differences between groups. It does **not**
> guarantee fairness or the absence of discrimination. Results depend on the data, the downstream model and the
> fairness definition, so measure them, preferably with cross-validation and several seeds.

## What fairness means here

### A running example

A bank's table of past loan applications has the columns `gender`, `income`, `employment` and `approved`. In the
past, women were approved less often than men with similar incomes. A model trained on this table learns to approve
women less often; synthetic data generated from it contain the same pattern.

* **Bias in a dataset** means a systematic difference between groups that comes from how the data arose, not from a
  legitimate reason: past decisions that disadvantaged a group, measurements that work worse for some people, or
  groups that are under-represented.
* The **sensitive attribute** (also *protected attribute*) is the column that defines the groups to be protected:
  here `gender`; elsewhere ethnicity, age group or disability. FairPrivSynth supports one sensitive attribute with
  two or more groups.
* A **proxy variable** is a column that reveals the sensitive group indirectly. If women in the data tend to work
  part time, `hours worked` is a proxy for `gender`: a model can disadvantage women through it even when `gender`
  itself is removed. Removing the sensitive column alone therefore does not remove the bias.

### Why synthetic data do not remove bias automatically

A generator learns the patterns of its training data, unfair ones included. Without fairness mechanisms, synthetic
data reproduce the group differences of the real data, sometimes in weakened or exaggerated form. Generating new rows
also cannot tell a legitimate difference between groups from an unfair one; that is a judgement about the
application.

### Fairness and usefulness go together

A model that rejects every applicant treats men and women identically and is useless. Fairness metrics must always
be read together with usefulness (utility) metrics: a smaller group gap is only an improvement if the synthetic data
remain useful. FairPrivSynth reports both, each next to a real-data reference.

## What FairPrivSynth can do

All fairness functionality needs a sensitive attribute (`DatasetSpec(sensitive=...)`), which may have more than two
groups. There are three kinds of mechanism; the presets `variant_config("vae", mode)` and
`variant_config("copula", mode)` combine them ([user_guide.md](user_guide.md#named-variants)).

### 1. Fairness penalties during training

Turned on by the modes `"fairness"` and `"both"`. The generator summarises every record in a short internal code
([backends.md](backends.md)). Three additional training objectives ("penalties") push that code to carry less
information about the sensitive group, so that records generated from codes depend less on it:

* **Adversarial penalty.** A second, small network, the *adversary*, tries to guess each record's group from its code
  (and outcome). The encoder is trained to make that guess fail, through a **gradient-reversal layer**: during
  training, the signal that would help the adversary is sent back to the encoder with its sign flipped, so the encoder
  learns the opposite of what helps the adversary. Effect: codes from which the group is hard to predict.
* **Conditional MMD** (maximum mean discrepancy). Compares the codes of different groups *among records with the same
  outcome* (for example, approved men versus approved women) and penalises differences between their distributions.
  Comparing within the same outcome keeps information that is legitimately related to the outcome.
* **HSIC** (Hilbert–Schmidt independence criterion). A measure of statistical dependence between the codes and the
  group; the penalty pushes it towards independence.

Their strengths are set by `fairness.w_adv`, `w_mmd`, `w_hsic` and `strength`. They start at zero and ramp in
during training.

**Limitations.** The penalties act on the internal code, not directly on the output. Proxy columns are rebuilt by the
decoder and can still carry group information, and labels can come from the anchor record. With the default schedule
the penalties may not even be active in the model that training keeps (below). They usually cost some fidelity and
usefulness.

**Is the debiasing actually active?** Training keeps the round that rebuilt the validation rows best. With the
default schedule the penalties ramp in until the last round, so the kept round often comes from before they had any
strength. Every fit records `synthesizer.history["fairness_activity"]`: `off`, `inactive` (less than 5% of the
configured strength in force), `partial` or `full` (at least 95%). Reports warn when it is `inactive` or `partial`.
The fix, used by the presets: `fairness.ramp_epochs=50` and `training.early_stopping_start_epoch="auto"`.

### 2. Choosing the group of each synthetic row

By default each synthetic row copies the sensitive value of the real record ("anchor") it was generated from, so the
synthetic group shares follow the anchors. `generation.sensitive_strategy` can instead **draw** the group:

* `"marginal"`: in the real group proportions, independently of the outcome (used by the presets);
* `"uniform"`: equally often for every group (equal representation);
* `"label_conditional"`: from the real proportions within each outcome, which keeps the real base rates.

Drawing the group breaks the direct copy of a real person's group. Combine it with
`model.decoder_conditions_on_s=True`, set before fitting: the decoder then also receives the drawn group, so proxy
columns (such as working hours) stay consistent with it. The `sensitive_consistency` metric checks this.

### Proxy-aware label repair

`generation.label_repair="proxy"` (used by the presets; **yes/no targets only**) is a final step after generation.
It estimates each synthetic row's group from its other columns, so proxies are taken into account even when the
group was drawn at random, and then adjusts the probabilities of the positive outcome so that they are distributed
alike in every group, before redrawing the labels. `generation.label_repair_strength` sets how far: 0 changes
nothing, 1 aligns the groups fully, above 1 over-corrects. It aims at **demographic parity** (equal rates of positive
outcomes) and changes labels only, so it can cost usefulness. The technical steps are
[below](#label-repair-algorithm-generationlabel_repairproxy).

### Trying it

```python
from fairprivsynth import DatasetSpec, TabularSynthesizer
from fairprivsynth.datasets import make_sample_dataset
from fairprivsynth.variants import variant_config

df = make_sample_dataset(n=1000, seed=0, bias=1.5)                  # bias: how strongly 'sex' affects approval
spec = DatasetSpec(label="approved", sensitive="sex", positive_label="yes")
syn = TabularSynthesizer(spec, variant_config("vae", "fairness", seed=1)).fit(df, holdout_size=0.25)
report = syn.evaluate()
print(syn.history["fairness_activity"]["status"])
print({k: (round(report.metrics[k], 3), round(report.reference[k], 3))
       for k in ("demographic_parity_diff", "equalized_odds_diff")})
for entry in report.fairness["comparison"].values():
    print(entry["statement"])
```

**Output:**

```text
full
{'demographic_parity_diff': (0.093, 0.12), 'equalized_odds_diff': (0.094, 0.183)}
demographic_parity_diff: synthetic gap 0.093 vs original 0.120 -> decreased
equal_opportunity_diff: synthetic gap 0.023 vs original 0.067 -> decreased
equalized_odds_diff: synthetic gap 0.094 vs original 0.183 -> decreased
```

The penalties were fully active (`full`). The pairs are (model trained on synthetic data, model trained on real data):
every gap is smaller for the synthetic-trained model in this run. This is one split of 250 held-out rows; confirm
such a result with cross-validation and several seeds before relying on it.

## How fairness is measured

Fairness is measured in two places, and the two can disagree:

1. **In the data** ("data level"): for example, how often the positive outcome appears for each group in the
   synthetic table. It says whether the *data* encode a difference.
2. **In a model trained on the data** ("model level"): a prediction model is trained on the synthetic data and
   applied to **real held-out people**; its predictions are compared across groups. It says whether the synthetic data
   lead to a fairer model *for real people*, which is what most uses care about.

Each model-level number comes with a **real-data reference**: the same model trained on real data (TRTR, "train on
real, test on real") and tested on the same people. Fairness is never measured on synthetic test data, which would
judge the generator against itself.

The main metrics, all "lower is better", 0 meaning no measured difference:

| Metric | Plain meaning | Example |
|---|---|---|
| Demographic-parity gap (`demographic_parity_diff`) | difference between groups in how often the model predicts the positive outcome | men predicted "approved" 50% of the time, women 38%: gap 0.12 |
| Equal-opportunity gap (`equal_opportunity_diff`) | difference in how often truly positive people are recognised as positive (true-positive rate) | among applicants who did repay, 80% of men and 70% of women are approved: 0.10 |
| Equalized-odds gap (`equalized_odds_diff`) | the larger of the gaps in true-positive and in false-positive rates | 0.10 if the false-positive gap is smaller than that |
| Label-parity gap (`label_parity_diff`) | difference in how often the positive outcome appears in the table itself, no model involved | |
| Regression gaps (`group_mean_gap`, `prediction_mean_gap`, `group_mae_gap`) | for a numeric target: differences between groups in the average value, the average prediction and the average error, in units of the target's spread | |

The example values are illustrative. Different definitions capture different ideas of fairness and cannot, in
general, all be zero at once; choose the one that fits your application (for example equal opportunity when
correctly recognising qualified people matters most). Groups with fewer held-out rows than `min_group_size` (default:
`DatasetSpec.min_group_count`, 15) are left out, because rates from a handful of people are mostly noise. Full
definitions and interpretation: [evaluation.md](evaluation.md#fairness-metrics-explained).

---

## Technical details

### Loss terms and schedule

During training the loss gains, when `fairness.enabled` ([methodology.md](methodology.md#4-training-objective-trainingpy-lossespy)
has the complete objective):

```text
λ_adv(t) · CE( s_head( GRL_α([z, y]) ), s )  +  λ_mmd(t) · cMMD(μ; s | y)  +  λ_hsic(t) · HSIC(μ, s)
```

* `GRL_α` is the identity in the forward pass and multiplies the gradient by −α in the backward pass; α(t) =
  min(max_alpha, (t + 1) / (T // 2) · max_alpha) rises linearly to `training.max_alpha` over the first half of
  training. `s_head` reads `[z, y]` (one-hot true label during training).
* cMMD: mean over target buckets (classes, or 5 quantile bins for regression) and group pairs of the biased Gaussian
  MMD² between the groups' latent means μ; one pooled median bandwidth (`fairness.legacy_mmd_bandwidth=True`
  restores the original implementation's per-term bandwidth).
* HSIC: linear-kernel biased HSIC between μ and the group (a scalar for two groups, one-hot for more).
* λ(t) = λ_max · clip((t − warmup) / R, 0, 1)², with λ_max = `w_* · strength`, warm-up `fairness.warmup`
  (`None` = min(10, T // 4)) and R = `fairness.ramp_epochs` (`None` = T − warmup, i.e. full strength only at the last
  epoch).
* Implementation: `fairprivsynth/fairness/` (gradient reversal, MMD, HSIC, scheduler) and `fairprivsynth/training.py`
  (activity record). For the copula the same terms act on the copula's latent code.

### Mechanisms in detail

#### In-training fairness losses (`fairness.enabled`, modes `fairness` / `both`)

Three terms are added to the training loss and act on the latent code `z` (VAE) or the copula latent code:

| Term | What it does |
|---|---|
| Adversary (`w_adv`) | A sensitive-attribute classifier reads `[z, y]` through a gradient-reversal layer, so the encoder is pushed to remove information that predicts the sensitive value beyond the label |
| Conditional MMD (`w_mmd`) | Maximum mean discrepancy between the latent codes of different groups **within each target bucket** (class, or regression quantile bin), so signal legitimately related to the outcome is kept |
| HSIC (`w_hsic`) | Hilbert–Schmidt independence criterion between the latent code and the group (one-hot kernel for more than two groups) |

The weights are zero for a warm-up period and then ramp in quadratically (`fairness.warmup`, `fairness.ramp_epochs`);
`fairness.strength` scales all three. When `fairness.enabled` is False the terms are not computed at all.

The activity record (`history["fairness_activity"]`: share of the configured strength in force in the selected
checkpoint, thresholds 5% and 95%) is computed in `fairprivsynth/training.py`. Sensitive-value strategies are applied
in `fairprivsynth/generation.py` in this order: label first, then the sensitive value, then decoding (the decoder may
be conditioned on it).

#### Label repair algorithm (`generation.label_repair="proxy"`)

A post-generation step for binary labels:

1. A gradient-boosting classifier fit on the **training** rows predicts each synthetic row's group from its features
   (so it also works when the synthetic sensitive value was drawn independently).
2. P(y = 1 | x, s) is cross-fitted on the synthetic table (2 folds).
3. Within each predicted group, scores are mapped towards the pooled score distribution at the same within-group
   quantile: `p' = (1 − λ) p + λ Q_pooled(F_group(p))`, with `λ = generation.label_repair_strength` (0 = no change,
   1 = equal group-wise score distributions, > 1 over-corrects).
4. Labels are redrawn from `p'`.

It targets demographic parity of downstream models and changes labels only. The group classifier is a model of the
training rows and is saved with the synthesizer.

The repair is implemented in `fairprivsynth/fairness/repair.py` (`ProxyLabelRepair`).

### Measuring fairness: conventions

### Metric definitions

| key | level | definition | convention it matches |
|---|---|---|---|
| `demographic_parity_diff` | model | max − min over groups of P(ŷ = pos) | fairlearn `demographic_parity_difference`; DECAF demographic parity (absolute) |
| `equal_opportunity_diff` | model | max − min TPR | fairlearn / Hardt et al. |
| `equalized_odds_diff` | model | max(TPR gap, FPR gap) | fairlearn `equalized_odds_difference` |
| `fairness.signed.*` | model | SPD and EOpp per group, **group minus reference** | AIF360 (SAFES reports signed SPD) |
| `label_parity_diff` | data | max − min over groups of P(y = pos) in the synthetic table | TabFairGAN "discrimination score" on generated data (absolute) |
| `fairness.label_parity` | data | signed per-group label SPD, synthetic and real held-out | TabFairGAN DS (they use privileged − unprivileged) |

Every model-level metric also has the **TRTR value** (same model trained on real training data, same held-out rows)
as the "original" reference, and every data-level metric has the value on the **real held-out table**.

### Exact protocol for model-level metrics

* Downstream model: random forest (100 trees, seeded) by default; logistic regression and gradient boosting are
  available (`EvaluationConfig.classifiers`). Same model and hyper-parameters for TSTR and TRTR.
* Inputs: all features with the training-fit encoding; the sensitive attribute is excluded unless
  `utility_includes_sensitive=True`. Proxies (e.g. German `Attribute9`) are always present.
* Predictions: hard labels from `predict` (threshold 0.5 for binary). Gaps are threshold-dependent.
* Positive label: `EvaluationConfig.positive_label` → `DatasetSpec.positive_label` → the largest class value.
  Set it explicitly (German: 1 = good credit).
* Groups: only groups with ≥ `min_group_size` held-out rows enter a gap; undefined gaps are `None` with a reason.
* Reference group for signed metrics: `EvaluationConfig.privileged_group`, else the group with the highest real
  positive rate (stated in the report).
* Evaluated on real held-out data only. Evaluating fairness on synthetic test data would measure the generator
  against itself and is not done.

### Comparing with other papers

The core protocol (train on synthetic, measure demographic parity, equal opportunity and equalized odds of predictions on real
held-out data) is the standard
one, and the definitions match fairlearn / AIF360 exactly for two groups. Numbers still differ between papers
because of choices that each paper makes differently and that you must state:

| choice | effect | what papers do |
|---|---|---|
| absolute vs signed | sign tells who is disadvantaged | TabFairGAN, SAFES signed; DECAF, fairlearn absolute |
| difference vs ratio | ratios inflate small rates | FairDiffuseVQVAE ratios; most others differences |
| data vs model level | can disagree completely | TabFairGAN both; DECAF, SAFES, Panagiotou model-level |
| downstream model | gaps vary by model class | DT (TabFairGAN), MLP (DECAF), LR (SAFES), XGBoost (Panagiotou) |
| sensitive attribute as input | changes gaps | varies; often unstated |
| positive label, groups, split | can flip the sign, change sizes | varies |

To be comparable with a specific paper, set the classifier, `utility_includes_sensitive`, `positive_label` and
`privileged_group` to that paper's choices and report the metric under its name and sign convention. The JSON
report contains every variant, so no rerun is needed to switch convention.
