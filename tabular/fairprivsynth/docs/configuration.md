# Configuration reference

**Type: reference with guidance.** The first part explains how configuration works and what the most important
settings do, in plain language, with recipes for common goals. The second part,
[Option tables](#option-tables), lists every option with its default, accepted values and restrictions.

> **You can start with the defaults.** `SynthConfig(mode="both")` (or a preset from
> [user_guide.md](user_guide.md#named-variants)) is a complete configuration. Change an option when you have a reason:
> a warning in a report, a result you want to move, or a [recipe](#recipes-for-common-goals) below.

## How configuration works

All settings live in one `SynthConfig` object, grouped into seven **sections**:

| Section | Controls | Takes effect |
|---|---|---|
| `preprocessing` | how raw columns are cleaned and encoded (missing values, dropped columns) | when fitting |
| `model` | which generator ("backend") and its size | when fitting |
| `training` | how long and how the generator learns; weights of its learning objectives | when fitting |
| `fairness` | the fairness penalties during training | when fitting |
| `privacy` | the adaptive noise added to the stored codes of the training records | after training; can be redone without retraining |
| `generation` | how synthetic rows are produced from the trained model | when sampling; can be changed without retraining |
| `evaluation` | how the synthetic data are evaluated | when evaluating |

plus three top-level values: `mode`, `seed` (alias `random_state`) and `device`.

```python
from fairprivsynth import SynthConfig, TrainingConfig

cfg = SynthConfig(mode="both", random_state=42)                      # short form
cfg = cfg.with_overrides(training={"epochs": 100}, model={"backend": "copula"})   # returns a changed copy
cfg = SynthConfig(mode="fairness", training=TrainingConfig(epochs=80))           # section objects
cfg.validate()                                                       # the synthesizer also validates
cfg.save_json("config.json")                                         # keep it with your results
same = SynthConfig.load_json("config.json")
```

* `with_overrides(section={option: value})` changes only the options you name, returns a copy and rejects unknown
  section or option names (with suggestions).
* `validate()` raises `ConfigError` naming the option for out-of-range values, unknown choices and unsupported
  combinations. The synthesizer calls it on construction and in `fit`.
* Presets ("variants") are named sets of options: [user_guide.md](user_guide.md#named-variants).
* On the command line every option is reachable as `--set SECTION.OPTION=VALUE` ([cli.md](cli.md)).

### What needs retraining

| You change ... | Retrain? | How to apply it to an already fitted model |
|---|---|---|
| `preprocessing`, `model`, `training`, `fairness` | **yes** | fit a new synthesizer |
| `privacy` (noise level, `k`, group calibration) | no | `synthesizer.with_privacy_noise(target_sigma=..., k=...)`, needs the training rows in memory (not after `load`) |
| `generation` | no | `synthesizer.with_generation(option=value)`; enabling `label_repair` after `load` is the exception |
| `evaluation` | no | pass `config=EvaluationConfig(...)` to `evaluate` |

### Size tiers: why some of your values seem ignored

With `training.auto_size=True` (default) the number of training rows selects a **size tier** that sets the network
size and training length for you, overriding `model.latent_dim`, `model.hidden_dim`, `training.epochs`,
`training.batch_size` and `training.patience` (and, in the Tiny tier, `model.dropout` and
`training.weight_decay`). Set `training.auto_size=False` to use your own values for these options. The configuration
actually used is in `synthesizer.effective_config` / `get_config(effective=True)` and in every report.

| Tier | Training rows | latent_dim | hidden_dim | epochs | batch_size | patience | other |
|---|---|---|---|---|---|---|---|
| Tiny | < 100 | 10 | 48 | 350 | max(4, min(16, n // 4)) | 60 | dropout 0.30, weight_decay 1e-3 |
| Small | < 500 | 12 | 48 | 350 | 16 | 60 | |
| Medium | < 3000 | 24 | 96 | 220 | 64 | 45 | |
| Large | ≥ 3000 | 32 | 128 | 150 | 128 | 35 | |

`epochs` is a maximum: training stops early when the model stops improving on the internal validation rows.

## The important settings explained

Each entry says what the setting does, its default, what moving it up or down generally changes, and whether it
needs retraining. "Generally" matters: the effects below are tendencies, not guarantees, and **no setting improves
its objective without limit**. Measure the effect on your data ([evaluation.md](evaluation.md)), ideally with
cross-validation.

### Mode and model size

* **`mode`** (default: none of the mechanisms): `"none"`, `"fairness"`, `"privacy"` or `"both"`. A shortcut that
  sets `fairness.enabled` and `privacy.enabled`. Retrain.
* **`model.latent_dim`** (VAE only; default 32, normally set by the size tier: 10 / 12 / 24 / 32). How many numbers
  the FairVAE uses to summarise each record (its *latent code*, see [glossary](glossary.md#latent-space)). Larger
  codes can capture more detail and more unusual combinations, need more data, and can also keep more about
  individual records, which matters for privacy. Smaller codes give smoother, more generic records and may lose rare
  patterns. Retrain. The copula uses `model.copula_factors` instead.
* **`model.hidden_dim`** (VAE only; default 128, tier: 48 / 48 / 96 / 128). Width of the network's internal layers:
  its capacity. Larger networks can fit more complex relations, take longer and overfit small data more easily.
  Retrain.
* **`model.backend`** (`"vae"`): the generator family, see [backends.md](backends.md). Retrain.

### Training objectives (loss weights)

The generator learns by minimising a weighted sum of several objectives ("losses"). The weights set their relative
importance. Raising one weight lowers the relative influence of all others. All need retraining.

* **`training.w_recon`** (1.0): how much the model is rewarded for rebuilding records accurately from their codes.
  The basis of fidelity. Lowering it far makes records less faithful.
* **`training.w_clf`** (3.0): how much the codes must allow predicting the target. Higher values keep the relation
  between features and target stronger (often better usefulness) at some cost to how well other columns are
  rebuilt; 0 ignores the target during training.
* **`training.w_kl`** (0.002): VAE, the Kullback–Leibler (KL) term that pulls codes towards a standard normal
  distribution; copula, a small penalty on code size. Higher values give a smoother, more regular code space (and
  more generic records); lower values let codes spread out to describe records in more detail, which can also mean
  closer copies.
* **`training.max_alpha`** (2.0): strength of the *gradient reversal* used by the fairness adversary (only when the
  fairness penalties are on). It ramps up linearly over the first half of training. Higher values push the encoder
  harder to hide the sensitive group from the adversary; too high can make training unstable or cost usefulness.

### Fairness penalties

Only active when `fairness.enabled` (modes `"fairness"` / `"both"`). See [fairness.md](fairness.md). Retrain.

* **`fairness.w_adv`** (1.0), **`fairness.w_mmd`** (2.0), **`fairness.w_hsic`** (1.0): maximum weights of the three
  penalties (an adversary that tries to guess the group from the code; a distance between the groups' code
  distributions within each outcome; an independence measure between code and group). `fairness.strength` (1.0)
  multiplies all three. Higher weights remove more group information from the codes and usually cost some fidelity
  and usefulness. They do **not** guarantee fairer synthetic data: group information can survive in decoded proxy
  columns and in how labels are generated.
* **`fairness.warmup`** (`None` = min(10, epochs / 4)) and **`fairness.ramp_epochs`** (`None`): the penalties are off
  during the warm-up and then increase. With `ramp_epochs=None` they reach full strength only at the last epoch.
* **`training.early_stopping_start_epoch`** (`None`): training keeps the round ("checkpoint") that rebuilt the
  validation rows best. With the default, that can be a round from before the fairness penalties had any strength,
  so they have **no effect in the kept model** (reports warn: "INACTIVE"). Setting `ramp_epochs=50` and
  `early_stopping_start_epoch="auto"` (only rounds after the penalties reach full strength may be kept) fixes this;
  the `vae` and `copula` presets do it.

### Privacy noise

Only active when `privacy.enabled` (modes `"privacy"` / `"both"`). See [privacy.md](privacy.md).

* **`privacy.target_sigma`** (`None` = 0.05, or a preset for the benchmark dataset names): the noise level, a
  multiplier of each record's own noise scale. Higher values make the stored codes less precise: membership attacks
  usually get closer to guessing, and fidelity and usefulness usually fall. 0 means no noise. No retraining:
  `with_privacy_noise(target_sigma=...)` or `evaluate(noise_levels=[...])` to compare levels.
* **`privacy.k`** (`None` = 10, or a preset): how many neighbouring records are used to judge how unusual a record
  is. Each record's noise scale is its average distance to its `k` nearest neighbours (capped), so records in sparse
  regions get more noise. Larger `k` measures "unusual" over a wider neighbourhood, which smooths the noise scales and
  usually increases them a little. No retraining.
* **`privacy.noise_shape`** (`"adaptive"`): `"fixed"` gives every record the same (average) scale. An experimental
  control for comparing against adaptive noise, not a recommended setting.

### Generation

Applied when sampling; change it on a fitted model with `with_generation(...)` without retraining.

* **`generation.sampler`** (`"auto"`): how a new code is produced from the stored codes. `"interpolation"` mixes the
  code of a real record (the *anchor*) with a nearby one and adds a little noise; `"jitter"` adds noise to the
  anchor's code; `"anchor"` uses the stored (noised) code as is. `"auto"` picks `anchor` in privacy-only mode, else
  `interpolation` below 3,000 stored codes and `jitter` above.
* **`generation.noise_scale`** (0.08): the size of the extra noise added by `interpolation` and `jitter`. Higher values
  make records more varied and less tied to particular training records, and usually less faithful; lower values
  keep them closer to the stored codes. Unlike `privacy.target_sigma` it is drawn fresh for every synthetic row, so
  it is not a privacy mechanism on its own.
* **`generation.label_strategy`** (`"auto"`): where the target value of a synthetic row comes from: the model's
  prediction (`"classifier"`), the anchor record's real label (`"anchor"`), or the prediction when the model is at
  least 80% confident and the anchor's label otherwise (`"hybrid"`, the default outside privacy-only mode).
* **`generation.anchor_strategy`** (`"balanced"`): how anchors are chosen. **The default draws equally many anchors
  per (outcome × group) combination, which rebalances outcomes and groups**: with 70% / 30% outcomes in the real data,
  the synthetic data come out near 50% / 50%. `"proportional"` keeps the real proportions (used by the presets).
* **`generation.sensitive_strategy`** (`"anchor"`): where the sensitive value of a synthetic row comes from: copied
  from the anchor, or drawn at random in the real group proportions (`"marginal"`), uniformly (`"uniform"`) or given
  the label (`"label_conditional"`). The drawn strategies need `model.decoder_conditions_on_s=True` (set before
  fitting) so that proxy columns match the drawn group.
* **`generation.label_repair`** (`"none"`): `"proxy"` adjusts synthetic yes/no labels after generation so that they
  depend less on the group and its proxies ([fairness.md](fairness.md#proxy-aware-label-repair)). Binary
  classification only; `label_repair_strength` (1.0) sets how far.

### Training length

* **`training.auto_size`** (`True`): choose network size and training length from the number of rows (see
  [size tiers](#size-tiers-why-some-of-your-values-seem-ignored)). Set `False` to control them yourself, for example
  for quick experiments.
* **`training.epochs`**, **`training.patience`**: maximum training rounds, and how many rounds without improvement
  are tolerated before stopping early. More epochs cost time and rarely help once early stopping triggers.

## Recipes for common goals

Each recipe builds a valid configuration. Pass it to `TabularSynthesizer(spec, cfg)` or `run_experiment(...)`.

```python
from fairprivsynth import EvaluationConfig, SynthConfig
from fairprivsynth.variants import variant_config

# 1. A quick trial run (minutes instead of longer; not for final results)
quick = SynthConfig(mode="both", random_state=0).with_overrides(
    training={"epochs": 30, "auto_size": False}, evaluation={"n_bootstrap": 0})

# 2. Fairness that is actually active in the kept model, real outcome/group proportions, label repair
fair = variant_config("vae", "fairness", seed=0)

# 3. The same with a numeric or multi-class target (label repair supports yes/no targets only)
fair_regression = variant_config("vae", "fairness", seed=0).with_overrides(generation={"label_repair": "none"})

# 4. Stronger privacy noise; compare several levels later with evaluate(noise_levels=[...]) without retraining
private = SynthConfig(mode="privacy", random_state=0).with_overrides(privacy={"target_sigma": 0.2})

# 5. Plain synthetic data that keep the real proportions of outcomes and groups
plain = SynthConfig(mode="none", random_state=0).with_overrides(generation={"anchor_strategy": "proportional"})

# 6. The statistical generator on CPU, with fairness and privacy
copula = variant_config("copula", "both", seed=0)

# 7. Equal numbers of rows per group, with proxy columns consistent with the drawn group
equal_groups = SynthConfig(mode="none", random_state=0).with_overrides(
    model={"decoder_conditions_on_s": True}, generation={"sensitive_strategy": "uniform"})

# 8. Evaluation with your own pass/fail thresholds and two downstream models
evaluation = EvaluationConfig(thresholds={"max_mean_ks": 0.25, "min_tstr_score": 0.6},
                              classifiers=("random_forest", "logistic_regression"))

for c in (quick, fair, fair_regression, private, plain, copula, equal_groups):
    c.validate()
```

## Decision guide

| If you want to ... | Change | Watch out for |
|---|---|---|
| just get started | nothing (`SynthConfig(mode="both")`) or a preset | the default fairness penalties are often inactive (a warning tells you) |
| make the fairness penalties actually work | a preset, or `fairness.ramp_epochs=50` + `training.early_stopping_start_epoch="auto"` | needs enough epochs: the start must be below the training length |
| keep the real proportions of outcomes and groups | `generation.anchor_strategy="proportional"` | the default rebalances them |
| reduce a membership-attack result | raise `privacy.target_sigma` (compare levels with `noise_levels`) | fidelity and usefulness usually fall |
| make synthetic data more faithful | try `generation.marginal_calibration=True`, the other backend, or a lower `generation.noise_scale` | check privacy again: closer data can mean closer copies |
| improve usefulness for prediction | try the other backend, `training.w_clf`, or more data | a higher `w_clf` can cost fidelity of other columns |
| balance groups in the synthetic data | `generation.sensitive_strategy="uniform"` + `model.decoder_conditions_on_s=True` | changes the group shares of the data on purpose |
| reduce the link between outcome and group (yes/no target) | `generation.label_repair="proxy"` | changes labels; can cost usefulness |
| run faster | `training.auto_size=False` with fewer `epochs`; `evaluation.n_bootstrap=0` | shorter training can lower quality |
| reproduce the original research implementation | `SynthConfig.legacy_compat(mode, seed)` | for regression checks only |

---

# Option tables

Every option, its default and accepted values. Section introductions say what each section controls and when to
change it.

## Top level

`mode` and `seed` are the two settings most people set. `device` matters only for the VAE with a GPU ([installation.md](installation.md#5-decide-cpu-or-gpu)).

| Option | Default | Accepted values | Effect |
|---|---|---|---|
| `mode` (constructor / `with_overrides` only) | `None` | `"none"`, `"fairness"`, `"privacy"`, `"both"` | sets `fairness.enabled` and `privacy.enabled`; `cfg.mode` is derived from these two flags |
| `seed` (alias `random_state`) | `42` | int | seeds Python, NumPy and PyTorch, the noise mechanism and the samplers |
| `device` | `"auto"` | `"auto"`, `"cpu"`, `"cuda"`, `"cuda:N"`, ... | VAE device; `"auto"` uses CUDA when available. The copula always runs on the CPU |

## `preprocessing`

Controls how raw columns are cleaned and encoded before training: missing values and dropped columns ([data.md](data.md)). The defaults suit most tables; change them when the report says that a column you need was dropped, or when integer codes should be categories. Applied when fitting (retrain).

| Option | Default | Accepted values | Effect | Restrictions |
|---|---|---|---|---|
| `mice_max_iter` | `15` | int ≥ 1 | iterations of the MICE imputer for numeric columns with gaps | |
| `high_missing_threshold` | `0.60` | float in [0, 1] | feature columns with a larger missing share are dropped (and reported) | |
| `keep_high_missing_columns` | `False` | bool | keep those columns anyway, with a missing indicator | |
| `restrict_to_complete_cases` | `False` | bool | fit the preprocessor on rows without missing values in the kept columns | |
| `integer_categorical_max_unique` | `None` | `None` or int ≥ 2 | `None`: every numeric column is continuous. `N`: integer-valued numeric columns with ≤ N distinct values become categorical | explicit `DatasetSpec` overrides win |

## `model`

Chooses the generator and its size. Change `backend` to compare generators; the sizes are normally set by the size tier. `decoder_conditions_on_s` must be chosen before fitting if you plan to draw the sensitive value at generation time. Applied when fitting (retrain).

| Option | Default | Accepted values | Effect | Restrictions |
|---|---|---|---|---|
| `backend` | `"vae"` | `"vae"`, `"copula"` | generator family ([backends.md](backends.md)) | `"copula"` cannot be combined with `use_causal_scm` |
| `copula_factors` | `24` | positive int or `None` | number of latent factors of the copula (capped at the copula dimension); `None` = full-rank copula | copula only |
| `copula_smooth_marginals` | `False` | bool | draw continuous values from a kernel-smoothed marginal instead of the empirical quantile function | copula only |
| `copula_target` | `"gradient_boosting"` | `"gradient_boosting"`, `"copula"` | `"gradient_boosting"`: the target is drawn from a gradient-boosting model of target given features, fit on the training rows. `"copula"`: the target comes from the copula | copula only |
| `hidden_dim` | `128` | int > 0 | VAE hidden width | overridden by the size tier when `training.auto_size` |
| `latent_dim` | `32` | int > 0 | VAE latent dimension | overridden by the size tier when `training.auto_size` |
| `dropout` | `0.10` | float in [0, 1) | VAE dropout | overridden by the Tiny tier |
| `use_causal_scm` | `False` | bool | insert a linear structural-causal layer over the latent space (ablation; unvalidated) | VAE only |
| `decoder_conditions_on_s` | `False` | bool | the decoder also receives the one-hot sensitive value, so proxy features agree with it | recommended whenever `generation.sensitive_strategy` is not `"anchor"` |

## `training`

Controls how the generator learns: training length, optimiser, the weights of its objectives and early stopping. Change it for quick trials (`epochs`, `auto_size`) or when the fairness penalties are reported inactive (`early_stopping_start_epoch`). Applied when fitting (retrain). The objectives are written out in [methodology.md](methodology.md#4-training-objective-trainingpy-lossespy).

| Option | Default | Accepted values | Effect | Restrictions |
|---|---|---|---|---|
| `epochs` | `150` | int > 0 | maximum epochs | size tier when `auto_size` |
| `batch_size` | `128` | int > 0 | mini-batch size (batches are drawn with a label × group stratified sampler) | size tier when `auto_size` |
| `lr` | `1e-3` | float > 0 | AdamW learning rate | |
| `weight_decay` | `1e-5` | float ≥ 0 | AdamW weight decay | Tiny tier sets 1e-3 |
| `w_recon` | `1.0` | float ≥ 0 | reconstruction-loss weight | |
| `w_clf` | `3.0` | float ≥ 0 | target-loss weight | |
| `w_consistency` | `0.25` | float ≥ 0 | latent consistency term (VAE) | |
| `w_kl` | `0.002` | float ≥ 0 | KL term (VAE) or L2 penalty on the latent code (copula) | |
| `w_scm` | `0.1` | float ≥ 0 | DAG penalty of the SCM layer | only with `model.use_causal_scm` |
| `max_alpha` | `2.0` | float ≥ 0 | final gradient-reversal strength, ramped linearly over the first half of training | |
| `patience` | `30` | int > 0 | early-stopping patience (epochs without validation improvement) | size tier when `auto_size` |
| `mixed_precision` | `True` | bool | automatic mixed precision | CUDA only; ignored on CPU |
| `val_fraction` | `0.15` | float in [0, 0.5) | share of the training rows split off for early stopping when `fit` gets no `val_df` (only with ≥ 50 rows); 0 disables early stopping | |
| `auto_size` | `True` | bool | apply the size tiers above | |
| `early_stopping_start_epoch` | `None` | `None`, int ≥ 0, `"auto"` | `None`: any epoch may be selected. An int: only checkpoints from that epoch on. `"auto"`: from the epoch at which the fairness weights reach full strength | `"auto"` needs `fairness.ramp_epochs`; the start must be below the effective number of epochs |

## `fairness`

The fairness penalties added during training ([fairness.md](fairness.md)). Without a sensitive attribute they are unavailable. With the defaults the penalties ramp in until the last epoch; see the [explanation above](#fairness-penalties). Applied when fitting (retrain).

| Option | Default | Accepted values | Effect | Restrictions |
|---|---|---|---|---|
| `enabled` | `False` | bool | switch the fairness losses on (`mode` sets it) | needs `DatasetSpec.sensitive` |
| `w_adv` | `1.0` | float ≥ 0 | maximum weight of the adversarial (gradient-reversal) loss | |
| `w_mmd` | `2.0` | float ≥ 0 | maximum weight of the target-conditional MMD between groups | |
| `w_hsic` | `1.0` | float ≥ 0 | maximum weight of the HSIC independence penalty | |
| `strength` | `1.0` | float ≥ 0 | multiplies all three weights; 0 switches the losses off | |
| `warmup` | `None` | `None` or int ≥ 0 | epochs before the weights ramp in; `None` = `min(10, epochs // 4)` | |
| `legacy_mmd_bandwidth` | `False` | bool | `True` reproduces the original research implementation's MMD (a separate kernel bandwidth per term) | |
| `ramp_epochs` | `None` | `None` or int ≥ 1 | `None`: quadratic ramp until the last epoch. `R`: full strength at epoch `warmup + R` | |

## `privacy`

The adaptive latent noise ([privacy.md](privacy.md)). Applied once after training to the stored codes of the training records; `with_privacy_noise` re-applies it at another level without retraining while the training rows are in memory.

| Option | Default | Accepted values | Effect | Restrictions |
|---|---|---|---|---|
| `enabled` | `False` | bool | switch privacy on (`mode` sets it) | |
| `target_sigma` | `None` | `None` or float ≥ 0 | adaptive noise multiplier; `None` = preset for `DatasetSpec.name` (adult, compas 0.05; german 0.09; heart 0.12; cirrhosis 0.15) else 0.05 | adaptive noise only |
| `k` | `None` | `None` or int ≥ 2 | neighbourhood size of the local-density estimate; `None` = preset (10–25) else 10 | adaptive noise only |
| `noise_shape` | `"adaptive"` | `"adaptive"`, `"fixed"` | `"fixed"` gives every record the mean of the adaptive scales (ablation control) | not with `group_calibration` |
| `group_calibration` | `"none"` | `"none"`, `"manual"`, `"nn_ratio"`, `"val_auc"` | per-group noise multipliers: manual, or searched on training-side data so that no group is more exposed than the least exposed one | needs `enabled=True` |
| `group_sigma_multipliers` | `None` | `{group: float ≥ 0}` | multipliers for `"manual"` (missing groups use 1) | required for `"manual"` |
| `calibration_grid` | `(1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 8.0)` | increasing values ≥ 1 | candidate multipliers for automatic calibration | |

## `generation`

How synthetic rows are produced from the fitted model. Change it to control proportions, group values, labels and post-processing. Applied at sampling time; `with_generation(...)` changes it without retraining.

| Option | Default | Accepted values | Effect | Restrictions |
|---|---|---|---|---|
| `sampler` | `"auto"` | `"auto"`, `"interpolation"`, `"jitter"` (alias `"gaussian"`), `"anchor"` | how latent codes are drawn. `auto`: `anchor` in privacy-only mode (switching to `interpolation` when more rows are requested than the bank holds); else `interpolation` for banks < 3000 rows and `jitter` otherwise | |
| `noise_scale` | `0.08` | float ≥ 0 | latent noise of the `interpolation` and `jitter` samplers | |
| `label_strategy` | `"auto"` | `"auto"`, `"hybrid"`, `"classifier"`, `"anchor"` | `hybrid`: the model's label when its confidence ≥ 0.8, else the anchor's (regression: the mean of both); `classifier`: the model's; `anchor`: the anchor's. `auto` = `classifier` in privacy-only mode, else `hybrid` | |
| `k_neighbors` | `10` | int ≥ 1 | neighbours used by `interpolation` | |
| `anchor_strategy` | `"balanced"` | `"balanced"`, `"proportional"` | anchors per (target bucket × group) cell: equal (rebalances) or proportional (preserves the joint distribution) | |
| `sensitive_strategy` | `"anchor"` | `"anchor"`, `"marginal"`, `"uniform"`, `"label_conditional"` | sensitive value of each synthetic row: copied from the real anchor, or drawn from the training group frequencies, uniformly, or from P(s \| label) | non-anchor needs `model.decoder_conditions_on_s=True` to keep proxies consistent |
| `enforce_domain` | `True` | bool | clip numeric values to the fit-time range and round integer columns | |
| `restore_missingness` | `False` | bool | `True` re-inserts missing values where the decoded indicator fires | |
| `marginal_calibration` | `False` | bool | rank-map decoded numeric features onto the training distribution (equal values ranked randomly; results rounded to the training values' decimals) | models fitted before 0.5.2 must be refit |
| `label_repair` | `"none"` | `"none"`, `"proxy"` | post-generation proxy-aware label repair ([fairness.md](fairness.md#proxy-aware-label-repair)) | binary classification only |
| `label_repair_strength` | `1.0` | float ≥ 0 | 0 = no change, 1 = full alignment of group score distributions, > 1 over-corrects | |

## `evaluation` (`EvaluationConfig`)

How the synthetic data are evaluated ([evaluation.md](evaluation.md)): downstream models, group settings, the membership attack's sample size, bootstrap intervals, thresholds, protocols and explanations. Never affects the generated data.

Also passed directly to `evaluate*` calls: `synthesizer.evaluate(config=EvaluationConfig(...))`.

| Option | Default | Accepted values | Effect |
|---|---|---|---|
| `classifiers` | `("random_forest",)` | non-empty subset of `"random_forest"`, `"logistic_regression"` (ridge for regression), `"gradient_boosting"` | downstream models for utility and fairness |
| `primary_classifier` | `"random_forest"` | one of `classifiers` | model behind the headline metrics |
| `positive_label` | `None` | a class value | favourable class; `None` → `DatasetSpec.positive_label` → largest class value |
| `privileged_group` | `None` | a group value | reference group of signed fairness metrics; `None` = group with the highest real positive rate |
| `min_group_size` | `None` | int ≥ 1 | groups with fewer held-out rows are excluded from gaps; `None` = `DatasetSpec.min_group_count` |
| `n_synthetic` | `None` | int ≥ 1 | rows sampled for an evaluation; `None` = number of training rows |
| `mia_max_samples` | `2000` | int ≥ 1 | members / non-members used by the membership attack |
| `n_bootstrap` | `200` | int ≥ 0 | bootstrap resamples for confidence intervals (0 = none) |
| `n_estimators` | `100` | int ≥ 1 | trees in random-forest models and attackers |
| `utility_includes_sensitive` | `False` | bool | give the sensitive attribute to the downstream models as an input |
| `ci_level` | `0.95` | float in (0, 1) | confidence level |
| `include_reference` | `True` | bool | report real-data reference values (utility and fairness) |
| `include_legacy_metrics` | `False` | bool | also compute the original research implementation's metric definitions |
| `thresholds` | `None` | `{name: number}` | acceptance thresholds ([evaluation.md](evaluation.md#acceptance-thresholds)); unknown names raise |
| `random_state` | `None` | int | evaluation seed; `None` = the synthesizer's seed |
| `test_size` | `0.2` | float in (0, 1) | held-out share for `evaluate_holdout` |
| `n_splits` | `5` | int ≥ 2 | folds for `evaluate_cv` |
| `stratify` | `"auto"` | `"auto"`, `"joint"`, `"target"`, `"sensitive"`, `"none"`, `True`, `False` | fold stratification ([cross_validation.md](cross_validation.md)) |
| `min_valid_fold_fraction` | `1.0` | float in (0, 1] | in CV a threshold is only judged when the metric is defined in at least this share of folds |
| `explain` | `False` | bool | also explain the results with SHAP ([evaluation.md](evaluation.md#explaining-the-results)); needs the `explain` extra; not run inside CV folds |
| `explain_max_rows` | `500` | int ≥ 10 | maximum rows explained per model (SHAP cost grows with it) |

## Reproducing the original research implementation

`SynthConfig.legacy_compat(mode, seed)` uses the original implementation's per-term MMD bandwidth, no clipping or rounding of
decoded values, no re-inserted missing values, and adds the original implementation's metric definitions to reports. It exists for
regression checks against the original research results.
