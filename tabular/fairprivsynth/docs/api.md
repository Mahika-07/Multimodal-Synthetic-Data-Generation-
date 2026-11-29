# API reference

**Type: reference.** Every public class and function, what it does, and what each argument means. For step-by-step
examples see [Getting started](getting_started.md) and the [user guide](user_guide.md); every configuration option is
listed in [configuration.md](configuration.md).

How to read this page:

* `name=value` in a signature is the default; arguments without one are required.
* Arguments after `*` must be passed by name, e.g. `run_experiment(df, spec, out_dir="outputs/run")`.
* `None` as a default usually means "use the value from the configuration".
* `help(name)` in Python shows the same information from the docstrings.

Anything not on this page, and every name that starts with `_`, is internal and may change without notice.

**Contents:** [TabularSynthesizer](#tabularsynthesizer) · [DatasetSpec](#datasetspec) ·
[SynthConfig](#synthconfig) · [Run folders](#run-folders-run_experiment-and-friends) ·
[Splitting and profiling](#splitting-and-profiling) · [Reports](#reports) · [Exceptions](#exceptions) ·
[Presets](#presets-fairprivsynthvariants) · [Optimisation](#optimisation-fairprivsynthoptimization) ·
[Mode comparison](#mode-comparison-fairprivsynthbenchmark) · [Datasets](#datasets) ·
[Evaluation tools](#evaluation-tools) · [Privacy tools](#privacy-tools-fairprivsynthprivacy) ·
[Reporting tools](#reporting-tools-fairprivsynthreporting) · [Figures](#figures-fairprivsynthreport_figures) ·
[Advanced building blocks](#advanced-building-blocks) · [Command line](#command-line-fairprivsynthcli) ·
[Logging](#logging-fairprivsynthutils) · [Data cleaning](#data-cleaning-fairprivsynthcleaning) · [Stability](#stability)

---

## TabularSynthesizer

```text
from fairprivsynth import TabularSynthesizer
TabularSynthesizer(spec, config=None, mode=None, **overrides)
```

The main class: learns from one real table and generates synthetic rows. `FairPrivSynthesizer` is an older name for
the same class.

| Argument | Meaning |
|---|---|
| `spec` | a [`DatasetSpec`](#datasetspec): which column is the target and which is the sensitive attribute |
| `config` | a [`SynthConfig`](#synthconfig) with all settings (default: library defaults). Do not combine with `mode` |
| `mode` | shortcut instead of `config`: `"none"` (default), `"fairness"`, `"privacy"` or `"both"` |
| `**overrides` | settings to change on top, by section, e.g. `training={"epochs": 50}` |

### `fit(df, val_df=None, holdout_size=0.0)`

Train the generator on a table. Returns the synthesizer itself, so calls can be chained:
`TabularSynthesizer(spec).fit(df).sample(100)`.

| Argument | Meaning |
|---|---|
| `df` | the real table (pandas DataFrame). Rows missing the target or sensitive value are dropped and counted |
| `val_df` | optional rows used only to decide when to stop training. By default a share of `df` is set aside for this (`training.val_fraction`) |
| `holdout_size` | share of rows (0 to below 1) kept aside and never used for training, so that `evaluate()` can test on them. `0` keeps none |

Raises `UnsupportedDataError` (unusable table), `SpecError` (a named column is missing) or `ConfigError` (invalid
setting, e.g. `holdout_size=1.5`).

### `sample(n=None, seed=None)`

Generate synthetic rows. Returns a DataFrame with the same columns and value types as the training table.

| Argument | Meaning |
|---|---|
| `n` | number of rows (default: as many as the training rows) |
| `seed` | random seed; the same seed gives the same rows on CPU (default: `config.seed + 1000`) |

Raises `NotFittedError` before `fit()`, and `ConfigError` if `n < 1`.

### `evaluate(original=None, synthetic=None, config=None, *, holdout=None, train=None, n_samples=None, seed=None, classifiers=None, noise_levels=None)`

Measure fidelity, utility, fairness and privacy of synthetic data against real rows the model never saw. Returns an
[`EvaluationReport`](#evaluationreport). With no arguments it uses the rows kept aside by `fit(holdout_size=...)`.

| Argument | Meaning |
|---|---|
| `original` | the full table that `fit()` was called on; the rows the model did not use are taken as held-out data |
| `synthetic` | synthetic rows to evaluate (default: a fresh sample) |
| `config` | an [`EvaluationConfig`](configuration.md#evaluation-evaluationconfig) with evaluation settings such as thresholds (default: `config.evaluation`) |
| `holdout` | real rows that were never used for training. Use either `original` or `holdout`, not both |
| `train` | the real training rows, used for the privacy attacks and the real-data comparison (default: the rows from `fit()`; needed after `load()`) |
| `n_samples` | rows to sample when `synthetic` is not given |
| `seed` | evaluation seed |
| `classifiers` | downstream models to use for this call, e.g. `("random_forest", "logistic_regression")` |
| `noise_levels` | also measure the privacy-noise trade-off at these noise levels, e.g. `[0, 0.1, 0.5, 1]` or `True` for a default list. No retraining |

The older names `test_df`, `train_df` and `synth_df` still work for `holdout`, `train` and `synthetic`. Raises
`LeakageError` if no held-out rows are available.

### `evaluate_holdout(df, config=None, test_size=None, random_state=None, noise_levels=None)`

Split `df`, train a fresh model on one part and evaluate it on the other, in one call. Returns an
`EvaluationReport`.

| Argument | Meaning |
|---|---|
| `df` | the full real table |
| `config` | evaluation settings (default: `config.evaluation`) |
| `test_size` | share of rows held out for testing (default 0.2) |
| `random_state` | seed for the split, the model and the evaluation |
| `noise_levels` | as in `evaluate()` |

### `evaluate_cv(df, n_splits=None, random_state=None, config=None, stratify=None, progress=False)`

Cross-validation: train and evaluate once per fold and summarise the spread. Returns a [`CVReport`](#cvreport).
More reliable than one split on small data ([cross_validation.md](cross_validation.md)).

| Argument | Meaning |
|---|---|
| `df` | the full real table |
| `n_splits` | number of folds (default 5) |
| `random_state` | base seed; fold *k* uses seed + *k* |
| `config` | evaluation settings |
| `stratify` | how folds keep group and target proportions: `"auto"`, `"joint"`, `"target"`, `"sensitive"` or `"none"` |
| `progress` | print one line per finished fold |

### `save(path, include_bank=True)` and `TabularSynthesizer.load(path)`

Save a fitted model to a folder and load it later; no retraining needed ([saving_and_loading.md](saving_and_loading.md)).

| Argument | Meaning |
|---|---|
| `path` | the model folder (created if needed) |
| `include_bank` | also save the stored latent codes. Needed to call `sample()` after loading |

`load` returns a fitted synthesizer. Only load folders you trust: loading runs code stored in the files.

### Other methods

| Method | What it does |
|---|---|
| `with_privacy_noise(target_sigma=None, k=None, **privacy_overrides)` | a copy with a different privacy-noise level, without retraining. `target_sigma`: noise strength; `k`: neighbours used to measure how isolated a record is |
| `with_generation(**generation_overrides)` | a copy with different [generation settings](configuration.md#generation), e.g. `sensitive_strategy="uniform"` |
| `clone(seed=None)` | an untrained copy with the same settings, optionally a new seed |
| `get_config(effective=False)` | the settings as a dict; `effective=True` gives the values actually used after automatic sizing |
| `schema_summary()` | one entry per column: role, type, missing share and notes |
| `spec_columns()` | the user columns of the fitted table |

### Attributes

| Attribute | Contents |
|---|---|
| `spec`, `config` | what you passed in |
| `effective_config` | the settings actually used (after automatic sizing) |
| `is_fitted`, `mode`, `tier` | trained or not; the mode; the size tier chosen from the row count |
| `history` | training record (see below) |
| `fit_info` | how many rows went where (see below) |
| `exclusions` | dropped rows and columns, with reasons |

`history` keys:

| Key | Meaning |
|---|---|
| `epochs_run` | number of epochs actually trained |
| `best_epoch` | the epoch whose model was kept. Without validation rows, the last epoch |
| `early_stopped_at` | the epoch at which training stopped early, or `None` if it ran to the epoch limit |
| `best_val_loss` | validation loss of the kept model, or `None` without validation rows |
| `seconds` | training time in seconds |
| `train_loss`, `val_loss` | one value per epoch, for plotting the training curves. `train_loss` includes the fairness penalties; `val_loss` is reconstruction plus target loss only. Not kept in saved models |
| `fairness_weights_at_best` | the fairness penalty weights (`adv`, `mmd`, `hsic`) in force at the kept epoch; all 0 means the fairness training had not started yet |
| `fairness_activity` | whether the fairness losses were active in the kept model ([fairness.md](fairness.md)) |

`fit_info` keys:

| Key | Meaning |
|---|---|
| `n_input` | rows in the table passed to `fit()` |
| `n_used` | rows left after dropping rows with a missing target or sensitive value |
| `n_holdout` | rows kept aside by `holdout_size` for evaluation |
| `n_validation` | rows used only to decide when to stop training |
| `n_train` | rows the model was trained on: `n_used` minus the held-out rows and minus the validation rows split off internally (rows from `val_df` are extra) |
| `validation_source` | where the validation rows came from: `"val_df"`, `"internal split of the training rows"`, or `"none (no early stopping)"` (no validation rows, e.g. under 50 training rows or `training.val_fraction=0`) |

---

## DatasetSpec

```text
from fairprivsynth import DatasetSpec
DatasetSpec(name="dataset", label=None, sensitive=None, categorical=[], numerical=[], ordinal={},
            ordinal_columns=[], structural_missing_groups={}, min_group_count=15, positive_label=None,
            domain_constraints={})
```

Describes your table. Usually only `label` and `sensitive` are needed; column types are detected automatically
([data.md](data.md)).

| Argument | Meaning |
|---|---|
| `name` | dataset name shown in reports and log messages |
| `label` | the target column (what a model would predict), or `None` |
| `sensitive` | the column that defines the groups to protect (e.g. `"sex"`), or `None` |
| `categorical` | columns to treat as categories even if they hold numbers (e.g. codes) |
| `numerical` | columns to treat as numbers |
| `ordinal` | ordered categories with their order, e.g. `{"education": ["school", "college", "degree"]}` |
| `ordinal_columns` | ordered columns whose order is taken from the data |
| `structural_missing_groups` | `{name: [columns]}` for columns that are missing together. Stored only; it does not change the model |
| `min_group_count` | groups with fewer held-out rows are left out of fairness gaps |
| `positive_label` | the favourable outcome for fairness metrics, e.g. `1` or `"approved"` (default: the largest value) |
| `domain_constraints` | hard limits for numeric columns, e.g. `{"age": (18, 100)}` |

`to_dict()` and `DatasetSpec.from_dict(d)` convert to and from a plain dict.

---

## SynthConfig

```text
from fairprivsynth import SynthConfig
SynthConfig(mode=None, random_state=None, *, preprocessing=None, model=None, training=None, fairness=None,
            privacy=None, generation=None, evaluation=None, seed=None, device="auto")
```

All settings, grouped in sections. Every option of every section is described in
[configuration.md](configuration.md#option-tables).

| Argument | Meaning |
|---|---|
| `mode` | `"none"`, `"fairness"`, `"privacy"` or `"both"`: which mechanisms are on |
| `random_state` / `seed` | random seed (default 42); the two names mean the same |
| `preprocessing`, `model`, `training`, `fairness`, `privacy`, `generation`, `evaluation` | section objects: `PreprocessingConfig`, `ModelConfig`, `TrainingConfig`, `FairnessConfig`, `PrivacyConfig`, `GenerationConfig`, `EvaluationConfig` (default: their defaults) |
| `device` | `"auto"` (GPU if available), `"cpu"` or `"cuda"`. The copula always uses the CPU |

| Method | What it does |
|---|---|
| `SynthConfig.from_mode(mode, **overrides)` | a config for a mode, with optional changes |
| `with_overrides(**overrides)` | a copy with some settings changed, e.g. `cfg.with_overrides(training={"epochs": 50}, seed=1)` |
| `validate()` | check all settings; raises `ConfigError` with an explanation, else returns the config |
| `to_dict()`, `SynthConfig.from_dict(d, strict=True)` | convert to and from a plain dict. `strict=False` ignores unknown options with a warning |
| `save_json(path)`, `SynthConfig.load_json(path, strict=True)` | write and read a JSON file |
| `SynthConfig.legacy_compat(mode="both", seed=42)` | settings that reproduce the original research code (for regression checks) |
| `mode` (property) | the current mode, derived from `fairness.enabled` and `privacy.enabled` |

`EvalConfig` is an older name for `EvaluationConfig`.

### `apply_size_tier(cfg, n_rows)`

Returns `(config_copy, tier_name)`: the configuration after automatic sizing for `n_rows` training rows (smaller
tables get a smaller network and more epochs). `fit()` does this for you.

---

## Run folders: `run_experiment` and friends

These functions write a complete folder: `synthetic.csv`, `model/`, both reports and figures ([reports.md](reports.md)).
Each returns an [`ExperimentResult`](#experimentresult). An existing folder is never overwritten unless
`overwrite=True`; a numbered folder (`_2`, `_3`, ...) is created instead.

### `run_experiment(data, spec, config=None, *, out_dir="outputs/experiment", name=None, n_synthetic=None, holdout_size=0.2, sample_seed=None, thresholds=None, evaluation_config=None, noise_levels=None, cv_folds=None, explain=None, column_descriptions=None, figures="auto", overwrite=False, verbose=True)`

Split, train, generate, evaluate and write the folder in one call.

| Argument | Meaning |
|---|---|
| `data` | the real table |
| `spec` | a `DatasetSpec` |
| `config` | a `SynthConfig` (default: mode `"none"`) |
| `out_dir` | the folder to write |
| `name` | experiment name used in the reports (default: the folder name) |
| `n_synthetic` | rows to generate (default: as many as the rows used for training) |
| `holdout_size` | share of rows kept aside for evaluation |
| `sample_seed` | seed for generating the rows |
| `thresholds` | pass/fail rules, e.g. `{"max_mean_ks": 0.3}` ([evaluation.md](evaluation.md#passfail-thresholds-pass-fail-and-not_evaluated)) |
| `evaluation_config` | an `EvaluationConfig` (default: `config.evaluation`) |
| `noise_levels` | also measure the privacy-noise trade-off (as in `evaluate()`) |
| `cv_folds` | also run cross-validation with this many folds |
| `explain` | also explain the results with SHAP (needs the `explain` extra) |
| `column_descriptions` | `{column: description}` shown in the reports |
| `figures` | `"auto"` (when matplotlib is installed), `True` or `False` |
| `overwrite` | replace an existing folder |
| `verbose` | print a short summary at the end |

### `save_experiment(synthesizer, synthetic, report, out_dir, *, name=None, data=None, cv_report=None, column_descriptions=None, figures="auto", overwrite=False, verbose=True)`

Write a run folder for results you produced yourself.

| Argument | Meaning |
|---|---|
| `synthesizer` | the fitted `TabularSynthesizer` |
| `synthetic` | the synthetic rows that were evaluated |
| `report` | their `EvaluationReport` |
| `out_dir` | the folder to write |
| `data` | the original table, used only to count missing values for the reports |
| `cv_report` | an optional `CVReport` to include |
| `name`, `column_descriptions`, `figures`, `overwrite`, `verbose` | as in `run_experiment` |

### `sample_from_saved_model(model_dir, n, *, seed=None, out_dir=None, name=None, real_data=None, train_data=None, thresholds=None, evaluation_config=None, column_descriptions=None, figures="auto", overwrite=False, verbose=True)`

Generate more rows from a saved model, without retraining, into a separate folder.

| Argument | Meaning |
|---|---|
| `model_dir` | a folder written by `save()`, e.g. `outputs/run/model` |
| `n` | number of rows |
| `seed` | sampling seed; a different seed gives different rows |
| `out_dir` | output folder (default: next to the training run, ending in `_sampling`) |
| `real_data` | real rows NOT used for training; when given, the new rows are evaluated |
| `train_data` | the original training rows, if available; enables the privacy attacks |
| `thresholds`, `evaluation_config` | settings for that evaluation |
| `name`, `column_descriptions`, `figures`, `overwrite`, `verbose` | as in `run_experiment` |

### `ExperimentResult`

| Attribute | Contents |
|---|---|
| `out_dir` | the folder actually written |
| `synthesizer` | the fitted or loaded synthesizer |
| `synthetic` | the generated rows |
| `report`, `cv_report` | the `EvaluationReport` and, if run, the `CVReport` (else `None`) |
| `paths` | `{output name: file path}` |
| `verdicts` | a short verdict per area (similarity, usefulness, fairness, privacy) |
| `summary` | the summary text printed at the end |

---

## Splitting and profiling

### `split_data(df, spec, val_size=0.2, test_size=0.2, seed=42, stratify=True)`

Split a table into training, validation and test parts that share no rows. Returns a `DataSplit`.

| Argument | Meaning |
|---|---|
| `df` | the table |
| `spec` | a `DatasetSpec` (only the target and sensitive columns are used) |
| `val_size` | validation share (0 = no validation part) |
| `test_size` | test share |
| `seed` | random seed |
| `stratify` | keep target and group proportions similar in every part |

`DataSplit` has `train`, `val` (or `None`) and `test`, plus `sizes()` and `assert_disjoint()` (raises
`LeakageError` if a row appears in two parts).

### `profile_dataset(df, spec, cfg=None)`

Check a table before training: column types, missing values, group and class balance, possible proxies of the
sensitive attribute. Returns a `DatasetProfile`. `cfg` is an optional `PreprocessingConfig`.

| `DatasetProfile` method | Returns |
|---|---|
| `summary()` | row and column counts, target type, columns that would be dropped |
| `diagnostics` (attribute) | the detailed checks |
| `recommend()` | a list of suggestions, each with `topic`, `severity` and `message` (rules of thumb, not guarantees) |
| `suggested_modes()` | which modes look relevant for this table |
| `recommended_config(base=None)` | `(config, notes)`: a size-adjusted copy of `base`. It does not switch fairness or privacy on |
| `report()`, `to_json()` | everything above as a dict or JSON text |

| `DatasetProfile` attribute | Contents |
|---|---|
| `target_type` | `"classification"` or `"regression"`, detected from the target column |
| `feature_types` | `{column: "continuous" / "categorical" / "ordinal"}` as detected (after your `DatasetSpec` overrides) |
| `missing_frac` | `{column: share of missing values}`, from 0 to 1 |
| `dropped_columns` | columns that would be dropped, e.g. because more than `preprocessing.high_missing_threshold` of their values are missing |

---

## Reports

### `EvaluationReport`

Returned by `evaluate()`, `evaluate_holdout()` and `run_experiment()`. Metrics are explained in
[evaluation.md](evaluation.md).

| Attribute | Contents |
|---|---|
| `metrics` | headline values for the synthetic data, e.g. `report.metrics["mean_ks"]` |
| `reference` | the same values for a model trained on real data, where defined |
| `unavailable` | `{metric: reason}` for metrics that could not be computed |
| `confidence_intervals` | bootstrap intervals |
| `thresholds`, `acceptance`, `acceptance_overall` | your pass/fail rules, each result, and the overall `PASS` / `FAIL` / `NOT_EVALUATED` |
| `warnings` | things to check before trusting the results |
| `fidelity`, `utility`, `fairness`, `privacy`, `validity` | detailed results per area |
| `meta`, `protocol`, `dataset`, `configuration`, `reproducibility` | how the evaluation was run |
| `noise_tradeoff`, `explanations`, `figures` | filled when requested |

| Method | What it does |
|---|---|
| `save(path, figures="auto")` | write `<path>.md`, `<path>.json` and figures in `<path>_figures/`; returns the file paths |
| `save_markdown(path)`, `save_json(path)` | write one format only |
| `to_markdown()`, `to_json()`, `to_dict()` | the report as text, JSON or dict |
| `headline()` | a flat dict of the main values |
| `comparison_rows()` | one row per metric: real value, synthetic value, difference and status |
| `metric_definitions()` | the definition of every reported metric |

### `CVReport`

Returned by `evaluate_cv()`.

| Attribute | Contents |
|---|---|
| `folds` | one entry per fold with its sizes and metrics |
| `aggregate` | per metric: mean, standard deviation, minimum, maximum and the number of valid folds |
| `aggregate_reference`, `aggregate_difference` | the same for the real-data model and for synthetic minus real |
| `acceptance`, `acceptance_overall` | pass/fail on the fold means |
| `warnings`, `unavailable`, `protocol` | as in `EvaluationReport` |
| `fold_reports` | the full `EvaluationReport` of every fold |
| `pooled` | results combined over all folds. `pooled["mia_by_group"]`: membership-attack AUC per sensitive group with a 95% interval (`per_group`), the gap between the most and least exposed group (`auc_gap`, `gap_ci95`, `gap_groups`), whether that gap is clearly above 0 (`gap_significant`) and `most_exposed_group`. Groups with too few rows get `None` |

| Method | What it does |
|---|---|
| `summary_frame()` | a DataFrame with one row per metric |
| `save(path, include_fold_reports=False, figures="auto")` | write Markdown, JSON and figures; `include_fold_reports` adds every fold's full report to the JSON |
| `to_markdown()`, `to_json(include_fold_reports=False)`, `to_dict(include_fold_reports=False)` | the report as text, JSON or dict |

---

## Exceptions

All library errors derive from `FairPrivSynthError`, so `except FairPrivSynthError` catches them all.

| Exception | Raised when | Also a |
|---|---|---|
| `ConfigError` | a setting or a combination of settings is invalid | `ValueError` |
| `SpecError` | the `DatasetSpec` names a column that does not exist, or is inconsistent | `ValueError` |
| `UnsupportedDataError` | the table cannot be used (too few rows, unsupported column types, ...) | `ValueError` |
| `NotFittedError` | a method needs a trained model | `RuntimeError` |
| `LeakageError` | evaluation would use rows the model was trained on | `RuntimeError` |

---

## Presets (`fairprivsynth.variants`)

### `variant_config(variant, mode, seed=42, base=None)`

A tested configuration for one generator. Returns a `SynthConfig`.

| Argument | Meaning |
|---|---|
| `variant` | `"vae"` or `"copula"` (all names are in `VARIANTS`; descriptions in `VARIANT_DESCRIPTIONS`) |
| `mode` | `"none"`, `"fairness"`, `"privacy"` or `"both"` |
| `seed` | random seed |
| `base` | a configuration to start from (not modified) |

`fairness_off(cfg)` returns a copy with the training fairness penalties switched off. `FAIRNESS_RAMP_EPOCHS` is the
ramp length the presets use.

---

## Optimisation (`fairprivsynth.optimization`)

### `optimize(df, spec, constraints, base_config=None, space=None, split=None, val_size=0.2, test_size=0.2, selection="max_utility", weights=None, seed=42)`

Try several configurations and pick one that meets all your limits. Candidates are compared on a validation part;
the test part is used once, for the chosen candidate. Returns an `OptimizationResult`.

| Argument | Meaning |
|---|---|
| `df`, `spec` | the table and its `DatasetSpec` |
| `constraints` | a `Constraints` object or a dict of thresholds, e.g. `{"max_mean_ks": 0.25, "min_tstr_score": 0.6}` |
| `base_config` | the configuration candidates start from |
| `space` | a `SearchSpace`: which candidates to try (default grid) |
| `split` | a ready `DataSplit` with a validation part (else one is made from `val_size` and `test_size`) |
| `selection` | how to choose among candidates that meet every limit: `"max_utility"`, `"min_fairness_gap"`, `"min_privacy_risk"` or `"weighted"` |
| `weights` | for `"weighted"`: `{"utility": ..., "fairness": ..., "privacy": ..., "fidelity": ...}` |
| `seed` | seed for the split, the models and the evaluation |

| Class | Arguments |
|---|---|
| `Constraints(fairness, privacy, utility, fidelity, extra)` | groups the four limit objects below; `extra` holds any other threshold names. `Constraints.from_thresholds(dict)` builds it from a flat dict |
| `FairnessConstraints` | `max_demographic_parity_diff`, `max_equal_opportunity_diff`, `max_equalized_odds_diff`, `max_group_mean_gap` |
| `PrivacyConstraints` | `max_mia_advantage`, `max_aia_member_gap` |
| `UtilityConstraints` | `metric` (`"accuracy"`, `"f1_macro"` or `"roc_auc"`), `min_tstr_score`, `max_tstr_rmse`, `max_drop_vs_real` |
| `FidelityConstraints` | `max_mean_ks`, `max_correlation_difference`, `max_mean_tvd` |
| `SearchSpace` | `modes`, `fairness_strengths`, `noise_sigmas`, `model_sizes` (`(latent_dim, hidden_dim)` pairs), `max_trials` (randomly keep at most this many), `seed` |

Every limit defaults to `None` (no limit). `OptimizationResult` has `feasible`, `best` (a `CandidateResult`),
`best_synthesizer`, `candidates`, `final_report` (test-part evaluation of the choice), `holds_on_test` and a readable
`message`.

---

## Mode comparison (`fairprivsynth.benchmark`)

### `compare_modes(df, spec, base_config=None, modes=("none", "fairness", "privacy", "both"), seeds=(0, 1, 2), test_size=0.25, extra_configs=None, align_generation=True, classifiers=None)`

Train and evaluate each mode on several seeded splits and compare. Returns a `ComparisonResult` with `runs` (one row
per mode and seed), `mean`, `std` and `reports`.

| Argument | Meaning |
|---|---|
| `df`, `spec` | the table and its `DatasetSpec` |
| `base_config` | the configuration the modes start from |
| `modes` | modes to compare |
| `seeds` | one split and model per seed |
| `test_size` | held-out share per split |
| `extra_configs` | more configurations to include, as `{name: SynthConfig}` |
| `align_generation` | use the same sampling settings for every mode, so differences come from the mechanisms |
| `classifiers` | downstream models (default: from the configuration) |

`config_for_mode(base, mode)` returns a copy of `base` switched to `mode`.

---

## Datasets

### `fairprivsynth.datasets` (offline, generated)

| Function | Returns |
|---|---|
| `make_sample_dataset(n=1000, seed=0, bias=1.0, missing=0.05)` | a small loan-style table (`approved` target, `sex` sensitive). `bias`: how strongly the outcome depends on sex; `missing`: share of missing values in one column. Use with `SAMPLE_SPEC` |
| `make_mixed_dataset(n=400, seed=0, regression=False)` | a table with every supported column kind; `regression=True` gives a numeric target. Use with `DatasetSpec(**MIXED_SPEC_KW)` |

### `fairprivsynth.loaders` (real benchmark data)

Functions without a `path` download the data when called (never on import) and need the `datasets` extra
([datasets.md](datasets.md)).

| Function | Returns |
|---|---|
| `load_adult()`, `load_german()`, `load_compas()`, `load_heart()`, `load_cirrhosis()` | the downloaded dataset as a DataFrame |
| `load_heart_file(path)` | the Heart data from a local copy of `processed.cleveland.data` |
| `load_german_file(path, drop_attribute9=False)` | German credit from a local `german.data`; `drop_attribute9=True` removes the column the `sex` column is derived from |
| `load_dataset(name)` | `(df, spec)` for `"adult"`, `"german"`, `"compas"`, `"heart"` or `"cirrhosis"` |

`DATASET_SPECS` holds the `DatasetSpec` of each benchmark dataset.

---

## Evaluation tools

### `fairprivsynth.evaluation.tradeoff.noise_tradeoff(synthesizer, levels=(0.0, 0.05, 0.1, 0.25, 0.5, 1.0), config=None, seed=None, **evaluate_kwargs)`

Evaluate one trained model at several privacy-noise levels without retraining. Returns a `NoiseTradeoff` with one
row of metrics per level. `evaluate(noise_levels=...)` calls this for you.

| Argument | Meaning |
|---|---|
| `synthesizer` | a fitted synthesizer whose training rows are still in memory (not a loaded one) |
| `levels` | noise levels to try (`DEFAULT_NOISE_LEVELS` is the default list) |
| `config` | evaluation settings (bootstrap intervals are switched off for the sweep) |
| `seed` | evaluation seed, the same for every level |
| `**evaluate_kwargs` | passed on to `evaluate()`, e.g. `holdout=` |

### `fairprivsynth.evaluation.explain`

SHAP explanations of an evaluation; switch them on with `EvaluationConfig(explain=True)` or
`run_experiment(explain=True)` ([evaluation.md](evaluation.md#explaining-the-results)). Needs the `explain` extra.
`shap_available()` tells whether SHAP is installed. `explain_evaluation`, `explain_utility`, `explain_fairness`,
`explain_privacy`, `explain_generator` and `explanations_markdown` are the parts it is built from.

### `fairprivsynth.evaluation` building blocks

For custom pipelines. Most users never call these: `evaluate()` combines them.

| Function | What it does |
|---|---|
| `check_thresholds(metrics, thresholds, target_type=None, unavailable=None)` | judge a dict of metrics against pass/fail rules; returns one result per rule (`PASS`, `FAIL` or `NOT_EVALUATED`). Valid rule names are in `THRESHOLD_METRICS` |
| `run_cross_validation(template, df, n_splits=None, random_state=None, config=None, stratify=None, progress=False, keep_fold_reports=True)` | the function behind `evaluate_cv`; `template` is an unfitted synthesizer |
| `seed_robustness(split, spec, cfg, seeds, n_samples=None)` | retrain with several seeds on the same split, to see how much results vary |
| `summarize_runs(rows)` | mean, std, min, max and count of a list of metric dicts |
| `evaluate_synthetic`, `fidelity_report`, `utility_report`, `group_stats`, `membership_inference`, `attribute_inference`, `nn_disclosure`, `validity_report` | the individual evaluation steps; they expect the fitted preprocessor (`synthesizer.prep`) and prepared tables. See their docstrings |

---

## Privacy tools (`fairprivsynth.privacy`)

| Name | What it does |
|---|---|
| `TabularPrivacyModule(k=10, target_sigma=0.05)` | the adaptive latent noise: adds more noise to latent codes in sparse regions. `target_sigma` sets the strength, `k` the number of neighbours used to measure sparseness. Not differential privacy |
| `resolve_noise_params(dataset_name, target_sigma, k)` | the noise settings actually used: your `target_sigma` and `k`, else the preset for `dataset_name` (`PRIVACY_PRESETS`), else `0.05` and `10` |
| `latent_distinguishability_audit(z_real, z_private, cv=5, seed=0)` | how well a classifier tells latent codes (`z_real`) from their noised copies (`z_private`); 0.5 = it cannot. `cv`: folds for honest held-out accuracy. Alias: `run_membership_inference_audit` |

---

## Reporting tools (`fairprivsynth.reporting`)

| Name | What it does |
|---|---|
| `assess(report)` | `{area: AreaVerdict}`: a short verdict on similarity, usefulness, fairness and privacy, as in the reports |
| `explain(key)` | the plain-language explanation of a metric (a `MetricExplanation`), e.g. `explain("mean_ks").plain` |
| `documented_metrics()` | the names of all metrics that have an explanation |
| `prepare_run_dir(path, overwrite=False)` | create an empty run folder; returns its path (numbered if `path` is not empty) |
| `CONCEPTS`, `FIGURES` | the texts used in the reports for general concepts and figures |

---

## Figures (`fairprivsynth.report_figures`)

Needs the `plots` extra. `EvaluationReport.save()` and `run_experiment()` draw these for you.

| Function | Draws |
|---|---|
| `write_report_figures(plot_data, out_dir, ...)` | every applicable figure into `out_dir`; returns `{name: path}` |
| `plot_marginal_distributions`, `plot_correlation_comparison`, `plot_group_fairness`, `plot_membership_roc`, `plot_noise_tradeoff`, `plot_tradeoff_curves` | one figure each: column distributions, correlations, group outcomes, membership-attack ROC, noise trade-off, and utility plotted against privacy and against fairness for the noise sweep |
| `plot_explain_utility`, `plot_explain_fairness`, `plot_explain_privacy`, `plot_explain_generator` | the SHAP explanation figures |
| `collect_plot_data(prep, spec, holdout, synthetic, train=None)` | the inputs those functions need |

`fairprivsynth.plotting` has further optional figures: `plot_distribution_comparison`, `plot_mode_comparison`,
`plot_causal_graph`, `fit_feature_level_scm`, `export_edge_list`.

---

## Advanced building blocks

For research and extension; not needed for normal use. See [methodology.md](methodology.md) for the maths.

| Module | Names |
|---|---|
| `fairprivsynth.models` | `FairVAE` (the neural generator), `LinearSCM`; `models.copula.GaussianCopulaFairModel` (the copula generator) |
| `fairprivsynth.fairness` | the fairness losses `conditional_mmd_loss`, `hsic_loss`, `pairwise_mmd`, `gaussian_kernel`, `latent_consistency_loss`; `GradientReversal` / `grad_reverse`; `AdaptiveFairnessScheduler` (how the penalties grow during training); `fairness.repair.ProxyLabelRepair` (label adjustment) |

---

## Command line (`fairprivsynth.cli`)

`main(argv=None)` runs the `fairprivsynth` command (`argv`: a list of arguments, default: the real command line);
`build_parser()` returns its argument parser. Commands and options are in [cli.md](cli.md).

---

## Logging (`fairprivsynth.utils`)

### `setup_logging(level="INFO")`

Print the library's log messages to the console (stderr). Safe to call more than once; later calls only change the
level.

| Argument | Meaning |
|---|---|
| `level` | `"DEBUG"`, `"INFO"`, `"WARNING"` or `"ERROR"` (any case), or a number such as `logging.WARNING` |

Raises `ValueError` for an unknown level name. Messages use the logger `fairprivsynth` and its children (e.g.
`fairprivsynth.training`), so `logging.getLogger("fairprivsynth").setLevel(...)` also works. What each level shows:
[user_guide.md](user_guide.md#logging).

### `get_logger(name=None)`

A logger inside the library's namespace, e.g. `get_logger("my_script")` gives `fairprivsynth.my_script`. Messages
you log with it appear together with the library's, in the same format, and follow the level set by
`setup_logging`. `name=None` returns the `fairprivsynth` logger itself.

---

## Data cleaning (`fairprivsynth.cleaning`)

| Function | What it does |
|---|---|
| `clean_strings(df)` | returns a copy in which text cells are trimmed of surrounding spaces and the placeholders `"?"`, `"-"`, `""`, `"nan"`, `"NaN"` and `"None"` become missing values. Number columns are not changed |
| `missing_summary(df)` | a table with the number and percentage of missing values per column, most missing first |

---

## Stability

The version is below 1.0: minor releases may change the API, with a compatibility alias where possible. Models saved
by one 0.x version can be loaded by later 0.x versions; a warning is logged when the versions differ.
