# Troubleshooting

**Type: guide.** Find your problem in the [frequently asked questions](#common-problems-faq) by stage, or look up an
exact error message or report warning in the tables below. For general questions see the [FAQ](faq.md).

## Common problems (FAQ)

### Installation

**`fairprivsynth` or `python` is "not found".** The virtual environment is not active in this terminal, or Python is
not on the PATH. Activate the environment ([installation.md](installation.md#4-create-and-activate-a-virtual-environment))
or run `python -m fairprivsynth.cli`. The [installation problems table](installation.md#common-installation-problems)
covers Python versions, Git, PyTorch downloads and PowerShell.

**`import fairprivsynth` fails in Jupyter or my editor, but works in the terminal.** The notebook or editor uses a
different Python. Select the interpreter of your virtual environment (VS Code: *Python: Select Interpreter*), or
install the library from inside the notebook with `%pip install "git+https://github.com/Mahika-07/Multimodal-Synthetic-Data-Generation-.git"`.

### Preparing data

**My dates, IDs or text columns cause errors or strange results.** Dates are rejected: convert them to numbers. IDs
and free text are not meaningful features: drop them ([data.md](data.md#dataset-preparation-checklist)).

**A column I need disappeared.** It had more than 60% missing values and was dropped; the report lists it. Set
`preprocessing={"keep_high_missing_columns": True}` to keep it.

**Rows disappeared.** Rows with a missing target or sensitive value are removed (counted in
`synthesizer.exclusions.rows_dropped` and the report). Fill or drop them yourself if another treatment is right.

**Codes such as 1, 2, 3 come out as 2.4.** The column was inferred as numerical. Declare it with
`DatasetSpec(categorical=[...])`.

### Training

**Training is slow.** The size tiers favour quality on small data (up to 350 epochs, with early stopping). For a quick
look use `training={"epochs": 30, "auto_size": False}` and `evaluation={"n_bootstrap": 0}`, and evaluate with a single
downstream model; the copula backend is often faster on CPU; a CUDA GPU speeds up the VAE on large data.

**The report says the fairness losses were INACTIVE.** Training kept a checkpoint from before the fairness penalties
ramped in. Use a preset (`variant_config("vae", mode)`) or set `fairness.ramp_epochs` and
`training.early_stopping_start_epoch="auto"` ([fairness.md](fairness.md#1-fairness-penalties-during-training)).

**`ConfigError ... label_repair='proxy' needs a binary classification label` with a preset.** The presets include the
label repair, which supports yes/no targets only. Add `.with_overrides(generation={"label_repair": "none"})`.

### Generated data

**The proportions of outcomes or groups in the synthetic data differ from the real data.** The default
`generation.anchor_strategy="balanced"` rebalances (outcome × group) combinations. Use `"proportional"` (the presets
do) to keep the real proportions.

**Decimal columns have many more decimals than my data.** Only integer columns are rounded; round decimal columns
yourself after generation if needed (`synthetic["hours"] = synthetic["hours"].round(1)`).

**The synthetic data contain no missing values although mine did.** Intended: `generation.restore_missingness=False`
by default. Set it to `True` to re-insert missing values.

### Evaluation

**`LeakageError: no held-out data`.** The model was fitted on all rows, so nothing unseen is left to evaluate
against. Fit with `holdout_size=0.2`, pass `holdout=` rows you kept aside, or use `run_experiment` / `evaluate_cv`.

**A metric is N/A (`None`).** It could not be computed; `report.unavailable[metric]` says why: no target, no
sensitive attribute, a group below `min_group_size`, or a class missing from the held-out rows. N/A is not 0.

**The membership-attack AUC is clearly above 0.5.** Synthetic rows sit close to training records. Try more privacy
noise (`evaluate(noise_levels=[...])` shows the trade-off), `sensitive_strategy="marginal"`, and check per-group
results ([privacy.md](privacy.md#interpreting-privacy-results)).

**Results change between runs.** Different seeds, splits or sampling draws change single-split numbers, especially on
small data. Fix `random_state`, compare with cross-validation and several seeds
([reproducibility.md](reproducibility.md)).

### Saving and loading

**`evaluate()` after `load` raises or skips the privacy attacks.** A loaded model does not contain its training rows.
Pass `holdout=` (rows never used for fitting) and `train=` (the original training rows)
([saving_and_loading.md](saving_and_loading.md#behaviour-after-loading)).

**A warning says the model was saved by another version.** It loads anyway; regenerate it with the current version if
results look wrong.

**`with_privacy_noise` raises `NotFittedError` after `load`.** Re-noising needs the training rows; refit, or choose
the noise level before saving.

## Errors

| Error (abbreviated) | Cause | Fix |
|---|---|---|
| `UnsupportedDataError: unsupported column(s): 'date': datetime/timedelta/period` | a datetime-like column | convert it to numbers (year, days since a reference date) or drop it |
| `UnsupportedDataError: ... contains +-inf` | infinite values | replace with `NaN` (`df.replace([np.inf, -np.inf], np.nan)`) or clip explicitly |
| `UnsupportedDataError: ... cells hold lists/dicts/arrays/bytes` | nested values | expand them into scalar columns or drop the column |
| `UnsupportedDataError: all column names must be strings` / `duplicate column names` | integer or repeated names | `df.columns = df.columns.astype(str)`; rename duplicates |
| `UnsupportedDataError: only N rows` | fewer than 10 usable rows | more data; rows with a missing label or sensitive value are dropped first |
| `UnsupportedDataError: no usable feature columns remain after preprocessing` | every feature was dropped (e.g. too many missing values) | lower the missing share, or `preprocessing={"keep_high_missing_columns": True}` |
| `SpecError: DatasetSpec.label refers to column 'x', which is not in the data` | typo or wrong file | check the column names listed in the message |
| `SpecError: columns [...] are listed as both categorical and numerical` | conflicting type overrides | list each column under one type only |
| `SpecError: ordinal column 'c': values [...] are not among the declared levels` | the data has a level you did not declare | add it to `ordinal={...}` in order |
| `SpecError: column 'c' was declared numerical but fewer than 90% ... parse as numbers` | text in a numeric column | clean it, or declare it categorical |
| `ConfigError: fairness mode needs DatasetSpec.sensitive` | `mode="fairness"` / `"both"` without a sensitive attribute | set `sensitive=...` or use `"none"` / `"privacy"` |
| `ConfigError: training.early_stopping_start_epoch=E >= effective epochs T` | `"auto"` start (warm-up + ramp) beyond the training length, e.g. a variant with few epochs | more `training.epochs`, a smaller `fairness.ramp_epochs`, or `early_stopping_start_epoch=None` |
| `ConfigError: generation.label_repair='proxy' needs a binary classification label` | label repair on a multiclass or regression target | `generation={"label_repair": "none"}` |
| `ConfigError: unknown option training.epoch; valid options: [...]` | typo in an override | use a name from the list |
| `ConfigError: unknown threshold ...` | typo in a threshold name | see the suggestions in the message and [evaluation.md](evaluation.md#acceptance-thresholds) |
| `LeakageError: no held-out data` | `evaluate()` without reserved rows | `fit(df, holdout_size=0.2)`, or pass `holdout=` / `original=`, or use `evaluate_holdout` / `evaluate_cv` |
| `LeakageError: ... only N held-out rows remain, so an evaluation against original would be in-sample` | `evaluate(original=df)` after fitting on (almost) all of `df` | as above |
| `NotFittedError: call fit() first` | sampling or evaluating an unfitted synthesizer | call `fit` (or `load`) |
| `NotFittedError: training rows are not in memory (loaded model)` | `with_privacy_noise` after `load` | refit, or re-noise before saving |
| `FileNotFoundError: ... is not a saved FairPrivSynth model directory` | wrong path for `load` | pass the directory written by `save` |
| `ImportError: pip install 'fairprivsynth[datasets]'` | a dataset loader without the optional extra | install the `datasets` extra |

All library errors derive from `fairprivsynth.FairPrivSynthError`; `ConfigError`, `SpecError` and
`UnsupportedDataError` are also `ValueError`s, `NotFittedError` and `LeakageError` also `RuntimeError`s.

## Warnings in reports

| Warning | Meaning | What to do |
|---|---|---|
| fairness losses enabled but INACTIVE / PARTIAL in the selected model | early stopping chose a checkpoint before the fairness weights ramped in | set `fairness.ramp_epochs` and `training.early_stopping_start_epoch="auto"`, or use the `vae` / `copula` preset |
| held-out set has only N rows | metrics are noisy | use `evaluate_cv` and several seeds |
| groups [...] are below min_group_size and excluded from fairness gaps | too few held-out rows in a group | more data, fewer folds, or a lower `min_group_size` (noisier) |
| MIA AUC CI includes 0.5 | the attack is not distinguishable from chance on this split | check per-group results and other seeds |
| N% of held-out rows also appear in train | duplicates between train and held-out | deduplicate, or interpret membership attacks with care |
| sensitive_strategy='...' with a decoder that does not see the sensitive attribute | proxies may contradict the sampled sensitive value | set `model.decoder_conditions_on_s=True` |
| held-out rows were not checked against the fitting rows | `evaluate(original=...)` on a loaded model | use `evaluate(holdout=...)` with rows you know were not used for fitting |
| decoder conditioned on a sampled sensitive value without the fairness losses | the sensitive value is drawn anew for each row, but without fairness training the latent code still carries the group of the original record, so other columns can match that group instead of the drawn one | switch fairness on (mode `"fairness"` or `"both"`), or keep the record's own group with `generation.sensitive_strategy="anchor"` |
| group-calibrated noise did not reach the target exposure for [groups] | with `privacy.group_calibration`, even the largest multiplier in `privacy.calibration_grid` left these groups more exposed than the least exposed group | add larger values to `calibration_grid`, and check the per-group privacy results for these groups |
| copula target ... not covered by the latent noise | with the copula, the target is predicted by a separate gradient-boosting model trained on the real training rows; the privacy noise protects the latent codes, not this model | expected with the default copula settings. If this matters for your data, use `model.copula_target="copula"` (usually lower utility) |
| sensitive_strategy='label_conditional' conditions s on the copula's label ... | the sensitive value is drawn based on a target value that the gradient-boosting step then replaces, so the two can disagree | use `generation.sensitive_strategy="marginal"`, or `model.copula_target="copula"` |

## Other issues

See also [Training](#training) and [Generated data](#generated-data) above.

* **A saved report has no figures.** matplotlib is not installed; install the `plots` extra, or call
  `save(path, figures=True)` to get an error instead of a silent skip. The CLI flag `--no-figures` turns them off.

* **Results differ between runs.** Check that the seed, data, configuration and package versions are identical and
  that you run on CPU ([reproducibility.md](reproducibility.md)).
* **Warnings from scikit-learn's imputer** (`ConvergenceWarning: [IterativeImputer] Early stopping criterion not
  reached`) come from MICE on numeric columns with missing values; raise `preprocessing.mice_max_iter` if needed.
* **A metric is `None`.** Read `report.unavailable[metric]`; common reasons are a missing target or sensitive
  attribute, too few rows per group, or a class absent from the held-out rows.
* **Large one-hot width.** Categorical columns with many levels are one-hot encoded; there is no rare-category
  grouping. Group rare levels yourself if needed.
