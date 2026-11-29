# Frequently asked questions

**Type: reference.** Short answers with links to the full explanations. For error messages see
[troubleshooting.md](troubleshooting.md).

### Do I need a GPU?

No. Everything runs on a normal CPU; the tutorial's 1,000 rows train in seconds. A CUDA GPU can speed up the VAE on
large tables. The copula backend always runs on the CPU. GPU runs are seeded but not bit-for-bit reproducible, and GPU
execution is not covered by the project's tests. [installation.md](installation.md#5-decide-cpu-or-gpu)

### Can I use my own CSV?

Yes. Read it with pandas (`pd.read_csv("file.csv")`), describe it with a `DatasetSpec` and fit. From a terminal:
`fairprivsynth run --data file.csv --label <target> --sensitive <group column> --out outputs/run`.
[getting_started.md](getting_started.md#part-2-your-own-csv-file)

### How many records do I need?

At least 10 rows are required technically, but there is no validated minimum for good results. Network size and
training length adapt to the number of rows (size tiers). With a few hundred rows, every metric is noisy and fairness
gaps may rest on a dozen people per group: use cross-validation (the cross-validation report warns below 1,000 rows)
and make sure each sensitive group has at least `min_group_count` (default 15) rows in the held-out part.
[cross_validation.md](cross_validation.md#small-data)

### Do I need to specify every column type?

No. Types are inferred: numbers → numerical, text and true/false → categorical. Declare only what inference gets
wrong: numeric codes that are categories (`categorical=[...]`) and ordered text (`ordinal={...}`). Check the result in
the report's dataset section or with `synthesizer.schema_summary()`. [data.md](data.md#how-column-types-are-decided)

### Can I generate data without a target column?

Yes: leave `label` out of the `DatasetSpec`. Generation works; the usefulness (TSTR) and fairness metrics are then
N/A, because both need an outcome. Fairness mode still runs if you name a sensitive attribute.

### Can I generate data without a sensitive attribute?

Yes: leave `sensitive` out. Use mode `"none"` or `"privacy"`; the fairness modes raise `ConfigError` without a
sensitive attribute, and fairness metrics are N/A.

### What happens to missing values?

Rows missing the target or sensitive value are removed (and counted). Missing numeric values are filled in by an
imputation model, missing categories become an extra category during training, and columns more than 60% empty are
dropped (and listed). By default the synthetic table has no missing values; `generation.restore_missingness=True`
re-inserts them. [data.md](data.md#missing-values-constant-columns-and-rare-categories)

### Does FairPrivSynth guarantee privacy?

No. The adaptive latent noise reduces how closely synthetic rows follow individual training records, but it is not
differential privacy and gives no formal guarantee. The built-in attacks measure specific risks on one split; an attack
that fails does not prove privacy. Some parts of the pipeline are not noised, and the saved model contains information
derived from the training data. [privacy.md](privacy.md)

### Does FairPrivSynth guarantee fairness?

No. Its mechanisms encourage the synthetic data, and models trained on them, to depend less on the sensitive
attribute, and its metrics measure group differences. Whether the result is fair enough depends on the data, the
fairness definition and the application, and must be checked. [fairness.md](fairness.md)

### What is the difference between VAE and copula?

The FairVAE is a neural network that can learn complex, non-linear relations; the factor Gaussian copula is a
statistical model that matches each column's distribution closely but represents only monotone relations, and runs on
the CPU only. Neither is better in general: compare both on your data. [backends.md](backends.md#practical-comparison)

### Why does training take time?

The generator passes over the training data up to several hundred times (epochs), stopping early when it no longer
improves; small tables get more epochs. Evaluation trains further models (downstream models, attackers) and computes
bootstrap intervals; cross-validation repeats everything per fold. For quick trials use
`training={"epochs": 30, "auto_size": False}` and `evaluation={"n_bootstrap": 0}`.
[configuration.md](configuration.md#recipes-for-common-goals)

### Why do some metrics show N/A?

N/A (`None`) means the metric could not be computed, for example no target, no sensitive attribute, a group with
too few held-out rows, or a class missing from the held-out rows. `report.unavailable` and the reports give the reason.
N/A is not a score of 0, and a threshold on an N/A metric is NOT_EVALUATED, never a pass.
[evaluation.md](evaluation.md#how-to-read-any-metric)

### Can I reuse a saved model?

Yes. `synthesizer.save("model_dir")`, later `TabularSynthesizer.load("model_dir").sample(n)`, or
`fairprivsynth resample --model model_dir --n 500`. No retraining and no original data are needed. Treat the model
folder like the training data and only load folders you trust. [saving_and_loading.md](saving_and_loading.md)

### Can I generate more records than the original dataset contains?

Yes: `sample(n)` accepts any `n`. Extra rows repeat the patterns the model learned; they do not add information, and
results computed on a very large synthetic table can look more certain than the real data justify. Privacy attacks
are evaluated on the rows you pass to `evaluate`, so check privacy for the number of rows you intend to release.
