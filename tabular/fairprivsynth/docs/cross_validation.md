# Cross-validation and leakage prevention

**Type: guide and reference.**

**In plain terms.** Testing a generator on rows it trained on is like grading students with the exam they studied
from: it rewards memorising. This mistake is called **leakage** (information from the test data leaking into training).
FairPrivSynth always tests on rows the generator never saw.

**Cross-validation** goes one step further. Instead of one split into training and test rows, the data are divided
into *k* parts ("folds", for example 5). Each fold serves once as the test set while a new generator is trained on the
other four. You get *k* results, and their average and spread show how much a result depends on the particular split.
On small data a single split can be lucky or unlucky, so use cross-validation for results you will report or base a
decision on. It costs *k* trainings.

An evaluation is only honest if the real rows used to judge the synthetic data played no part in fitting or
selecting the model. FairPrivSynth enforces three roles throughout:

| Role | Used for | Never used for |
|---|---|---|
| **train** | preprocessing statistics, size tier, model weights, latent bank, label-repair and chained-target models | evaluation |
| **validation** | early stopping (an internal split of the training rows, or `fit(val_df=...)`); candidate scoring in `optimize` | final reporting |
| **held-out / test** | evaluation only | fitting, early stopping, model selection |

The original research implementation selected checkpoints on its test folds; the library does not reproduce that defect
under any configuration.

## Protocols

### Reserved holdout: `fit(df, holdout_size=...)` + `evaluate()`

```python
from fairprivsynth import DatasetSpec, SynthConfig, TabularSynthesizer
from fairprivsynth.datasets import make_sample_dataset

df = make_sample_dataset(n=900, seed=0)
spec = DatasetSpec(label="approved", sensitive="sex")
syn = TabularSynthesizer(spec, SynthConfig(mode="both", random_state=0)).fit(df, holdout_size=0.2)
report = syn.evaluate()                    # held-out = the reserved 20 %
same = syn.evaluate(original=df)           # held-out = rows of df not used by fit (exact-row multiset difference)
print(report.protocol["name"], same.protocol["name"], same.protocol["n_removed_as_fit_rows"])
```

`evaluate(original=df)` removes from `df` every row used by `fit` (training and validation rows, matched as a
multiset of exact rows) and raises `LeakageError` if fewer than 10 rows remain. Rows of `df` that coincidentally
duplicate a training row are treated as fitting rows, which is conservative. After `load()` the fitting rows are
unknown: `evaluate(original=...)` then cannot check disjointness and says so in a warning; use `holdout=` instead.

### Your own split: `evaluate(holdout=test_df)`

```python
from fairprivsynth import split_data

split = split_data(df, spec, val_size=0.0, test_size=0.25, seed=0)    # disjoint, stratified, index labels kept
syn2 = TabularSynthesizer(spec, SynthConfig(mode="both", random_state=0)).fit(split.train)
report2 = syn2.evaluate(holdout=split.test)
print(report2.meta["holdout_rows_also_in_train_fraction"])
```

The overlap between held-out and training rows is measured and reported; above 20% the report warns that the
non-member set is contaminated.

### Single split, fresh model: `evaluate_holdout(df)`

Fits a clone of the synthesizer (same spec and configuration) on a stratified training split and evaluates it on the
held-out split. The synthesizer you call it on is not modified.

### K-fold cross-validation: `evaluate_cv(df)`

```python
from fairprivsynth import EvaluationConfig

cv = TabularSynthesizer(spec, SynthConfig(mode="both", random_state=0)).evaluate_cv(
    df, n_splits=3, random_state=0, config=EvaluationConfig(thresholds={"max_mean_ks": 0.3}, n_bootstrap=50)
)
print(cv.protocol["strategy"], cv.protocol["reason"])
print(cv.summary_frame()[["mean", "std", "n_valid", "reference_mean"]].round(3))
print(cv.aggregate["tstr_score"]["values"])          # per-fold values
fold0 = cv.fold_reports[0]                           # full EvaluationReport of fold 0
cv.save("cv_report")                                 # .md and .json; include_fold_reports=True embeds every fold
```

For each fold an **independent** model is fitted on that fold's training rows only: preprocessing, size tier,
internal early-stopping split, model, latent bank and every auxiliary model are refitted inside the fold, and the
fold's held-out rows are used only for evaluation. Model, sampling and evaluation seeds are `random_state + fold`.
Folds are generated with `StratifiedKFold` / `KFold` (shuffled), and an internal guard raises `LeakageError` if a
fold ever shared rows between its training and test parts. Test indices are recorded in the report (up to 100,000
rows).

Cross-validation evaluates the **procedure**. A final model fitted on all rows is not covered by it; report the CV
estimate as the expected performance of that procedure.

## Stratification

`EvaluationConfig.stratify` (or the `stratify=` argument):

* `"auto"` (default): classification → joint (label × sensitive group) if every cell has at least `n_splits` rows,
  else label only, else sensitive only, else none; regression → quantile bins of the target (× group when feasible);
  no target → sensitive group when feasible. The chosen strategy and the reason are recorded in the report.
* `"joint"`, `"target"`, `"sensitive"`: force that key; if a stratum is too small, `ConfigError` (no silent fallback).
* `"none"`: plain shuffled k-fold. `True` / `False` mean `"auto"` / `"none"`.

## Small data

On a few hundred rows every metric is noisy: fairness gaps can rest on a dozen rows per group and membership-attack
AUCs move by several points between folds. The CV report warns below 1,000 rows. Look at the fold standard deviation,
use more folds or repeated seeds, and do not over-interpret single-split numbers. Groups smaller than
`min_group_size` held-out rows are excluded from fairness gaps; when that leaves fewer than two groups the gap is
`None` for that fold, and the fold count of valid values (`n_valid`) shows it.
