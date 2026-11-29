# Preparing your data

**Type: guide and reference.** The first half explains, in plain language, what kinds of tables FairPrivSynth accepts
and how to prepare yours. The second half ([technical reference](#technical-reference)) lists the exact rules.

## What FairPrivSynth expects

One **table** held in a pandas `DataFrame`: one row per record (a person, an application, a patient) and one column
per property. Read your file with pandas yourself (`pd.read_csv`, `pd.read_excel`, `pd.read_parquet`, ...); the
library never reads or modifies your data files, except that the command line reads the CSV you pass with `--data`
and `save` methods write where you tell them. Column names must be text and unique.

Columns can have three **roles**:

* **Features**: ordinary columns, such as age, income or region. Most columns are features.
* **Target** (optional; also *label* or *outcome*): one column that a prediction model would learn to predict, such
  as "loan approved". It enables the usefulness and fairness checks.
* **Sensitive attribute** (optional): one column describing groups that must be treated fairly, such as sex or
  ethnicity. It enables the fairness mechanisms and checks.

Every feature has a **kind**, which decides how it is learned and generated.

## Column kinds, with examples

| Kind | Meaning | Examples | How FairPrivSynth treats it |
|---|---|---|---|
| **Numerical** (continuous) | numbers where differences and order matter | age 42, income 51,300, blood pressure 120 | learns the distribution; generates new values inside the observed range |
| **Categorical** | a fixed set of labels with no order | occupation (clerk, tech, manager), region | learns how often each label occurs and with what; generates only labels seen in training |
| **Ordinal** | labels with a natural order | education (school < college < graduate), grade A–E | stores the order and treats levels as positions on a scale; generates only declared levels |
| **Boolean** | true / false | owns_home | treated as categorical; generated values are `True` / `False` again |

Two cases need care:

* **Numbers that are really categories.** Codes such as `region_code` = 1, 2, 3 or postal codes are numbers in the
  file, so they are inferred as numerical, and the generator could produce 2.4. Declare them categorical.
* **Ordered text.** FairPrivSynth cannot know that "college" lies between "school" and "graduate". Without a
  declaration, text is categorical (order ignored). Declare the order with `ordinal={...}`.

### How column types are decided

1. Your declarations in `DatasetSpec` win: `ordinal` / `ordinal_columns`, then `categorical`, then `numerical`.
2. Otherwise they are **inferred**: number columns are numerical; true/false columns are categorical; text columns
   are categorical, except that a text column whose values are at least 90% numbers (including values such as
   `>25.8` from lab reports) is numerical.
3. Integer columns stay numerical even when they have few distinct values, unless you declare them categorical or
   set `preprocessing.integer_categorical_max_unique` (for example to 10, to treat integer columns with at most 10
   distinct values as categorical).

You can check the decisions after fitting with `synthesizer.schema_summary()` (example below) and in section B of
the experiment report. Override an inferred type when the column's meaning differs from how it is stored: codes,
IDs stored as numbers that you nevertheless want to keep, or ordered text.

### The target: classification or regression

If the target is a set of classes (yes/no, or several categories) FairPrivSynth treats the task as
**classification**. If it is a number with many distinct values (at least 90% numeric and more than max(10, 5% of the
rows) distinct values) it is **regression**. The type decides which usefulness and fairness metrics are computed
([evaluation.md](evaluation.md)). For fairness metrics on a classification target, name the favourable outcome with
`positive_label` ("approved", "yes", 1); otherwise the largest class value is used, which may not be what you mean.

### The sensitive attribute

One column, with two or more groups (for example Female / Male, or several ethnic groups). Rows where it is missing
are removed. Groups with fewer held-out rows than `min_group_count` (default 15) are left out of fairness gaps,
because rates computed from a handful of people are mostly noise. Only one sensitive attribute is supported:
combinations such as "sex × ethnicity" (intersectional groups) are not.

## Missing values, constant columns and rare categories

**Missing values** (`NaN`, `None`, empty cells read by pandas) are allowed in feature columns:

| Where | What happens |
|---|---|
| target or sensitive attribute | the **row is removed** (it belongs to no group / has no outcome) and counted in the report |
| numeric feature | filled in by an imputation model fitted on the training rows (MICE, see below); the generator also learns *that* the value was missing, through an extra indicator |
| categorical feature | treated as an extra category `__missing__` during training |
| ordinal feature | encoded at the middle (median) level |
| a feature with more than 60% missing values | the **column is dropped** and listed in the report (`preprocessing.high_missing_threshold`); `preprocessing.keep_high_missing_columns=True` keeps it |

By default the **synthetic table has no missing values**: numeric gaps are filled with generated values and the
`__missing__` category is replaced by the most likely real category. Set `generation.restore_missingness=True` to
re-insert missing values where the generator predicts them. Be aware that filled-in values are estimates: if 60% of
patients have no blood-pressure measurement, the synthetic blood pressure of comparable rows is generated, not
measured.

**Constant columns** (the same value in every row) are kept, reported, and reproduced unchanged.

**Rare categories** (for example an occupation held by 2 of 5,000 people) are kept as they are: there is no automatic
grouping, and every category seen in training can appear in the synthetic data. Two consequences: each category adds
a column to the internal encoding (very many categories make training slower), and a category held by one or two
people can make those people recognisable. Merge rare categories yourself (for example into "other") before training
when that matters. `profile_dataset` lists categories held by less than 1% of the rows.

**Categories not seen in training** (in evaluation data) are encoded as "none of the known categories" and counted
in the report; they are never generated.

## A realistic example

A loan dataset with the typical mix of kinds. The code builds a small fictional version so that it runs as is.

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
n = 400
loans = pd.DataFrame({
    "applicant_id": np.arange(1, n + 1),                                     # identifier: remove before training
    "age": rng.integers(18, 75, n),                                          # numerical (integer)
    "income": rng.normal(42000, 12000, n).round(0),                          # numerical
    "employment_type": rng.choice(["salaried", "self-employed", "unemployed"], n),   # categorical
    "education": rng.choice(["school", "college", "graduate"], n),           # ordinal: declare the order
    "credit_grade": rng.choice(list("ABCDE"), n),                            # ordinal: order inferred (sorted)
    "region_code": rng.integers(1, 4, n),                                    # numbers that are categories
    "owns_home": rng.random(n) < 0.4,                                        # boolean
    "gender": rng.choice(["Female", "Male"], n),                             # sensitive attribute
})
loans.loc[rng.random(n) < 0.1, "income"] = np.nan                            # 10% missing incomes
loans["approved"] = np.where(rng.random(n) < 0.5, "yes", "no")               # target
loans = loans.drop(columns=["applicant_id"])                                 # identifiers are not features
```

Describe it with a `DatasetSpec`:

```python
from fairprivsynth import DatasetSpec

loan_spec = DatasetSpec(
    name="loans",                                              # shown in reports (and selects a noise preset, see privacy.md)
    label="approved",                                          # target; omit for target-free generation
    sensitive="gender",                                        # sensitive attribute; omit if there is none
    positive_label="yes",                                      # favourable outcome for fairness metrics
    categorical=["region_code"],                               # integer codes that are categories
    ordinal={"education": ["school", "college", "graduate"]},  # ordered levels, lowest first
    ordinal_columns=["credit_grade"],                          # ordinal, order taken from the sorted values (A < ... < E)
    min_group_count=10,                                        # default 15; smaller groups are left out of fairness gaps
    domain_constraints={"age": (18, 100)},                     # public bounds: synthetic ages stay inside them
)
```

Check how every column was understood. A short fit is enough to see the schema (the settings below make it quick;
they are not good settings for real use):

```python
from fairprivsynth import SynthConfig, TabularSynthesizer

quick = SynthConfig(mode="none", random_state=0).with_overrides(training={"epochs": 5, "auto_size": False})
check = TabularSynthesizer(loan_spec, quick).fit(loans)
for column, info in check.schema_summary().items():
    print(f"{column:16s} {info['role']:10s} {info['kind']}")
```

**Output:**

```text
age              feature    continuous
income           feature    continuous
employment_type  feature    categorical
education        feature    ordinal
credit_grade     feature    ordinal
region_code      feature    categorical
owns_home        feature    categorical
gender           sensitive  categorical
approved         label      target (classification)
```

## Dataset preparation checklist

1. **Remove identifiers and free text**: names, IDs, e-mail addresses, phone numbers, notes. They are not supported
   as meaningful columns and must not be learned.
2. **Convert dates and times** to numbers (year, month, age in days, days since a reference date) or drop them;
   date columns are rejected.
3. **Flatten nested values**: one value per cell; lists, dictionaries and arrays are rejected.
4. **Replace infinite values** (`inf`) with `NaN` or a bound.
5. **Pick at most one target and one sensitive attribute**, and decide the favourable outcome (`positive_label`).
6. **Declare kinds the inference gets wrong**: numeric codes → `categorical`, ordered text → `ordinal`.
7. **Look at missing values**: columns above 60% missing are dropped; rows missing the target or sensitive value
   are removed.
8. **Merge rare categories** that could identify people or that you do not need.
9. **Check group sizes**: each group should have enough rows for its fairness numbers to mean something (at least
   `min_group_count` rows in the held-out part; more is better).
10. **Keep enough rows**: at least 10 are required technically; with a few hundred rows results are noisy, so use
    cross-validation ([cross_validation.md](cross_validation.md)).
11. Optionally run `profile_dataset(df, spec)` for imbalance, proxies, rare categories, outliers and duplicates.

## What is not supported

* **One target and one sensitive attribute** at most. Several targets, several sensitive attributes and
  intersectional fairness (combinations of groups) are not supported.
* **No time series** (rows that depend on earlier rows), **no relational data** (several linked tables), **no free
  text, images or audio**. Each row is treated as an independent record.
* **No dates and times** as such (convert them to numbers).
* Decimal columns are not rounded to the precision of the original data; only integer columns stay whole numbers.

---

## Technical reference

### Accepted input

| Column kind | Supported dtypes | Treated as |
|---|---|---|
| Numeric | int, float, nullable `Int64` / `Float64` | continuous (default), or categorical / ordinal when declared |
| Boolean | bool | categorical |
| Text | object / string / category holding scalars | categorical; a text column whose values are at least 90% numeric (including censored lab values such as `>25.8`) is continuous |
| Missing values | `NaN` / `None` / `pd.NA` in feature columns | imputed (numeric, plus a missing-indicator column), a `__missing__` category (categorical) or the median level (ordinal) |

Rejected with `UnsupportedDataError` (the message says how to fix it): datetime, timedelta and period columns;
complex numbers; cells holding lists, dicts, sets, arrays or bytes; ±inf; duplicate or non-string column names;
MultiIndex columns; empty tables; fewer than 10 rows; a table with no feature column besides the label and the
sensitive attribute; the reserved column names `__label__` and `__sensitive__`.

### `DatasetSpec` fields and rules

Fields: `name`, `label`, `sensitive`, `categorical`, `numerical`, `ordinal` (`{column: [levels low to high]}`),
`ordinal_columns` (order inferred from the sorted values), `min_group_count` (default 15), `positive_label`,
`domain_constraints` (`{column: (low, high)}`, public bounds used for clipping and validity checks) and
`structural_missing_groups` (`{indicator: [columns]}`, a description of block-structured missingness such as a lab
panel that was not taken). `structural_missing_groups` is stored with the spec and in saved models, but in the
current version it is **recorded only**: preprocessing, training and generation do not use it.

Precedence of type decisions: `ordinal` / `ordinal_columns` > `categorical` > `numerical` > inference. A column may
appear under one type only, and the label / sensitive columns cannot have a type override (`SpecError`). Every
column named in the spec must exist in the data (`SpecError` lists the available columns).

**Missing roles.** Without a `label`, generation is target-free and utility metrics are reported as not applicable.
Without a `sensitive` attribute, the fairness modes are unavailable and fairness metrics are not applicable.
Internally a missing role is replaced by a constant sentinel column that never appears in outputs.

**Target type** is detected: a target that is at least 90% numeric with more than `max(10, 5% of rows)` distinct
values is a regression target; everything else is classification (binary or multiclass).

### Row and column exclusions (never silent)

* Rows with a missing label or a missing sensitive value are dropped (they are neither a real group nor a supervised
  example) and counted in `synthesizer.exclusions.rows_dropped`.
* Feature columns with more than `preprocessing.high_missing_threshold` (default 60%) missing values are dropped and
  listed in `exclusions.columns_dropped`; set `preprocessing.keep_high_missing_columns=True` to keep them.
* Constant columns are kept, listed in `exclusions.constant_columns`, and reproduced as they are.

No other rows or columns are removed.

### Preprocessing (fit on the training rows only)

| Column kind | Encoding |
|---|---|
| Continuous | MICE imputation (`IterativeImputer`, `preprocessing.mice_max_iter` iterations) when the column has missing values, then standardisation with the training mean and standard deviation; a binary missing-indicator column for every column that had missing values |
| Ordinal | level index divided by (number of levels − 1), in [0, 1]; missing values encoded at the median level |
| Categorical | one-hot over the training categories, including a `__missing__` category when the column has gaps; a category never seen in training encodes as an all-zero block and is counted in the report |
| Label | class index (classification) or standardised value (regression) |
| Sensitive | group index |

MICE (multivariate imputation by chained equations) predicts each missing numeric value from the other numeric
columns, iteratively. Integer-valued numeric columns stay continuous unless declared categorical, or unless you set
`preprocessing.integer_categorical_max_unique=N` to treat integer columns with at most `N` distinct values as
categorical. `preprocessing.restrict_to_complete_cases=True` fits the preprocessor on complete rows only.

### Decoding: what the synthetic table looks like

* Same columns (minus dropped ones), in the same order, with the original value types: integers stay integers,
  booleans stay booleans, category values keep their original Python values.
* With `generation.enforce_domain=True` (default) numeric values are clipped to the training range (or to
  `domain_constraints`) and integer-valued columns are rounded. Decimal columns keep full floating-point precision.
* With `generation.restore_missingness=False` (default since 0.5.0) the synthetic table has **no missing values**:
  numeric gaps stay imputed and the `__missing__` category is replaced by the most likely observed category. Set it
  to `True` to re-insert missing values where the decoded missing indicator fires.
* `generation.marginal_calibration=True` (opt-in) maps each numeric feature onto the training distribution by rank.
  Equal values are ranked randomly, and the results are rounded to the decimals the training values use.

The `validity` section of every report checks the synthetic rows against the fitted schema, categories and ranges.

### Sample datasets for tests and examples

`fairprivsynth.datasets` generates two offline tables (no real people involved):

* `make_sample_dataset(n, seed, bias, missing)`: mixed types, a binary label `approved`, a sensitive attribute
  `sex` with a controllable direct effect (`bias`) and a proxy (`hours`); `SAMPLE_SPEC` describes it and
  `SAMPLE_COLUMN_DESCRIPTIONS` holds plain descriptions of its columns.
* `make_mixed_dataset(n, seed, regression=False)`: every supported column kind (int, float with gaps, binary int,
  an integer-coded categorical, an ordinal string with gaps, bool, a string column with a rare category and gaps, a
  constant column), a three-group sensitive attribute and a binary or numeric target; `MIXED_SPEC_KW` holds the
  matching `DatasetSpec` keyword arguments.

The original benchmark datasets are described in [datasets.md](datasets.md).
