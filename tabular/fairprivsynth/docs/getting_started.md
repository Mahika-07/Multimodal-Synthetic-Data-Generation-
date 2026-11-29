# Getting started: your first synthetic dataset

**Type: tutorial.** This page takes you from a CSV file to a synthetic dataset you can share, an evaluation of how
good it is, and a saved model, in one sitting. It assumes FairPrivSynth is installed ([installation.md](installation.md))
and that you can run a Python script or a Jupyter notebook. No machine-learning background is needed: every term is
explained when it first appears, and the [glossary](glossary.md) collects them.

**What you will do**

1. Look at an example dataset and save it as a CSV file (Part 1 uses it so everything works offline).
2. Tell FairPrivSynth which column is the outcome and which column holds the sensitive group.
3. Train a generator, create synthetic records and save them as a CSV.
4. Check the synthetic data for similarity, usefulness, fairness and privacy, and read the results.
5. Save the trained model and use it again.
6. Repeat the workflow with your own CSV (Part 2).

**Time:** under a minute of computing on a laptop CPU for Part 1, a few minutes for Part 2 (it runs a
cross-validation). No GPU is needed.

> **You do not need to understand every option.** Every setting has a default. This tutorial changes only the few
> settings that matter for a first run, and points to the [configuration reference](configuration.md) for the rest.

**How to run the code.** Each grey block below is Python. Run them **in order in the same session**: paste them one
after another into a Jupyter notebook, or into one `.py` file that you run with `python my_first_run.py`. Later blocks
use variables created by earlier ones. Lines starting with `#` are comments for you; Python ignores them. Blocks
labelled *Output* show what one run printed; your numbers can differ slightly between computers and library versions.

---

## Part 1: the built-in example dataset

### Step 1. Get an example dataset

FairPrivSynth includes a small generator of **fictional** loan-application data, so you can practise without real
people's data and without an internet connection. This block creates 1,000 applications and saves them as
`loans.csv` in the folder where you run the code, so that the rest of the tutorial works exactly as it would with
your own file.

```python
from fairprivsynth.datasets import make_sample_dataset

example = make_sample_dataset(n=1000, seed=0)     # n = number of rows; seed = makes the table identical every time
example.to_csv("loans.csv", index=False)          # index=False: do not write pandas' row numbers as an extra column
```

**Output:** nothing is printed; a file `loans.csv` appears in your working folder.

The table describes loan applications. Its columns:

| Column | Meaning | Kind of values |
|---|---|---|
| `age` | applicant's age in years | whole numbers |
| `hours` | weekly working hours | decimal numbers |
| `score` | a credit score; about 5% of the values are missing | decimal numbers with gaps |
| `occupation` | clerk, tech, manager or service | categories (text) |
| `region` | north, south or east | categories (text) |
| `sex` | Male or Female | categories: the **sensitive attribute** in this tutorial |
| `approved` | yes or no | categories: the **outcome** (target) in this tutorial |

The data were built with a deliberate **bias**: men are approved more often, both directly and through `hours`,
which differs between men and women. This lets you see the fairness tools at work.

### Step 2. Load a CSV with pandas

FairPrivSynth works on a **DataFrame**, the table object of the [pandas](https://pandas.pydata.org/) library
(installed automatically with FairPrivSynth). A DataFrame has **rows** (one per record, here one per application)
and **columns** (one per property, here age, hours, ...). Reading a CSV into a DataFrame takes one line:

```python
import pandas as pd

data = pd.read_csv("loans.csv")      # change the file name to read your own CSV
print(data.shape)                    # (number of rows, number of columns)
print(data.head())                   # the first five rows
```

**Output:**

```text
(1000, 7)
   age  hours  score occupation region     sex approved
0   64   38.4  62.72    service  south  Female       no
1   18   43.7  49.31      clerk   east    Male       no
2   50   40.3  64.56      clerk  south    Male       no
3   69   37.2  67.51    service   east    Male      yes
4   66   33.9    NaN       tech  south  Female       no
```

`NaN` ("not a number") marks a missing value: the fifth applicant has no `score`. FairPrivSynth handles missing
values for you (Step 5). It never reads, changes or deletes your files on its own: you load the data and you decide
where results are written.

### Step 3. Look at the column types

Before generating data, check how pandas read each column and where values are missing:

```python
print(data.dtypes)          # the type pandas assigned to each column
print(data.isna().sum())    # the number of missing values per column
```

**Output:**

```text
age             int64
hours         float64
score         float64
occupation        str
region            str
sex               str
approved          str
dtype: object
age            0
hours          0
score         47
occupation     0
region         0
sex            0
approved       0
dtype: int64
```

`int64` means whole numbers, `float64` decimal numbers, and `object` or `str` text. FairPrivSynth sorts every column
into one of three kinds:

* **Numerical** (also called continuous): numbers where size and distance matter, such as `age`, `hours` and
  `score`. The generator learns their spread and creates new values within the observed range.
* **Categorical**: a fixed set of labels without an order, such as `occupation` or `region`. The generator learns how
  often each label occurs and with what.
* **Ordinal**: labels with a natural order, such as education levels (school < college < graduate). FairPrivSynth
  cannot guess an order from text, so you declare ordinal columns yourself (Part 2).

The kind is **inferred** automatically: numbers become numerical, text and true/false columns become categorical.
Here every column is inferred correctly, so nothing needs to be declared. When inference is wrong (for example
numeric codes such as `1 = north, 2 = south` that are really categories) you override it; see
[data.md](data.md#how-column-types-are-decided).

### Step 4. Choose the target and the sensitive attribute

Two columns have special roles. Both are optional, but they unlock the usefulness and fairness checks.

* The **target** (also called the label or outcome) is the column a prediction model would later learn to predict,
  here `approved`. FairPrivSynth uses it to check whether the synthetic data are *useful* for prediction.
* The **sensitive attribute** is the column describing groups that must not be treated unfairly, such as sex,
  ethnicity or age group. Here it is `sex`. FairPrivSynth uses it to measure and, if you ask, reduce differences
  between groups.

Look at how often each outcome occurs, overall and per group:

```python
print(data["approved"].value_counts())
print(data["sex"].value_counts())
print(data.groupby("sex")["approved"].apply(lambda s: (s == "yes").mean()).round(2))   # approval rate per group
```

**Output:**

```text
approved
no     526
yes    474
Name: count, dtype: int64
sex
Male      581
Female    419
Name: count, dtype: int64
sex
Female    0.35
Male      0.56
Name: approved, dtype: float64
```

56% of men but only 35% of women are approved: a gap of 21 percentage points in the real data. Synthetic data
trained on this table will tend to copy that gap unless you ask for fairness ([fairness.md](fairness.md)).

### Step 5. Describe the dataset: `DatasetSpec`

A `DatasetSpec` ("dataset specification") tells FairPrivSynth the roles of your columns. Everything you do not
specify is inferred.

```python
from fairprivsynth import DatasetSpec

spec = DatasetSpec(
    name="loans",               # any name; it appears in the reports
    label="approved",           # the target column (omit it if your data have none)
    sensitive="sex",            # the sensitive attribute (omit it if your data have none)
    positive_label="yes",       # the favourable outcome; fairness metrics compare how often groups receive it
)
```

**Output:** nothing is printed. A mistake, such as a column name that does not exist, raises a `SpecError` that lists
the available columns.

What FairPrivSynth will do with the data when it trains:

* Rows with a missing target or sensitive value are **removed** (none here) and counted in the report.
* Missing numbers (the `score` gaps) are **filled in** by an imputation method, and the generator also learns *that*
  a value was missing. By default the synthetic table has **no** missing values.
* Columns that are more than 60% empty are **dropped** and listed in the report.

Optional: ask the library for a quick profile of the data before training. It reports the size, imbalances and
**proxy variables**: columns that reveal the sensitive group indirectly.

```python
from fairprivsynth import profile_dataset

profile = profile_dataset(data, spec)
for rec in profile.recommend():
    print(f"[{rec.severity}] {rec.topic}: {rec.message}")
```

**Output:**

```text
[info] size: 1000 rows -> 'Medium' tier (default size tiers). Generation sampler: anchor + kNN latent interpolation.
[info] fairness: Real data already has a base-rate gap of 0.21 across groups. A demographic-parity constraint tighter than this will cost accuracy by construction; equal opportunity / equalized odds may be a better target.
[warning] fairness: Features associated with the sensitive attribute (proxies): [('hours', 0.382)]. The fairness losses act on the latent code, so decoded proxy features may still carry group information.
```

The profile confirms the 21-point approval gap and flags `hours` as a proxy for `sex`. Recommendations are
rule-based hints, not guarantees.

### Step 6. Choose a configuration: `SynthConfig`

A `SynthConfig` holds every setting of the generator. The most important one is the **mode**, which switches the two
protective mechanisms on or off:

| Mode | What it adds | Choose it when |
|---|---|---|
| `"none"` | nothing: plain synthetic data | you want a baseline to compare against |
| `"fairness"` | training penalties that make the generator depend less on the sensitive attribute | group differences matter for your use |
| `"privacy"` | adaptive noise that makes individual records harder to recover | the data describe real people |
| `"both"` | fairness and privacy together | both matter (a common choice) |

```python
from fairprivsynth import SynthConfig

config = SynthConfig(mode="both", random_state=42)   # random_state: a seed, so the same run gives the same result
```

**Output:** nothing is printed. Every other setting keeps its default; [configuration.md](configuration.md) explains
them, and Step 11 shows a ready-made preset that improves on the defaults.

### Step 7. Train the generator ("fit")

Training, called **fitting**, is where the generator learns the patterns of your data. `holdout_size=0.2` keeps 20% of
the rows aside: the generator never sees them, and Step 10 uses them to check the synthetic data fairly.

```python
from fairprivsynth import TabularSynthesizer

synthesizer = TabularSynthesizer(spec, config)
synthesizer.fit(data, holdout_size=0.2)

print(synthesizer.fit_info["n_train"], synthesizer.fit_info["n_validation"], synthesizer.fit_info["n_holdout"])
print(synthesizer.tier, synthesizer.history["epochs_run"], synthesizer.history["fairness_activity"]["status"])
```

**Output** (fitting took 6 to 15 seconds on the CPUs we tried):

```text
680 120 200
Medium 61 inactive
```

What happened behind the scenes:

1. **Checks.** The table was validated, and rows missing the target or sensitive value were removed (none here).
2. **Held-out rows.** 200 rows (20%) were set aside, with the same mix of approvals and sexes as the whole table.
3. **Validation rows.** 120 of the remaining 800 rows were set aside to decide when to stop training; 680 rows were
   used for training itself.
4. **Size tier.** From the number of training rows the library chose a model size and training length ("Medium").
5. **Learning.** A neural network, the FairVAE (fair variational autoencoder; see [backends.md](backends.md)),
   learned to compress each record into a short code and rebuild it. Training ran for 61 rounds ("epochs") and kept
   the round that rebuilt the validation rows best.
6. **Privacy noise.** Because privacy is on, random noise was added once to the stored codes of the training
   records, more for unusual records ([privacy.md](privacy.md)).

The last value, `inactive`, matters: the fairness penalties start at zero and ramp up slowly, and the round that was
kept came before they had any effect. The library warns about this on screen. Step 11 shows the fix. A message
starting with `[loans]` is the library's log; it does not mean the program crashed.

### Step 8. Generate synthetic records

```python
synthetic = synthesizer.sample(n=1000, seed=1)     # n = how many records; seed = repeatable results
print(synthetic.shape)
print(synthetic.head())
print(synthetic.isna().sum().sum())               # total number of missing values in the synthetic table
```

**Output:**

```text
(1000, 7)
   age      hours      score occupation region     sex approved
0   49  28.206308  59.505954       tech  south  Female      yes
1   65  37.665956  66.750954       tech  south    Male      yes
2   79  45.951069  51.886271    service   east  Female      yes
3   53  51.524446  54.943681    manager  north    Male      yes
4   66  44.103292  57.883874      clerk  south    Male      yes
0
```

The synthetic table has the same columns, in the same order and with the same kinds of values, as the real one.
None of its rows is meant to be a copy of a real applicant. You can ask for any number of rows, also more than the
original table has; extra rows repeat the learned patterns and do not add information. Integer columns stay whole
numbers, but decimal columns are not rounded to the precision of the original data (here `hours` had one decimal).

### Step 9. Save the synthetic data as a CSV

```python
synthetic.to_csv("synthetic_loans.csv", index=False)
```

**Output:** a file `synthetic_loans.csv` in your working folder, which you can open in a spreadsheet program.

### Step 10. Evaluate the synthetic data

Synthetic data are only worth using if they are similar to the real data, useful for the same tasks and, depending on
your mode, fairer and harder to trace back to real people. `evaluate` measures all four by comparing the synthetic
records with the **held-out** real rows from Step 7, which the generator never saw.

You can give **acceptance thresholds**: your own pass/fail rules. There is no universally correct value; these are
illustrative choices for a first run.

```python
from fairprivsynth import EvaluationConfig

thresholds = {
    "max_mean_ks": 0.25,              # similarity: average difference of numeric columns at most 0.25
    "min_tstr_score": 0.6,            # usefulness: a model trained on synthetic data is right at least 60% of the time
    "max_equalized_odds_diff": 0.15,  # fairness: error rates may differ between groups by at most 0.15
    "max_mia_advantage": 0.2,         # privacy: an attacker may do at most 0.2 better than guessing
}
report = synthesizer.evaluate(synthetic=synthetic, config=EvaluationConfig(thresholds=thresholds))

for key in ("mean_ks", "mean_tvd", "tstr_score", "demographic_parity_diff", "equalized_odds_diff", "mia_auc"):
    real = report.reference.get(key)
    print(f"{key:25s} synthetic={report.metrics.get(key):.3f}  real={'-' if real is None else round(real, 3)}")
for row in report.acceptance:
    print(row["constraint"], row["status"])
print("overall:", report.acceptance_overall)
```

**Output** (evaluation took a few seconds):

```text
mean_ks                   synthetic=0.087  real=-
mean_tvd                  synthetic=0.049  real=-
tstr_score                synthetic=0.595  real=0.61
demographic_parity_diff   synthetic=0.044  real=0.094
equalized_odds_diff       synthetic=0.033  real=0.064
mia_auc                   synthetic=0.666  real=-
max_mean_ks PASS
min_tstr_score FAIL
max_equalized_odds_diff PASS
max_mia_advantage FAIL
overall: FAIL
```

### Step 11. Understand the results

How to read each line (full definitions in [evaluation.md](evaluation.md)):

| Metric | Family | Meaning in this run |
|---|---|---|
| `mean_ks` | similarity | numeric columns of the synthetic data differ from the real held-out rows by 0.09 on a 0 (identical) to 1 (completely different) scale |
| `mean_tvd` | similarity | category frequencies differ by about 5%: 5 in 100 records would have to change category to match |
| `tstr_score` | usefulness | a model trained on **synthetic** data predicted 59.5% of the **real** held-out applications correctly; the same model trained on real data managed 61%. TSTR = "train on synthetic, test on real" |
| `demographic_parity_diff` | fairness | difference between men and women in how often that model predicts approval: 0.04, compared with 0.09 for the model trained on real data |
| `equalized_odds_diff` | fairness | difference between groups in the model's error rates: 0.03, compared with 0.06 |
| `mia_auc` | privacy | an attacker trying to tell training applicants from unseen ones scored 0.67, where 0.5 is pure guessing |

The `real` column is the **reference**: the same measurement for a model trained on real data, or for the real
held-out table. Similarity and privacy describe the synthetic data alone, so they have no reference (`-`).

**What this run tells you.** Two of four checks failed. The usefulness gap is small (59.5% against 61%), but the
privacy attack is clearly better than guessing (advantage 0.33 = 2 × 0.67 − 1), and the fairness penalties were
inactive (Step 7), so the smaller fairness gaps here do not come from them. These are single-split numbers from 200
held-out rows: small differences, such as 59.5% against 61%, are within chance (see the confidence intervals in the
saved report).

**The fix: a preset.** FairPrivSynth ships two named **presets** ("variants"), `vae` and `copula`, that switch on a
tested set of options: the fairness penalties reach full strength in the kept model, the synthetic data keep the real
proportions of outcomes and groups, and a final step reduces the link between outcome and group
([user_guide.md](user_guide.md#named-variants)). Train again with the `vae` preset:

```python
from fairprivsynth.variants import variant_config

preset_config = variant_config("vae", "both", seed=42)     # preset name, mode, seed
better = TabularSynthesizer(spec, preset_config).fit(data, holdout_size=0.2)
print("fairness penalties:", better.history["fairness_activity"]["status"])

better_synthetic = better.sample(n=1000, seed=1)
better_report = better.evaluate(synthetic=better_synthetic, config=EvaluationConfig(thresholds=thresholds))
for key in ("mean_ks", "tstr_score", "equalized_odds_diff", "mia_auc"):
    print(f"{key:20s} {better_report.metrics.get(key):.3f}")
print("overall:", better_report.acceptance_overall)
```

**Output:**

```text
fairness penalties: full
mean_ks              0.126
tstr_score           0.655
equalized_odds_diff  0.049
mia_auc              0.563
overall: PASS
```

The fairness penalties are now fully active and all four checks pass, at the cost of a somewhat larger difference in
the numeric columns (0.13 instead of 0.09). Trade-offs like this are normal; which balance is right depends on your
use. This is one split of one small dataset: before relying on a configuration, compare it with cross-validation
([cross_validation.md](cross_validation.md)).

Other things in the report:

* `report.warnings` lists problems found during the run, such as inactive fairness penalties.
* `report.unavailable` explains every metric that could not be computed. Such a metric is `None` (shown as N/A in
  reports): **not computed is different from a score of 0**.
* A threshold on a metric that could not be computed is `NOT_EVALUATED`, which never counts as a pass.

### Step 12. Save the report and the model, and reuse the model

```python
better_report.save("evaluation_report")       # writes evaluation_report.md (readable) and evaluation_report.json
better.save("loan_model")                     # writes the folder loan_model/

reloaded = TabularSynthesizer.load("loan_model")    # later, or in another script: no retraining
more = reloaded.sample(n=200, seed=2)
print(more.shape)
```

**Output:**

```text
(200, 7)
```

`evaluation_report.md` can be opened in any text editor or Markdown viewer; it has every metric with its definition.
The `loan_model/` folder is all you need to generate more records later; the original CSV is not needed.

> **Warning: a saved model is derived from the training data.** It stores, among other things, the real outcome and
> sensitive value of every training record. Store it as carefully as the original data, and only load model folders
> from sources you trust (loading can run code). See [saving_and_loading.md](saving_and_loading.md).

### The shortcut: one call, one folder

Steps 7 to 12 can be done in a single call that writes everything into a **run folder**: the synthetic CSV, the model,
a plain-English `experiment_report.md`, a detailed `technical_report.md`, the results as JSON, and figures.

```python
from fairprivsynth import run_experiment

result = run_experiment(data, spec, preset_config, out_dir="outputs/my_first_run",
                        thresholds=thresholds, n_synthetic=1000, verbose=False)
print(result.out_dir)
print(sorted(result.paths))
```

**Output:**

```text
outputs/my_first_run
['experiment_report', 'json', 'model', 'synthetic', 'technical_report', 'visualizations']
```

Open `outputs/my_first_run/experiment_report.md` to read the whole run explained in plain language. In our run its
verdict was **FAIL** (the accuracy and equalized-odds thresholds were missed and the membership attack did better than
guessing), although the same preset passed all four checks in Step 11. `run_experiment` makes its own held-out split
and samples with a different seed, and on 200 held-out rows such differences in random draws are enough to move
results across a threshold. This is why decisions should rest on cross-validation and several seeds, not on one run.
[reports.md](reports.md) describes every file. With `verbose=True` (the default) a short summary is also printed.

---

## Part 2: your own CSV file

The steps are the same as in Part 1. This section shows what to adapt. The example builds a small CSV in the format of
a typical real dataset so that it runs as is; replace the file name and the column names with yours.

```python
# A stand-in for "your" file: the example data with an extra integer-coded column and an ordinal column.
own = make_sample_dataset(n=600, seed=3)
own["branch_code"] = (own.index % 3) + 1                                   # 1, 2, 3: codes, not quantities
own["education"] = pd.Series(["school", "college", "graduate"] * 200)       # ordered levels
own.to_csv("my_data.csv", index=False)
```

**1. Load and inspect it.**

```python
my_data = pd.read_csv("my_data.csv")
print(my_data.shape)
print(my_data.dtypes)
print(my_data.isna().mean().round(2))      # share of missing values per column
```

Check:

* Which column is the outcome you care about? Which column describes the groups to protect? Either may be absent.
* Are there columns that must not be shared at all, such as names, IDs, e-mail addresses or free-text notes? **Drop
  them before training** (`my_data = my_data.drop(columns=["patient_id"])`). An ID column would be treated as an
  ordinary column and its values learned.
* Are there dates? Convert them to numbers first (for example the year, or days since a reference date): date
  columns are not supported.
* Are numeric codes really categories (`branch_code` above)? Are text levels ordered (`education`)? Declare them.

**2. Describe it.**

```python
my_spec = DatasetSpec(
    name="my_data",
    label="approved",                                              # your target column, or leave it out
    sensitive="sex",                                               # your sensitive column, or leave it out
    positive_label="yes",
    categorical=["branch_code"],                                   # numbers that are really categories
    ordinal={"education": ["school", "college", "graduate"]},      # ordered levels, lowest first
)
```

**3. Run it** with the shortcut, the preset and a cross-validation, which repeats training and evaluation on five
different splits for more reliable numbers on small data:

```python
my_result = run_experiment(my_data, my_spec, variant_config("vae", "both", seed=0),
                           out_dir="outputs/my_data_run", thresholds=thresholds, cv_folds=5, verbose=False)
print(my_result.report.acceptance_overall)
print(my_result.cv_report.summary_frame().loc[["tstr_score", "mean_ks", "mia_auc"], ["mean", "std"]].round(3))
```

**Output** (about two and a half minutes, most of it the five cross-validation models):

```text
FAIL
             mean    std
metric
tstr_score  0.665  0.024
mean_ks     0.235  0.018
mia_auc     0.578  0.029
```

The overall verdict is `FAIL`: at least one of your thresholds was missed. `my_result.report.acceptance` lists each
threshold with its value and status, and the experiment report explains them. On this data the numeric columns differ
more (mean KS 0.235 across folds, close to the 0.25 limit) than in Part 1; the cross-validation spread (`std`) shows
how much each number moves between splits.

The report folder `outputs/my_data_run/` now holds `synthetic.csv`, both reports, `cv_report.md` and the figures.
Without a target or sensitive attribute, simply leave `label` / `sensitive` out of the `DatasetSpec` and use mode
`"none"` or `"privacy"`: fairness needs a sensitive attribute, and the usefulness metrics need a target.

## Common mistakes

| Mistake | What happens | What to do |
|---|---|---|
| Fitting on all rows and then evaluating on the same rows | `evaluate()` raises `LeakageError` | keep rows aside with `holdout_size=0.2`, or use `run_experiment` / `evaluate_cv` |
| Leaving an ID or name column in the data | it is learned like any other column | drop identifiers before training |
| Expecting the default `"fairness"` / `"both"` mode to reduce bias by itself | the penalties are often inactive in the kept model (a warning says so) | use `variant_config("vae", mode)` / `variant_config("copula", mode)`, or set `fairness.ramp_epochs=50` and `training.early_stopping_start_epoch="auto"` yourself |
| Using the `vae` / `copula` preset with a numeric or multi-class target | `ConfigError`: the label-repair step needs a yes/no target | add `.with_overrides(generation={"label_repair": "none"})` |
| Reading one number as the final answer | single-split results on small data vary between runs | use cross-validation and several seeds |
| Treating "attack ≈ guessing" as proof of privacy | it only shows that this attack failed on this split | see [privacy.md](privacy.md#interpreting-privacy-results) |
| Sharing the `model/` folder like the synthetic CSV | the model contains information derived from the real data | share `synthetic.csv`; keep the model as protected as the original data |

## Where next

* **Customise the generation:** [user guide](user_guide.md), then [configuration](configuration.md).
* **Prepare a difficult dataset:** [data.md](data.md).
* **Understand every number in a report:** [evaluation.md](evaluation.md) and [reports.md](reports.md).
* **Work from a terminal instead of Python:** [cli.md](cli.md).
* **Look something up:** [glossary](glossary.md) and [FAQ](faq.md).
* Runnable scripts: [`examples/`](../examples).
