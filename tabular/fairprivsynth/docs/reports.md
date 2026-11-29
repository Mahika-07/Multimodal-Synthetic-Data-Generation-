# Run folders and reports

**Type: guide.** Every time you generate synthetic data with `run_experiment` (or `fairprivsynth run`), FairPrivSynth
writes a complete, self-contained **run folder**: the synthetic records, the trained model, two reports, the figures
and the machine-readable results. This page explains what is in the folder and how to read it. The meaning of each
metric is explained in [evaluation.md](evaluation.md).

## Two reports for two audiences

| File | Written for | Contains |
|---|---|---|
| `experiment_report.md` | anyone, including readers without a background in statistics or machine learning | what was done and found, in plain English: every metric explained, its direction, its comparison, its limits, figures explained, conclusions and next steps |
| `technical_report.md` | researchers and reviewers | every number, setting, split, seed, threat model and definition, with technical figure captions |

Both are Markdown files: open them in any text editor, or in a Markdown viewer (VS Code, GitHub, many note apps)
to see tables and figures. The same results are in `evaluation_report.json` for programs.

**Where is my synthetic data?** In `synthetic.csv` inside the run folder, for example
`outputs/my_first_run/synthetic.csv`. The folder path is printed at the end of the run and returned as
`result.out_dir`; `result.paths["synthetic"]` is the file itself.

## Generate synthetic data and both reports

```python
from fairprivsynth import DatasetSpec, SynthConfig, run_experiment
from fairprivsynth.datasets import SAMPLE_COLUMN_DESCRIPTIONS, make_sample_dataset

df = make_sample_dataset(n=1000, seed=0)                       # or pd.read_csv("your_data.csv")
spec = DatasetSpec(name="sample", label="approved", sensitive="sex")
config = SynthConfig(mode="both", random_state=42)

result = run_experiment(
    df, spec, config,
    out_dir="outputs/my_first_run",
    n_synthetic=800,                                        # default: as many as the training rows
    thresholds={"max_mean_ks": 0.3, "min_tstr_score": 0.6, "max_mia_advantage": 0.2},  # optional pass/fail rules
    column_descriptions=SAMPLE_COLUMN_DESCRIPTIONS,            # optional {column: description}
)
print(result.out_dir)                                       # the folder actually written
```

From a shell: `fairprivsynth run --data your_data.csv --label approved --sensitive sex --mode both --out
outputs/my_first_run`. Options: `--n`, `--thresholds thresholds.json`, `--descriptions columns.json`, `--cv-folds 5`,
`--noise-levels 0,0.1,0.5,1`, `--explain`, `--variant vae`, `--overwrite`, `--no-figures`.

If you fitted and evaluated a synthesizer yourself, `save_experiment(synthesizer, synthetic, report, out_dir)` writes
the same folder.

`run_experiment(..., cv_folds=5)` also runs 5-fold cross-validation (one model per fold); it is summarised in both
reports and written in full to `cv_report.md` / `cv_report.json`. `noise_levels=[...]` adds the privacy-noise
trade-off ([evaluation.md](evaluation.md#privacy-noise-trade-off)). `explain=True` adds SHAP explanations of the
results: a report section and four figures ([evaluation.md](evaluation.md#explaining-the-results)).

## What a run folder contains

```text
outputs/
└── my_first_run/
    ├── synthetic.csv            the synthetic records
    ├── model/                   the trained model (reuse it without retraining, see below)
    ├── experiment_report.md     the experiment in plain English
    ├── technical_report.md      every number, setting and definition
    ├── evaluation_report.json   the same results, machine-readable
    ├── cv_report.md / .json     only with cv_folds
    └── visualizations/
        ├── distributions.png
        ├── correlations.png
        ├── group_fairness.png
        ├── membership_roc.png
        ├── noise_tradeoff.png   only with noise_levels
        ├── tradeoff_curves.png  only with noise_levels
        └── explain_*.png        only with explain=True (utility, fairness, privacy, generator)
```

* **Folders are never overwritten.** If `out_dir` already contains results, the run is written to `out_dir_2`,
  `out_dir_3`, ... and the path is printed and returned (`result.out_dir`). Pass `overwrite=True` to replace it.
* **Only supported figures are drawn.** `group_fairness.png` needs a classification target and a sensitive
  attribute; `correlations.png` needs two numeric columns that vary; `membership_roc.png` needs the training rows.
  A figure without data is left out, never drawn empty. Figures need matplotlib (the `plots` extra).
* Both reports embed the same files from `visualizations/` with relative paths, so the folder can be moved or
  zipped as a whole.

At the end of a run a short summary is printed. This one is from a real run (the `vae` preset on the
[getting-started](getting_started.md) data, with four thresholds):

```text
FAIRPRIVSYNTH — EXPERIMENT COMPLETE

Synthetic data generation: SUCCESS

Original records: 1,000
Synthetic records generated: 1,000
Backend: FairVAE generator (a neural network)
Mode: Fairness + privacy

RESULT SUMMARY

Data similarity:       Meets your similarity thresholds
Predictive usefulness: Does not meet your usefulness thresholds
Fairness:              Does not meet your fairness thresholds
Privacy:               Potential risk detected

Overall acceptance: FAIL

OUTPUTS GENERATED

✓ synthetic.csv
✓ model/
✓ experiment_report.md
✓ technical_report.md
✓ evaluation_report.json
✓ visualizations/

Full reports saved to: outputs/summary_demo/
```

The verdicts come from three rules only: a threshold you set (PASS / FAIL / NOT_EVALUATED), a comparison with the
real-data reference measured in the same run (using its confidence interval where one exists), and, for the
membership attack, whether its confidence interval excludes random guessing. No universal "good" cut-off is used;
without a threshold or reference the verdict says the area was measured.

## Reading `experiment_report.md`

Written for readers without a background in machine learning or statistics. Sections:

| Section | What you find |
|---|---|
| A. Experiment overview | dataset, date, generator, mode, record counts, status, and what the run tried to do |
| B. Understanding your dataset | every column with its role, type, missing values and description; what the target and the sensitive attribute mean; dropped rows and columns |
| C. Understanding the generation process | how the generator learned; which fairness and privacy mechanisms were configured **and whether they were actually active** in the kept model; how rows, labels and groups were produced; post-generation steps |
| D. Data quality and similarity | every similarity metric: what it measures, the result, the preferable direction, the comparison, what it cannot tell you; per-column results |
| E. Usefulness | TSTR and TRTR explained; synthetic-trained vs real-trained model |
| F. Fairness | every fairness metric with its real-data reference and whether the disparity increased or decreased; per-group tables |
| G. Privacy | membership inference, attribute inference and exact copies |
| H. Visualizations | each figure with a plain explanation, how to read its axes and legend, and what it shows for this run |
| I. Acceptance | each threshold with value, requirement, margin and result; why the run passed or failed |
| J. Confidence intervals | what was resampled, what is not covered; cross-validation spread when run |
| K. Conclusion and recommendations | strengths, weaknesses and next steps derived from the results |
| L. Generated files | what each file is for |

With `explain=True` a section **"Why these results: explanations"** is inserted after G (so the later sections move
one letter on): which columns the prediction models rely on, which columns reveal the sensitive group and how each
column contributes to the group gap, which kinds of training records sit closest to the synthetic data (totals only),
and, for the copula generator, which relationships it changed most ([evaluation.md](evaluation.md#explaining-the-results)).

### A representative excerpt

Section K of the same run's `experiment_report.md`:

```text
| Area | Assessment | Basis |
|---|---|---|
| Similarity | Meets your similarity thresholds | 1 threshold(s) passed. Mean KS 0.127, Mean TVD 0.026. |
| Usefulness | Does not meet your usefulness thresholds | Failed threshold(s): TSTR accuracy. |
| Fairness | Does not meet your fairness thresholds | Failed threshold(s): Equalized-odds gap. |
| Privacy | Potential risk detected | Membership-attack AUC 0.596 (95% interval 0.543 to 0.646); 0.5 is random guessing. The attack did better than random guessing in this evaluation. |
```

Read it row by row: each area's assessment and the evidence for it. Here the similarity threshold passed; the accuracy
and equalized-odds thresholds failed; and the membership attack's interval (0.543 to 0.646) lies entirely above 0.5,
so the attack did better than guessing: a privacy risk to investigate. The section then lists strengths, weaknesses
and next steps derived from these results (for privacy: try a higher noise level and check the most exposed groups).

### Interpreting the acceptance verdict

* **PASS**: every threshold you set was met. It says nothing about checks you did not set.
* **FAIL**: at least one threshold was missed. Section I lists each threshold with its value, requirement and margin.
* **NOT_EVALUATED**: no threshold failed, but at least one could not be judged (the metric is N/A), or you set none.
  It is not a pass.

A verdict is only as meaningful as the thresholds behind it, and a single run on small data can move across a
threshold by chance; confirm decisions with `cv_folds`. Without thresholds, areas are assessed against the real-data
reference (for example "close to the real-data reference") or reported as measured.

Metrics that could not be computed are shown as **N/A** with the reason. They are never shown as 0 and a threshold
on them is NOT_EVALUATED, which never counts as a pass.

## Reading `evaluation_report.json`

The machine-readable record of the run, for scripts and archives. Top-level keys include `meta` (dataset, roles, row
counts), `dataset` (schema and exclusions), `protocol` (which rows were used for what), `configuration` (the user and the effective configuration),
`reproducibility` (seeds, package and dependency versions, hardware), the result sections (`fidelity`, `utility`,
`fairness`, `privacy`, `validity`), `metrics` and `reference` (headline values), `unavailable` (reasons),
`thresholds`, `acceptance` and `acceptance_overall`, `confidence_intervals`, `warnings`, `metric_definitions`, `figures`, and, when run,
`noise_tradeoff` and `explanations`. Missing or undefined numbers are `null` (strict JSON). Load it with
`json.load(open(path))`.

## Reading `technical_report.md`

The full evaluation report for researchers: A. executive summary, B. schema, C. splits and preprocessing, D. effective
configuration and environment, E. training information (epochs, selected checkpoint, losses, fairness activity),
F. real-data references, G. every synthetic-data metric, H–K. fidelity, utility, fairness and privacy comparisons
(per-group tables, threat model, attack definitions), L. per-column results, M. acceptance checks with margins,
N. confidence intervals, O. conclusion, then numbered figures with technical
captions and the related metric values. Values are those of `evaluation_report.json`.

## Reuse a saved model without retraining

```python
from fairprivsynth import TabularSynthesizer, sample_from_saved_model

synthesizer = TabularSynthesizer.load(result.paths["model"])   # loading never trains
more = synthesizer.sample(n=500, seed=2)                       # new records; the same seed gives the same records

# the same, written as a separate sampling folder with its own reports:
run = sample_from_saved_model(result.paths["model"], 500, seed=2)
print(run.out_dir)                                             # outputs/my_first_run_sampling
```

From a shell: `fairprivsynth resample --model outputs/my_first_run/model --n 500 --seed 2`.

* The model folder is only read; the training run's folder is left unchanged and the sampling run gets its own
  folder (default: `<training run>_sampling`, numbered if it exists).
* Sampling needs only the model folder, not the original CSV.
* Without real data, a sampling report contains only what can be computed from the synthetic records and the saved
  model: provenance, schema, configuration and training details of the model, and
  label / group shares. No training or evaluation metric is invented.
* `real_data=` (real records that were **not** used for training; the library cannot check this) adds the
  similarity, usefulness and fairness evaluation and the figures. The privacy attacks also need the original
  training rows: pass them as `train_data=` if you still have them.
* Saved models record the library version; models saved by another version load with a warning. A saved model
  contains information derived from the training data; treat it like the data and only load folders you trust
  ([saving_and_loading.md](saving_and_loading.md)).

## Reference: the metric texts used in the reports

Both reports take their explanations from one place, `fairprivsynth.reporting.explanations` (on top of the technical
definitions in `fairprivsynth.evaluation.registry`); `fairprivsynth.reporting.explain("mean_ks")` returns the full
entry. The table below lists every metric.

### Fidelity

| Metric | What it measures | Preferable | Compared with | Applies to |
|---|---|---|---|---|
| Mean KS (`mean_ks`) | How different the numeric columns of the synthetic data are from the same columns in real records that the generator never saw. For each numeric column it takes the largest gap between the two cumulative distributions (0 = identical, 1 = completely separate), then averages over the columns. | Lower | No fixed reference; compare with a threshold you set or with other runs on the same data. | any task |
| Max KS (`max_ks`) | The KS distance of the single worst-matching numeric column. | Lower | No fixed reference; the per-column table shows which column it is. | any task |
| Mean TVD (`mean_tvd`) | How different the category frequencies are between synthetic and unseen real records, averaged over the category columns (including the label and the sensitive attribute). A value of 0.05 means that, on average, 5% of the records would have to change category to make the two match. | Lower | No fixed reference. | any task |
| Correlation difference (`correlation_difference`) | How well the relationships between numeric columns are kept: the average absolute difference between the correlation of every pair of numeric columns in the real and in the synthetic data. | Lower | No fixed reference. | any task |
| Sensitive-attribute consistency (`sensitive_consistency`) | Whether the sensitive attribute fits the rest of each synthetic row. A model trained on real records predicts the sensitive attribute from the other columns; this is its accuracy on the synthetic rows. | close to the reference value are generally preferable. | The same model's accuracy on unseen real rows; values close to it mean the synthetic rows are as consistent as real ones. | data with a sensitive attribute |

### Utility

| Metric | What it measures | Preferable | Compared with | Applies to |
|---|---|---|---|---|
| TSTR accuracy (`tstr_score`) | Usefulness for prediction: a model is trained on the synthetic data and tested on real records that were set aside (Train on Synthetic, Test on Real, TSTR). This is the share of those real records it predicts correctly. | Higher | The same model trained on the real training records (TRTR) and tested on the same set-aside records. | classification targets |
| TSTR macro-F1 (`tstr_f1_macro`) | Like TSTR accuracy, but every class counts equally, so poor predictions of a rare class are not hidden by good predictions of a common one. | Higher | TRTR macro-F1. | classification targets |
| TSTR ROC-AUC (`tstr_roc_auc`) | How well the model trained on synthetic data ranks real records from most to least likely to be positive. 0.5 is guessing, 1.0 is a perfect ranking. | Higher | TRTR ROC-AUC. | classification targets |
| TRTR - TSTR accuracy (`tstr_drop`) | Accuracy lost by training on synthetic instead of real data (TRTR accuracy minus TSTR accuracy). Negative means the synthetic-trained model did better. | Lower | 0 = no loss. | classification targets |
| TSTR RMSE (`tstr_rmse`) | Typical prediction error, in the target's own units, of a model trained on synthetic data and tested on set-aside real records (large errors count more). | Lower | TRTR RMSE. | regression targets |
| TSTR MAE (`tstr_mae`) | Average absolute prediction error, in the target's units, of the synthetic-trained model on real records. | Lower | TRTR MAE. | regression targets |
| TSTR R^2 (`tstr_r2`) | Share of the variation of the target that the synthetic-trained model explains on real records (1 = perfect, 0 = no better than always predicting the average). | Higher | TRTR R². | regression targets |

### Fairness

| Metric | What it measures | Preferable | Compared with | Applies to |
|---|---|---|---|---|
| Demographic-parity gap (`demographic_parity_diff`) | Difference between groups in how often the model predicts the positive outcome (for example, approval). 0 means every group receives positive predictions at the same rate. | Lower | The same gap for the model trained on real data (the original gap). | classification targets with a sensitive attribute |
| Equal-opportunity gap (`equal_opportunity_diff`) | Difference between groups in how often truly positive records are recognised as positive (the true-positive rate). 0 means qualified people in every group are recognised equally often. | Lower | The same gap for the real-data model. | classification targets with a sensitive attribute |
| Equalized-odds gap (`equalized_odds_diff`) | The larger of two gaps between groups: in true-positive rates and in false-positive rates (how often truly negative records are wrongly predicted positive). | Lower | The same gap for the real-data model. | classification targets with a sensitive attribute |
| Label parity gap (data-level) (`label_parity_diff`) | Difference between groups in how often the positive label appears in the table itself, without any model. | Lower | The same gap in the real set-aside records. | classification targets with a sensitive attribute |
| Group-mean gap (regression) (`group_mean_gap`) | Difference between groups in the average value of the target in the synthetic table, in units of the target's spread. | Lower | The same gap in the real set-aside records. | regression targets with a sensitive attribute |
| Prediction-mean gap (regression) (`prediction_mean_gap`) | Difference between groups in the average prediction of a model trained on synthetic data and applied to real records, in units of the target's spread. | Lower | The same gap for the model trained on real data. | regression targets with a sensitive attribute |
| Group MAE gap (regression) (`group_mae_gap`) | Difference between groups in the average prediction error of the synthetic-trained model, in units of the target's spread. | Lower | The same gap for the model trained on real data. | regression targets with a sensitive attribute |

### Privacy

| Metric | What it measures | Preferable | Compared with | Applies to |
|---|---|---|---|---|
| Exact row-match rate (`exact_row_match_rate`) | The share of synthetic rows that are exact copies of a real training record. | Lower | How often unseen real records happen to be identical to a training record. | any task |
| MIA AUC (`mia_auc`) | Success of a membership-inference attack: an attacker holding the synthetic data tries to tell whether a real record was used to train the generator, guessing 'yes' when the record has a very close synthetic look-alike. 0.5 is the same as random guessing; higher values mean the attack separates training records from unseen records more successfully. | closer to 0.5 are generally preferable. | 0.5 (random guessing). | any task |
| MIA advantage (`mia_advantage`) | The membership attack's success above random guessing, on a 0 to 1 scale: 2 × AUC − 1, with values below 0 shown as 0. | Lower | 0 = no advantage over guessing. | any task |
| &#124;MIA AUC - 0.5&#124; (`mia_auc_deviation`) | How far the attack AUC is from 0.5 in either direction. An AUC well below 0.5 is also unusual: it means unseen records look more like the synthetic data than training records do. | Lower | 0 = exactly at chance. | any task |
| MIA AUC gap between groups (`mia_auc_group_gap`) | Whether some groups are more exposed than others: the same membership attack is run within each group, and this is the difference between the highest and the lowest group result. | Lower | 0 = equal exposure across groups. | data with a sensitive attribute |
| Attribute-inference member gap (`aia_member_gap`) | An attacker trains a model on the synthetic data to guess the sensitive attribute of real people. This is how much better the guess is for people who were in the training data than for people who were not. A clearly positive gap suggests that the synthetic data reveal something about specific individuals. | Lower | 0 = no difference between training and unseen records. | data with a sensitive attribute |

The four figures are explained in the same module (`FIGURES`), once for beginners and once technically.
