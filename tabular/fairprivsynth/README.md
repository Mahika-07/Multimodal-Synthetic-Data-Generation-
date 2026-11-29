# FairPrivSynth

**Fairness- and privacy-aware synthetic tabular data generation, with leakage-safe evaluation.**

FairPrivSynth fits a generative model to a table (a pandas DataFrame), generates synthetic rows with the same schema,
and evaluates them against real data the model never saw. Optional mechanisms aim to reduce how much the synthetic
data reproduces group disparities linked to a sensitive attribute (fairness) and how much it reveals about the
individual training records (privacy). Every evaluation reports what was measured and on which rows.

> **Measure the effect on your data.** The fairness mechanisms *encourage* smaller disparities, and the privacy noise
> is evaluated with membership- and attribute-inference attacks. Details: [docs/fairness.md](docs/fairness.md) and
> [docs/privacy.md](docs/privacy.md).

## Contents

[Features](#features) · [Architecture](#architecture) · [Installation](#installation) · [Quick start](#quick-start) ·
[Supported data](#supported-data) · [Backends and mechanisms](#backends-and-mechanisms) ·
[Configuration](#configuration) · [Evaluation](#evaluation) · [Command line](#command-line) ·
[Examples and documentation](#examples-and-documentation) · [Limitations](#limitations)

## Features

* **Synthetic tabular data** for mixed numerical, categorical, ordinal and boolean columns with missing values;
  classification, regression or no target; with or without a sensitive attribute. Generated tables keep column
  names, order, value types, category sets and value ranges.
* **Two generator backends** sharing one pipeline: a **FairVAE** (default) and a **factor Gaussian copula**.
* **Fairness mechanisms** (opt-in): a gradient-reversal adversary, conditional MMD and HSIC losses on the latent
  code with a ramp-in schedule; generation of the sensitive attribute instead of copying it; a decoder conditioned on
  the sensitive attribute; post-generation proxy-aware label repair. Each fit records whether the fairness losses
  were actually active in the selected model.
* **Privacy**: adaptive latent noise on the latent codes of the training records, stronger for records that are
  easier to single out; optional per-group calibration.
* **Evaluation** against held-out real data: fidelity (KS, TVD, correlations),
  utility (train-on-synthetic / test-on-real vs train-on-real), fairness (demographic parity, equal opportunity,
  equalized odds and more, with the real-data model as reference), empirical privacy risk (membership and attribute
  inference, distance to closest record, per-group risk), bootstrap confidence intervals, and acceptance thresholds
  that return `PASS`, `FAIL` or `NOT_EVALUATED`.
* **Protocols**: reserved holdout, single holdout split, k-fold cross-validation with one independent model per
  fold, a constraint-driven configuration search, and a multi-seed comparison of operating modes.
* **Reports** in Markdown and strict JSON, including protocol, configuration, seeds and environment, with figures
  (real vs synthetic distributions per column, correlation matrices, per-group fairness rates, membership-attack ROC
  curves overall and per group, and an optional privacy-noise trade-off) when matplotlib is installed.
* **Explanations** (opt-in, `explain=True`, needs `shap`): which columns the prediction models rely on (SHAP, model
  trained on synthetic vs on real data), which columns reveal the sensitive attribute and an exact per-column split
  of the group gap, which kinds of training records sit closest to the synthetic data (aggregate only), and the
  relationships the copula generator kept or changed ([docs/evaluation.md](docs/evaluation.md#explaining-the-results)).
* **Logging** of training progress, evaluation, cross-validation and saving through the standard `logging` module;
  logs never contain data values ([docs/user_guide.md](docs/user_guide.md#logging)).
* **Run folders with two reports**: every run writes the synthetic data, the reusable model, a plain-English
  experiment report, a technical report and the figures ([docs/reports.md](docs/reports.md)).
* **Command line** interface for complete runs, resampling, profiling, generation, evaluation, cross-validation,
  optimisation and benchmarking.

## Architecture

```mermaid
flowchart LR
    A[pandas DataFrame] --> B[DatasetSpec + validation]
    B --> C[Profiling and preprocessing<br/>fit on training rows only]
    C --> D{Backend}
    D -->|vae| E[FairVAE]
    D -->|copula| F[Factor Gaussian copula]
    G[Fairness losses<br/>adversary, MMD, HSIC] -.-> E & F
    E & F --> I[Latent bank<br/>+ optional adaptive noise]
    I --> J[Sampling<br/>anchors, kNN interpolation,<br/>label and sensitive strategies]
    J --> L[Decoding + optional<br/>label repair]
    L --> M[Synthetic DataFrame]
    M --> N[Evaluation vs held-out real data<br/>fidelity, utility, fairness, privacy]
    N --> O[EvaluationReport / CVReport<br/>Markdown + JSON]
```

| Component | Module |
|---|---|
| Public entry point | `fairprivsynth.TabularSynthesizer` (`synthesizer.py`) |
| Column roles and type overrides | `DatasetSpec` (`spec.py`), validation in `schema.py` |
| Configuration | `SynthConfig` and its sections (`config.py`); named variants in `variants.py` |
| Profiling and preprocessing | `profiling.py`, `preprocessing.py` |
| Generators | `models/vae.py`, `models/copula.py`, training loops in `training.py` |
| Fairness | `fairness/losses.py` (training losses), `fairness/repair.py` (label repair) |
| Privacy | `privacy/noise.py` (adaptive noise), `privacy/group_calibration.py` (per-group noise) |
| Sampling | `generation.py` |
| Evaluation and reports | `evaluation/` |
| Search and comparison | `optimization.py`, `benchmark.py` |

## Installation

FairPrivSynth needs **Python 3.10–3.13** and PyTorch. It is not yet on PyPI; install it from GitHub:

```bash
python -m pip install "git+https://github.com/Mahika-07/Multimodal-Synthetic-Data-Generation-.git"
```

**PyTorch.** `pip` installs the default PyTorch build for your platform. For a smaller CPU-only install, or a
specific CUDA version, install PyTorch first following [pytorch.org](https://pytorch.org/get-started/locally/), e.g.

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu    # CPU only
```

**Optional extras**: `datasets` (loaders for the original benchmark datasets; they download from the internet when
called), `plots` (figures) and `explain` (SHAP explanations of the results):

```bash
python -m pip install "fairprivsynth[datasets,plots] @ git+https://github.com/Mahika-07/Multimodal-Synthetic-Data-Generation-.git"
```

**Development install**:

```bash
git clone https://github.com/Mahika-07/Multimodal-Synthetic-Data-Generation-.git && cd FairPrivSynth
python -m pip install -e ".[dev]"
python -m pytest -q -m "not slow"
```

More detail: [docs/installation.md](docs/installation.md).

## Quick start

A complete, offline example on the built-in sample dataset (about a minute on a laptop CPU). One call fits the
generator, creates synthetic records, evaluates them against real records it never saw and writes a run folder:

```python
from fairprivsynth import DatasetSpec, SynthConfig, run_experiment
from fairprivsynth.datasets import make_sample_dataset

df = make_sample_dataset(n=1000, seed=0)                    # any pandas DataFrame, e.g. pd.read_csv("data.csv")
spec = DatasetSpec(label="approved", sensitive="sex")    # the target and the sensitive attribute; types are inferred
config = SynthConfig(mode="both", random_state=42)       # fairness losses + adaptive latent noise

result = run_experiment(
    df, spec, config,
    out_dir="outputs/quick_start",                       # 20 % of the rows are reserved for evaluation
    n_synthetic=1000,
    thresholds={"max_mean_ks": 0.25, "min_tstr_score": 0.6, "max_mia_advantage": 0.2},
)
```

```text
outputs/quick_start/
├── synthetic.csv            the synthetic records
├── model/                   the trained model (reuse it without retraining)
├── experiment_report.md     the experiment explained in plain English
├── technical_report.md      every number, setting and definition
├── evaluation_report.json   the same results, machine-readable
└── visualizations/          distributions, correlations, group fairness, membership-attack ROC
```

A folder that already holds results is never overwritten (a numbered folder is used instead). Generate more records
later from the saved model, without retraining and without the original data:

```python
from fairprivsynth import TabularSynthesizer, sample_from_saved_model

synthesizer = TabularSynthesizer.load("outputs/quick_start/model")
more = synthesizer.sample(n=500, seed=2)
sample_from_saved_model("outputs/quick_start/model", 500, seed=2)   # same, as a separate folder with its own reports
```

The step-by-step API (`TabularSynthesizer(spec, config).fit(df, holdout_size=0.2)`, `.sample()`, `.evaluate()`,
`.save()`) is still available for custom workflows.

Next steps: [docs/reports.md](docs/reports.md) explains the run folder and how to read both reports,
[docs/getting_started.md](docs/getting_started.md) walks through the step-by-step API, and
[docs/user_guide.md](docs/user_guide.md) covers the other workflows.

## Supported data

| Input | Support |
|---|---|
| Numerical columns (int, float, nullable) | yes; integer columns stay integers, values are clipped to the training range |
| Categorical columns (string, object, category, bool) | yes; integer codes must be declared `categorical` |
| Ordinal columns | yes; declare the level order with `DatasetSpec(ordinal={...})` |
| Missing values in features | yes (MICE imputation + missing indicators); synthetic tables are complete by default |
| Classification target (binary or multiclass) | yes |
| Regression target | yes |
| No target / no sensitive attribute | yes (utility / fairness metrics are then *not applicable*) |
| Sensitive attribute with more than two groups | yes |
| Rows with a missing label or sensitive value | dropped and reported |
| Datetime / timedelta / period, complex numbers, list/dict cells, ±inf, duplicate or non-string column names, fewer than 10 rows | rejected with an `UnsupportedDataError` that says what to do |
| Multiple sensitive attributes, multiple targets, free text, time series, relational data | not supported |

Details: [docs/data.md](docs/data.md).

## Backends and mechanisms

| | `model.backend="vae"` (default) | `model.backend="copula"` |
|---|---|---|
| Model | MLP encoder/decoder with a target head and a sensitive-attribute adversary | Factor Gaussian copula over [features, target] with empirical marginals and a linear encoder/decoder |
| Fairness losses (adversary, MMD, HSIC) | yes | yes |
| Sensitive-attribute strategies, conditioned decoder, label repair | yes | yes |
| Adaptive latent noise | yes | yes |
| Device | GPU if available, else CPU | CPU |

Operating modes switch the mechanisms:

| `mode` | fairness losses | privacy mechanism |
|---|---|---|
| `none` | off | off |
| `fairness` | on | off |
| `privacy` | off | adaptive latent noise |
| `both` | on | adaptive latent noise |

Details: [docs/backends.md](docs/backends.md), [docs/fairness.md](docs/fairness.md), [docs/privacy.md](docs/privacy.md).

## Configuration

All settings live in a `SynthConfig` with seven sections (`preprocessing`, `model`, `training`, `fairness`,
`privacy`, `generation`, `evaluation`). Override any option without touching the others:

```python
from fairprivsynth import SynthConfig
from fairprivsynth.variants import variant_config

config = SynthConfig(mode="fairness", random_state=0).with_overrides(
    model={"backend": "copula"},
    training={"epochs": 100},
    generation={"sensitive_strategy": "marginal"},
)
fair_cfg = variant_config("vae", "both", seed=0)   # a named, documented set of opt-in fixes
```

The defaults reproduce the original research method; size tiers adapt the network size and training length to the
number of rows. Every option, its accepted values, default, effect and restrictions: [docs/configuration.md](docs/configuration.md).

## Evaluation

Every evaluation uses three disjoint samples: the **training** rows (the only data the model is fitted on; privacy
*members*), the **held-out** real rows (never used for fitting; the reference for fidelity, the test set for
downstream models, privacy *non-members*) and the **synthetic** rows.

| Family | Main metrics | Real-data reference |
|---|---|---|
| Fidelity | mean / max KS, mean TVD, correlation difference | — |
| Utility | TSTR accuracy / macro-F1 / ROC-AUC (RMSE, MAE, R² for regression) | same model trained on real training rows (TRTR) |
| Fairness | demographic-parity, equal-opportunity and equalized-odds gaps of the TSTR model on real held-out rows; data-level label gaps | gaps of the TRTR model; real held-out table |
| Privacy | membership-inference AUC / advantage, attribute-inference member gap, exact matches, per-group membership risk | — |

Undefined metrics are `None` with a reason, never 0. Protocols:

* `fit(df, holdout_size=0.2)` then `evaluate()` — the reserved rows are the held-out data.
* `evaluate(holdout=test_df)` — your own held-out rows; overlap with the training rows is measured and reported.
* `evaluate_holdout(df)` — one stratified split, a fresh model.
* `evaluate_cv(df, n_splits=5)` — one independent model per fold; preprocessing, size tier, early stopping and
  latent bank are all fitted inside the fold.

Details: [docs/evaluation.md](docs/evaluation.md), [docs/cross_validation.md](docs/cross_validation.md).

## Command line

```bash
fairprivsynth run      --data data.csv --label outcome --sensitive group --mode both --out outputs/my_run
fairprivsynth resample --model outputs/my_run/model --n 500 --seed 2        # new folder outputs/my_run_sampling
fairprivsynth profile  --data data.csv --label outcome --sensitive group --out profile.json
fairprivsynth generate --data data.csv --label outcome --sensitive group --mode both --n 1000 \
                       --out synthetic.csv --save-model model_dir
fairprivsynth sample   --model model_dir --n 500 --seed 1 --out more_synthetic.csv
fairprivsynth evaluate --model model_dir --test heldout.csv --train train.csv --out evaluation_report
fairprivsynth holdout  --data data.csv --label outcome --sensitive group --test-size 0.2 --out holdout_report
fairprivsynth cv       --data data.csv --label outcome --sensitive group --n-splits 5 \
                       --thresholds thresholds.json --out cv_report
fairprivsynth optimize --data data.csv --label outcome --sensitive group --constraints constraints.json \
                       --out optimization.json
fairprivsynth benchmark --data data.csv --label outcome --sensitive group --n-seeds 3 --out comparison.md
```

Configuration on the command line: `--mode`, `--backend`, `--variant`, `--config file.json`, and
`--set SECTION.OPTION=VALUE` (repeatable). Exit codes: 0 success, 1 a threshold failed, 2 usage error or no feasible
configuration, 3 input or configuration error, 4 internal error. Reference: [docs/cli.md](docs/cli.md).

## Examples and documentation

Every example writes run folders through the central reporting (`synthetic.csv`, `model/`, both reports,
`visualizations/`) under `outputs/<example>/`. Run them from the repository root, e.g.
`python examples/basic_usage.py`; each takes `--out` to choose the folder.

| Example (all run offline) | Shows |
|---|---|
| [`examples/basic_usage.py`](examples/basic_usage.py) | one complete run folder on the sample data |
| [`examples/custom_dataset.py`](examples/custom_dataset.py) | your own CSV, type overrides, column descriptions, cross-validation in the reports |
| [`examples/fair_generation.py`](examples/fair_generation.py) | four fairness configurations, one run folder each, and whether the fairness losses were active |
| [`examples/privacy_mechanisms.py`](examples/privacy_mechanisms.py) | adaptive latent noise levels without retraining, the noise trade-off, reading the attacks |
| [`examples/copula_backend.py`](examples/copula_backend.py) | the Gaussian copula backend (`copula` preset) |
| [`examples/evaluation_and_cv.py`](examples/evaluation_and_cv.py) | holdout with thresholds plus k-fold cross-validation in one run folder |
| [`examples/optimize_configuration.py`](examples/optimize_configuration.py) | constraint-driven search, then a run folder for the selected configuration |
| [`examples/save_and_load.py`](examples/save_and_load.py) | reusing a saved model: more records without retraining, with and without evaluation data |

Documentation index, with learning paths for beginners, intermediate users and researchers:
[docs/index.md](docs/index.md). New to synthetic data? Start with [docs/getting_started.md](docs/getting_started.md);
terms are explained in the [glossary](docs/glossary.md) and common questions in the [FAQ](docs/faq.md). Every class,
function and argument is listed in the [API reference](docs/api.md). The code that reproduces the paper's experiments is in
[research/](research/README.md); it is not part of the installed package.

## Limitations

* Downstream fairness depends on the data, the proxies it contains and the downstream model. Measure it.
* Saved models contain information derived from the training rows and use pickle; only load trusted directories.
* Small datasets give noisy estimates of every metric; use cross-validation and several seeds.
* CPU runs are reproducible for a fixed seed and package versions; GPU runs are seeded but not bit-identical.
