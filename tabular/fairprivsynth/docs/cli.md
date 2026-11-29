# Command-line interface

**Type: guide and reference.** Installing the package provides the `fairprivsynth` command (also runnable as
`python -m fairprivsynth.cli`). It runs the same workflows as the Python API without writing code: point it at a CSV
file, name the target and sensitive columns, and it writes the results to a folder.

## Terminal basics

The command line is used in a **terminal** ([installation.md](installation.md#1-open-a-terminal) explains how to open
one). You type a command and press Enter. Commands run "in" a current folder, the *working directory*; relative file
names such as `data.csv` are looked up there.

| Task | Windows (PowerShell) | macOS / Linux |
|---|---|---|
| show the current folder | `pwd` | `pwd` |
| list its files | `dir` | `ls` |
| go into a folder | `cd Documents\project` | `cd Documents/project` |
| go up one folder | `cd ..` | `cd ..` |
| activate the environment | `.venv\Scripts\Activate.ps1` | `source .venv/bin/activate` |

Paths to files:

* A **relative** path starts from the current folder: `data.csv`, `data/loans.csv`.
* An **absolute** path is the full location: `C:\Users\ana\Documents\loans.csv` (Windows),
  `/Users/ana/Documents/loans.csv` (macOS), `/home/ana/loans.csv` (Linux).
* Put paths that contain spaces in quotes: `--data "My Documents/loans.csv"`.
* A long command can be split over lines with a trailing `\` (macOS / Linux) or a backtick `` ` `` (PowerShell).
  The examples below use `\`; in PowerShell replace it with a backtick or write the command on one line.

Make sure the virtual environment where FairPrivSynth is installed is **activated** in this terminal; otherwise the
`fairprivsynth` command is not found.

## A first run

```bash
fairprivsynth run --data loans.csv --label approved --sensitive sex --variant vae --mode both --out outputs/first_run
```

* `--data loans.csv`: your CSV file (here in the current folder).
* `--label approved`, `--sensitive sex`: the target and the sensitive column; leave either out if your data have none.
* `--variant vae --mode both`: the `vae` preset with fairness and privacy ([user_guide.md](user_guide.md#named-variants)).
* `--out outputs/first_run`: the run folder to create.

While it runs, progress messages appear. At the end a summary is printed and the folder `outputs/first_run/` holds
`synthetic.csv`, both reports and the figures ([reports.md](reports.md)). The command's **exit code** tells scripts
whether it succeeded ([exit codes](#exit-codes)).

## Commands

```text
fairprivsynth [--version] COMMAND [options]
```

| Command | Does |
|---|---|
| `run` | **recommended**: fit, generate, evaluate and write a run folder with both reports ([reports.md](reports.md)) |
| `resample` | generate more records from a saved model without retraining, into a new sampling folder |
| `profile` | profile a CSV (inferred types, missingness, imbalance, proxies, recommendations) as JSON |
| `generate` | fit a model on a CSV, write synthetic rows, optionally save the model |
| `sample` | sample rows from a saved model directory |
| `evaluate` | evaluate a saved model against held-out real rows |
| `holdout` | fit on a stratified split of a CSV and evaluate on the held-out part |
| `cv` | k-fold cross-validation (independent model per fold) |
| `optimize` | constraint-driven search over mechanisms and strengths |
| `benchmark` | compare operating modes over repeated seeded splits |
| `variants` | list the named configuration presets for `--variant` (`vae`, `copula`), with a description each |

`fairprivsynth COMMAND --help` lists every option.

## `run` and `resample`

```bash
fairprivsynth run --data data.csv --label outcome --sensitive group --mode both --out outputs/my_run \
    --thresholds thresholds.json --cv-folds 5
fairprivsynth resample --model outputs/my_run/model --n 500 --seed 2
fairprivsynth resample --model outputs/my_run/model --n 500 --real-data unseen.csv --out outputs/more_evaluated
```

`run` takes the shared options below plus `--n` (records to generate), `--test-size` (share reserved for
evaluation, default 0.2), `--sample-seed`, `--thresholds FILE`, `--noise-levels LEVELS`, `--cv-folds K`,
`--explain` (SHAP explanations of the results; needs the `explain` extra),
`--descriptions FILE` (JSON `{column: description}`), `--experiment-name`, `--overwrite` and `--no-figures`;
`--out` is the run folder (default `outputs/<--name>`). `resample` takes `--model`, `--n`, `--seed`, `--out`
(default `<run folder>_sampling`), `--real-data` (real records not used for training: enables the evaluation),
`--train-data` (the original training records: enables the privacy attacks), `--thresholds`, `--overwrite` and
`--no-figures`. Neither command overwrites an existing folder without `--overwrite`.

## Options shared by the commands that read `--data`

| Option | Meaning |
|---|---|
| `--data FILE` | input CSV (required) |
| `--label COL`, `--sensitive COL` | column roles (both optional) |
| `--name NAME` | dataset name used in reports (and for noise presets) |
| `--categorical COL ...`, `--numerical COL ...` | type overrides |
| `--ordinal COL ...` | ordinal columns, level order inferred |
| `--ordinal-levels JSON` | ordered levels, e.g. `'{"education": ["school", "college", "graduate"]}'` |
| `--positive-label VALUE`, `--min-group-count N` | fairness settings |
| `--config FILE` | a JSON `SynthConfig` (as written by `SynthConfig.save_json`) |
| `--variant NAME` | a named preset: `vae` or `copula` |
| `--mode {none,fairness,privacy,both}`, `--backend {vae,copula}` | shortcuts |
| `--set SECTION.OPTION=VALUE` | any option, repeatable; the value is parsed as JSON (plain strings may be unquoted) |
| `--seed N` | seed |
| `--log-level {DEBUG,INFO,WARNING,ERROR}` | how much progress to print (default `INFO`; any case); see [Logging](#logging) |
| `--out PATH` | output path |
| `--noise-levels LEVELS` | `holdout`: also run the privacy-noise trade-off at these latent-noise levels (`0,0.1,0.5,1` or `default`) |
| `--no-figures` | `evaluate`, `holdout`, `cv`: do not write the report figures |
| `--explain` | `run`, `holdout`: also explain the results with SHAP ([evaluation.md](evaluation.md#explaining-the-results)); needs the `explain` extra |
| `--stratify {auto,joint,target,sensitive,none}` | `cv`: fold stratification (default `auto`; [cross_validation.md](cross_validation.md#stratification)) |
| `--selection {max_utility,min_fairness_gap,min_privacy_risk,weighted}` | `optimize`: how to choose among the configurations that satisfy every constraint (default `max_utility`) |

Configuration is applied in this order: `--config`, `--variant`, `--mode`, `--backend`, `--set`, `--seed`.

## Examples

```bash
# a demo CSV to try the commands on
python -c "from fairprivsynth.datasets import make_sample_dataset as m; m(800, seed=0).to_csv('sample.csv', index=False)"
COLS="--label approved --sensitive sex"

fairprivsynth profile --data sample.csv $COLS --out profile.json

fairprivsynth generate --data sample.csv $COLS --mode both --n 1000 \
    --set training.epochs=60 --set training.auto_size=false \
    --out synthetic.csv --save-model model_dir

fairprivsynth sample --model model_dir --n 500 --seed 7 --out more.csv

# evaluate a saved model: --test must be rows never used for fitting; --train enables privacy attacks
python -c "
import pandas as pd; from fairprivsynth import split_data, DatasetSpec
s = split_data(pd.read_csv('sample.csv'), DatasetSpec(label='approved', sensitive='sex'), 0.0, 0.25, seed=0)
s.train.to_csv('train.csv', index=False); s.test.to_csv('test.csv', index=False)"
fairprivsynth generate --data train.csv $COLS --mode privacy --out synth_train.csv --save-model model_train
fairprivsynth evaluate --model model_train --test test.csv --train train.csv --out evaluation_report

echo '{"max_mean_ks": 0.3, "min_tstr_score": 0.6}' > thresholds.json
fairprivsynth holdout --data sample.csv $COLS --mode both --thresholds thresholds.json --out holdout_report
fairprivsynth cv --data sample.csv $COLS --variant vae --mode both --n-splits 5 \
    --thresholds thresholds.json --out cv_report

echo '{"max_equalized_odds_diff": 0.15, "max_mia_advantage": 0.2, "min_tstr_score": 0.6}' > constraints.json
echo '{"modes": ["none", "both"], "noise_sigmas": [0.2, 0.8], "max_trials": 6}' > space.json
fairprivsynth optimize --data sample.csv $COLS --constraints constraints.json --space space.json --out optimization.md

fairprivsynth benchmark --data sample.csv $COLS --modes none fairness --n-seeds 2 --out comparison.md
```

Output conventions:

* `generate` / `sample` write a CSV (default `synthetic.csv` in the current directory).
* `evaluate`, `holdout` and `cv` write `PATH.md` and `PATH.json` with `--out PATH` (a `.md` / `.json` suffix is
  stripped first), otherwise they print the Markdown report. The overall acceptance verdict goes to stderr.
* `optimize` and `benchmark` write Markdown when `--out` ends in `.md`, JSON otherwise.

## Logging

Progress messages go to the terminal's error stream (stderr), so they never mix with output you redirect to a file.
Choose how much you see with `--log-level` (default `INFO`):

```bash
fairprivsynth run --data data.csv --label approved --sensitive sex --out outputs/run --log-level WARNING  # quiet
fairprivsynth run --data data.csv --label approved --sensitive sex --out outputs/run --log-level DEBUG    # detailed
```

| Level | Prints |
|---|---|
| `DEBUG` | everything below, plus training losses every 25 epochs and other details |
| `INFO` | the start and end of each step (fitting, sampling, evaluation, cross-validation folds, saving, reports) |
| `WARNING` | only problems that may affect the results, each with a suggested fix |
| `ERROR` | nothing during normal runs (command errors are always printed) |

To keep a copy, redirect stderr: `fairprivsynth run ... 2> run.log`. Logs never contain data values; see
[user_guide.md](user_guide.md#logging) for the details of each level.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | success |
| 1 | an acceptance threshold FAILED (`evaluate`, `holdout`, `cv`) |
| 2 | invalid command-line usage (argparse), or `optimize` found no configuration satisfying all constraints |
| 3 | invalid input or configuration: missing file, invalid JSON, unsupported data, invalid option (one-line message on stderr) |
| 4 | unexpected internal error (traceback on stderr; please report it) |

Use the exit code to gate pipelines, e.g. `fairprivsynth cv ... --thresholds t.json || exit 1`.
