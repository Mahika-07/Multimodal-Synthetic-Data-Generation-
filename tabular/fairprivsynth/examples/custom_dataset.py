"""Your own mixed-type CSV: explicit schema overrides, holdout evaluation, cross-validation and both reports.

    python examples/custom_dataset.py                       # uses a generated demo table (offline)
    python examples/custom_dataset.py --csv my.csv --label outcome --sensitive group \
        --categorical region_code --numerical income --ordinal '{"education": ["school", "college", "graduate"]}'

Input: a CSV with a label column and a sensitive column (by default a generated demo table with int, float, bool,
string, ordinal, integer-coded categorical and constant columns, plus missing values). Optionally
``--descriptions columns.json`` with ``{column: description}`` for the reports' column table; without it the
reports only restate each column's type and range.

Shows: explicit type overrides, a holdout evaluation with thresholds, k-fold cross-validation summarised in both
reports, and the run folder (see examples/basic_usage.py). The default (size-tiered) training is used, so this
example takes a few minutes on a CPU; pass ``--epochs 30`` for a quick look.
"""

from __future__ import annotations

import argparse
import json
import os

import pandas as pd

from fairprivsynth import DatasetSpec, SynthConfig, run_experiment
from fairprivsynth.datasets import make_mixed_dataset


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--csv", default=None)
    ap.add_argument("--label", default="outcome")
    ap.add_argument("--sensitive", default="group")
    ap.add_argument("--categorical", nargs="*", default=["region_code"])
    ap.add_argument("--numerical", nargs="*", default=["income"])
    ap.add_argument("--ordinal", default='{"education": ["school", "college", "graduate"]}')
    ap.add_argument("--descriptions", default=None, help="JSON file {column: description}")
    ap.add_argument("--mode", default="both")
    ap.add_argument("--epochs", type=int, default=None, help="override training epochs (default: size tier)")
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--out", default="outputs/custom_dataset", help="output folder")
    a = ap.parse_args()
    if a.csv is None:  # demo data, generated in memory
        df, name = make_mixed_dataset(800, seed=0), "mixed_demo"
    else:
        df, name = pd.read_csv(a.csv), os.path.splitext(os.path.basename(a.csv))[0]

    spec = DatasetSpec(
        name=name,
        label=a.label,
        sensitive=a.sensitive,
        categorical=a.categorical,
        numerical=a.numerical,
        ordinal=json.loads(a.ordinal),
        min_group_count=15,
    )
    config = SynthConfig(mode=a.mode, random_state=42)
    if a.epochs:
        config = config.with_overrides(training={"epochs": a.epochs, "auto_size": False})
    descriptions = None
    if a.descriptions:
        with open(a.descriptions) as fh:
            descriptions = json.load(fh)

    result = run_experiment(
        df,
        spec,
        config,
        out_dir=a.out,
        name=f"Custom dataset: {spec.name}",
        n_synthetic=1000,
        holdout_size=0.2,  # 20 % reserved, never used for fitting
        thresholds={
            "max_mean_ks": 0.25,
            "min_tstr_score": 0.60,
            "max_demographic_parity_diff": 0.10,
            "max_equalized_odds_diff": 0.15,
            "max_mia_advantage": 0.10,
        },
        cv_folds=a.n_splits,  # one independent model per fold; summarised in both reports, details in cv_report.md
        column_descriptions=descriptions,
    )
    print(result.cv_report.summary_frame().round(3).to_string())


if __name__ == "__main__":
    main()
