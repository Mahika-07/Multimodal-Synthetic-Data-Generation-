"""Basic usage: generate synthetic data and get both reports, on a built-in sample dataset (offline, about a minute).

    python examples/basic_usage.py [--out outputs/basic_usage] [--mode both]

Input: none. The sample table (``fairprivsynth.datasets.make_sample_dataset``) is generated in memory; it has mixed
column types, missing values, a binary label ``approved`` and a sensitive attribute ``sex`` with a built-in bias.

Output (in ``--out``; an existing folder is never overwritten, a numbered one is used instead)::

    synthetic.csv           the synthetic records
    model/                  the trained model (reuse it with examples/save_and_load.py)
    experiment_report.md    the experiment in plain English
    technical_report.md     every number, setting and definition
    evaluation_report.json  the same results as JSON
    visualizations/         distributions, correlations, group fairness, membership-attack ROC
"""

from __future__ import annotations

import argparse

from fairprivsynth import DatasetSpec, SynthConfig, run_experiment
from fairprivsynth.datasets import SAMPLE_COLUMN_DESCRIPTIONS, make_sample_dataset


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="outputs/basic_usage", help="output folder")
    ap.add_argument("--mode", default="both", choices=["none", "fairness", "privacy", "both"])
    ap.add_argument("--epochs", type=int, default=40, help="training epochs (small for a fast demo)")
    a = ap.parse_args()

    # 1. data: any pandas DataFrame works; here a generated sample table
    df = make_sample_dataset(n=1000, seed=0)

    # 2. describe the columns: the label and the sensitive attribute; every other type is inferred
    spec = DatasetSpec(name="sample", label="approved", sensitive="sex")

    # 3. configure: mode switches the fairness losses and the privacy noise on or off.
    #    auto_size=False with few epochs keeps the demo fast; drop the training override for real data.
    config = SynthConfig(mode=a.mode, random_state=42).with_overrides(training={"epochs": a.epochs, "auto_size": False})

    # 4. fit (20 % of the rows reserved for evaluation), generate 800 records, evaluate against the reserved rows
    #    with acceptance thresholds, and write the run folder with both reports and the figures
    run_experiment(
        df,
        spec,
        config,
        out_dir=a.out,
        name="Basic usage (sample data)",
        n_synthetic=800,
        sample_seed=1,
        thresholds={"max_mean_ks": 0.3, "min_tstr_score": 0.6, "max_mia_advantage": 0.2},
        column_descriptions=SAMPLE_COLUMN_DESCRIPTIONS,
    )


if __name__ == "__main__":
    main()
