"""Constraint-driven optimisation on the sample data, then a run folder for the selected configuration.

    python examples/optimize_configuration.py [--out outputs/optimize_configuration]

Input: none (offline sample data).

``optimize`` fits candidates on a training split, checks fairness / privacy / utility / fidelity constraints on a
validation split and evaluates the selected candidate once on a test split. The search table is written to
``--out/optimization.md``; the selected model, its synthetic records and its test-split evaluation are written as a
run folder with both reports (``--out/selected_configuration/``).
"""

from __future__ import annotations

import argparse
import os

from fairprivsynth import EvaluationConfig, SynthConfig, save_experiment
from fairprivsynth.datasets import SAMPLE_COLUMN_DESCRIPTIONS, SAMPLE_SPEC, make_sample_dataset
from fairprivsynth.optimization import (
    Constraints,
    FairnessConstraints,
    FidelityConstraints,
    PrivacyConstraints,
    SearchSpace,
    UtilityConstraints,
    optimize,
)
from fairprivsynth.splits import split_data

THRESHOLDS = {"max_equal_opportunity_diff": 0.15, "max_mia_advantage": 0.2, "min_tstr_score": 0.55, "max_mean_ks": 0.3}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="outputs/optimize_configuration", help="output folder")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    base = SynthConfig().with_overrides(
        training={"epochs": 25, "auto_size": False, "batch_size": 64, "patience": 10},
        model={"latent_dim": 8, "hidden_dim": 48},
    )
    cons = Constraints(
        fairness=FairnessConstraints(max_equal_opportunity_diff=0.15),
        privacy=PrivacyConstraints(max_mia_advantage=0.2),  # membership-attack advantage
        utility=UtilityConstraints(min_tstr_score=0.55),
        fidelity=FidelityConstraints(max_mean_ks=0.3),
    )
    # equivalent flat form (same names as EvaluationConfig.thresholds): THRESHOLDS
    df = make_sample_dataset(1200, 0)
    split = split_data(df, SAMPLE_SPEC, val_size=0.2, test_size=0.2, seed=42)
    res = optimize(df, SAMPLE_SPEC, cons, base,
                   SearchSpace(fairness_strengths=(1.0, 3.0), noise_sigmas=(0.1, 0.4), max_trials=20),
                   split=split, selection="max_utility")  # fmt: skip
    print(res.message)
    with open(os.path.join(a.out, "optimization.md"), "w") as fh:
        fh.write(res.to_markdown())
    print(f"wrote {os.path.join(a.out, 'optimization.md')}")

    # the selected model, evaluated once on the test split (never seen during the search), as a run folder
    syn = res.best_synthesizer
    synthetic = syn.sample(len(split.train), seed=42)
    report = syn.evaluate(synthetic=synthetic, holdout=split.test, config=EvaluationConfig(thresholds=THRESHOLDS))
    save_experiment(syn, synthetic, report, os.path.join(a.out, "selected_configuration"),
                    name=f"Selected configuration: {res.best.description}", data=df,
                    column_descriptions=SAMPLE_COLUMN_DESCRIPTIONS)  # fmt: skip


if __name__ == "__main__":
    main()
