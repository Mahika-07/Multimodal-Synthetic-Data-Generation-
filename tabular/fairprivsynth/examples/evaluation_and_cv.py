"""Evaluation protocols: holdout evaluation with thresholds plus k-fold cross-validation, in one run folder.

    python examples/evaluation_and_cv.py [--out outputs/evaluation_and_cv] [--n-splits 3]

Input: none (offline sample data).

The holdout evaluation (25 % of the rows reserved) drives both reports and the figures; the cross-validation (one
independent model per fold) is summarised in both reports and written in full to ``cv_report.md`` / ``.json``.
Bootstrap intervals cover test-set noise only; the spread across folds shows variation from retraining.
"""

from __future__ import annotations

import argparse

from fairprivsynth import DatasetSpec, EvaluationConfig, SynthConfig, run_experiment
from fairprivsynth.datasets import SAMPLE_COLUMN_DESCRIPTIONS, make_sample_dataset


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="outputs/evaluation_and_cv", help="output folder")
    ap.add_argument("--n-splits", type=int, default=3, help="cross-validation folds (default 5 in the library)")
    ap.add_argument("--epochs", type=int, default=30, help="training epochs (small for a fast demo)")
    a = ap.parse_args()

    df = make_sample_dataset(n=900, seed=1)
    spec = DatasetSpec(name="sample", label="approved", sensitive="sex")
    config = SynthConfig(mode="both", random_state=5).with_overrides(training={"epochs": a.epochs, "auto_size": False})
    evaluation = EvaluationConfig(
        thresholds={
            "max_mean_ks": 0.3,
            "min_tstr_roc_auc": 0.6,
            "max_equalized_odds_diff": 0.3,
            "max_mia_advantage": 0.2,
        },
        n_bootstrap=100,
    )
    result = run_experiment(df, spec, config, out_dir=a.out, name="Holdout and cross-validation",
                            holdout_size=0.25, evaluation_config=evaluation, cv_folds=a.n_splits,
                            column_descriptions=SAMPLE_COLUMN_DESCRIPTIONS)  # fmt: skip
    cv = result.cv_report
    print(f"{a.n_splits}-fold CV, stratification: {cv.protocol['strategy']} ({cv.protocol['reason']}); "
          f"acceptance on fold means: {cv.acceptance_overall}")  # fmt: skip


if __name__ == "__main__":
    main()
