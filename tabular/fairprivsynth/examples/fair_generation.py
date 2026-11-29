"""Fairness-aware generation: compare no debiasing, the in-training fairness losses and the ``vae`` preset.

    python examples/fair_generation.py [--out outputs/fair_generation]

Input: none (offline sample data with a biased label and a proxy feature ``hours`` correlated with ``sex``).

Every configuration gets its own run folder (``--out/<configuration>/``) with both reports; the experiment report
explains whether the fairness losses were actually active in the kept model. The script ends with a side-by-side
table of the fairness gaps of each configuration (classifier trained on synthetic data, evaluated on real held-out
rows) next to the same gaps for a classifier trained on the real training rows.

The fairness mechanisms encourage smaller group disparities. Results on this sample data are illustrations, not
evidence about other datasets.
"""

from __future__ import annotations

import argparse
import os

from fairprivsynth import DatasetSpec, SynthConfig, run_experiment
from fairprivsynth.datasets import SAMPLE_COLUMN_DESCRIPTIONS, make_sample_dataset
from fairprivsynth.reporting.explanations import fmt_num
from fairprivsynth.variants import variant_config

GAPS = ("demographic_parity_diff", "equal_opportunity_diff", "equalized_odds_diff", "tstr_score")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="outputs/fair_generation", help="output folder")
    ap.add_argument("--epochs", type=int, default=80, help="training epochs (>= 61 for the active schedule)")
    a = ap.parse_args()

    df = make_sample_dataset(n=1500, seed=0, bias=1.5)
    spec = DatasetSpec(name="sample", label="approved", sensitive="sex", positive_label="yes")
    fast = {"training": {"epochs": a.epochs, "auto_size": False}}

    configs = {
        "no_debiasing": SynthConfig(mode="none", random_state=7),
        "fairness_losses": SynthConfig(mode="fairness", random_state=7),
        # ramp_epochs makes the losses reach full strength early, so early stopping cannot pick a checkpoint
        # in which they are still switched off (see section C of the experiment report)
        "fairness_losses_active_schedule": SynthConfig(mode="fairness", random_state=7).with_overrides(
            fairness={"ramp_epochs": 50}, training={"early_stopping_start_epoch": "auto"}
        ),
        "vae_preset": variant_config("vae", "fairness", seed=7),
    }
    rows = []
    for name, cfg in configs.items():
        res = run_experiment(df, spec, cfg.with_overrides(**fast), out_dir=os.path.join(a.out, name), name=name,
                             holdout_size=0.25, column_descriptions=SAMPLE_COLUMN_DESCRIPTIONS, verbose=False)  # fmt: skip
        r = res.report
        rows.append((name, res.synthesizer.history["fairness_activity"]["status"], r, res.out_dir))
    print(f"\n{'configuration':<34}{'fairness activity':<19}" + "".join(f"{k[:22]:>24}" for k in GAPS))
    for name, act, r, _ in rows:
        cells = "".join(f"{fmt_num(r.metrics.get(k)) + ' / ' + fmt_num(r.reference.get(k)):>24}" for k in GAPS)
        print(f"{name:<34}{act:<19}{cells}")
    print("(each cell: synthetic-trained model / real-trained model; N/A = undefined, never 0)")
    print("\nrun folders:\n" + "\n".join(f"  {d}" for *_, d in rows))


if __name__ == "__main__":
    main()
