"""Reuse a trained model: generate more records later without retraining, each run in its own folder.

    python examples/save_and_load.py [--out outputs/save_and_load]

Input: none (offline sample data).

1. A first run trains a model and writes the full run folder (``--out/training_run/``, with ``model/``).
2. A second run loads ``model/`` and generates 500 new records with another seed, without retraining and without
   the original data (``--out/sampling_run/``). Its reports contain only what the synthetic records and the saved
   model allow (validity, duplicates, label/group shares, the model's training details).
3. A third run does the same and also evaluates the new records against real records the model never saw
   (``--out/sampling_run_evaluated/``); the privacy attacks need the original training rows and are therefore
   only computed when ``train_data=`` is given, as here.

The saved model folder is only read by the later runs. It contains information derived from the training data;
treat it like the data and only load folders you trust.
"""

from __future__ import annotations

import argparse
import os

from fairprivsynth import DatasetSpec, SynthConfig, TabularSynthesizer, run_experiment, sample_from_saved_model
from fairprivsynth.datasets import SAMPLE_COLUMN_DESCRIPTIONS, make_sample_dataset
from fairprivsynth.splits import split_data


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="outputs/save_and_load", help="output folder")
    a = ap.parse_args()

    df = make_sample_dataset(n=800, seed=2)
    spec = DatasetSpec(name="sample", label="approved", sensitive="sex")
    # keep 25 % of the rows completely outside the first run, to evaluate later sampling runs on unseen records
    split = split_data(df, spec, val_size=0.0, test_size=0.25, seed=0)
    config = SynthConfig(mode="privacy", random_state=9).with_overrides(training={"epochs": 30, "auto_size": False})

    # 1. training run
    first = run_experiment(split.train, spec, config, out_dir=os.path.join(a.out, "training_run"),
                           name="Training run", column_descriptions=SAMPLE_COLUMN_DESCRIPTIONS)  # fmt: skip
    model_dir = first.paths["model"]

    # the loaded model reproduces the original model's samples (CPU, same seed)
    loaded = TabularSynthesizer.load(model_dir)
    same = loaded.sample(50, seed=123).equals(first.synthesizer.sample(50, seed=123))
    print(f"same rows from the original and the loaded model with the same seed (CPU): {same}")

    # 2. more records later, no retraining, no data
    sample_from_saved_model(model_dir, 500, seed=2, out_dir=os.path.join(a.out, "sampling_run"),
                            name="500 more records (no evaluation data)")  # fmt: skip
    # 3. more records, evaluated against real records the model never saw (and its training rows for the attacks)
    sample_from_saved_model(model_dir, 500, seed=3, out_dir=os.path.join(a.out, "sampling_run_evaluated"),
                            name="500 more records, evaluated", real_data=split.test, train_data=split.train,
                            column_descriptions=SAMPLE_COLUMN_DESCRIPTIONS)  # fmt: skip


if __name__ == "__main__":
    main()
