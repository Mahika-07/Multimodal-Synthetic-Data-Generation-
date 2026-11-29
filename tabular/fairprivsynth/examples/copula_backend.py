"""Gaussian copula backend: the ``copula`` preset on a mixed-type table or your own CSV, with both reports.

    python examples/copula_backend.py [--csv my.csv --label outcome --sensitive group] [--out outputs/copula_backend]

Input: none (a generated mixed-type demo table), or a CSV with ``--label`` and ``--sensitive``.

The copula backend shares preprocessing, fairness losses, latent noise, samplers and evaluation with the VAE. It
runs on the CPU. Output: a run folder (see examples/basic_usage.py).
"""

from __future__ import annotations

import argparse
import os

import pandas as pd

from fairprivsynth import DatasetSpec, run_experiment
from fairprivsynth.datasets import MIXED_SPEC_KW, make_mixed_dataset
from fairprivsynth.variants import variant_config


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--csv", default=None, help="input CSV (default: generated mixed-type demo table)")
    ap.add_argument("--label", default=None, help="label column (required with --csv)")
    ap.add_argument("--sensitive", default=None, help="sensitive column (required with --csv)")
    ap.add_argument("--factors", type=int, default=24, help="copula latent factors (0 = full-rank copula)")
    ap.add_argument("--n", type=int, default=None, help="synthetic rows (default: number of training rows)")
    ap.add_argument("--out", default="outputs/copula_backend", help="output folder")
    a = ap.parse_args()

    if a.csv is None:
        df = make_mixed_dataset(n=800, seed=0)
        spec = DatasetSpec(name="mixed_demo", **MIXED_SPEC_KW)
    else:
        if not (a.label and a.sensitive):
            ap.error("--csv needs --label and --sensitive")
        df = pd.read_csv(a.csv)
        spec = DatasetSpec(name=os.path.splitext(os.path.basename(a.csv))[0], label=a.label, sensitive=a.sensitive)

    binary = df[spec.label].dropna().nunique() == 2
    cfg = variant_config("copula", "both", seed=11).with_overrides(
        model={"copula_factors": a.factors or None},
        generation={"label_repair": "proxy" if binary else "none"},  # the proxy repair needs a binary label
    )
    run_experiment(df, spec, cfg, out_dir=a.out, name="Copula backend", n_synthetic=a.n, sample_seed=1)


if __name__ == "__main__":
    main()
