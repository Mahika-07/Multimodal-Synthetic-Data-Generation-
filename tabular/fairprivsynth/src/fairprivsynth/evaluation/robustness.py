"""Robustness: variability across random seeds (full refit), classifiers and sensitive subgroups.
Classifier and subgroup robustness are part of every report; this module adds the seed dimension."""

from __future__ import annotations

import pandas as pd


def summarize_runs(rows: list) -> pd.DataFrame:
    """Mean, std, min, max and count of each numeric column of a list of metric dicts."""
    df = pd.DataFrame(rows).apply(pd.to_numeric, errors="coerce")
    out = pd.DataFrame(
        {
            "mean": df.mean(),
            "std": df.std(ddof=1) if len(df) > 1 else 0.0,
            "min": df.min(),
            "max": df.max(),
            "n": df.count(),
        }
    )
    return out.dropna(subset=["mean"])


def seed_robustness(split, spec, cfg, seeds, n_samples=None) -> dict:
    """Refit the whole pipeline for each seed on the SAME split and evaluate on the test part."""
    from ..synthesizer import TabularSynthesizer

    rows, reports = [], []
    for sd in seeds:
        c = cfg.with_overrides(seed=int(sd))
        syn = TabularSynthesizer(spec, c).fit(split.train, val_df=split.val)
        rep = syn.evaluate(holdout=split.test, n_samples=n_samples, seed=int(sd))
        rows.append(rep.headline())
        reports.append(rep)
    return {"seeds": list(seeds), "summary": summarize_runs(rows), "reports": reports}
