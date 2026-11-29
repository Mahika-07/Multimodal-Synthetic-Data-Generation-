"""Uncertainty estimates.

* :func:`bootstrap_prediction_cis` -- percentile bootstrap over the HELD-OUT rows for metrics computed from fixed
  predictions (accuracy, macro-F1, fairness gaps).  It captures test-set sampling noise only; it does NOT capture
  variation from retraining the generator or the classifier (use cross-validation / repeated seeds for that).
* :func:`fold_summary` -- mean, sample std, valid-fold count and a t-based interval across CV folds.  Folds share
  training data, so the fold values are positively correlated and the t-interval is optimistic (too narrow); it
  is reported as a descriptive interval, not as an exact confidence interval.
"""

from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from .fairness import group_stats


def _pct(vals, level):
    vals = [v for v in vals if v is not None and np.isfinite(v)]
    if len(vals) < 10:
        return None
    a = (1 - level) / 2
    return [float(np.percentile(vals, 100 * a)), float(np.percentile(vals, 100 * (1 - a)))]


def bootstrap_prediction_cis(
    y_true,
    y_pred,
    groups,
    pos_idx,
    min_count: int,
    n_boot: int = 200,
    seed: int = 0,
    level: float = 0.95,
    target_type: str = "classification",
) -> dict:
    """Bootstrap CIs (resampling held-out rows) for metrics derived from one set of predictions."""
    if y_pred is None or n_boot <= 0:
        return {}
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    groups = None if groups is None else np.asarray(groups).astype(str)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    acc, f1, dpar, eo, eod, rmse, mae = [], [], [], [], [], [], []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if target_type == "classification":
            acc.append(accuracy_score(y_true[i], y_pred[i]))
            f1.append(f1_score(y_true[i], y_pred[i], average="macro", zero_division=0))
            if groups is not None and pos_idx is not None:
                g = group_stats(y_true[i], y_pred[i], groups[i], pos_idx, min_count)
                dpar.append(g["demographic_parity_diff"])
                eo.append(g["equal_opportunity_diff"])
                eod.append(g["equalized_odds_diff"])
        else:
            e = y_true[i] - y_pred[i]
            rmse.append(float(np.sqrt(np.mean(e**2))))
            mae.append(float(np.mean(np.abs(e))))
    out = {
        "method": f"percentile bootstrap over {n} held-out rows, {n_boot} resamples, level {level}",
        "captures": "test-set sampling noise only (generator and classifier are not retrained)",
    }
    if target_type == "classification":
        out.update(
            accuracy=_pct(acc, level),
            f1_macro=_pct(f1, level),
            demographic_parity_diff=_pct(dpar, level),
            equal_opportunity_diff=_pct(eo, level),
            equalized_odds_diff=_pct(eod, level),
        )
    else:
        out.update(rmse_standardized=_pct(rmse, level), mae_standardized=_pct(mae, level))
    return out


def _t_quantile(level: float, df: int) -> float:
    try:
        from scipy.stats import t

        return float(t.ppf(0.5 + level / 2, df))
    except Exception:  # pragma: no cover
        return 1.96


def fold_summary(values: list, level: float = 0.95) -> dict:
    """Aggregate per-fold values. ``None``/NaN folds are counted as invalid, never as 0."""
    vals = [
        float(v)
        for v in values
        if v is not None and isinstance(v, (int, float, np.floating, np.integer)) and math.isfinite(float(v))
    ]
    n = len(vals)
    out = {
        "values": [
            None
            if (v is None or not isinstance(v, (int, float, np.floating, np.integer)) or not math.isfinite(float(v)))
            else float(v)
            for v in values
        ],
        "n_valid": n,
        "n_folds": len(values),
        "mean": None,
        "std": None,
        "min": None,
        "max": None,
        "ci": None,
    }
    if n == 0:
        return out
    out.update(mean=float(np.mean(vals)), min=float(np.min(vals)), max=float(np.max(vals)))
    if n >= 2:
        sd = float(np.std(vals, ddof=1))
        h = _t_quantile(level, n - 1) * sd / math.sqrt(n)
        out.update(std=sd, ci=[out["mean"] - h, out["mean"] + h])
    return out


def describe_fold_ci(level: float) -> str:
    """One-line description of the cross-validation interval method."""
    return (
        f"{int(level * 100)}% t-interval mean +- t(n_valid-1) * sd / sqrt(n_valid) over valid folds. Folds overlap "
        "in training data, so fold values are correlated and this interval is optimistic (too narrow)."
    )
