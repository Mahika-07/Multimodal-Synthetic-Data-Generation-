"""Acceptance thresholds: user constraints that are *actually evaluated*.

Three states, never anything else:

* ``PASS``          the metric was computed, is finite, and satisfies the bound,
* ``FAIL``          the metric was computed and violates the bound,
* ``NOT_EVALUATED`` the metric is unavailable / undefined / not applicable (reason given).  A missing metric
                    can never pass.

Constraint names are ``max_<metric>`` / ``min_<metric>`` (see :data:`THRESHOLD_METRICS`).  Unknown names raise
``ConfigError`` instead of being ignored, so a typo cannot silently disable a check.
"""

from __future__ import annotations

import difflib
import math

from ..exceptions import ConfigError

PASS, FAIL, NOT_EVALUATED = "PASS", "FAIL", "NOT_EVALUATED"

# constraint name -> (headline metric key, "max" | "min", applicability)
#   applicability: None | "classification" | "regression"
THRESHOLD_METRICS: dict = {
    # fidelity
    "max_mean_ks": ("mean_ks", "max", None),
    "max_max_ks": ("max_ks", "max", None),
    "max_mean_tvd": ("mean_tvd", "max", None),
    "max_correlation_difference": ("correlation_difference", "max", None),
    "max_cramers_v_difference": ("cramers_v_difference", "max", None),
    "max_missingness_pattern_tvd": ("missingness_pattern_tvd", "max", None),
    "min_sensitive_consistency": ("sensitive_consistency", "min", None),
    "min_valid_row_fraction": ("valid_row_fraction", "min", None),
    "max_synthetic_duplicate_rate": ("synthetic_duplicate_rate", "max", None),
    "max_exact_row_match_rate": ("exact_row_match_rate", "max", None),
    # utility
    "min_tstr_score": ("tstr_score", "min", "classification"),  # accuracy
    "min_tstr_accuracy": ("tstr_score", "min", "classification"),
    "min_tstr_f1_macro": ("tstr_f1_macro", "min", "classification"),
    "min_tstr_roc_auc": ("tstr_roc_auc", "min", "classification"),
    "max_tstr_drop": ("tstr_drop", "max", "classification"),  # TRTR accuracy - TSTR accuracy
    "max_tstr_rmse": ("tstr_rmse", "max", "regression"),
    "max_tstr_mae": ("tstr_mae", "max", "regression"),
    "min_tstr_r2": ("tstr_r2", "min", "regression"),
    # fairness
    "max_demographic_parity_diff": ("demographic_parity_diff", "max", "classification"),
    "max_equal_opportunity_diff": ("equal_opportunity_diff", "max", "classification"),
    "max_equalized_odds_diff": ("equalized_odds_diff", "max", "classification"),
    "max_group_mean_gap": ("group_mean_gap", "max", "regression"),
    "max_prediction_mean_gap": ("prediction_mean_gap", "max", "regression"),
    "max_group_mae_gap": ("group_mae_gap", "max", "regression"),
    "max_average_odds_diff": ("average_odds_diff", "max", "classification"),
    "min_disparate_impact_ratio": ("disparate_impact_ratio", "min", "classification"),
    "min_equalized_odds_ratio": ("equalized_odds_ratio", "min", "classification"),
    "max_ftu": ("ftu", "max", "classification"),
    "max_label_parity_diff": ("label_parity_diff", "max", "classification"),
    "min_sensitive_ber": ("sensitive_ber", "min", None),
    "max_mia_auc_group_gap": ("mia_auc_group_gap", "max", None),
    # privacy
    "max_mia_advantage": ("mia_advantage", "max", None),
    "max_mia_auc": ("mia_auc", "max", None),
    "max_mia_auc_deviation": ("mia_auc_deviation", "max", None),  # |AUC - 0.5|
    "max_aia_member_gap": ("aia_member_gap", "max", None),
    "min_dcr_ratio": ("dcr_ratio_vs_holdout", "min", None),
}


def validate_thresholds(thresholds: dict) -> None:
    """Raise :class:`ConfigError` for unknown threshold names or non-finite / non-numeric values."""
    if not isinstance(thresholds, dict):
        raise ConfigError("thresholds must be a dict like {'max_mean_ks': 0.25}")
    for name, thr in thresholds.items():
        if name not in THRESHOLD_METRICS:
            close = difflib.get_close_matches(name, THRESHOLD_METRICS, n=3)
            raise ConfigError(
                f"unknown threshold {name!r}"
                + (f"; did you mean {close}?" if close else "")
                + f" Valid names: {sorted(THRESHOLD_METRICS)}"
            )
        if isinstance(thr, bool) or not isinstance(thr, (int, float)) or not math.isfinite(float(thr)):
            raise ConfigError(f"threshold {name!r} must be a finite number, got {thr!r}")


def _finite(v) -> bool:
    try:
        return v is not None and math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def check_thresholds(
    metrics: dict, thresholds: dict | None, target_type: str | None = None, unavailable: dict | None = None
) -> list:
    """Evaluate every threshold against flat headline ``metrics``.

    ``unavailable`` optionally maps metric key -> human-readable reason (used for NOT_EVALUATED rows).
    """
    if not thresholds:
        return []
    validate_thresholds(thresholds)
    unavailable = unavailable or {}
    rows = []
    for name, thr in thresholds.items():
        key, op, applies = THRESHOLD_METRICS[name]
        row = {
            "constraint": name,
            "metric": key,
            "op": op,
            "threshold": float(thr),
            "value": None,
            "margin": None,
            "status": NOT_EVALUATED,
            "reason": None,
        }
        if applies is not None and target_type is not None and applies != target_type:
            row["reason"] = (
                f"not applicable: {key} is defined for {applies} targets, this dataset has a {target_type} target"
            )
        else:
            v = metrics.get(key)
            if not _finite(v):
                row["reason"] = unavailable.get(key) or f"metric {key!r} is unavailable for this run"
            else:
                v = float(v)
                margin = (thr - v) if op == "max" else (v - thr)
                row.update(value=v, margin=float(margin), status=PASS if margin >= 0 else FAIL)
        rows.append(row)
    return rows


def overall_status(rows: list) -> str:
    """FAIL if any constraint fails; PASS only if there is at least one constraint and all pass; else NOT_EVALUATED."""
    if not rows:
        return NOT_EVALUATED
    sts = [r["status"] for r in rows]
    if FAIL in sts:
        return FAIL
    return PASS if all(s == PASS for s in sts) else NOT_EVALUATED


def check_thresholds_cv(
    aggregate: dict,
    thresholds: dict | None,
    n_folds: int,
    target_type: str | None = None,
    min_valid_fraction: float = 1.0,
    unavailable: dict | None = None,
) -> list:
    """Cross-validation version: judged on the fold mean of each metric.

    ``aggregate[key]`` must hold ``{"mean", "n_valid", "values": [per-fold or None]}``.  A metric that is valid
    in fewer than ``min_valid_fraction`` of the folds is NOT_EVALUATED (its partial mean is still shown).  The row
    also records in how many folds the bound held, so a mean that passes while several folds fail is visible.
    """
    if not thresholds:
        return []
    validate_thresholds(thresholds)
    unavailable = unavailable or {}
    rows = []
    for name, thr in thresholds.items():
        key, op, applies = THRESHOLD_METRICS[name]
        agg = aggregate.get(key) or {}
        vals = [v for v in agg.get("values", []) if _finite(v)]
        row = {
            "constraint": name,
            "metric": key,
            "op": op,
            "threshold": float(thr),
            "value": agg.get("mean"),
            "n_valid_folds": len(vals),
            "n_folds": n_folds,
            "margin": None,
            "status": NOT_EVALUATED,
            "reason": None,
            "folds_satisfying": None,
        }
        if applies is not None and target_type is not None and applies != target_type:
            row["reason"] = (
                f"not applicable: {key} is defined for {applies} targets, this dataset has a {target_type} target"
            )
        elif not vals:
            row["reason"] = unavailable.get(key) or f"metric {key!r} was undefined in every fold"
        elif len(vals) / n_folds < min_valid_fraction:
            row["reason"] = (
                f"metric {key!r} valid in only {len(vals)}/{n_folds} folds "
                f"(< required fraction {min_valid_fraction:g}); partial mean not judged"
            )
        else:
            mean = float(sum(vals) / len(vals))
            margin = (thr - mean) if op == "max" else (mean - thr)
            row["value"], row["margin"] = mean, float(margin)
            row["status"] = PASS if margin >= 0 else FAIL
            row["folds_satisfying"] = int(sum((v <= thr) if op == "max" else (v >= thr) for v in vals))
        rows.append(row)
    return rows
