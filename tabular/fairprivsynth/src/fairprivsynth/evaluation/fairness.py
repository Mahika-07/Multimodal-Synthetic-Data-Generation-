"""Fairness metrics.

Two different questions are measured and kept separate:
  1. data-level: do synthetic labels differ across sensitive groups? (original implementation's demographic-parity diff)
  2. model-level: does a classifier trained on synthetic data, evaluated on REAL held-out data, treat groups
     differently? (demographic parity, equal opportunity, equalized odds, per-group rates)
Gaps are max-min over groups with at least ``min_group_count`` rows; smaller groups are listed but excluded.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score


def _rate(mask_num, mask_den):
    d = int(mask_den.sum())
    return float(mask_num[mask_den].mean()) if d > 0 else float("nan")


def _unavailable(reason: str) -> dict:
    return {"status": "unavailable", "reason": reason}


def group_stats(y_true, y_pred, groups, pos_idx, min_count: int = 15) -> dict:
    """Per-group selection rate / TPR / FPR / accuracy and the three gap metrics.

    Gaps are max - min over groups with at least ``min_count`` rows.  When a gap is undefined (fewer than two
    eligible groups, or a group without positives/negatives for TPR/FPR) the value is ``None`` and
    ``metric_status[<gap>]`` says why -- an undefined metric is never reported as 0.
    """
    y_true, y_pred, groups = np.asarray(y_true), np.asarray(y_pred), np.asarray(groups).astype(str)
    yt, yp = (y_true == pos_idx), (y_pred == pos_idx)
    per, eligible, excluded = {}, [], []
    for g in sorted(str(x) for x in np.unique(groups)):
        m = groups == g
        per[g] = {
            "n": int(m.sum()),
            "n_positive": int(yt[m].sum()),
            "selection_rate": float(yp[m].mean()),
            "tpr": _rate(yp[m], yt[m]),
            "fpr": _rate(yp[m], ~yt[m]),
            "accuracy": float((y_true[m] == y_pred[m]).mean()),
        }
        (eligible if m.sum() >= min_count else excluded).append(g)
    keys = ("demographic_parity_diff", "equal_opportunity_diff", "equalized_odds_diff", "disparate_impact_ratio")
    out: dict = {
        "per_group": per,
        "excluded_groups": excluded,
        "eligible_groups": eligible,
        "min_group_count": min_count,
        "group_sizes": {g: per[g]["n"] for g in per},
        **{k: None for k in keys},
        "metric_status": {},
    }
    if len(eligible) < 2:
        why = f"fewer than 2 groups with >= {min_count} rows (eligible: {eligible}, excluded: {excluded})"
        out["note"] = why
        out["metric_status"] = {k: _unavailable(why) for k in keys}
        return out

    def gap(key):
        v = [per[g][key] for g in eligible if not np.isnan(per[g][key])]
        return float(max(v) - min(v)) if len(v) >= 2 else None

    sel = [per[g]["selection_rate"] for g in eligible]
    out["demographic_parity_diff"] = float(max(sel) - min(sel))
    out["metric_status"]["demographic_parity_diff"] = {"status": "available", "reason": None}
    if max(sel) > 0:
        out["disparate_impact_ratio"] = float(min(sel) / max(sel))
        out["metric_status"]["disparate_impact_ratio"] = {"status": "available", "reason": None}
    else:
        out["metric_status"]["disparate_impact_ratio"] = _unavailable("no group received a positive prediction")
    tg, fg = gap("tpr"), gap("fpr")

    def ratio(key):
        v = [per[g][key] for g in eligible if not np.isnan(per[g][key])]
        return float(min(v) / max(v)) if (len(v) >= 2 and max(v) > 0) else None

    tr, fr = ratio("tpr"), ratio("fpr")
    out["equalized_odds_ratio"] = (
        min(x for x in (tr, fr) if x is not None) if (tr is not None or fr is not None) else None
    )
    out["equal_opportunity_diff"] = tg
    out["metric_status"]["equal_opportunity_diff"] = (
        {"status": "available", "reason": None}
        if tg is not None
        else _unavailable("TPR undefined: fewer than 2 eligible groups contain real positives")
    )
    if tg is not None or fg is not None:
        out["equalized_odds_diff"] = max(v for v in (tg, fg) if v is not None)
        out["metric_status"]["equalized_odds_diff"] = (
            {"status": "available", "reason": None}
            if (tg is not None and fg is not None)
            else {
                "status": "available",
                "reason": "partial: only the " + ("TPR" if tg is not None else "FPR") + " gap was defined",
            }
        )
    else:
        out["metric_status"]["equalized_odds_diff"] = _unavailable("neither TPR nor FPR gaps are defined")
    return out


def data_level_fairness(df, spec, target_type: str, positive=None, min_count: int = 15) -> dict:
    """Fairness of the labels in a table itself (no classifier): label-rate or group-mean gaps."""
    g = df[spec.sensitive].astype(str)
    sizes = g.value_counts()
    ok = [k for k, n in sizes.items() if n >= min_count]
    out = {"group_sizes": sizes.to_dict()}
    if len(ok) < 2:
        out["note"] = f"fewer than 2 groups with >= {min_count} rows"
        out["status"] = "unavailable"
        return out
    if target_type == "classification":
        rates = (df[spec.label].astype(str) == str(positive)).groupby(g).mean()[ok]
        out["positive_rate_by_group"] = rates.to_dict()
        out["demographic_parity_diff"] = float(rates.max() - rates.min())
    else:
        y = pd.to_numeric(df[spec.label], errors="coerce")
        means = y.groupby(g).mean()[ok]
        out["group_means"] = means.to_dict()
        out["group_mean_gap_normalized"] = float((means.max() - means.min()) / (y.std() or 1.0))
    return out


def _probe_accuracy(z, s):
    if len(np.unique(s)) < 2 or len(z) < 10:
        return None
    try:
        cv = max(2, min(5, int(np.unique(s, return_counts=True)[1].min())))
        return float(cross_val_score(LogisticRegression(max_iter=1000), z, s, cv=cv).mean())
    except Exception:
        return None


def latent_leakage(z, s, key: str = "probe_accuracy") -> dict:
    """How well a linear probe recovers the sensitive attribute from a latent code (CV accuracy vs majority)."""
    acc = _probe_accuracy(z, s)
    if acc is None:
        return {"error": "not enough data/groups for a leakage probe"}
    base = float(pd.Series(s).value_counts(normalize=True).max())
    return {key: acc, "majority_class_baseline": base, "leakage_above_baseline": acc - base}


def resolve_reference_group(df, spec, target_type: str, positive, privileged=None, min_count: int = 1):
    """Reference ('privileged') group for signed metrics. Explicit ``privileged`` wins; otherwise the group with the
    highest real-data rate of the positive label (classification) or highest mean target (regression), among groups
    with >= ``min_count`` rows. Returns ``(group, how_chosen)``."""
    g = df[spec.sensitive].astype(str)
    if privileged is not None:
        return str(privileged), "EvaluationConfig.privileged_group"
    ok = [k for k, n in g.value_counts().items() if n >= min_count]
    if not ok:
        return None, "no group large enough"
    if target_type == "classification":
        rate = (df[spec.label].astype(str) == str(positive)).groupby(g).mean()
    else:
        rate = pd.to_numeric(df[spec.label], errors="coerce").groupby(g).mean()
    return str(
        rate[ok].idxmax()
    ), "group with the highest real positive rate (set EvaluationConfig.privileged_group to fix it)"


def signed_metrics(per_group: dict, reference: str, eligible: list) -> dict:
    """AIF360-style signed differences, each non-reference group minus the reference group:
    statistical parity difference (SPD), equal opportunity difference (TPR), average odds difference
    (mean of FPR and TPR differences) and disparate impact ratio. 0 (ratio 1) = parity. ``worst_*`` = largest |value|."""
    if reference is None or reference not in per_group or reference not in eligible:
        return {"status": "unavailable", "reason": f"reference group {reference!r} missing or below the size threshold"}
    r = per_group[reference]
    out = {"reference_group": reference, "by_group": {}}
    for g in eligible:
        if g == reference:
            continue
        u = per_group[g]
        d = lambda k: None if (np.isnan(u[k]) or np.isnan(r[k])) else float(u[k] - r[k])
        tpr, fpr = d("tpr"), d("fpr")
        out["by_group"][g] = {
            "statistical_parity_diff": float(u["selection_rate"] - r["selection_rate"]),
            "equal_opportunity_diff": tpr,
            "average_odds_diff": None if (tpr is None or fpr is None) else 0.5 * (tpr + fpr),
            "disparate_impact": float(u["selection_rate"] / r["selection_rate"]) if r["selection_rate"] > 0 else None,
        }
    for k in ("statistical_parity_diff", "equal_opportunity_diff", "average_odds_diff"):
        v = [x[k] for x in out["by_group"].values() if x[k] is not None]
        out[f"worst_{k}"] = max(v, key=abs) if v else None
    di = [x["disparate_impact"] for x in out["by_group"].values() if x["disparate_impact"] is not None]
    out["worst_disparate_impact"] = min(di, key=lambda v: min(v, 1 / v) if v > 0 else 0) if di else None
    return out


def label_parity(df, spec, positive, reference, min_count: int) -> dict:
    """Data-level (no classifier) signed SPD of the LABELS: P(y=pos | g) - P(y=pos | reference), and |max-min|.
    This is the 'discrimination score' style metric of TabFairGAN-type papers (they use reference minus group)."""
    g = df[spec.sensitive].astype(str)
    ok = [k for k, n in g.value_counts().items() if n >= min_count]
    rate = (df[spec.label].astype(str) == str(positive)).groupby(g).mean()
    out = {"positive_rate_by_group": {k: float(rate[k]) for k in ok}, "reference_group": reference}
    if len(ok) < 2 or reference not in ok:
        out["status"] = "unavailable"
        return out
    out["spd_by_group"] = {k: float(rate[k] - rate[reference]) for k in ok if k != reference}
    out["abs_gap"] = float(rate[ok].max() - rate[ok].min())
    return out


def sensitive_predictability(df, prep, seed: int = 0, n_splits: int = 3) -> dict:
    """Task-agnostic independence check (FLIP-style): balanced error rate (BER) of a classifier predicting the
    sensitive attribute from ALL other columns (features + label), estimated by stratified CV within ``df``.
    BER = 1 - balanced accuracy; 1 - 1/k (0.5 for two groups) = the sensitive attribute is unpredictable."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    s = prep.transform_sensitive(df)
    vals, counts = np.unique(s, return_counts=True)
    if len(vals) < 2 or counts.min() < n_splits:
        return {"ber": None, "reason": "fewer than 2 groups or a group smaller than the CV folds"}
    X = prep.transform_features(df)
    if prep.target_type == "classification":
        X = np.hstack([X, np.eye(prep.y_output_dim, dtype=np.float32)[prep.transform_target(df)]])
    else:
        X = np.hstack([X, prep.transform_target(df).reshape(-1, 1)])
    pred = cross_val_predict(
        RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=1),
        X,
        s,
        cv=StratifiedKFold(n_splits, shuffle=True, random_state=seed),
    )
    return {
        "ber": float(1 - balanced_accuracy_score(s, pred)),
        "chance_ber": float(1 - 1 / len(vals)),
        "n": int(len(s)),
        "model": "random forest, stratified 3-fold CV within this table",
    }


def regression_group_stats(y_true, y_pred, groups, min_count: int) -> dict:
    """Model-level fairness for a regression target: per-group mean prediction / MAE and their normalised gaps
    (divided by the std of the real held-out target). Groups below ``min_count`` rows are excluded; with fewer than
    two eligible groups the gaps are None."""
    y_true, y_pred, groups = np.asarray(y_true, float), np.asarray(y_pred, float), np.asarray(groups)
    scale = float(np.std(y_true)) or 1.0
    per = {}
    for g in np.unique(groups):
        m = groups == g
        per[str(g)] = {
            "n": int(m.sum()),
            "mean_prediction": float(y_pred[m].mean()),
            "mean_target": float(y_true[m].mean()),
            "mae": float(np.abs(y_true[m] - y_pred[m]).mean()),
        }
    ok = [g for g, v in per.items() if v["n"] >= min_count]
    out = {
        "per_group": per,
        "eligible_groups": ok,
        "scale": "standardised target; gaps divided by std(real held-out target)",
    }
    if len(ok) < 2:
        out.update(
            prediction_mean_gap=None,
            group_mae_gap=None,
            reason=f"fewer than 2 groups with >= {min_count} held-out rows",
        )
        return out
    mp = [per[g]["mean_prediction"] for g in ok]
    ma = [per[g]["mae"] for g in ok]
    out.update(prediction_mean_gap=float((max(mp) - min(mp)) / scale), group_mae_gap=float((max(ma) - min(ma)) / scale))
    return out


GAP_KEYS = ("demographic_parity_diff", "equal_opportunity_diff", "equalized_odds_diff")
CHANGE_TOL = 0.005  # |synthetic - original| below this is reported as "unchanged"


def compare_gaps(original: dict, synthetic: dict) -> dict:
    """Original (TRTR) vs synthetic (TSTR) gap for each fairness metric, with an explicit direction statement.
    ``None`` on either side -> ``status='unavailable'`` (never treated as 0)."""
    out = {}
    for k in GAP_KEYS:
        o, s_ = (original or {}).get(k), (synthetic or {}).get(k)
        if o is None or s_ is None:
            out[k] = {
                "original": o,
                "synthetic": s_,
                "difference": None,
                "change": "unavailable",
                "status": "unavailable",
            }
            continue
        d = float(s_ - o)
        change = "unchanged" if abs(d) < CHANGE_TOL else ("increased" if d > 0 else "decreased")
        out[k] = {
            "original": float(o),
            "synthetic": float(s_),
            "difference": d,
            "change": change,
            "status": "available",
            "statement": f"{k}: synthetic gap {s_:.3f} vs original {o:.3f} -> {change}",
        }
    return out


def fairness_report(
    prep,
    spec,
    preds: dict,
    test_df,
    synth_df,
    primary: str,
    pos_idx,
    positive,
    min_count: int,
    artifacts=None,
    s_train=None,
    reference=None,
    reference_how=None,
    seed: int = 0,
) -> dict:
    """Assemble the fairness section of an :class:`EvaluationReport` (model-level and data-level)."""
    if spec.sensitive_is_dummy:
        return {"status": "not_applicable", "reason": "no sensitive attribute was declared in DatasetSpec"}
    if spec.label_is_dummy:
        return {"status": "not_applicable", "reason": "fairness metrics need a target; none was declared"}
    out: dict = {
        "positive_label": None if positive is None else str(positive),
        "synthetic_data_level": data_level_fairness(synth_df, spec, prep.target_type, positive, min_count),
        "real_test_data_level": data_level_fairness(test_df, spec, prep.target_type, positive, min_count),
        "notes": [
            "gaps are max-min across groups with >= min_group_count rows",
            "measurements on one split/seed -- see robustness for variability",
        ],
    }
    s_test = test_df[spec.sensitive].astype(str).to_numpy()
    if prep.target_type == "classification":
        out["classifier_level"] = {}
        for name, p in preds.items():
            if p["tstr"] is None:
                continue
            entry = {"tstr": group_stats(p["y_true"], p["tstr"], s_test, pos_idx, min_count)}
            if p.get("trtr") is not None:
                entry["trtr_reference"] = group_stats(p["y_true"], p["trtr"], s_test, pos_idx, min_count)
            out["classifier_level"][name] = entry
        prim = (out["classifier_level"].get(primary) or {}).get("tstr")
        if prim:
            out["headline"] = {
                k: prim.get(k)
                for k in (
                    "demographic_parity_diff",
                    "equal_opportunity_diff",
                    "equalized_odds_diff",
                    "disparate_impact_ratio",
                    "equalized_odds_ratio",
                )
            }
            out["subgroups"] = prim["per_group"]
            out["comparison"] = compare_gaps((out["classifier_level"][primary].get("trtr_reference") or {}), prim)
            out["metric_status"] = prim.get("metric_status", {})
            out["signed"] = {
                "reference_group": reference,
                "reference_chosen_by": reference_how,
                "tstr": signed_metrics(prim["per_group"], reference, prim.get("eligible_groups", [])),
                "trtr_reference": signed_metrics(
                    out["classifier_level"][primary]["trtr_reference"]["per_group"],
                    reference,
                    out["classifier_level"][primary]["trtr_reference"].get("eligible_groups", []),
                )
                if "trtr_reference" in out["classifier_level"][primary]
                else None,
                "convention": "group minus reference (AIF360); 0 = parity; negative = group disadvantaged "
                "when the positive label is favourable",
            }
            out["notes"].append(
                "a smaller synthetic gap is not by itself an improvement: read it together with the "
                "utility (TSTR vs TRTR) and fidelity sections"
            )
        # robustness across classifiers
        for k in ("demographic_parity_diff", "equal_opportunity_diff", "equalized_odds_diff"):
            v = [c["tstr"][k] for c in out["classifier_level"].values() if c["tstr"].get(k) is not None]
            if v:
                out.setdefault("across_classifiers", {})[k] = {
                    "mean": float(np.mean(v)),
                    "std": float(np.std(v)),
                    "min": float(np.min(v)),
                    "max": float(np.max(v)),
                }
        out["label_parity"] = {
            "synthetic": label_parity(synth_df, spec, positive, reference, min_count),
            "real_holdout": label_parity(test_df, spec, positive, reference, min_count),
        }
    else:
        out["regressor_level"] = {}
        for name, p in preds.items():
            if p["tstr"] is None:
                continue
            entry = {"tstr": regression_group_stats(p["y_true"], p["tstr"], s_test, min_count)}
            if p.get("trtr") is not None:
                entry["trtr_reference"] = regression_group_stats(p["y_true"], p["trtr"], s_test, min_count)
            out["regressor_level"][name] = entry
        prim = (out["regressor_level"].get(primary) or {}).get("tstr") or {}
        out["headline"] = {
            "group_mean_gap_normalized": out["synthetic_data_level"].get("group_mean_gap_normalized"),
            "prediction_mean_gap": prim.get("prediction_mean_gap"),
            "group_mae_gap": prim.get("group_mae_gap"),
        }
        out["notes"].append(
            "regression target: classification gaps (demographic parity / equalized odds) are not defined; reported are the "
            "data-level group-mean gap and the model-level prediction-mean and MAE gaps"
        )
    out["sensitive_predictability"] = {
        "synthetic": sensitive_predictability(synth_df, prep, seed),
        "real_holdout": sensitive_predictability(test_df, prep, seed),
    }
    if artifacts is not None and s_train is not None:
        out["latent_leakage_baseline"] = latent_leakage(artifacts["z_raw"], s_train)
    return out
