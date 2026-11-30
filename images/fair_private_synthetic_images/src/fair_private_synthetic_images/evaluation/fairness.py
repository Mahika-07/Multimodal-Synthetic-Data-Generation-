"""Fairness evaluation (fairness notebook): group metrics, bootstrap CIs, pluggable attribute auditing, realised vs intended composition,
quality-filter rejection rates per group, representation leakage.

Conventions (checked by the tests): target y = 1 is the POSITIVE class; sensitive s in {0, 1}; a prediction of 1 means "positive".
  TPR = TP/(TP+FN), FPR = FP/(FP+TN) within a group. A rate whose denominator is 0 is UNDEFINED = NaN (never 0); gaps and the EO gap
  built from an undefined rate are NaN as well.  EO_gap = max(TPR_gap, FPR_gap).  DP_gap = |P(yhat=1 | s=0) - P(yhat=1 | s=1)|.
  A constant classifier has EO_gap = 0, so read EO together with balanced accuracy.
Metrics take plain arrays (labels, predictions or scores, sensitive attribute), so any classifier from any framework can be evaluated.
"""
from __future__ import annotations

import warnings
from typing import Callable, Dict, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score


def _rate(num, den):
    return num / den if den > 0 else np.nan


def _check_binary(**arrays):
    for k, a in arrays.items():
        bad = set(np.unique(a).tolist()) - {0, 1}
        if bad:
            raise ValueError(f"{k} must contain only 0/1 with 1 = positive class; found {sorted(bad)}")


def group_rates(y_true, y_pred, s) -> dict:
    rates = {}
    for g in (0, 1):
        m = s == g
        yt, yp = y_true[m], y_pred[m]
        tp, fn = int(((yt == 1) & (yp == 1)).sum()), int(((yt == 1) & (yp == 0)).sum())
        fp, tn = int(((yt == 0) & (yp == 1)).sum()), int(((yt == 0) & (yp == 0)).sum())
        rates[g] = {"TP": tp, "FN": fn, "FP": fp, "TN": tn, "n": int(m.sum()), "TPR": _rate(tp, tp + fn), "FPR": _rate(fp, fp + tn),
                    "pos_rate": _rate(tp + fp, int(m.sum()))}
    return rates


def fairness_metrics(y_true, y_pred, s, y_score=None, group_names: Sequence[str] = ("S=0", "S=1")) -> dict:
    """Utility (accuracy, balanced accuracy, F1, AUROC) + per-group TPR/FPR, TPR/FPR/EO/DP gaps and per-group confusion counts."""
    y_true, y_pred, s = (np.asarray(a).astype(int) for a in (y_true, y_pred, s))
    _check_binary(y_true=y_true, y_pred=y_pred, s=s)
    r = group_rates(y_true, y_pred, s)
    tpr_gap, fpr_gap = abs(r[0]["TPR"] - r[1]["TPR"]), abs(r[0]["FPR"] - r[1]["FPR"])
    two_classes = len(np.unique(y_true)) == 2
    try:
        auroc = roc_auc_score(y_true, y_score) if (y_score is not None and two_classes) else np.nan
    except ValueError:
        auroc = np.nan
    out = {"accuracy": accuracy_score(y_true, y_pred), "bal_acc": balanced_accuracy_score(y_true, y_pred) if two_classes else np.nan,
           "F1": f1_score(y_true, y_pred, zero_division=0), "AUROC": auroc}
    for g in (0, 1):
        out[f"TPR {group_names[g]}"] = r[g]["TPR"]
    for g in (0, 1):
        out[f"FPR {group_names[g]}"] = r[g]["FPR"]
    undefined = np.isnan(tpr_gap) or np.isnan(fpr_gap)
    out.update({"TPR_gap": tpr_gap, "FPR_gap": fpr_gap, "EO_gap": np.nan if undefined else max(tpr_gap, fpr_gap),
                "DP_gap": abs(r[0]["pos_rate"] - r[1]["pos_rate"]),
                "TPR_diff_10": r[1]["TPR"] - r[0]["TPR"], "FPR_diff_10": r[1]["FPR"] - r[0]["FPR"]})  # signed: group 1 - group 0
    for g in (0, 1):
        out.update({f"n {group_names[g]}": r[g]["n"], f"n_pos {group_names[g]}": r[g]["TP"] + r[g]["FN"], f"n_neg {group_names[g]}": r[g]["FP"] + r[g]["TN"],
                    f"TP {group_names[g]}": r[g]["TP"], f"FN {group_names[g]}": r[g]["FN"], f"FP {group_names[g]}": r[g]["FP"], f"TN {group_names[g]}": r[g]["TN"]})
    return out


def evaluate_predictions(y_true, predictions, sensitive, threshold: float = 0.5, group_names: Sequence[str] = ("S=0", "S=1")) -> dict:
    """Generic entry point: ``predictions`` are either scores/probabilities in [0, 1] (thresholded at ``threshold``) or hard 0/1 labels."""
    p = np.asarray(predictions, dtype=float)
    hard = set(np.unique(p).tolist()) <= {0.0, 1.0}
    pred = p.astype(int) if hard else (p > threshold).astype(int)
    return fairness_metrics(y_true, pred, sensitive, None if hard else p, group_names)


def demographic_parity_gap(y_pred, s) -> float:
    return fairness_metrics(np.zeros(len(y_pred), int), y_pred, s)["DP_gap"]


def equalized_odds_gap(y_true, y_pred, s) -> float:
    return fairness_metrics(y_true, y_pred, s)["EO_gap"]


def confusion_by_group(y_true, y_pred, s, group_names: Sequence[str] = ("S=0", "S=1")) -> pd.DataFrame:
    y_true, y_pred, s = (np.asarray(a).astype(int) for a in (y_true, y_pred, s))
    _check_binary(y_true=y_true, y_pred=y_pred, s=s)
    rows = {}
    for name, m in ((group_names[0], s == 0), (group_names[1], s == 1), ("All", np.ones(len(s), bool))):
        r = group_rates(y_true[m], y_pred[m], np.zeros(int(m.sum()), int))[0]
        rows[name] = {"n": r["n"], "n_pos": r["TP"] + r["FN"], "n_neg": r["FP"] + r["TN"], "TN": r["TN"], "FP": r["FP"], "FN": r["FN"], "TP": r["TP"],
                      "TPR": r["TPR"], "FPR": r["FPR"], "pos_rate": r["pos_rate"]}
    return pd.DataFrame(rows).T


# ------------------------------------------------------------------------------------------------ bootstrap
def _seed_metrics(P, y, s, cols):
    each = {c: [] for c in cols}
    for p in np.atleast_2d(P):
        m = fairness_metrics(y, (p > 0.5).astype(int), s, p)
        for c in cols:
            each[c].append(m[c])
    return {c: np.array(v) for c, v in each.items()}


def bootstrap_ci(P, y, s, cols: Sequence[str], n_boot: int = 1000, seed: int = 0, resample_seeds: bool = False) -> pd.DataFrame:
    """Mean over seeds of per-seed metrics with a percentile bootstrap CI over test images (and seeds if ``resample_seeds``).
    P: (n_seeds, n) probabilities. Replicates in which a metric is undefined are excluded from its CI and counted in '% undefined replicates'."""
    P = np.atleast_2d(P)
    k, n = P.shape
    y, s = np.asarray(y), np.asarray(s)
    each = _seed_metrics(P, y, s, cols)
    rng = np.random.default_rng(seed)
    vals = np.full((n_boot, len(cols)), np.nan)
    for r in range(n_boot):
        ix = rng.integers(0, n, n)
        js = rng.integers(0, k, k) if resample_seeds else np.arange(k)
        ms = [fairness_metrics(y[ix], (P[j, ix] > 0.5).astype(int), s[ix], P[j, ix]) for j in js]
        vals[r] = np.mean([[m[c] for c in cols] for m in ms], axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        lo, hi = np.nanpercentile(vals, [2.5, 97.5], axis=0)
    return pd.DataFrame({"estimate": [each[c].mean() for c in cols], "std across seeds": [each[c].std(ddof=1) if k > 1 else 0.0 for c in cols],
                         "95% CI low": lo, "95% CI high": hi, "% undefined replicates": 100 * np.isnan(vals).mean(0)}, index=list(cols))


def paired_bootstrap(PA, PB, y, s, cols: Sequence[str], labels=("A", "B"), n_boot: int = 1000, seed: int = 0, resample_seeds: bool = False) -> pd.DataFrame:
    """Paired comparison B - A (same test images, same seed order). Point estimates and CI use the same predictions and aggregation."""
    PA, PB = np.atleast_2d(PA), np.atleast_2d(PB)
    if PA.shape != PB.shape:
        raise ValueError("A and B need the same seeds and the same test images")
    k, n = PA.shape
    y, s = np.asarray(y), np.asarray(s)
    a_each, b_each = _seed_metrics(PA, y, s, cols), _seed_metrics(PB, y, s, cols)
    d_each = np.stack([b_each[c] - a_each[c] for c in cols], axis=1)
    rng = np.random.default_rng(seed)
    deltas = np.full((n_boot, len(cols)), np.nan)
    for r in range(n_boot):
        ix = rng.integers(0, n, n)
        js = rng.integers(0, k, k) if resample_seeds else np.arange(k)
        d = []
        for j in js:
            ma = fairness_metrics(y[ix], (PA[j, ix] > 0.5).astype(int), s[ix], PA[j, ix])
            mb = fairness_metrics(y[ix], (PB[j, ix] > 0.5).astype(int), s[ix], PB[j, ix])
            d.append([mb[c] - ma[c] for c in cols])
        deltas[r] = np.mean(d, axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        lo, hi = np.nanpercentile(deltas, [2.5, 97.5], axis=0)
    return pd.DataFrame({labels[0]: [a_each[c].mean() for c in cols], labels[1]: [b_each[c].mean() for c in cols], "delta = B - A": d_each.mean(0),
                         "95% CI low": lo, "95% CI high": hi, "CI excludes 0": (lo > 0) | (hi < 0),
                         "% undefined replicates": 100 * np.isnan(deltas).mean(0)}, index=list(cols))


# ------------------------------------------------------------------------------------------------ attribute auditing (pluggable)
def audit_composition(auditor: Callable, images_u8: torch.Tensor, intended_target, intended_sensitive, batch: int = 256) -> dict:
    """Compare the INTENDED conditioning labels with attributes MEASURED on the generated pixels by a user-supplied ``auditor``.

    ``auditor(images_u8)`` receives a uint8 tensor (B, 3, H, W) and returns an array (B, 2): P(target=1) and P(sensitive=1) (or hard 0/1).
    It should be a classifier that took no part in generation or filtering. Its own errors and biases are part of what you measure: calibrate
    it on real held-out images (see ``examples/evaluate.py``). Returns agreement rates and the intended vs observed composition."""
    y, s = np.asarray(intended_target), np.asarray(intended_sensitive)
    out = []
    for i in range(0, len(images_u8), batch):
        o = np.asarray(auditor(images_u8[i:i + batch]), dtype=float)
        if o.ndim != 2 or o.shape[1] != 2 or len(o) != len(images_u8[i:i + batch]):
            raise ValueError(f"auditor must return an array of shape (batch, 2) = [P(target=1), P(sensitive=1)]; got {o.shape}")
        out.append(o)
    probs = np.concatenate(out) if out else np.zeros((0, 2))
    pt, ps = (probs[:, 0] > 0.5).astype(int), (probs[:, 1] > 0.5).astype(int)
    grp = 2 * y + s
    per_cell = {f"t{g // 2}_s{g % 2}": {"n": int((grp == g).sum()),
                                         "target_agreement": float((pt[grp == g] == y[grp == g]).mean()) if (grp == g).any() else float("nan"),
                                         "sensitive_agreement": float((ps[grp == g] == s[grp == g]).mean()) if (grp == g).any() else float("nan")}
                for g in range(4)}
    obs_cells = np.bincount(2 * pt + ps, minlength=4) / max(len(pt), 1)
    return {"n": int(len(pt)), "target_agreement": float((pt == y).mean()) if len(pt) else float("nan"),
            "sensitive_agreement": float((ps == s).mean()) if len(pt) else float("nan"),
            "joint_agreement": float(((pt == y) & (ps == s)).mean()) if len(pt) else float("nan"), "per_cell": per_cell,
            "intended_cell_shares": (np.bincount(grp, minlength=4) / max(len(grp), 1)).round(4).tolist(),
            "observed_cell_shares": obs_cells.round(4).tolist(), "_probs": probs,
            "note": "observed attributes come from the supplied auditor and inherit its errors and biases"}


# ------------------------------------------------------------------------------------------------ representation diagnostics
def leakage_given_target(z_fit, s_fit, y_fit, z_eval, s_eval, y_eval) -> dict:
    """Balanced accuracy (0.5 = no sensitive information) of a linear probe predicting s from z, marginally and WITHIN each target class
    (the quantity Z independent of S given Y removes). Probes are fitted on ``fit`` data and scored on held-out ``eval`` data."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def probe():
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced"))
    z_fit, s_fit, y_fit, z_eval, s_eval, y_eval = (np.asarray(a) for a in (z_fit, s_fit, y_fit, z_eval, s_eval, y_eval))
    out = {"leakage": float("nan"), "leakage|y": float("nan")}
    if len(np.unique(s_fit)) == 2 and len(np.unique(s_eval)) == 2:
        out["leakage"] = float(balanced_accuracy_score(s_eval, probe().fit(z_fit, s_fit).predict(z_eval)))
    cond = []
    for c in (0, 1):
        mf, me = y_fit == c, y_eval == c
        if len(np.unique(s_fit[mf])) == 2 and len(np.unique(s_eval[me])) == 2:
            cond.append(balanced_accuracy_score(s_eval[me], probe().fit(z_fit[mf], s_fit[mf]).predict(z_eval[me])))
    if len(cond) == 2:
        out["leakage|y"] = float(np.mean(cond))
    return out




# ------------------------------------------------------------------------------------------------ generation-set diagnostics
def composition_and_rejection(report) -> pd.DataFrame:
    """Per (target, sensitive) cell of a latent-diffusion ``GenerationReport``: requested vs realised (intended-label) counts and shares,
    and the rejection rate of each quality gate. Unequal rejection rates mean the gates reshape who is represented."""
    f = report.funnel.copy()
    gen = f["generated"].replace(0, np.nan)
    out = pd.DataFrame({"quota": report.quota, "returned": f["returned"].to_numpy(),
                        "requested_share": np.asarray(report.plan.shares).round(4),
                        "realised_share": (f["returned"] / max(int(f["returned"].sum()), 1)).round(4).to_numpy(),
                        "rejected_label_verifier": (1 - f["label_verified"] / gen).to_numpy(),
                        "rejected_memorisation": (1 - f["not_memorised"] / gen).to_numpy(),
                        "rejected_any_gate": (1 - f["passed_all_gates"] / gen).to_numpy()}, index=f.index)
    if report.audit is not None:
        out["observed_share (auditor)"] = report.audit["observed_cell_shares"]
    return out


def downstream_fairness(train_features, train_target, test_features, test_target, test_sensitive, C: float = 0.1,
                        group_names: Sequence[str] = ("S=0", "S=1")) -> dict:
    """Train a balanced logistic-regression classifier on (synthetic or real) features, evaluate DP / EO / per-group TPR, FPR and utility
    on UNTOUCHED real test data. Features should come from an extractor the generator did not use (pass your own)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(train_features)
    clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(sc.transform(train_features), np.asarray(train_target))
    p = clf.predict_proba(sc.transform(test_features))[:, 1]
    return fairness_metrics(test_target, (p > 0.5).astype(int), test_sensitive, p, group_names)
