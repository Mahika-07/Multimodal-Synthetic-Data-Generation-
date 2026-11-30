"""Utility evaluation: label / attribute preservation and downstream classifiers on UNTOUCHED real test data (ISIC + CelebA notebooks).

Rare-class aware: balanced accuracy and AUROC instead of plain accuracy ("always negative" scores 98% accuracy on ISIC). Confidence
intervals resample IDENTITIES (patients / people), because images of one subject are correlated.
"""
from __future__ import annotations

from typing import Callable, Dict, Optional, Sequence

import numpy as np
import pandas as pd


def balanced_acc(pred, y) -> np.ndarray:
    """Per column: mean of sensitivity and specificity (NaN if a column has only one class)."""
    pred, y = np.asarray(pred), np.asarray(y)
    if y.ndim == 1:
        pred, y = pred[:, None], y[:, None]
    out = []
    for j in range(y.shape[1]):
        pos, neg = y[:, j] == 1, y[:, j] == 0
        out.append(0.5 * ((pred[pos, j] == 1).mean() + (pred[neg, j] == 0).mean()) if pos.any() and neg.any() else np.nan)
    return np.array(out)


def safe_auc(y, s) -> float:
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y)
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def attr_report(logits, Y, names: Sequence[str], target_name: Optional[str] = None) -> dict:
    """Balanced accuracy per attribute (logit > 0 = positive), their mean, and the target's AUROC (ISIC notebook ``attr_report``)."""
    logits, Y = np.asarray(logits), np.asarray(Y)
    bal = balanced_acc((logits > 0).astype(np.int64), Y)
    with np.errstate(all="ignore"):
        out = {"attr_bacc_mean": float(np.nanmean(bal)) if np.isfinite(bal).any() else float("nan")}
    if target_name is not None and target_name in names:
        t = list(names).index(target_name)
        out[f"{target_name}_auroc"] = safe_auc(Y[:, t], logits[:, t])
    out.update({f"{a}_bacc": float(v) for a, v in zip(names, bal)})
    return out


def sens_at_spec(y, p, spec: float = 0.90) -> float:
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(y, p)
    return float(tpr[fpr <= 1 - spec].max())


def grouped_bootstrap_auc(y, p, groups, n_boot: int = 200, seed: int = 42):
    """95% CI of AUROC resampling GROUPS (identities). ``groups``: one id per row (None = resample rows)."""
    from sklearn.metrics import roc_auc_score
    y, p = np.asarray(y), np.asarray(p)
    idx_groups = list(pd.Series(np.arange(len(y))).groupby(np.asarray(groups) if groups is not None else np.arange(len(y))).indices.values())
    r, vals = np.random.RandomState(seed), []
    for _ in range(n_boot):
        idx = np.concatenate([idx_groups[j] for j in r.randint(0, len(idx_groups), len(idx_groups))])
        if 0 < y[idx].sum() < len(idx):
            vals.append(roc_auc_score(y[idx], p[idx]))
    return tuple(np.percentile(vals, [2.5, 97.5])) if vals else (float("nan"), float("nan"))


def downstream_run(name: str, X, y, X_test, y_test, test_groups=None, C: float = 0.1, n_boot: int = 200, seed: int = 42) -> dict:
    """ISIC notebook ``run``: standardised, class-balanced logistic regression on features -> AUROC (+ identity-bootstrap CI), AP,
    sensitivity at 90% specificity on the real test set. ``class_weight='balanced'`` everywhere, so a gain from adding synthetic data cannot
    come from simply up-weighting a class."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(sc.transform(X), y)
    p = clf.predict_proba(sc.transform(X_test))[:, 1]
    lo, hi = grouped_bootstrap_auc(y_test, p, test_groups, n_boot, seed)
    return {"setting": name, "n_train": int(len(y)), "n_positive_train": int(np.sum(y)), "AUROC": float(roc_auc_score(y_test, p)),
            "AUROC_95CI": f"{lo:.3f}-{hi:.3f}", "AP": float(average_precision_score(y_test, p)), "sens@90%spec": sens_at_spec(y_test, p),
            "_scores": p}


def downstream_table(real_X, real_y, syn_X, syn_y, test_X, test_y, test_groups=None, C: float = 0.1, n_boot: int = 200, seed: int = 42,
                     source_X=None, source_y=None) -> pd.DataFrame:
    """real only / real + synthetic / synthetic only (TSTR) [/ TRTR on the synthetic data's real sources, if given]."""
    rows = [downstream_run("real only", real_X, real_y, test_X, test_y, test_groups, C, n_boot, seed),
            downstream_run("real + synthetic", np.vstack([real_X, syn_X]), np.r_[real_y, syn_y], test_X, test_y, test_groups, C, n_boot, seed)]
    if len(np.unique(syn_y)) == 2:
        rows.append(downstream_run("synthetic only (TSTR)", syn_X, syn_y, test_X, test_y, test_groups, C, n_boot, seed))
    else:   # e.g. a rare-class-only set (GenerationConfig.target_class): no classifier can be trained on one class
        rows.append({"setting": "synthetic only (TSTR)", "n_train": int(len(syn_y)), "n_positive_train": int(np.sum(syn_y)),
                     "AUROC_95CI": "undefined: the synthetic set has a single class", "_scores": None})
    if source_X is not None:
        rows.append(downstream_run("real sources only (TRTR reference)", source_X, source_y, test_X, test_y, test_groups, C, n_boot, seed))
    for r in rows:
        r.pop("_scores")
    return pd.DataFrame(rows).set_index("setting")


def attribute_preservation(scores_real, labels_real, scores_syn, labels_syn, names: Sequence[str], target_name: Optional[str] = None) -> pd.DataFrame:
    """Do synthetic images still show their (intended / source) labels? ``scores_*``: logits (> 0 = positive) of an attribute classifier
    trained on REAL training images only, applied to real test images and to synthetic images."""
    return pd.DataFrame({"real images": attr_report(scores_real, labels_real, names, target_name),
                         "synthetic images": attr_report(scores_syn, labels_syn, names, target_name)}).T


def classifier_scores(classifier: Callable, images_u8, batch: int = 256) -> np.ndarray:
    """Run a user attribute classifier ``f(uint8 (B,3,H,W)) -> (B, k)`` probabilities in [0,1] -> logits."""
    out = [np.asarray(classifier(images_u8[i:i + batch]), dtype=float) for i in range(0, len(images_u8), batch)]
    p = np.clip(np.concatenate(out), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))
