"""Downstream utility: Train on Synthetic, Test on Real (TSTR) using held-out real data.

Features are encoded with the *training-fit* preprocessor, identically for synthetic and real, so no
test-set statistic enters the encoding. TRTR (train real-train, test real-test) is the reference upper
bound; TRTS (train on the real held-out set, test on synthetic -- the original implementation's 'trts') is a realism check."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, r2_score, roc_auc_score

CLASSIFIER_NAMES = ("random_forest", "logistic_regression", "gradient_boosting")


def make_model(name: str, target_type: str, seed: int, n_estimators: int = 100):
    """Create a downstream model by name.

    ``random_forest``, ``logistic_regression`` (ridge regression for regression targets) or ``gradient_boosting``.
    """
    if name not in CLASSIFIER_NAMES:
        raise ValueError(f"unknown classifier {name!r}; choose from {CLASSIFIER_NAMES}")
    if target_type == "classification":
        return {
            "random_forest": lambda: RandomForestClassifier(n_estimators=n_estimators, random_state=seed, n_jobs=1),
            "logistic_regression": lambda: LogisticRegression(max_iter=2000),
            "gradient_boosting": lambda: HistGradientBoostingClassifier(max_iter=100, random_state=seed),
        }[name]()
    return {
        "random_forest": lambda: RandomForestRegressor(n_estimators=n_estimators, random_state=seed, n_jobs=1),
        "logistic_regression": lambda: Ridge(),
        "gradient_boosting": lambda: HistGradientBoostingRegressor(max_iter=100, random_state=seed),
    }[name]()


def _score(prep, y_true, y_pred, proba, classes, pos_idx) -> dict:
    if prep.target_type == "regression":
        err = (np.asarray(y_true) - np.asarray(y_pred)) * prep.target_std  # back to original units
        return {
            "rmse": float(np.sqrt(np.mean(err**2))),
            "mae": float(np.mean(np.abs(err))),
            "r2": float(r2_score(y_true, y_pred)),
        }
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "roc_auc": float("nan"),
    }
    try:
        if proba is not None and len(classes) == 2 and len(np.unique(y_true)) == 2:
            col = list(classes).index(pos_idx) if pos_idx in classes else 1
            out["roc_auc"] = float(roc_auc_score((np.asarray(y_true) == pos_idx).astype(int), proba[:, col]))
        elif proba is not None and len(classes) > 2 and len(np.unique(y_true)) == len(classes):
            out["roc_auc"] = float(roc_auc_score(y_true, proba, multi_class="ovr", labels=list(classes)))
    except ValueError:
        pass
    return out


def _dist(y, prep) -> dict:
    """Class -> relative frequency (label names as decoded strings)."""
    y = np.asarray(y).astype(int)
    counts = np.bincount(y, minlength=len(prep.label_categories)).astype(float)
    return {c: float(v / max(counts.sum(), 1)) for c, v in zip(prep.label_categories, counts)}


def _ftu(model, Xte, k: int, pos_idx) -> float:
    """DECAF-style fairness through unawareness: mean over test rows of (max - min) predicted probability of the
    positive class when the one-hot sensitive block (the last ``k`` columns) is set to each group in turn."""
    classes = list(model.classes_)
    col = classes.index(pos_idx) if pos_idx in classes else (1 if len(classes) == 2 else None)
    if col is None:
        return None
    probs = []
    for g in range(k):
        X = Xte.copy()
        X[:, -k:] = 0.0
        X[:, X.shape[1] - k + g] = 1.0
        probs.append(model.predict_proba(X)[:, col])
    P = np.vstack(probs)
    return float(np.mean(P.max(axis=0) - P.min(axis=0)))


def _fit_predict(prep, name, Xtr, ytr, Xte, yte, seed, n_estimators, pos_idx, ftu_k: int = 0, sink=None):
    if prep.target_type == "classification" and len(np.unique(ytr)) < 2:
        return None, {"error": "training data has a single class"}
    model = make_model(name, prep.target_type, seed, n_estimators).fit(Xtr, ytr)
    if sink is not None:
        sink.append(model)
    pred = model.predict(Xte)
    proba = (
        model.predict_proba(Xte) if (prep.target_type == "classification" and hasattr(model, "predict_proba")) else None
    )
    classes = getattr(model, "classes_", None)
    if classes is None and prep.target_type != "regression":
        return pred, {}
    sc = _score(prep, yte, pred, proba, classes, pos_idx)
    if prep.target_type == "classification":
        present = set(np.unique(yte).tolist())
        sc["predicted_class_coverage"] = float(len(set(np.unique(pred).tolist()) & present) / max(len(present), 1))
        sc["predicted_distribution"] = _dist(pred, prep)
        if ftu_k >= 2 and proba is not None:
            sc["ftu"] = _ftu(model, Xte, ftu_k, pos_idx)
    return pred, sc


def model_features(prep, df, include_sensitive: bool = False) -> np.ndarray:
    """Encoded downstream-model inputs: all features (training-fit encoding), plus the one-hot sensitive attribute
    when ``include_sensitive`` (default False = fairness through unawareness)."""
    X = prep.transform_features(df)
    if include_sensitive and not getattr(prep.spec, "sensitive_is_dummy", False):
        X = np.hstack([X, np.eye(prep.n_sensitive, dtype=np.float32)[prep.transform_sensitive(df)]])
    return X


def utility_report(
    prep,
    synth_df,
    test_df,
    train_df=None,
    classifiers=("random_forest",),
    primary="random_forest",
    seed: int = 0,
    n_estimators: int = 100,
    pos_idx=None,
    include_sensitive: bool = False,
    model_sink: dict | None = None,
):
    """Returns ``(report_dict, predictions)``; predictions[name] = {'tstr': y_pred_on_test, 'trtr': ...}.

    ``model_sink``: if a dict, the fitted primary TSTR / TRTR models and the encoded held-out features are stored in
    it (``{'tstr', 'trtr', 'X_test'}``; used by the explanations, never serialised).

    ``include_sensitive``: whether the downstream models see the sensitive attribute as an input feature
    (applied identically to TSTR, TRTR and TRTS). Default False (fairness through unawareness). Proxies of the
    sensitive attribute among the features are used either way."""
    metric = "accuracy" if prep.target_type == "classification" else "rmse"
    k = prep.n_sensitive if (include_sensitive and not getattr(prep.spec, "sensitive_is_dummy", False)) else 0
    Xte, yte = model_features(prep, test_df, include_sensitive), prep.transform_target(test_df)
    Xs, ys = model_features(prep, synth_df, include_sensitive), prep.transform_target(synth_df)
    Xtr = ytr = None
    if train_df is not None:
        Xtr, ytr = model_features(prep, train_df, include_sensitive), prep.transform_target(train_df)
    report: dict = {
        "target_type": prep.target_type,
        "metric": metric,
        "classifiers": {},
        "protocol": {
            "tstr": "classifier/regressor trained on SYNTHETIC rows, scored on held-out real rows",
            "trtr": "same model class and settings trained on REAL training rows, scored on the "
            "same held-out real rows",
            "trts": "trained on the held-out real rows, scored on synthetic rows (realism check)",
            "features": "encoded with the training-fit preprocessor (no test statistic is used)",
            "sensitive_attribute_as_feature": bool(include_sensitive),
            "n_train_real": None if Xtr is None else int(len(Xtr)),
            "n_train_synthetic": int(len(Xs)),
            "n_test_real": int(len(Xte)),
        },
    }
    if prep.target_type == "classification":
        report["class_distribution"] = {"real_test": _dist(yte, prep), "synthetic": _dist(ys, prep)}
        if ytr is not None:
            report["class_distribution"]["real_train"] = _dist(ytr, prep)
    preds: dict = {}
    for name in classifiers:
        entry: dict = {}
        keep = ([], []) if (model_sink is not None and name == primary) else (None, None)
        p_s, entry["tstr"] = _fit_predict(prep, name, Xs, ys, Xte, yte, seed, n_estimators, pos_idx, k, keep[0])
        preds[name] = {"tstr": p_s, "y_true": yte}
        if Xtr is not None:
            p_r, entry["trtr"] = _fit_predict(prep, name, Xtr, ytr, Xte, yte, seed, n_estimators, pos_idx, k, keep[1])
            preds[name]["trtr"] = p_r
        if keep[0] is not None:
            model_sink.update(tstr=(keep[0] or [None])[0], trtr=(keep[1] or [None])[0], X_test=Xte,
                              n_sensitive_inputs=k, classifier=name)  # fmt: skip
        if name == primary:  # original implementation's TRTS: real held-out -> synthetic
            _, entry["trts"] = _fit_predict(prep, name, Xte, yte, Xs, ys, seed, n_estimators, pos_idx)
        report["classifiers"][name] = entry
    prim = report["classifiers"].get(primary) or next(iter(report["classifiers"].values()))
    report["primary"] = {
        "classifier": primary,
        "tstr_score": prim["tstr"].get(metric),
        "trtr_score": (prim.get("trtr") or {}).get(metric),
        "tstr_mae": prim["tstr"].get("mae"),
        "trtr_mae": (prim.get("trtr") or {}).get("mae"),
    }
    # robustness across classifiers
    vals = [c["tstr"].get(metric) for c in report["classifiers"].values() if c["tstr"].get(metric) is not None]
    if vals:
        report["across_classifiers"] = {
            "metric": metric,
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals)),
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
            "n": len(vals),
        }
    return report, preds
