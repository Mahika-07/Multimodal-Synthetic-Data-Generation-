"""Explanations of an evaluation: *why* the utility, fairness, privacy and fidelity results look the way they do.

Computed by :meth:`TabularSynthesizer.evaluate` when ``EvaluationConfig.explain`` is True (stored in
``EvaluationReport.explanations``). Four parts, each answering one question:

``utility``
    Which columns do the downstream models rely on? SHAP values (``shap.TreeExplainer`` for the tree models,
    ``shap.LinearExplainer`` for the linear ones) of the primary TSTR model (trained on synthetic rows) and of the
    TRTR model (same learner, trained on real rows), both computed on the same held-out real rows. A column that
    matters for the real-trained model but not for the synthetic-trained one is a relationship the synthetic data
    did not keep.
``fairness``
    *Proxies*: a random forest predicts the sensitive attribute from the feature columns, once trained on real rows
    and once on synthetic rows; SHAP shows which columns carry information about the group. *Gap decomposition*:
    SHAP values are additive, so the difference between two groups in the model's average output is exactly the sum
    over columns of the difference in their average SHAP values. This splits the group gap of the TSTR and TRTR
    models into per-column contributions.
``privacy``
    Which kinds of training records sit closest to the synthetic data? For every training record, *excess
    closeness* = log(distance to its nearest other training record / distance to its nearest synthetic record),
    in the encoded space of the membership attack. Positive values mean a synthetic row is closer than any other
    real record, which is how memorisation shows. A random-forest surrogate predicts excess closeness from the
    record's columns and SHAP shows which columns drive it. Only aggregate results are reported: no individual
    record, score or value is stored.
``generator``
    What did the generator learn? (copula backend only, read from the fitted model's parameters, not SHAP): the
    share of each column's variation that the model ties to the shared factors, the column pairs whose dependence
    in the model differs most from the real training data (normal-score correlations), and the columns that load on
    each factor.

SHAP explains the evaluation models (and the surrogate), not the generator: "the synthetic-trained model relies on
X" is a statement about a model trained on the synthetic data. All parts are diagnostics on one split.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

log = logging.getLogger("fairprivsynth.explain")

TOP = 15  # columns kept per ranked list in the stored results
MIN_SHARE = 0.05  # a column is only flagged as weaker / stronger when its importance share is at least this


def shap_available() -> bool:
    """True if the optional ``shap`` package can be imported."""
    try:
        import shap  # noqa: F401
    except ImportError:
        return False
    return True


# ---------------------------------------------------------------------------------------------- encoded columns
def feature_owners(prep) -> list:
    """Original column of every encoded feature column (numeric value and its missing indicator share a column;
    one-hot categories share their column)."""
    owners = []
    for c in prep.numeric_cols:
        owners.append(c)
        if c in prep._numeric_missing_cols:
            owners.append(c)
    owners += list(prep.ordinal_maps)
    for c, cats in prep.categorical_maps.items():
        owners += [c] * len(cats)
    return owners


def record_owners(prep, spec, include_label: bool = True, include_sensitive: bool = True) -> list:
    """Owners of the columns of :func:`fairprivsynth.evaluation.privacy.record_matrix`."""
    owners = feature_owners(prep)
    if include_label:
        owners += [spec.label] * (prep.y_output_dim if prep.target_type == "classification" else 1)
    if include_sensitive:
        owners += [spec.sensitive] * prep.n_sensitive
    return owners


def _group(values: np.ndarray, owners: list) -> tuple:
    """Sum SHAP values (rows x encoded columns) into original columns. Returns ``(names, rows x columns)``."""
    names = list(dict.fromkeys(owners))
    idx = {n: i for i, n in enumerate(names)}
    out = np.zeros((values.shape[0], len(names)))
    for j, o in enumerate(owners):
        out[:, idx[o]] += values[:, j]
    return names, out


def _rows(n: int, cap: int, seed: int) -> np.ndarray:
    if n <= cap:
        return np.arange(n)
    return np.sort(np.random.default_rng(seed).choice(n, cap, replace=False))


# ---------------------------------------------------------------------------------------------- SHAP
def _shap_values(model, X: np.ndarray, background: np.ndarray, out_col: int | None) -> tuple:
    """SHAP values of one model output (rows x columns) and its units.

    ``out_col``: index into ``model.classes_`` of the explained class (None for regression or to keep every class,
    in which case a rows x columns x classes array is returned)."""
    import shap

    name = type(model).__name__
    if hasattr(model, "estimators_") or "GradientBoosting" in name:
        ex = shap.TreeExplainer(model)
        sv = ex.shap_values(X, check_additivity=False)
        units = "probability" if (hasattr(model, "estimators_") and hasattr(model, "classes_")) else (
            "log-odds" if hasattr(model, "classes_") else "target")  # fmt: skip
    elif hasattr(model, "coef_"):
        bg = background[_rows(len(background), 100, 0)]
        ex = shap.LinearExplainer(model, bg)
        sv = ex.shap_values(X)
        units = "log-odds" if hasattr(model, "classes_") else "target"
    else:  # pragma: no cover - every built-in downstream model is a tree or linear model
        ex = shap.Explainer(model.predict, background[_rows(len(background), 100, 0)])
        sv = ex(X).values
        units = "target"
    if isinstance(sv, list):  # older shap: one array per class
        sv = np.stack(sv, axis=-1)
    sv = np.asarray(sv, dtype=float)
    classes = list(getattr(model, "classes_", []))
    if sv.ndim == 2 and len(classes) == 2:  # binary model with a single output (log-odds of classes_[1])
        if out_col is None:
            sv = np.stack([-sv, sv], axis=-1)
        else:
            return (sv if out_col == 1 else -sv), units
    if sv.ndim == 3 and out_col is not None:
        return sv[:, :, out_col], units
    return sv, units


def _importance(sv: np.ndarray) -> np.ndarray:
    """Mean |SHAP| per column (summed over classes for a multi-output array)."""
    a = np.abs(sv).mean(axis=0)
    return a.sum(axis=-1) if a.ndim == 2 else a


def _direction(values: pd.Series, phi: np.ndarray, min_count: int = 5) -> str | None:
    """Plain description of how a column's value relates to its SHAP value."""
    num = pd.to_numeric(values, errors="coerce")
    if num.notna().mean() > 0.9 and num.nunique() > 2:
        from scipy.stats import spearmanr

        ok = num.notna().to_numpy()
        if ok.sum() < 5 or np.std(phi[ok]) == 0:
            return None
        r = spearmanr(num.to_numpy()[ok], phi[ok]).statistic
        if not np.isfinite(r) or abs(r) < 0.2:
            return "no clear direction"
        return "higher values increase it" if r > 0 else "lower values increase it"
    v = values.astype(object).where(values.notna(), "(missing)").map(_label).to_numpy()
    means = {c: float(phi[v == c].mean()) for c in np.unique(v) if (v == c).sum() >= min_count}
    if len(means) < 2:
        return None
    hi, lo = max(means, key=means.get), min(means, key=means.get)
    return f"highest for {hi}, lowest for {lo}"


def _label(v) -> str:
    if isinstance(v, (float, np.floating)) and float(v).is_integer():
        return str(int(v))
    return str(v)


def _ranked(names, *cols, keys) -> list:
    rows = [{"column": n, **{k: float(c[i]) for k, c in zip(keys, cols)}} for i, n in enumerate(names)]
    return sorted(rows, key=lambda r: -max(abs(r[k]) for k in keys))


# ---------------------------------------------------------------------------------------------- 1. utility
def explain_utility(prep, spec, models: dict, synth_df, train_df, seed: int, cap: int, pos_idx) -> dict:
    """SHAP importance of the primary TSTR and TRTR models on the same held-out real rows."""
    from scipy.stats import spearmanr

    from .utility import model_features

    tstr, trtr, X = models.get("tstr"), models.get("trtr"), models.get("X_test")
    if tstr is None or X is None:
        return {"status": "not_available", "reason": "no downstream model was trained on the synthetic data"}
    k = int(models.get("n_sensitive_inputs") or 0)
    owners = feature_owners(prep) + [spec.sensitive] * k
    rows = _rows(len(X), cap, seed)
    Xe = X[rows]
    out_col = None
    if prep.target_type == "classification" and pos_idx is not None and pos_idx in list(tstr.classes_):
        out_col = list(tstr.classes_).index(pos_idx)
    bg_s = model_features(prep, synth_df, k > 0)
    sv_s, units = _shap_values(tstr, Xe, bg_s, out_col)
    scale = prep.target_std if (prep.target_type == "regression") else 1.0
    names, imp_s = _group(_importance(sv_s).reshape(1, -1), owners)
    imp_s = imp_s[0] * scale
    out = {
        "status": "computed",
        "classifier": models.get("classifier"),
        "explained_output": _output_text(prep, units, out_col is not None, tstr),
        "n_rows": int(len(Xe)),
        "importance_units": "target units" if prep.target_type == "regression" else units,
    }
    if trtr is not None and train_df is not None:
        oc = list(trtr.classes_).index(pos_idx) if (out_col is not None and pos_idx in list(trtr.classes_)) else out_col
        sv_r, _ = _shap_values(trtr, Xe, model_features(prep, train_df, k > 0), oc)
        _, imp_r = _group(_importance(sv_r).reshape(1, -1), owners)
        imp_r = imp_r[0] * scale
        cols = _ranked(names, imp_s, imp_r, keys=("synthetic", "real"))
        rho = spearmanr(imp_s, imp_r).statistic if len(names) > 2 else None
        tot_s, tot_r = imp_s.sum() or 1.0, imp_r.sum() or 1.0
        for c in cols:
            c["synthetic_share"], c["real_share"] = float(c["synthetic"] / tot_s), float(c["real"] / tot_r)
        top_r = sorted(cols, key=lambda c: -c["real"])[:5]
        top_s = sorted(cols, key=lambda c: -c["synthetic"])[:5]
        out.update(
            columns=cols[:TOP],
            rank_correlation=None if rho is None or not np.isfinite(rho) else float(rho),
            top5_overlap=len({c["column"] for c in top_r} & {c["column"] for c in top_s}),
            weaker_in_synthetic=[
                c["column"]
                for c in top_r
                if c["real_share"] >= MIN_SHARE and c["synthetic_share"] < 0.5 * c["real_share"]
            ],
            stronger_in_synthetic=[
                c["column"]
                for c in top_s
                if c["synthetic_share"] >= MIN_SHARE and c["synthetic_share"] > 2 * c["real_share"]
            ],
        )
    else:
        out["columns"] = _ranked(names, imp_s, keys=("synthetic",))[:TOP]
        out["note"] = "no model trained on real rows (training rows not available): synthetic side only"
    return out


def _output_text(prep, units, has_class, model) -> str:
    if prep.target_type == "regression":
        return "predicted target value"
    if units == "probability":
        return "predicted probability of the positive class" if has_class else "predicted class probabilities"
    return "log-odds of the positive class" if has_class else "log-odds of each class"


# ---------------------------------------------------------------------------------------------- 3. fairness
def explain_fairness(prep, spec, rep, models: dict, synth_df, test_df, train_df, seed: int, cap: int, pos_idx,
                     n_estimators: int, min_count: int) -> dict:  # fmt: skip
    """Proxies of the sensitive attribute and the SHAP decomposition of the group gap in model output."""
    out = {"proxies": _proxies(prep, spec, synth_df, test_df, train_df, seed, cap, n_estimators)}
    out["gap"] = _gap_decomposition(prep, spec, rep, models, test_df, seed, cap, pos_idx, min_count)
    return out


def _proxies(prep, spec, synth_df, test_df, train_df, seed, cap, n_estimators) -> dict:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import balanced_accuracy_score

    s_te = prep.transform_sensitive(test_df)
    if len(np.unique(s_te)) < 2:
        return {"status": "not_available", "reason": "fewer than 2 groups in the held-out rows"}
    X_te = prep.transform_features(test_df)
    owners = feature_owners(prep)
    rows = _rows(len(X_te), cap, seed)
    res, imps = {}, {}
    for side, df in (("synthetic", synth_df), ("real", train_df)):
        if df is None:
            continue
        s = prep.transform_sensitive(df)
        if len(np.unique(s)) < 2:
            res[side] = None
            continue
        clf = RandomForestClassifier(n_estimators=n_estimators, min_samples_leaf=3, random_state=seed, n_jobs=1)
        clf.fit(prep.transform_features(df), s)
        res[side] = float(balanced_accuracy_score(s_te, clf.predict(X_te)))
        sv, _ = _shap_values(clf, X_te[rows], X_te, None)
        _, imp = _group(_importance(sv).reshape(1, -1), owners)
        imps[side] = imp[0]
    if not imps:
        return {"status": "not_available", "reason": "the sensitive attribute has a single group"}
    names = list(dict.fromkeys(owners))
    keys = tuple(imps)
    cols = _ranked(names, *[imps[k] for k in keys], keys=keys)
    out = {
        "status": "computed",
        "model": "random forest: feature columns -> sensitive attribute (the target is not an input)",
        "importance_units": "predicted probability of each group (summed over groups)",
        "balanced_accuracy_on_holdout": res,
        "chance_level": 1.0 / prep.n_sensitive,
        "n_rows": int(len(rows)),
        "columns": cols[:TOP],
    }
    if "real" in imps and "synthetic" in imps:
        top_r = sorted(cols, key=lambda c: -c["real"])[:5]
        out["weaker_in_synthetic"] = [c["column"] for c in top_r if c["synthetic"] < 0.5 * c["real"]]
    return out


def _gap_decomposition(prep, spec, rep, models, test_df, seed, cap, pos_idx, min_count) -> dict:
    tstr, X = models.get("tstr"), models.get("X_test")
    if tstr is None or X is None:
        return {"status": "not_available", "reason": "no downstream model was trained on the synthetic data"}
    groups = test_df[spec.sensitive].astype(str).to_numpy()
    sizes = pd.Series(groups).value_counts()
    eligible = [g for g in sizes.index if sizes[g] >= min_count]
    if len(eligible) < 2:
        return {"status": "not_available", "reason": f"fewer than 2 groups with >= {min_count} held-out rows"}
    ref = ((rep.fairness or {}).get("signed") or {}).get("reference_group")
    ref = str(ref) if ref is not None and str(ref) in eligible else str(sizes.index[0])
    out_col = None
    if prep.target_type == "classification":
        if pos_idx is None or pos_idx not in list(tstr.classes_):
            return {"status": "not_available", "reason": "no positive class to decompose"}
        out_col = list(tstr.classes_).index(pos_idx)
    k = int(models.get("n_sensitive_inputs") or 0)
    owners = feature_owners(prep) + [spec.sensitive] * k
    rows = _rows(len(X), max(cap, 1), seed)
    Xe, ge = X[rows], groups[rows]
    scale = 1.0
    if prep.target_type == "regression":  # prediction_mean_gap divides by the std of the held-out target
        scale = float(np.std(prep.transform_target(test_df))) or 1.0
    sides = {"synthetic": tstr, "real": models.get("trtr")}
    phis, units = {}, None
    for side, m in sides.items():
        if m is None:
            continue
        oc = None if out_col is None else list(m.classes_).index(pos_idx)
        sv, units = _shap_values(m, Xe, Xe, oc)
        names, g = _group(sv, owners)
        phis[side] = g / scale
    comparisons = []
    for grp in eligible:
        if grp == ref:
            continue
        a, b = ge == grp, ge == ref
        if a.sum() == 0 or b.sum() == 0:
            continue
        contrib = {s: phis[s][a].mean(0) - phis[s][b].mean(0) for s in phis}
        cols = _ranked(names, *[contrib[s] for s in phis], keys=tuple(phis))
        comparisons.append({
            "group": grp, "reference": ref, "n_group": int(a.sum()), "n_reference": int(b.sum()),
            "total": {s: float(contrib[s].sum()) for s in phis}, "columns": cols[:TOP],
        })  # fmt: skip
    if prep.target_type == "regression":
        what = ("difference in mean prediction (group minus reference), in units of the held-out target's spread "
                "(the scale of prediction_mean_gap)")  # fmt: skip
    else:
        what = ("difference in the model's average " + ("predicted probability" if units == "probability" else
                "log-odds") + " of the positive class (group minus reference); the reported fairness gaps use the "
                "predicted classes, so the totals are related to but not equal to them")  # fmt: skip
    return {"status": "computed", "decomposes": what, "reference_group": ref, "n_rows": int(len(rows)),
            "comparisons": comparisons}  # fmt: skip


# ---------------------------------------------------------------------------------------------- 4. privacy
def explain_privacy(prep, spec, synth_df, test_df, train_df, seed: int, cap: int, n_estimators: int,
                    min_count: int) -> dict:  # fmt: skip
    """Aggregate drivers of excess closeness of training records to the synthetic data (no per-record output)."""
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import cross_val_predict
    from sklearn.neighbors import NearestNeighbors

    from .privacy import record_matrix

    if train_df is None or len(train_df) < 30:
        return {"status": "not_available", "reason": "needs at least 30 real training rows"}
    Rt, Rs = record_matrix(prep, train_df), record_matrix(prep, synth_df)
    nn_s, nn_t = NearestNeighbors(n_neighbors=1).fit(Rs), NearestNeighbors(n_neighbors=2).fit(Rt)
    rows = _rows(len(Rt), cap, seed)
    Rm = Rt[rows]
    d_syn = nn_s.kneighbors(Rm)[0][:, 0]
    d_real = nn_t.kneighbors(Rm)[0][:, 1]  # nearest OTHER training record
    eps = 1e-6 * (float(np.median(d_real[d_real > 0])) if np.any(d_real > 0) else 1.0)
    excess = np.clip(np.log((d_real + eps) / (d_syn + eps)), -5, 5)
    out = {
        "status": "computed",
        "quantity": "excess closeness = log(distance to nearest other training record / distance to nearest "
        "synthetic record), encoded feature + target + sensitive space (the membership attack's space)",
        "n_members": int(len(rows)),
        "share_closer_to_synthetic_members": float(np.mean(d_syn < d_real)),
        "mean_excess_members": float(excess.mean()),
    }
    if test_df is not None and len(test_df) >= 5:
        Rh = record_matrix(prep, test_df)
        dn_syn = nn_s.kneighbors(Rh)[0][:, 0]
        dn_real = NearestNeighbors(n_neighbors=1).fit(Rt).kneighbors(Rh)[0][:, 0]
        out["n_nonmembers"] = int(len(Rh))
        p1, p0 = out["share_closer_to_synthetic_members"], float(np.mean(dn_syn < dn_real))
        out["share_closer_to_synthetic_nonmembers"] = p0
        out["mean_excess_nonmembers"] = float(np.clip(np.log((dn_real + eps) / (dn_syn + eps)), -5, 5).mean())
        se = float(np.sqrt(p1 * (1 - p1) / len(rows) + p0 * (1 - p0) / len(Rh)))
        out["share_difference"] = p1 - p0
        out["share_difference_ci95"] = [p1 - p0 - 1.96 * se, p1 - p0 + 1.96 * se]
        out["members_closer_than_nonmembers"] = bool(p1 - p0 - 1.96 * se > 0)
    # by group (members), aggregate only
    g = train_df[spec.sensitive].astype(str).to_numpy()[rows]
    out["by_group"] = {grp: {"n": int((g == grp).sum()), "share_closer": float(np.mean((d_syn < d_real)[g == grp])),
                             "mean_excess": float(excess[g == grp].mean())}
                       for grp in np.unique(g) if (g == grp).sum() >= min_count}  # fmt: skip
    if np.std(excess) == 0:
        out.update(surrogate=None, columns=[], note="excess closeness is constant: nothing to explain")
        return out
    leaf = max(5, len(Rm) // 40)
    rf = RandomForestRegressor(n_estimators=max(100, n_estimators), min_samples_leaf=leaf, random_state=seed, n_jobs=1)
    pred = cross_val_predict(rf, Rm, excess, cv=min(5, max(2, len(Rm) // 20)))
    r2 = float(1 - np.sum((excess - pred) ** 2) / max(np.sum((excess - excess.mean()) ** 2), 1e-12))
    rf.fit(Rm, excess)
    sv, _ = _shap_values(rf, Rm, Rm, None)
    owners = record_owners(prep, spec)
    names, phi = _group(sv, owners)
    imp = np.abs(phi).mean(0)
    order = np.argsort(-imp)[:TOP]
    sub = train_df.iloc[rows]
    cols = []
    for i in order:
        n = names[i]
        cols.append({"column": n, "importance": float(imp[i]),
                     "direction": _direction(sub[n], phi[:, i], min_count) if n in sub else None})  # fmt: skip
    out.update(
        surrogate={
            "model": "random forest regressor (out-of-fold R^2 measures how much of excess closeness the "
            "columns explain)",
            "out_of_fold_r2": r2,
            "min_samples_leaf": leaf,
        },  # fmt: skip
        columns=cols,
        explained=bool(r2 >= 0.05),
        note="aggregate results only: no individual record, score or value is reported",
    )
    return out


# ---------------------------------------------------------------------------------------------- 5. generator
def explain_generator(synthesizer, train_df) -> dict:
    """Structure of a fitted copula generator, read from its parameters (no SHAP)."""
    import torch

    from ..models.copula import GaussianCopulaFairModel

    model, prep = getattr(synthesizer, "model", None), synthesizer.prep
    if not isinstance(model, GaussianCopulaFairModel):
        return {"status": "not_applicable", "reason": "available for the copula backend only"}
    if synthesizer.bank is None or train_df is None:
        return {"status": "not_available", "reason": "needs the latent bank and the real training rows"}
    spec = synthesizer._rspec
    eff = synthesizer.effective_config
    names = []
    order = prep.encoded_columns_order
    owners = feature_owners(prep)
    for kind, ix in model.marg.dims:
        if kind == "categorical":
            names.append(owners[ix.start])
        elif kind == "indicator":
            names.append(f"{owners[ix]} (missing)")
        else:
            names.append(order[ix])
    if model.has_target:
        names.append(spec.label)
    # real dependence: normal scores of the training rows (mid-rank ties, no randomness consumed)
    x = prep.transform_features(train_df)
    y = prep.transform_target(train_df) if model.has_target else None
    U = model.to_U(x, y, randomize=False)
    # model dependence: decoded scores of the stored training codes + the factor model's unique variances
    with torch.no_grad():
        z = torch.tensor(synthesizer.bank.z, dtype=torch.float32)
        s = torch.tensor(synthesizer.bank.s, dtype=torch.long)
        Uh = model.decode_u(z, s if model.decoder_conditions_on_s else None).numpy().astype(float)
        psi = model.psi.numpy().astype(float)
        Z = z.numpy().astype(float)
    keep = (U.std(0) > 1e-9) & (Uh.std(0) + psi > 1e-9)
    restore = bool(eff.generation.restore_missingness)
    if not restore:  # missing indicators only matter for the released rows when missingness is restored
        keep &= np.array([kind != "indicator" for kind, _ in model.marg.dims] + [True] * int(model.has_target))
    drop_target = model.has_target and eff.model.copula_target != "copula"
    if drop_target:  # the released target comes from the gradient-boosting model, not from the copula
        keep[-1] = False
    idx = np.flatnonzero(keep)
    names_k = [names[i] for i in idx]
    R_real = np.corrcoef(U[:, idx], rowvar=False)
    cov_m = np.cov(Uh[:, idx], rowvar=False) + np.diag(psi[idx])
    sd = np.sqrt(np.clip(np.diag(cov_m), 1e-12, None))
    R_model = cov_m / np.outer(sd, sd)
    iu = np.triu_indices(len(idx), 1)
    diff = R_model[iu] - R_real[iu]
    pairs = sorted(
        ({"a": names_k[i], "b": names_k[j], "real": float(R_real[i, j]), "model": float(R_model[i, j])}
         for i, j in zip(*iu)), key=lambda p: -abs(p["model"] - p["real"]))  # fmt: skip
    shared = np.var(Uh[:, idx], axis=0)
    communality = shared / np.clip(shared + psi[idx], 1e-12, None)
    np.fill_diagonal(R_real, 0)
    strongest = np.abs(R_real).max(1)
    cols = sorted(({"column": n, "shared_share": float(c), "strongest_real_dependence": float(s_)}
                   for n, c, s_ in zip(names_k, communality, strongest)), key=lambda r: r["shared_share"])  # fmt: skip
    out = {
        "status": "computed",
        "backend": "copula",
        "n_factors": int(model.k),
        "n_dimensions": int(model.d),
        "full_rank": bool(model.k == model.d),
        "factor_variance_explained_at_fit": float(model.factor_variance_explained),
        "target_included": bool(model.has_target and not drop_target),
        "mean_abs_dependence_difference": float(np.mean(np.abs(diff))) if len(diff) else None,
        "pairs": pairs[:TOP],
        "columns": cols,
        "dependence": "normal-score (Gaussian copula) correlations: real training rows vs the fitted model",
        "missing_indicators_included": restore,
    }
    if drop_target:
        out["target_note"] = (f"`{spec.label}` is excluded: in the released rows it is predicted by a separate "
                              "gradient-boosting model, not drawn from the copula")  # fmt: skip
    if model.k < model.d:  # factor loadings: correlation of each column's model score with each factor
        Zc = Z - Z.mean(0)
        Uc = Uh[:, idx] - Uh[:, idx].mean(0)
        cov_uz = Uc.T @ Zc / max(len(Z) - 1, 1)
        L = cov_uz / np.outer(sd, np.clip(Z.std(0, ddof=1), 1e-12, None))
        share = (L**2).sum(0)
        share = share / max(share.sum(), 1e-12)
        factors = []
        for f in np.argsort(-share)[:6]:
            top = np.argsort(-np.abs(L[:, f]))[:5]
            factors.append({"factor": int(f + 1), "share": float(share[f]),
                            "loadings": [{"column": names_k[i], "loading": float(L[i, f])} for i in top
                                         if abs(L[i, f]) >= 0.2]})  # fmt: skip
        out["factors"] = factors
    return out


# ---------------------------------------------------------------------------------------------- entry point
def explain_evaluation(rep, synthesizer, synth_df, test_df, train_df, ec, seed: int) -> dict:
    """All explanations for one evaluation. Never raises: a failing part is recorded with its error."""
    if not shap_available():
        return {"status": "not_available",
                "reason": 'the shap package is not installed: pip install "fairprivsynth[explain]"'}  # fmt: skip
    prep, spec = synthesizer.prep, synthesizer._rspec
    models = (rep.raw or {}).get("models") or {}
    cap = int(ec.explain_max_rows)
    min_count = rep.meta.get("min_group_size") or spec.min_group_count
    pos_idx = None
    if prep.target_type == "classification" and rep.meta.get("positive_label") is not None:
        lab = str(rep.meta["positive_label"])
        pos_idx = prep.label_categories.index(lab) if lab in prep.label_categories else None
    out = {
        "status": "computed",
        "method": "SHAP (shap.TreeExplainer / shap.LinearExplainer) for the utility, fairness and privacy parts; "
        "the generator part is read from the fitted copula's parameters",
        "max_rows": cap,
        "seed": int(seed),
    }
    parts = {
        "utility": lambda: (
            {"status": "not_applicable", "reason": "no target column"} if spec.label_is_dummy
            else explain_utility(prep, spec, models, synth_df, train_df, seed, cap, pos_idx)),
        "fairness": lambda: (
            {"status": "not_applicable", "reason": "needs a target and a sensitive attribute"}
            if (spec.label_is_dummy or spec.sensitive_is_dummy) else
            explain_fairness(prep, spec, rep, models, synth_df, test_df, train_df, seed, cap, pos_idx,
                             ec.n_estimators, min_count)),
        "privacy": lambda: explain_privacy(prep, spec, synth_df, test_df, train_df, seed, cap, ec.n_estimators,
                                           min_count),
        "generator": lambda: explain_generator(synthesizer, train_df),
    }  # fmt: skip
    for key, fn in parts.items():
        try:
            out[key] = fn()
        except Exception as e:  # diagnostics only: never fail the evaluation because of an explanation
            log.warning("explanation '%s' failed (%s: %s); it is left out of the report, the evaluation itself is "
                        "unaffected", key, type(e).__name__, e)  # fmt: skip
            out[key] = {"status": "error", "reason": f"{type(e).__name__}: {e}"}
    return out


# ---------------------------------------------------------------------------------------------- Markdown (technical)
def _f(v, nd: int = 4) -> str:
    if v is None:
        return "N/A"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    return f"{float(v):.{nd}g}"


def _skip(part: dict | None) -> str | None:
    if not isinstance(part, dict):
        return "not computed"
    if part.get("status") != "computed":
        return f"{part.get('status', 'not computed')}: {part.get('reason', '')}".rstrip(": ")
    return None


def explanations_markdown(e: dict | None) -> list:
    """Technical Markdown lines of ``EvaluationReport.explanations`` (every number, with its definition)."""
    if not e:
        return []
    if e.get("status") != "computed":
        return [f"Not computed ({e.get('reason', e.get('status'))})."]
    L = [f"Method: {e['method']}. At most {e['max_rows']} rows per model; seed {e['seed']}. Diagnostics on this "
         "split; SHAP explains the evaluation models and the surrogate, not the generator.", ""]  # fmt: skip
    u = e.get("utility")
    L += ["### Utility: what the downstream models rely on", ""]
    if _skip(u):
        L += [f"Not computed ({_skip(u)}).", ""]
    else:
        L += [
            f"Mean |SHAP| of the primary {u['classifier']} ({u['explained_output']}, {u['importance_units']}) on "
            f"{u['n_rows']} held-out real rows; one-hot and missing-indicator columns summed into their column.",
            "",
        ]
        has_r = any("real" in c for c in u["columns"])
        if has_r:
            L += [
                "| column | trained on synthetic | trained on real | share (synthetic) | share (real) |",
                "|---|---:|---:|---:|---:|",
            ]
            L += [
                f"| {c['column']} | {_f(c['synthetic'])} | {_f(c['real'])} | {_f(c['synthetic_share'], 3)} | "
                f"{_f(c['real_share'], 3)} |"
                for c in u["columns"]
            ]
            L += [
                "",
                f"Spearman rank correlation of the two importance profiles: {_f(u.get('rank_correlation'), 3)}; "
                f"top-5 overlap {u.get('top5_overlap')}/5. Real top-5 columns with less than half their real share "
                f"in the synthetic-trained model: {u.get('weaker_in_synthetic') or 'none'}. Synthetic top-5 columns "
                f"with more than twice their real share: {u.get('stronger_in_synthetic') or 'none'}.",
                "",
            ]
        else:
            L += ["| column | trained on synthetic |", "|---|---:|"]
            L += [f"| {c['column']} | {_f(c['synthetic'])} |" for c in u["columns"]] + ["", u.get("note", ""), ""]
    f = e.get("fairness") or {}
    p, g = f.get("proxies"), f.get("gap")
    L += ["### Fairness: proxies of the sensitive attribute", ""]
    if _skip(p):
        L += [f"Not computed ({_skip(p)}).", ""]
    else:
        ba = p["balanced_accuracy_on_holdout"]
        L += [
            f"{p['model']}. Balanced accuracy on the held-out rows: trained on real {_f(ba.get('real'), 3)}, "
            f"trained on synthetic {_f(ba.get('synthetic'), 3)} (chance {_f(p['chance_level'], 3)}). Mean |SHAP| "
            f"({p['importance_units']}) on {p['n_rows']} held-out rows:",
            "",
        ]
        keys = [k for k in ("real", "synthetic") if k in p["columns"][0]]
        L += ["| column | " + " | ".join(f"trained on {k}" for k in keys) + " |", "|---|" + "---:|" * len(keys)]
        L += [f"| {c['column']} | " + " | ".join(_f(c[k]) for k in keys) + " |" for c in p["columns"]]
        if "weaker_in_synthetic" in p:
            L += [
                "",
                f"Real top-5 proxies with less than half their real importance in the synthetic data: "
                f"{p['weaker_in_synthetic'] or 'none'}.",
            ]
        L.append("")
    L += ["### Fairness: per-column split of the group gap", ""]
    if _skip(g):
        L += [f"Not computed ({_skip(g)}).", ""]
    else:
        L += [
            f"Exact SHAP decomposition (contributions sum to the total) of the {g['decomposes']}; reference group "
            f"`{g['reference_group']}`; {g['n_rows']} held-out rows.",
            "",
        ]
        for c in g["comparisons"]:
            keys = list(c["total"])
            L += [
                f"`{c['group']}` (n={c['n_group']}) vs `{c['reference']}` (n={c['n_reference']}): total "
                + ", ".join(f"{k}-trained model {_f(c['total'][k])}" for k in keys)
                + ".",
                "",
                "| column | " + " | ".join(f"{k}-trained model" for k in keys) + " |",
                "|---|" + "---:|" * len(keys),
            ]
            L += [f"| {r['column']} | " + " | ".join(_f(r[k]) for k in keys) + " |" for r in c["columns"]] + [""]
    pv = e.get("privacy")
    L += ["### Privacy: which training records sit closest to the synthetic data", ""]
    if _skip(pv):
        L += [f"Not computed ({_skip(pv)}).", ""]
    else:
        L += [f"Quantity: {pv['quantity']}. {pv['note'] if 'note' in pv else ''}", "",
              f"- Training records whose nearest synthetic record is closer than their nearest other training record: "
              f"{_f(pv['share_closer_to_synthetic_members'], 3)} (mean excess closeness "
              f"{_f(pv['mean_excess_members'], 3)}, {pv['n_members']} records)."]  # fmt: skip
        if "share_closer_to_synthetic_nonmembers" in pv:
            L.append(f"- Held-out records whose nearest synthetic record is closer than their nearest training record: "
                     f"{_f(pv['share_closer_to_synthetic_nonmembers'], 3)} (mean "
                     f"{_f(pv['mean_excess_nonmembers'], 3)}, {pv['n_nonmembers']} records).")  # fmt: skip
            lo, hi = pv["share_difference_ci95"]
            L.append(f"- Difference (training minus held-out): {_f(pv['share_difference'], 3)}, 95% interval "
                     f"[{_f(lo, 3)}, {_f(hi, 3)}] (normal approximation)"
                     + ("; above 0." if pv["members_closer_than_nonmembers"] else "; includes 0."))  # fmt: skip
        for grp, v in (pv.get("by_group") or {}).items():
            L.append(f"- Group `{grp}` (training records, n={v['n']}): share closer {_f(v['share_closer'], 3)}, mean "
                     f"excess {_f(v['mean_excess'], 3)}.")  # fmt: skip
        if pv.get("surrogate"):
            sg = pv["surrogate"]
            L += ["", f"Surrogate: {sg['model']}; out-of-fold R^2 {_f(sg['out_of_fold_r2'], 3)} "
                  f"(min_samples_leaf {sg['min_samples_leaf']})." + ("" if pv.get("explained") else
                  " Below 0.05: the columns explain almost none of the variation, so the ranking below is weak."),
                  "", "| column | mean abs SHAP | direction |", "|---|---:|---|"]  # fmt: skip
            L += [f"| {c['column']} | {_f(c['importance'])} | {c['direction'] or ''} |" for c in pv["columns"]]
        L.append("")
    gen = e.get("generator")
    L += ["### Generator: what the fitted model learned", ""]
    if _skip(gen):
        L += [f"Not computed ({_skip(gen)}).", ""]
    else:
        L += [f"Copula with {gen['n_factors']} of {gen['n_dimensions']} possible factors"
              + (" (full rank)" if gen["full_rank"] else f"; the factors explained "
                 f"{_f(gen['factor_variance_explained_at_fit'], 3)} of the real normal-score variance when fitted")
              + f". Dependence: {gen['dependence']}; mean absolute difference over all pairs "
              f"{_f(gen['mean_abs_dependence_difference'], 3)}." + (f" {gen['target_note']}." if gen.get('target_note')
              else "") + ("" if gen.get("missing_indicators_included", True) else " Missing-value indicators are "
              "left out (generation.restore_missingness is off, so they do not shape the released rows)."),
              "", "Pairs with the largest difference:", "",
              "| column A | column B | real | model |", "|---|---|---:|---:|"]  # fmt: skip
        L += [f"| {q['a']} | {q['b']} | {_f(q['real'], 3)} | {_f(q['model'], 3)} |" for q in gen["pairs"]]
        if not gen["full_rank"]:
            L += ["", "Share of each column's variation tied to the shared factors (the rest is drawn independently "
                  "of every other column), lowest first:", "", "| column | shared share | strongest real dependence |",
                  "|---|---:|---:|"]  # fmt: skip
            L += [
                f"| {c['column']} | {_f(c['shared_share'], 3)} | {_f(c['strongest_real_dependence'], 3)} |"
                for c in gen["columns"][:TOP]
            ]
            if gen.get("factors"):
                L += ["", "Factors (share of the shared variance; columns with |loading| >= 0.2):", ""]
                L += [f"- Factor {fa['factor']} ({_f(fa['share'], 3)}): " + (", ".join(
                    f"{x['column']} {x['loading']:+.2f}" for x in fa["loadings"]) or "no column above 0.2")
                    for fa in gen["factors"]]  # fmt: skip
        L.append("")
    return L
