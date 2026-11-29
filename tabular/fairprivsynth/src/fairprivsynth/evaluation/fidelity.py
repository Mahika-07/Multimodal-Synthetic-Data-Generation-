"""Statistical fidelity: KS / Wasserstein (numeric), TVD / Jensen-Shannon (categorical), correlation preservation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp, wasserstein_distance

from ..utils import cramers_v


def _dist(real: pd.Series, synth: pd.Series):
    r = real.fillna("__missing__").astype(str).value_counts(normalize=True)
    s = synth.fillna("__missing__").astype(str).value_counts(normalize=True)
    idx = r.index.union(s.index)
    return r.reindex(idx, fill_value=0.0).to_numpy(), s.reindex(idx, fill_value=0.0).to_numpy()


def categorical_distance(real: pd.Series, synth: pd.Series) -> dict:
    """Total variation and Jensen-Shannon distance between two categorical distributions."""
    p, q = _dist(real, synth)
    return {
        "tvd": float(0.5 * np.abs(p - q).sum()),
        "js_distance": float(jensenshannon(p, q, base=2)) if len(p) > 1 else 0.0,
    }


def correlation_preservation(real: pd.DataFrame, synth: pd.DataFrame, cols: list) -> dict:
    """Mean absolute difference of the upper-triangle Pearson correlations of ``cols``."""
    if len(cols) < 2:
        return {}
    cr = real[cols].apply(pd.to_numeric, errors="coerce").corr().fillna(0).to_numpy()
    cs = synth[cols].apply(pd.to_numeric, errors="coerce").corr().fillna(0).to_numpy()
    diff = np.abs(cr - cs)
    iu = np.triu_indices(len(cols), k=1)
    return {
        "correlation_difference": float(diff[iu].mean()),
        "max_correlation_difference": float(diff[iu].max()),
        # original implementation's value: mean over the FULL matrix incl. the zero diagonal (dilutes by (d-1)/d)
        "correlation_difference_legacy": float(diff.mean()),
    }


def _pattern_keys(df: pd.DataFrame, cols: list) -> pd.Series:
    return df[cols].isna().astype(int).astype(str).agg("".join, axis=1) if cols else pd.Series([""] * len(df))


def missingness_pattern_tvd(real_df: pd.DataFrame, synth_df: pd.DataFrame, cols: list) -> float | None:
    """TVD between the distributions of row-level missingness patterns (which columns are NaN together)."""
    cols = [c for c in cols if c in real_df and c in synth_df]
    if not cols or len(real_df) == 0 or len(synth_df) == 0:
        return None
    r = _pattern_keys(real_df, cols).value_counts(normalize=True)
    s = _pattern_keys(synth_df, cols).value_counts(normalize=True)
    idx = r.index.union(s.index)
    return float(0.5 * np.abs(r.reindex(idx, fill_value=0.0) - s.reindex(idx, fill_value=0.0)).sum())


def duplicate_rate(df: pd.DataFrame, cols: list | None = None) -> float | None:
    """Fraction of rows that duplicate an earlier row (floats rounded to 6 decimals, NaN == NaN)."""
    if len(df) == 0:
        return None
    d = df[cols] if cols else df
    d = d.copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].round(6)
    return float(d.astype(str).duplicated().mean())


def fidelity_report(real_df, synth_df, prep, spec, max_assoc_cols: int = 30) -> dict:
    """Two-sample fidelity of ``synth_df`` against ``real_df``.

    The evaluation passes the held-out real rows as ``real_df`` (and, under ``fidelity["vs_train"]``, the training
    rows). KS / Wasserstein are computed on continuous columns; TVD / Jensen-Shannon on categorical and ordinal
    columns plus the sensitive attribute and a classification label.
    """
    out: dict = {
        "ks_statistics": {},
        "wasserstein": {},
        "categorical": {},
        "compared": {"sample_a": f"real (n={len(real_df)})", "sample_b": f"synthetic (n={len(synth_df)})"},
    }
    for col in prep.numeric_cols:
        r = pd.to_numeric(real_df[col], errors="coerce").dropna()
        s = pd.to_numeric(synth_df[col], errors="coerce").dropna()
        if len(r) > 1 and len(s) > 1:
            out["ks_statistics"][col] = float(ks_2samp(r, s).statistic)
            out["wasserstein"][col] = float(wasserstein_distance(r, s))
    out["mean_ks"] = float(np.mean(list(out["ks_statistics"].values()))) if out["ks_statistics"] else None
    out["max_ks"] = float(np.max(list(out["ks_statistics"].values()))) if out["ks_statistics"] else None

    cat_cols = [c for c in list(prep.categorical_maps) + list(prep.ordinal_maps) if c in real_df and c in synth_df]
    extra = ([spec.sensitive] if not spec.sensitive_is_dummy else []) + (
        [spec.label] if (prep.target_type == "classification" and not spec.label_is_dummy) else []
    )
    for c in cat_cols + extra:
        out["categorical"][c] = categorical_distance(real_df[c], synth_df[c])
    tv = [v["tvd"] for v in out["categorical"].values()]
    out["mean_tvd"] = float(np.mean(tv)) if tv else None
    out["mean_js_distance"] = float(np.mean([v["js_distance"] for v in out["categorical"].values()])) if tv else None
    if prep.target_type == "regression" and not spec.label_is_dummy:
        yr, ys = (
            pd.to_numeric(real_df[spec.label], errors="coerce").dropna(),
            pd.to_numeric(synth_df[spec.label], errors="coerce").dropna(),
        )
        if len(yr) > 1 and len(ys) > 1:
            out["label_ks"] = float(ks_2samp(yr, ys).statistic)

    out.update(correlation_preservation(real_df, synth_df, [c for c in prep.numeric_cols if c in synth_df]))
    # categorical association (Cramer's V) preservation, capped for cost
    acols = (cat_cols + extra)[:max_assoc_cols]
    if len(acols) >= 2:
        diffs = []
        for i, a in enumerate(acols):
            for b in acols[i + 1 :]:
                diffs.append(
                    abs(
                        cramers_v(real_df[a].fillna("__missing__"), real_df[b].fillna("__missing__"))
                        - cramers_v(synth_df[a].fillna("__missing__"), synth_df[b].fillna("__missing__"))
                    )
                )
        out["cramers_v_difference"] = float(np.mean(diffs))
    feat_cols = [c for c in prep.output_columns if c in real_df and c in synth_df]
    out["missingness_pattern_tvd"] = missingness_pattern_tvd(real_df, synth_df, feat_cols)
    out["column_missing_rate_difference"] = {
        c: float(abs(real_df[c].isna().mean() - synth_df[c].isna().mean()))
        for c in feat_cols
        if real_df[c].isna().any() or synth_df[c].isna().any()
    }
    out["n_numeric_columns"], out["n_categorical_columns"] = len(out["ks_statistics"]), len(out["categorical"])
    return out


def subgroup_fidelity(real_df, synth_df, prep, spec, min_count: int = 20) -> dict:
    """Mean KS between synthetic and real rows *within* each sensitive group."""
    if spec.sensitive_is_dummy:
        return {"status": "not_applicable", "reason": "no sensitive attribute declared"}
    res = {}
    for g in real_df[spec.sensitive].dropna().unique():
        r, s = real_df[real_df[spec.sensitive] == g], synth_df[synth_df[spec.sensitive] == g]
        if len(r) < min_count or len(s) < min_count:
            res[str(g)] = {"n_real": int(len(r)), "n_synth": int(len(s)), "mean_ks": None, "note": "too few rows"}
            continue
        ks = [
            ks_2samp(
                pd.to_numeric(r[c], errors="coerce").dropna(), pd.to_numeric(s[c], errors="coerce").dropna()
            ).statistic
            for c in prep.numeric_cols
            if c in r and c in s and r[c].notna().sum() > 1 and s[c].notna().sum() > 1
        ]
        res[str(g)] = {"n_real": int(len(r)), "n_synth": int(len(s)), "mean_ks": float(np.mean(ks)) if ks else None}
    return res


def sensitive_consistency(prep, train_df, holdout_df, synth_df, seed: int = 0, n_estimators: int = 100) -> dict:
    """Does each synthetic row's sensitive value agree with its other columns the way real rows do?

    A random forest trained on REAL training rows predicts the sensitive attribute from the features and the label.
    ``synthetic`` = its accuracy on synthetic rows (against their own sensitive value); ``real_holdout`` = its
    accuracy on held-out real rows (the reference). A synthetic value far below the reference means rows whose
    proxies contradict their sensitive value (e.g. German Attribute9 vs sex)."""
    from sklearn.ensemble import RandomForestClassifier

    def xy(df):
        X = prep.transform_features(df)
        if prep.target_type == "classification":
            X = np.hstack([X, np.eye(prep.y_output_dim, dtype=np.float32)[prep.transform_target(df)]])
        else:
            X = np.hstack([X, prep.transform_target(df).reshape(-1, 1)])
        return X, prep.transform_sensitive(df)

    Xt, st = xy(train_df)
    if len(np.unique(st)) < 2:
        return {"synthetic": None, "real_holdout": None, "reason": "fewer than 2 groups in the training rows"}
    clf = RandomForestClassifier(n_estimators=n_estimators, random_state=seed, n_jobs=1).fit(Xt, st)
    Xs, ss = xy(synth_df)
    Xh, sh = xy(holdout_df)
    return {
        "synthetic": float((clf.predict(Xs) == ss).mean()),
        "real_holdout": float((clf.predict(Xh) == sh).mean()),
        "model": "random forest trained on real training rows (features + label -> sensitive)",
    }
