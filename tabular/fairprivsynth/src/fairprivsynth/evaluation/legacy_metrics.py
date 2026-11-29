"""The original implementation's OWN metric definitions, reproduced verbatim (``evaluate_fidelity``, ``evaluate_utility``,
``evaluate_fairness``, ``evaluate_privacy``, latent leakage and the in-sample latent 'membership audit').

These are NOT the library's recommended metrics (the library's versions fix several weaknesses); they exist so a
refactored run can be compared number-for-number with the original implementation's published k-fold outputs.
Enabled with ``EvaluationConfig.include_legacy_metrics``.

Verbatim quirks kept on purpose:
  * ``correlation_difference`` is only computed when the table has at least one categorical column and is a
    mean over the FULL matrix including the zero diagonal;
  * utility uses *every* common column (the sensitive attribute is a feature) and label-encodes non-numeric
    columns on real+synthetic jointly (a transductive encoding, harmless for the label-encoding itself);
  * demographic parity compares only the first two groups in order of appearance in the synthetic data;
  * the latent 'membership inference' number is an IN-SAMPLE probe accuracy on real-vs-noised latents.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, mean_squared_error
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import LabelEncoder

from ..privacy.audits import latent_distinguishability_audit
from .fairness import latent_leakage


def _fidelity(real_df, synth_df, prep) -> dict:
    ks = {}
    for col in prep.numeric_cols:
        r = pd.to_numeric(real_df[col], errors="coerce").dropna()
        s = pd.to_numeric(synth_df[col], errors="coerce").dropna()
        if len(r) > 1 and len(s) > 1:
            ks[col] = float(ks_2samp(r, s).statistic)
    out = {"mean_ks": float(np.mean(list(ks.values()))) if ks else None}
    common_cat = [c for c in prep.categorical_maps if c in real_df.columns and c in synth_df.columns]
    num_cols = [c for c in prep.numeric_cols if c in real_df.columns]
    if common_cat and num_cols:
        cr = real_df[num_cols].apply(pd.to_numeric, errors="coerce").corr().fillna(0)
        cs = synth_df[num_cols].apply(pd.to_numeric, errors="coerce").corr().fillna(0)
        out["correlation_difference"] = float(np.abs(cr - cs).mean().mean())
    return out


def _encode_for_ml(real_df, synth_df, feature_cols, label_col):
    r, s = real_df.copy(), synth_df.copy()
    for col in feature_cols + [label_col]:
        if col in r.columns and (
            not pd.api.types.is_numeric_dtype(r[col]) or not pd.api.types.is_numeric_dtype(s[col])
        ):
            le = LabelEncoder().fit(pd.concat([r[col].astype(str), s[col].astype(str)]))
            r[col], s[col] = le.transform(r[col].astype(str)), le.transform(s[col].astype(str))
    return r, s


def _utility(real_df, synth_df, label_col, target_type, seed) -> dict:
    common = [c for c in real_df.columns if c in synth_df.columns and c != label_col]
    r, s = _encode_for_ml(real_df.dropna(subset=[label_col]), synth_df.dropna(subset=[label_col]), common, label_col)
    Xr, yr, Xs, ys = r[common], r[label_col], s[common], s[label_col]
    if target_type == "classification":
        cls, name, score = RandomForestClassifier, "accuracy", accuracy_score
    else:
        cls, name = RandomForestRegressor, "rmse"
        score = lambda yt, yp: float(np.sqrt(mean_squared_error(yt, yp)))
    out = {}
    out[f"tstr_{name}"] = float(score(yr, cls(n_estimators=100, random_state=seed).fit(Xs, ys).predict(Xr)))
    out[f"trts_{name}"] = float(score(ys, cls(n_estimators=100, random_state=seed).fit(Xr, yr).predict(Xs)))
    return out


def _fairness(synth_df, label_col, sensitive_col, target_type) -> dict:
    groups = synth_df[sensitive_col].dropna().unique()
    if len(groups) < 2:
        return {"error": "fewer than 2 groups present"}
    g0, g1 = groups[0], groups[1]
    if target_type == "classification":
        y = synth_df[label_col]
        if not pd.api.types.is_numeric_dtype(y):
            y = pd.Series(LabelEncoder().fit_transform(y.astype(str)), index=synth_df.index)
        return {
            "demographic_parity_diff": float(
                abs(y[synth_df[sensitive_col] == g0].mean() - y[synth_df[sensitive_col] == g1].mean())
            )
        }
    y = pd.to_numeric(synth_df[label_col], errors="coerce")
    return {
        "group_mean_gap_normalized": float(
            abs(y[synth_df[sensitive_col] == g0].mean() - y[synth_df[sensitive_col] == g1].mean()) / (y.std() or 1.0)
        )
    }


def _nn_ratio(x_train, x_synth) -> dict:
    real_to_real, _ = NearestNeighbors(n_neighbors=2).fit(x_train).kneighbors(x_train)
    synth_to_real, _ = NearestNeighbors(n_neighbors=1).fit(x_train).kneighbors(x_synth)
    rn, sn = float(np.median(real_to_real[:, 1])), float(np.median(synth_to_real[:, 0]))
    return {"privacy_ratio": sn / max(rn, 1e-8)}


def compute_legacy_metrics(real_test_df, synth_df, prep, train_df, artifacts, s_train, mode: str, seed: int) -> dict:
    """Flat dict keyed like the original implementation's ``pd.json_normalize(..., sep='.')`` output."""
    spec = prep.spec
    flat = {}
    for k, v in _fidelity(real_test_df, synth_df, prep).items():
        flat[f"fidelity.{k}"] = v
    for k, v in _utility(real_test_df, synth_df, spec.label, prep.target_type, seed).items():
        flat[f"utility.{k}"] = v
    x_train, x_synth = prep.transform_features(train_df), prep.transform_features(synth_df)
    flat["privacy_nn_distance_ratio.privacy_ratio"] = _nn_ratio(x_train, x_synth)["privacy_ratio"]
    if mode in ("fairness", "both"):
        for k, v in _fairness(synth_df, spec.label, spec.sensitive, prep.target_type).items():
            flat[f"fairness.{k}"] = v
        ll = latent_leakage(artifacts["z_raw"], s_train) if artifacts and s_train is not None else {}
        for k, v in ll.items():
            flat[f"latent_leakage_baseline.{k}"] = v
    if mode in ("privacy", "both") and artifacts and "z_private" in artifacts:
        au = latent_distinguishability_audit(
            artifacts["z_raw"], artifacts["z_private"], cv=0
        )  # in-sample, as originally defined
        flat["membership_inference.membership_inference_acc"] = au["membership_inference_acc"]
        flat["membership_inference.avg_latent_displacement"] = au["avg_latent_displacement"]
        flat["membership_inference.attacker_advantage"] = au["attacker_advantage"]
        ll = (
            latent_leakage(artifacts["z_private"], s_train, key="probe_accuracy_after_noise")
            if s_train is not None
            else {}
        )
        for k, v in ll.items():
            flat[f"attribute_leakage_after_noise.{k}"] = v
    return {
        k: (None if (isinstance(v, float) and np.isnan(v)) else v) for k, v in flat.items() if not isinstance(v, str)
    }
