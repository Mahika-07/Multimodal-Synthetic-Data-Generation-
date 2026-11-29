"""Privacy evaluation: attack-based diagnostics on one dataset/seed.

  * membership inference via distance-to-closest-record (DCR) on the synthetic data,
  * attribute inference (attacker trained on synthetic data, applied to members vs non-members),
  * nearest-neighbour disclosure diagnostics (+ the original implementation's NN distance ratio).

Members = the real records the generator was fit on; non-members = real records it never saw
(the held-out test or validation split). Without non-members no MIA is computed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.neighbors import NearestNeighbors


def record_matrix(prep, df, include_label: bool = True, include_sensitive: bool = True) -> np.ndarray:
    """Encoded feature matrix, optionally with label and sensitive attribute appended (one-hot / scaled)."""
    blocks = [prep.transform_features(df)]
    if include_label:
        y = prep.transform_target(df)
        blocks.append(
            np.eye(prep.y_output_dim, dtype=np.float32)[y]
            if prep.target_type == "classification"
            else y.reshape(-1, 1).astype(np.float32)
        )
    if include_sensitive:
        blocks.append(np.eye(prep.n_sensitive, dtype=np.float32)[prep.transform_sensitive(df)])
    return np.hstack(blocks)


def _nn_dist(ref: np.ndarray, query: np.ndarray, leave_one_out: bool = False) -> np.ndarray:
    k = 2 if leave_one_out else 1
    d, _ = NearestNeighbors(n_neighbors=k).fit(ref).kneighbors(query)
    return d[:, -1]


def _row_keys(df: pd.DataFrame, cols) -> pd.Series:
    d = df[cols].copy()
    for c in cols:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].round(6)
    return pd.util.hash_pandas_object(d.astype(str), index=False)


def nn_disclosure(prep, synth_df, train_df, holdout_df=None) -> dict:
    """Nearest-neighbour disclosure diagnostics on encoded records (euclidean)."""
    if len(train_df) < 3 or len(synth_df) < 1:
        return {"error": "not enough data"}
    Rt, Rs = record_matrix(prep, train_df), record_matrix(prep, synth_df)
    d_ss = _nn_dist(Rt, Rs)
    d_tt = _nn_dist(Rt, Rt, leave_one_out=True)
    out = {
        "median_synth_to_train": float(np.median(d_ss)),
        "p05_synth_to_train": float(np.percentile(d_ss, 5)),
        "median_train_to_train_loo": float(np.median(d_tt)),
        "frac_synth_within_1e-6_of_train": float(np.mean(d_ss < 1e-6)),
        # legacy metric (features only): >=1 'healthier'; unreliable with many duplicate rows
        "privacy_ratio_legacy": float(
            np.median(_nn_dist(prep.transform_features(train_df), prep.transform_features(synth_df)))
            / max(np.median(_nn_dist(prep.transform_features(train_df), prep.transform_features(train_df), True)), 1e-8)
        ),
    }
    common = [c for c in train_df.columns if c in synth_df.columns]
    out["exact_row_match_rate"] = float(_row_keys(synth_df, common).isin(set(_row_keys(train_df, common))).mean())
    if holdout_df is not None and len(holdout_df) >= 3:
        Rh = record_matrix(prep, holdout_df)
        d_ht = _nn_dist(Rt, Rh)
        out["median_holdout_to_train"] = float(np.median(d_ht))
        med_ht = float(np.median(d_ht))
        if med_ht > 1e-8:  # <1: synthetic rows are closer to training rows than unseen real rows are
            out["dcr_ratio_vs_holdout"] = float(np.median(d_ss) / med_ht)
        else:  # most held-out rows duplicate a training row (e.g. COMPAS): ratio undefined
            out["dcr_ratio_vs_holdout"] = None
            out["dcr_ratio_reason"] = (
                "median held-out-to-train distance is 0 (held-out rows duplicate training rows), "
                "so the ratio is undefined"
            )
        out["frac_synth_closer_than_holdout_p05"] = float(np.mean(d_ss < np.percentile(d_ht, 5)))
    return out


def membership_inference(
    prep,
    synth_df,
    members_df,
    nonmembers_df,
    max_samples: int = 2000,
    n_bootstrap: int = 200,
    seed: int = 0,
    raw_sink: dict | None = None,
) -> dict:
    """DCR membership-inference attack: score = -distance to the closest synthetic record.
    AUC 0.5 = attacker no better than chance. ``advantage`` = max(0, 2*AUC-1). A bootstrap CI is
    reported because on small data this attack is very noisy. With ``raw_sink`` the per-record scores and membership
    labels are stored under ``raw_sink["mia"]`` (for the ROC figure; never serialised)."""
    if nonmembers_df is None or len(nonmembers_df) < 5 or len(members_df) < 5:
        return {"error": "need >=5 members and >=5 non-members (held-out real records)"}
    rng = np.random.default_rng(seed)
    m = min(len(members_df), len(nonmembers_df), max_samples)
    mi = rng.choice(len(members_df), m, replace=False)
    ni = rng.choice(len(nonmembers_df), m, replace=False)
    Rs = record_matrix(prep, synth_df)
    nn = NearestNeighbors(n_neighbors=1).fit(Rs)
    s_mem = -nn.kneighbors(record_matrix(prep, members_df.iloc[mi]))[0][:, 0]
    s_non = -nn.kneighbors(record_matrix(prep, nonmembers_df.iloc[ni]))[0][:, 0]
    y = np.r_[np.ones(m), np.zeros(m)]
    sc = np.r_[s_mem, s_non]
    if raw_sink is not None:
        raw_sink["mia"] = {"score": sc, "member": y}
    auc = float(roc_auc_score(y, sc))
    fpr, tpr, _ = roc_curve(y, sc)
    aucs = []
    for _ in range(n_bootstrap):
        a, b = rng.integers(0, m, m), rng.integers(0, m, m)
        aucs.append(roc_auc_score(y, np.r_[s_mem[a], s_non[b]]))
    lo, hi = (float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))) if aucs else (None, None)
    return {
        "attack": "distance-to-closest-synthetic-record",
        "auc": auc,
        "auc_ci95": [lo, hi],
        "advantage": float(max(0.0, 2 * auc - 1)),
        "balanced_accuracy_best_threshold": float(0.5 + 0.5 * np.max(tpr - fpr)),
        "tpr_at_fpr_0.1": float(np.interp(0.1, fpr, tpr)),
        "n_members": int(m),
        "n_nonmembers": int(m),
        "significant_above_chance": bool(lo is not None and lo > 0.5),
        "note": "empirical attack on this split/seed",
    }


def membership_inference_by_group(
    prep,
    synth_df,
    members_df,
    nonmembers_df,
    sensitive: str,
    min_count: int = 15,
    max_samples: int = 5000,
    n_bootstrap: int = 200,
    seed: int = 0,
) -> tuple:
    """Group-conditional membership inference: the same distance-to-closest-synthetic-record attack, with AUC computed
    WITHIN each sensitive group (members of group g vs non-members of group g).

    All available members / non-members are scored (members capped at ``max_samples`` by random subsample); AUC is
    insensitive to the class ratio, so no equal-size subsampling is needed. Groups with fewer than ``min_count``
    members or non-members get ``auc=None`` and a reason. ``auc_gap`` = max - min AUC over eligible groups.

    Returns ``(summary_dict, raw)`` where ``raw`` holds per-record scores for pooling across folds (not serialised)."""
    if nonmembers_df is None or len(nonmembers_df) < 5 or len(members_df) < 5:
        return {"error": "need >=5 members and >=5 non-members"}, None
    rng = np.random.default_rng(seed + 17)
    mem = (
        members_df
        if len(members_df) <= max_samples
        else members_df.iloc[rng.choice(len(members_df), max_samples, replace=False)]
    )
    nn = NearestNeighbors(n_neighbors=1).fit(record_matrix(prep, synth_df))
    s_mem = -nn.kneighbors(record_matrix(prep, mem))[0][:, 0]
    s_non = -nn.kneighbors(record_matrix(prep, nonmembers_df))[0][:, 0]
    g_mem, g_non = mem[sensitive].astype(str).to_numpy(), nonmembers_df[sensitive].astype(str).to_numpy()
    per, eligible = {}, {}
    for g in sorted(set(g_mem) | set(g_non)):
        a, b = s_mem[g_mem == g], s_non[g_non == g]
        row = {"n_members": int(len(a)), "n_nonmembers": int(len(b)), "auc": None, "auc_ci95": None}
        if len(a) < min_count or len(b) < min_count:
            row["reason"] = f"fewer than {min_count} members or non-members in this group"
        else:
            y = np.r_[np.ones(len(a)), np.zeros(len(b))]
            row["auc"] = float(roc_auc_score(y, np.r_[a, b]))
            boots = [
                roc_auc_score(y, np.r_[a[rng.integers(0, len(a), len(a))], b[rng.integers(0, len(b), len(b))]])
                for _ in range(n_bootstrap)
            ]
            if boots:
                row["auc_ci95"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
            row["advantage"] = float(max(0.0, 2 * row["auc"] - 1))
            eligible[g] = row["auc"]
        per[g] = row
    out = {
        "attack": "distance-to-closest-synthetic-record, AUC within each sensitive group",
        "per_group": per,
        "auc_gap": float(max(eligible.values()) - min(eligible.values())) if len(eligible) >= 2 else None,
        "most_exposed_group": max(eligible, key=eligible.get) if len(eligible) >= 2 else None,
        "min_count": min_count,
        "note": "per-group AUCs on small groups are noisy (see CIs); pool across folds for stable estimates",
    }
    if len(eligible) < 2:
        out["reason"] = f"fewer than 2 groups with >= {min_count} members and non-members"
    raw = {
        "score": np.r_[s_mem, s_non],
        "member": np.r_[np.ones(len(s_mem)), np.zeros(len(s_non))],
        "group": np.r_[g_mem, g_non],
    }
    return out, raw


def attribute_inference(
    prep,
    synth_df,
    members_df,
    nonmembers_df,
    target: str = "sensitive",
    seed: int = 0,
    n_bootstrap: int = 200,
    n_estimators: int = 100,
) -> dict:
    """Attacker trains on SYNTHETIC data to predict ``target`` ('sensitive' or 'label') from the other
    attributes and applies it to real members and non-members.
      member_gap          = acc(members) - acc(non-members)  -> individual-level leakage signal
      advantage_over_baseline = acc(non-members) - majority   -> plain statistical inference (not a breach by itself)
    """
    if prep.target_type == "regression" and target == "label":
        return {"error": "label attribute inference only implemented for classification targets"}
    if nonmembers_df is None or len(nonmembers_df) < 5:
        return {"error": "need held-out real non-members"}

    def xy(df):
        base = prep.transform_features(df)
        if target == "sensitive":
            extra = (
                np.eye(prep.y_output_dim, dtype=np.float32)[prep.transform_target(df)]
                if prep.target_type == "classification"
                else prep.transform_target(df).reshape(-1, 1)
            )
            return np.hstack([base, extra]), prep.transform_sensitive(df)
        return np.hstack(
            [base, np.eye(prep.n_sensitive, dtype=np.float32)[prep.transform_sensitive(df)]]
        ), prep.transform_target(df)

    Xs, ys = xy(synth_df)
    Xm, ym = xy(members_df)
    Xn, yn = xy(nonmembers_df)
    clf = RandomForestClassifier(n_estimators=n_estimators, random_state=seed, n_jobs=1).fit(Xs, ys)
    hit_m, hit_n = (clf.predict(Xm) == ym).astype(float), (clf.predict(Xn) == yn).astype(float)
    majority = int(pd.Series(ys).mode().iloc[0])
    base = float(np.mean(yn == majority))
    rng = np.random.default_rng(seed)
    gaps = [
        hit_m[rng.integers(0, len(hit_m), len(hit_m))].mean() - hit_n[rng.integers(0, len(hit_n), len(hit_n))].mean()
        for _ in range(n_bootstrap)
    ]
    gap = float(hit_m.mean() - hit_n.mean())
    lo, hi = (float(np.percentile(gaps, 2.5)), float(np.percentile(gaps, 97.5))) if gaps else (None, None)
    return {
        "target": target,
        "acc_members": float(hit_m.mean()),
        "acc_nonmembers": float(hit_n.mean()),
        "majority_baseline": base,
        "member_gap": gap,
        "member_gap_ci95": [lo, hi],
        "advantage_over_baseline": float(hit_n.mean() - base),
        "n_members": len(hit_m),
        "n_nonmembers": len(hit_n),
        "note": "empirical attack on this split/seed",
    }


THREAT_MODEL = {
    "adversary": "holds the released synthetic table (black box on the generator) and, for the membership attack, "
    "candidate real records",
    "membership_inference": "score = -(distance of a candidate record to its closest synthetic record) in the encoded "
    "feature+label+sensitive space; members = real rows the generator was fit on, non-members = "
    "real rows it never saw (held-out fold); equal-size random subsamples; no attack training, "
    "so no leakage between attack fitting and evaluation. AUC 0.5 = chance; advantage = max(0, 2*AUC-1). "
    "Direction: lower advantage / AUC closer to 0.5 is better.",
    "attribute_inference": "random-forest attacker trained ONLY on synthetic rows to predict the sensitive attribute; "
    "member_gap = accuracy on members - accuracy on non-members (individual-level leakage signal); "
    "advantage_over_baseline is plain statistical inference, not a breach by itself.",
    "nearest_neighbour": "distance to closest training record: synthetic vs held-out real; exact matches counted on "
    "rounded values.",
    "limits": [
        "estimates are noisy on small data (see CIs)",
    ],
}


def privacy_report(
    prep,
    synth_df,
    train_df,
    holdout_df,
    artifacts=None,
    s_train=None,
    max_samples=2000,
    n_bootstrap=200,
    n_estimators=100,
    seed=0,
    min_group_count: int = 15,
    raw_sink: dict = None,
) -> dict:
    """Assemble the privacy section: empirical attacks (MIA, AIA, nearest-neighbour) and the latent-noise audit."""
    empirical: dict = {
        "note": "empirical diagnostics on this split/seed",
        "threat_model": THREAT_MODEL,
    }
    if train_df is None:
        empirical["skipped"] = (
            "training data not available (e.g. loaded model without train_df): MIA/AIA/NN diagnostics skipped"
        )
    else:
        empirical["nn_disclosure"] = nn_disclosure(prep, synth_df, train_df, holdout_df)
        empirical["membership_inference"] = membership_inference(
            prep, synth_df, train_df, holdout_df, max_samples, n_bootstrap, seed, raw_sink
        )
        if not getattr(prep.spec, "sensitive_is_dummy", False):
            grp, raw = membership_inference_by_group(
                prep,
                synth_df,
                train_df,
                holdout_df,
                prep.spec.sensitive,
                min_group_count,
                max(max_samples, 5000),
                n_bootstrap,
                seed,
            )
            empirical["membership_inference_by_group"] = grp
            if raw_sink is not None and raw is not None:
                raw_sink["mia_by_group"] = raw
        empirical["attribute_inference_sensitive"] = attribute_inference(
            prep, synth_df, train_df, holdout_df, "sensitive", seed, n_bootstrap, n_estimators
        )
    if artifacts is not None and "latent_audit" in artifacts:
        empirical["latent_noise_audit"] = artifacts["latent_audit"]  # original implementation's audit (NOT an MIA)
        from .fairness import latent_leakage

        if s_train is not None:
            empirical["attribute_leakage_after_noise"] = latent_leakage(
                artifacts["z_private"], s_train, key="probe_accuracy_after_noise"
            )
        empirical["latent_noise_params"] = artifacts.get("noise_params")
    return {"empirical": empirical}
