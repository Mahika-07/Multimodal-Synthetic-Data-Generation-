"""Post-generation, proxy-aware label repair (``generation.label_repair = "proxy"``).

Why: models trained on synthetic data inherit group disparities through *proxy* features (e.g. marital status for
sex), even when the synthetic sensitive value itself carries no information about the label. Repairing labels
by the synthetic sensitive value therefore does nothing when that value is sampled independently
(``sensitive_strategy="marginal"``); repairing by the group the *features* point to does.

Procedure for one synthetic table (binary label):

1. ``g(x)``: a gradient-boosting classifier trained at fit time on the TRAINING rows (features -> sensitive value);
   each synthetic row is assigned to its most likely group (hard assignment).
2. ``p``: cross-fitted P(y = 1 | x, s) on the synthetic table itself (2 folds; no row is scored by a model that saw
   it).
3. Quantile alignment (Krchova et al., 2023): within each predicted group, every score is mapped to the pooled
   score distribution at the same within-group quantile, ``p' = (1 - lambda) p + lambda Q_pooled(F_group(p))``.
4. Labels are redrawn at random from ``p'``.

``lambda = generation.label_repair_strength``: 0 leaves labels unchanged in expectation, 1 equalises the group-wise
score distributions, > 1 over-corrects. Validated (pre-registered, seeds 7 and 123) on Adult and COMPAS with the
other options of the ``vae`` preset: lower downstream demographic parity and equalized odds gaps in 10/10
seed x fold pairs; the AUC cost was 0.008 on Adult and 0.039 on COMPAS. It does not help when the downstream
gaps are already small (German).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold

from ..exceptions import ConfigError


def quantile_align(p: np.ndarray, groups: np.ndarray, strength: float) -> np.ndarray:
    """Move each group's score distribution towards the pooled one (``strength`` = lambda)."""
    p = np.asarray(p, dtype=float)
    pooled = np.sort(p)
    target = p.copy()
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        if len(idx) < 2:
            continue
        order = idx[np.argsort(p[idx], kind="stable")]
        q = (np.arange(len(order)) + 0.5) / len(order)  # within-group mid-rank quantiles
        target[order] = np.quantile(pooled, q)
    return np.clip((1 - strength) * p + strength * target, 0.0, 1.0)


class ProxyLabelRepair:
    """Fit on training rows (group predictor), apply to synthetic tables (see module docstring)."""

    def __init__(self, strength: float = 1.0, seed: int = 0):
        self.strength = float(strength)
        self.seed = int(seed)
        self.group_model = None

    def fit(self, prep, train_df: pd.DataFrame) -> ProxyLabelRepair:
        """Fit the group predictor (features -> sensitive value) on the training rows.

        Raises:
            ConfigError: If the label is not binary or fewer than two groups are present.
        """
        if prep.target_type != "classification" or prep.y_output_dim != 2:
            raise ConfigError(
                "generation.label_repair='proxy' needs a binary classification label "
                f"(got {prep.target_type} with {prep.y_output_dim} classes)"
            )
        s = prep.transform_sensitive(train_df)
        if len(np.unique(s)) < 2:
            raise ConfigError(
                "generation.label_repair='proxy' needs at least two sensitive groups in the training rows"
            )
        self.group_model = HistGradientBoostingClassifier(random_state=self.seed).fit(
            prep.transform_features(train_df), s
        )
        return self

    def _scores(self, X: np.ndarray, y: np.ndarray, seed: int) -> np.ndarray:
        """Cross-fitted P(y = 1 | x, s); falls back to the observed labels when a class is too rare to cross-fit."""
        counts = np.bincount(y, minlength=2)
        if counts.min() < 2:
            return y.astype(float)
        p = np.zeros(len(y))
        for tr, te in StratifiedKFold(2, shuffle=True, random_state=seed).split(X, y):
            m = HistGradientBoostingClassifier(random_state=seed).fit(X[tr], y[tr])
            p[te] = m.predict_proba(X[te])[:, 1]
        return p

    def apply(self, prep, synthetic: pd.DataFrame, positive_index: int, seed: int) -> tuple:
        """Return ``(repaired_table, info)``; only the label column changes."""
        if self.group_model is None:
            raise ConfigError("ProxyLabelRepair.apply called before fit")
        X = prep.transform_features(synthetic)
        y = (prep.transform_target(synthetic) == positive_index).astype(int)
        s = prep.transform_sensitive(synthetic)
        Xs = np.hstack([X, np.eye(prep.n_sensitive, dtype=np.float32)[s]])
        p = self._scores(Xs, y, seed)
        groups = self.group_model.predict(X)
        p_new = quantile_align(p, groups, self.strength)
        y_new = (np.random.default_rng([seed, 9973]).random(len(p_new)) < p_new).astype(int)
        codes = np.where(y_new == 1, positive_index, 1 - positive_index)
        out = synthetic.copy()
        out[prep.spec.label] = prep.decode_target(codes)
        info = {
            "method": "proxy",
            "strength": self.strength,
            "flipped_share": float((y_new != y).mean()),
            "predicted_group_counts": {
                str(prep.sensitive_categories[int(g)]): int((groups == g).sum()) for g in np.unique(groups)
            },
        }
        return out, info
