"""Chained conditional target for the copula backend (``model.copula_target="gradient_boosting"``, the default).

A Gaussian copula captures the target's dependence on the features only through one correlation matrix, which loses
non-linear and threshold relations (e.g. a status column derived from the target). The chained step keeps the
copula's features and replaces the synthetic target with a draw from a conditional model of the target given the
features:

* regression:      ``y = f(x) + r``, ``f`` a shallow, regularised gradient-boosting regressor; ``r`` resampled from
                   ``f``'s OUT-OF-FOLD residuals on the training rows (an honest noise level). Values are clipped to the
                   training range and rounded when the training target is integer-valued.
* classification:  ``y ~ Categorical(p(x))``, ``p`` from a gradient-boosting classifier.

``f`` is fit on the TRAINING rows only, on the preprocessor's encoded features, which do not include the sensitive
attribute: the synthetic label never depends on the sensitive value directly (proxies among the features still act,
as in the real data). The step runs after decoding and before the optional label repair, so the repair sees the
chained labels.

Privacy note: ``f`` is a model of the training rows and the residual pool consists of training residuals; neither is
covered by the latent noise.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import KFold, cross_val_predict

# Shallow and regularised: the aim is a smooth conditional mean, not a memorised training set.
GBM_PARAMS = dict(max_depth=3, max_iter=200, learning_rate=0.05, min_samples_leaf=10, l2_regularization=1.0)


class ChainedTargetModel:
    """Conditional target model fit on the training rows and applied to every sampled table."""

    def __init__(self, seed: int = 0):
        self.seed = int(seed)
        self.model = None
        self.info: dict = {}

    def fit(self, prep, train_df: pd.DataFrame) -> ChainedTargetModel:
        """Fit the conditional target model on the training rows (encoded features, no sensitive attribute)."""
        X = prep.transform_features(train_df)
        self.target_type = prep.target_type
        if self.target_type == "regression":
            y = pd.to_numeric(train_df[prep.spec.label], errors="coerce").to_numpy(float)
            mk = lambda: HistGradientBoostingRegressor(random_state=self.seed, **GBM_PARAMS)
            k = min(5, len(y))
            oof = cross_val_predict(mk(), X, y, cv=KFold(k, shuffle=True, random_state=self.seed))
            self.residuals = (y - oof).astype(float)  # out-of-fold residuals = honest noise level
            self.model = mk().fit(X, y)
            self.y_range = (float(np.nanmin(y)), float(np.nanmax(y)))
            self.integer = bool(np.allclose(y, np.round(y)))
            ss = float(np.sum((y - y.mean()) ** 2)) or 1.0
            self.info = {
                "model": "gradient boosting regressor",
                "out_of_fold_r2": float(1 - np.sum(self.residuals**2) / ss),
                "residual_sd": float(np.std(self.residuals)),
            }
        else:
            y = prep.transform_target(train_df)
            self.n_classes = prep.y_output_dim
            if len(np.unique(y)) < 2:  # a single class: nothing to model
                self.model, self.constant = None, int(y[0])
                self.info = {"model": "constant (single training class)"}
                return self
            self.model = HistGradientBoostingClassifier(random_state=self.seed, **GBM_PARAMS).fit(X, y)
            self.info = {"model": "gradient boosting classifier", "classes": int(self.n_classes)}
        return self

    def apply(self, prep, synthetic: pd.DataFrame, seed: int) -> pd.DataFrame:
        """Return ``synthetic`` with the label column replaced by a conditional draw given its features."""
        rng = np.random.default_rng([int(seed), 6151])
        out = synthetic.copy()
        X = prep.transform_features(synthetic)
        if self.target_type == "regression":
            y = self.model.predict(X) + rng.choice(self.residuals, len(X))
            y = np.clip(y, *self.y_range)
            out[prep.spec.label] = np.round(y).astype(int) if self.integer else y
            return out
        if self.model is None:
            codes = np.full(len(X), self.constant)
        else:
            proba = self.model.predict_proba(X)
            cum = np.cumsum(proba, axis=1)
            draw = (cum < rng.random((len(X), 1))).sum(axis=1)
            codes = self.model.classes_[np.minimum(draw, len(self.model.classes_) - 1)]
        out[prep.spec.label] = prep.decode_target(codes)
        return out
