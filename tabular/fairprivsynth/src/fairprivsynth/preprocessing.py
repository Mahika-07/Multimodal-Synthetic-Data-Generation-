"""Adaptive preprocessor (ported from the original implementation's ``AdaptivePreprocessor``).

Fit on the training split only. Tiered missingness policy:
  * 0% missing            -> used as-is
  * 0 < missing <= high   -> MICE-imputed (numeric) or '__missing__' category + missingness indicator
  * missing > high        -> dropped (unless preprocessing.keep_high_missing_columns)

Differences from the original implementation (all deliberate):
  * unseen categories encode to an all-zero block instead of silently becoming category 0;
  * decoded labels / sensitive values are cast back to the original numeric dtype;
  * ``decode_features`` can clip to the fit-time range, round integer columns and either re-insert NaN where the
    decoded missing-indicator fires, or (default) emit complete rows: numeric values stay imputed and a categorical
    '__missing__' level is replaced by the most likely observed category;
  * no global config: everything comes from the profile / seed it is given.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer

from .exceptions import SpecError
from .profiling import DatasetProfile


class AdaptivePreprocessor:
    """Encodes a table to a numeric matrix and decodes generator output back to a table.

    Fit on the training rows only. Continuous columns are MICE-imputed (when needed) and standardised, with a
    missing indicator per column that had gaps; ordinal columns become a level index scaled to [0, 1]; categorical
    columns are one-hot encoded (an unseen category encodes to an all-zero block). Decoding restores the original
    column order and value types. Instances are pickled into saved models.

    Args:
        profile: Profile of the training rows (column kinds and missingness plan).
        seed: Seed of the imputer.
    """

    def __init__(self, profile: DatasetProfile, seed: int = 42):
        self.profile = profile
        self.spec = profile.spec
        self.seed = seed
        self.numeric_imputer = None
        self.numeric_cols: list = []
        self.numeric_means = None
        self.numeric_stds = None
        self.categorical_maps: dict = {}
        self.ordinal_maps: dict = {}
        self.feature_columns: list = []
        self.encoded_columns_order: list = []
        self.label_categories = None
        self.target_mean = None
        self.target_std = None
        self.sensitive_categories = None
        self._numeric_missing_cols: list = []
        self.numeric_ranges: dict = {}
        self.numeric_quantiles: dict = {}  # training quantile grids (marginal calibration)
        self.integer_cols: set = set()
        self.numeric_decimals: dict = {}  # col -> decimals the training values use (marginal calibration rounds to it)
        self.output_columns: list = []
        self.category_originals: dict = {}  # col -> {str(value): original python value} (categorical + ordinal)
        self.column_dtypes: dict = {}  # col -> dtype string at fit time (reported, used to restore types)
        self._fitted = False

    # ------------------------------------------------------------------------------- fit
    def fit(self, df: pd.DataFrame) -> AdaptivePreprocessor:
        """Learn encodings, imputer, scaling, ranges and category lists from the training rows."""
        spec, profile, cfg = self.spec, self.profile, self.profile.cfg
        df = df.copy()
        if cfg.restrict_to_complete_cases:
            kept = [c for c, p in profile.column_plans.items() if p.tier != "drop"]
            df = df.dropna(subset=kept)

        self.feature_columns = [
            c for c in df.columns if c not in (spec.label, spec.sensitive) and c not in profile.dropped_columns
        ]
        keep = set(self.feature_columns) | {spec.label, spec.sensitive}
        self.output_columns = [c for c in df.columns if c in keep]  # original column order
        self.numeric_cols = [c for c in self.feature_columns if profile.column_plans[c].kind == "continuous"]
        categorical_cols = [c for c in self.feature_columns if profile.column_plans[c].kind == "categorical"]
        ordinal_cols = [c for c in self.feature_columns if profile.column_plans[c].kind == "ordinal"]

        if self.numeric_cols:
            numeric_df = df[self.numeric_cols].apply(pd.to_numeric, errors="coerce")
            has_missing = numeric_df.isna().any()
            if has_missing.any():
                self.numeric_imputer = IterativeImputer(random_state=self.seed, max_iter=cfg.mice_max_iter)
                imputed = self.numeric_imputer.fit_transform(numeric_df)
            else:
                imputed = numeric_df.to_numpy(dtype=np.float32)
            self._numeric_missing_cols = list(numeric_df.columns[has_missing])
            self.numeric_means = np.nanmean(imputed, axis=0)
            self.numeric_stds = np.nanstd(imputed, axis=0)
            self.numeric_stds[self.numeric_stds < 1e-8] = 1.0
            for c in self.numeric_cols:
                v = numeric_df[c].dropna()
                if len(v):
                    self.numeric_ranges[c] = (float(v.min()), float(v.max()))
                    self.numeric_quantiles[c] = np.quantile(v.to_numpy(float), np.linspace(0, 1, min(len(v), 1001)))
                    if np.all(np.isclose(v, np.round(v))):
                        self.integer_cols.add(c)
                    dec = _decimals(v.to_numpy(float))
                    if dec is not None:
                        self.numeric_decimals[c] = dec
            for c, (lo, hi) in spec.domain_constraints.items():  # public bounds override data bounds
                if c in self.numeric_cols:
                    d_lo, d_hi = self.numeric_ranges.get(c, (-np.inf, np.inf))
                    self.numeric_ranges[c] = (d_lo if lo is None else float(lo), d_hi if hi is None else float(hi))
        else:
            self.numeric_means = np.array([], dtype=np.float32)
            self.numeric_stds = np.array([], dtype=np.float32)

        for col in categorical_cols:
            self.categorical_maps[col] = sorted(df[col].fillna("__missing__").astype(str).unique().tolist())
            self.category_originals[col] = {str(v): v for v in df[col].dropna().unique()}
        self.column_dtypes = {c: str(df[c].dtype) for c in df.columns if c in keep}

        for col in ordinal_cols:
            vals = df[col].dropna()
            levels = spec.ordinal_levels(col)
            if levels is not None:  # explicit, user-declared order
                declared = {str(v): v for v in levels}
                unknown = sorted(set(vals.astype(str)) - set(declared))
                if unknown:
                    raise SpecError(
                        f"ordinal column {col!r}: values {unknown[:5]} are not among the declared levels {list(levels)}"
                    )
                self.ordinal_maps[col] = {str(v): i for i, v in enumerate(levels)}
                self.category_originals[col] = declared
            else:  # order inferred (original behaviour)
                try:
                    uniq_sorted = sorted(vals.unique(), key=lambda v: float(v))
                except (ValueError, TypeError):
                    uniq_sorted = sorted(vals.astype(str).unique())
                self.ordinal_maps[col] = {str(v): i for i, v in enumerate(uniq_sorted)}
                self.category_originals[col] = {str(v): v for v in uniq_sorted}

        self.target_type = profile.target_type
        if self.target_type == "regression":
            y = pd.to_numeric(df[spec.label], errors="coerce")
            self.target_mean = float(y.mean())
            self.target_std = float(y.std(ddof=0)) or 1.0
        else:
            self.label_categories = sorted(df[spec.label].fillna("__missing__").astype(str).unique().tolist())
        self.sensitive_categories = sorted(df[spec.sensitive].fillna("__missing__").astype(str).unique().tolist())

        self._label_numeric = pd.api.types.is_numeric_dtype(df[spec.label])
        self._label_int = pd.api.types.is_integer_dtype(df[spec.label])
        self._sens_numeric = pd.api.types.is_numeric_dtype(df[spec.sensitive])
        self._sens_int = pd.api.types.is_integer_dtype(df[spec.sensitive])

        self.encoded_columns_order = []
        for col in self.numeric_cols:
            self.encoded_columns_order.append(col)
            if col in self._numeric_missing_cols:
                self.encoded_columns_order.append(f"{col}_missing")
        self.encoded_columns_order.extend(ordinal_cols)
        for col in categorical_cols:
            self.encoded_columns_order.extend(f"{col}={cat}" for cat in self.categorical_maps[col])
        self._fitted = True
        return self

    # --------------------------------------------------------------------------- encoding
    def transform_features(self, df: pd.DataFrame) -> np.ndarray:
        """Encode the feature columns of ``df`` (fit-time statistics only)."""
        blocks = []
        if self.numeric_cols:
            numeric_df = df[self.numeric_cols].apply(pd.to_numeric, errors="coerce")
            missing_mask = numeric_df.isna().to_numpy(dtype=np.float32)
            imputed = (
                self.numeric_imputer.transform(numeric_df)
                if self.numeric_imputer is not None
                else numeric_df.to_numpy(dtype=np.float32)
            )
            # fit-time mean/std: encoding and decoding are exact inverses and every split shares one scale
            scaled = (imputed - self.numeric_means) / self.numeric_stds
            for j, col in enumerate(self.numeric_cols):
                blocks.append(scaled[:, [j]].astype(np.float32))
                if col in self._numeric_missing_cols:
                    blocks.append(missing_mask[:, [j]])
        for col, mapping in self.ordinal_maps.items():
            vals = (
                df[col]
                .astype(object)
                .where(df[col].notna(), None)
                .map(lambda v: mapping.get(str(v)) if v is not None else None)
            )
            vals = pd.to_numeric(vals, errors="coerce").fillna(np.nanmedian(list(mapping.values())) if mapping else 0)
            blocks.append((vals.to_numpy(dtype=np.float32) / max(len(mapping) - 1, 1)).reshape(-1, 1))
        for col, cats in self.categorical_maps.items():
            vals = df[col].fillna("__missing__").astype(str)
            idx = vals.map({c: i for i, c in enumerate(cats)})
            out = np.zeros((len(df), len(cats)), dtype=np.float32)
            known = idx.notna().to_numpy()  # unseen category -> all-zero block (not category 0)
            out[np.flatnonzero(known), idx[known].astype(int).to_numpy()] = 1.0
            blocks.append(out)
        if not blocks:
            return np.empty((len(df), 0), dtype=np.float32)
        return np.hstack(blocks).astype(np.float32)

    def transform_target(self, df: pd.DataFrame) -> np.ndarray:
        """Encode the label: class index, or standardised value for regression."""
        if self.target_type == "regression":
            y = pd.to_numeric(df[self.spec.label], errors="coerce").fillna(self.target_mean)
            return ((y - self.target_mean) / self.target_std).to_numpy(dtype=np.float32)
        vals = df[self.spec.label].fillna("__missing__").astype(str)
        mapping = {c: i for i, c in enumerate(self.label_categories)}
        return vals.map(mapping).fillna(0).astype(int).to_numpy()

    def transform_sensitive(self, df: pd.DataFrame) -> np.ndarray:
        """Encode the sensitive attribute as a group index."""
        vals = df[self.spec.sensitive].fillna("__missing__").astype(str)
        mapping = {c: i for i, c in enumerate(self.sensitive_categories)}
        return vals.map(mapping).fillna(0).astype(int).to_numpy()

    def transform_all(self, df: pd.DataFrame):
        """``(features, target, sensitive)`` encodings of ``df``."""
        return self.transform_features(df), self.transform_target(df), self.transform_sensitive(df)

    # --------------------------------------------------------------------------- decoding
    def decode_features(
        self, x: np.ndarray, enforce_domain: bool = True, restore_missingness: bool = True
    ) -> pd.DataFrame:
        """Decode generator output to feature columns (optionally clipping/rounding and restoring NaN)."""
        data, ptr = {}, 0
        for j, col in enumerate(self.numeric_cols):
            vals = x[:, ptr] * self.numeric_stds[j] + self.numeric_means[j]
            ptr += 1
            has_ind = col in self._numeric_missing_cols
            miss = (x[:, ptr] > 0) if (has_ind and restore_missingness) else None
            if has_ind:
                ptr += 1
            if enforce_domain:
                if col in self.numeric_ranges:
                    lo, hi = self.numeric_ranges[col]
                    vals = np.clip(vals, lo, hi)
                if col in self.integer_cols:
                    vals = np.round(vals)
            vals = vals.astype(float)
            if miss is not None:
                vals[miss] = np.nan
            if col in self.integer_cols and enforce_domain and not np.isnan(vals).any():
                vals = vals.astype(np.int64)
            data[col] = vals
        for col, mapping in self.ordinal_maps.items():
            n_levels = max(len(mapping) - 1, 1)
            inv_map = {i: v for v, i in mapping.items()}
            idx = np.clip(np.round(x[:, ptr] * n_levels), 0, len(mapping) - 1).astype(int)
            data[col] = self._restore_values(col, [inv_map[i] for i in idx])
            ptr += 1
        for col, cats in self.categorical_maps.items():
            width = len(cats)
            block = np.asarray(x[:, ptr : ptr + width], dtype=float).copy()
            if not restore_missingness and "__missing__" in cats and width > 1:
                block[:, cats.index("__missing__")] = -np.inf  # never emit the missing placeholder as a value
            idx = np.argmax(block, axis=1)
            arr = np.asarray(cats, dtype=object)[np.clip(idx, 0, width - 1)]
            if restore_missingness:
                arr[arr == "__missing__"] = np.nan
            data[col] = self._restore_values(col, arr)
            ptr += width
        return pd.DataFrame(data)

    def calibrate_marginals(self, feats: pd.DataFrame, rng: np.random.Generator | None = None) -> pd.DataFrame:
        """Map each numeric feature column onto its training distribution by rank (``generation.marginal_calibration``).
        The k-th smallest of n values becomes the training quantile at (k + 0.5) / n. Equal values are ranked in random
        order (``rng``), not by row position. Missing values stay missing, integer columns are rounded and other columns
        are rounded to the number of decimals the training values use."""
        grids = getattr(self, "numeric_quantiles", None)
        if grids is None:
            raise SpecError("this preprocessor was fitted before marginal calibration existed (< 0.5.2); refit it")
        rng = np.random.default_rng(0) if rng is None else rng
        decimals = getattr(self, "numeric_decimals", {})  # absent in models saved by older versions
        out = feats.copy()
        for col in self.numeric_cols:
            if col not in grids or col not in out:
                continue
            v = pd.to_numeric(out[col], errors="coerce").to_numpy(float)
            ok = ~np.isnan(v)
            n = int(ok.sum())
            if n == 0:
                continue
            order = np.lexsort((rng.random(n), v[ok]))  # sort by value; ties in random order
            q = (np.arange(n) + 0.5) / n
            grid = grids[col]
            new = np.empty(n)
            new[order] = np.interp(q, np.linspace(0, 1, len(grid)), grid)
            if col in self.numeric_ranges:
                new = np.clip(new, *self.numeric_ranges[col])
            res = v.copy()
            res[ok] = new
            if col in self.integer_cols:
                res[ok] = np.round(res[ok])
                out[col] = res.astype(np.int64) if ok.all() else res
            else:
                if col in decimals:
                    res[ok] = np.round(res[ok], decimals[col])
                out[col] = res
        return out

    def _restore_values(self, col: str, values) -> np.ndarray:
        """Map decoded category strings back to the original Python values (ints stay ints, bools stay bools)."""
        orig = self.category_originals.get(col, {})
        out = [orig.get(v, v) if isinstance(v, str) else v for v in values]
        ser = pd.Series(out, dtype=object)
        notna = ser.dropna()
        if len(notna) and all(isinstance(v, (bool, np.bool_)) for v in notna):
            return ser.astype(object).to_numpy() if ser.isna().any() else ser.astype(bool).to_numpy()
        if len(notna) and all(isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_)) for v in notna):
            return ser.astype("float64").to_numpy() if ser.isna().any() else ser.astype("int64").to_numpy()
        if len(notna) and all(
            isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_)) for v in notna
        ):
            return ser.astype("float64").to_numpy()
        return ser.to_numpy(dtype=object)

    def unseen_summary(self, df: pd.DataFrame) -> dict:
        """Per-column count of non-missing values in ``df`` that were never seen at fit time (categorical /
        ordinal).  Unseen categories encode to an all-zero block; this makes that visible instead of silent."""
        out = {}
        for col, cats in self.categorical_maps.items():
            if col in df:
                known = set(cats)
                n = int((df[col].dropna().astype(str).map(lambda v: v not in known)).sum())
                if n:
                    out[col] = n
        for col, mp in self.ordinal_maps.items():
            if col in df:
                n = int((df[col].dropna().astype(str).map(lambda v: v not in mp)).sum())
                if n:
                    out[col] = n
        return out

    @staticmethod
    def _restore_dtype(arr, numeric: bool, integer: bool):
        if not numeric:
            return arr
        num = pd.to_numeric(pd.Series(arr), errors="coerce")
        return num.astype(int).to_numpy() if (integer and num.notna().all()) else num.to_numpy()

    def decode_target(self, y):
        """Decode label indices / standardised values to the original label values and dtype."""
        if self.target_type == "regression":
            return np.asarray(y, dtype=float) * self.target_std + self.target_mean
        cats = np.asarray(self.label_categories, dtype=object)
        out = cats[np.clip(np.asarray(y).astype(int), 0, len(cats) - 1)]
        return self._restore_dtype(out, self._label_numeric, self._label_int)

    def decode_sensitive(self, s):
        """Decode group indices to the original sensitive values and dtype."""
        cats = np.asarray(self.sensitive_categories, dtype=object)
        out = cats[np.clip(np.asarray(s).astype(int), 0, len(cats) - 1)]
        return self._restore_dtype(out, self._sens_numeric, self._sens_int)

    def assemble(self, features: pd.DataFrame, y, s) -> pd.DataFrame:
        """Decoded features + label + sensitive in the original column order."""
        df = features.copy()
        df[self.spec.label] = self.decode_target(y)
        df[self.spec.sensitive] = self.decode_sensitive(s)
        return df[[c for c in self.output_columns if c in df.columns]].reset_index(drop=True)

    # ------------------------------------------------------------------ layout properties
    @property
    def input_dim(self) -> int:
        """Width of the encoded feature vector."""
        return len(self.encoded_columns_order)

    @property
    def y_output_dim(self) -> int:
        """Number of classes (1 for regression)."""
        return len(self.label_categories) if self.target_type == "classification" else 1

    @property
    def n_sensitive(self) -> int:
        """Number of sensitive groups seen at fit time."""
        return len(self.sensitive_categories)

    def _numeric_width(self) -> int:
        return len(self.numeric_cols) + len(self._numeric_missing_cols)

    @property
    def continuous_indices(self) -> list:
        """Positions of continuous values in the encoded vector."""
        idx, ptr = [], 0
        for col in self.numeric_cols:
            idx.append(ptr)
            ptr += 1 + (col in self._numeric_missing_cols)
        return idx

    @property
    def missing_indicator_indices(self) -> list:
        """Positions of missing-value indicators in the encoded vector."""
        idx, ptr = [], 0
        for col in self.numeric_cols:
            ptr += 1
            if col in self._numeric_missing_cols:
                idx.append(ptr)
                ptr += 1
        return idx

    @property
    def ordinal_indices(self) -> list:
        """Positions of ordinal values in the encoded vector."""
        start = self._numeric_width()
        return list(range(start, start + len(self.ordinal_maps)))

    @property
    def categorical_slices(self) -> list:
        """Slices of the one-hot blocks in the encoded vector."""
        ptr = self._numeric_width() + len(self.ordinal_maps)
        slices = []
        for cats in self.categorical_maps.values():
            slices.append(slice(ptr, ptr + len(cats)))
            ptr += len(cats)
        return slices


def _decimals(values: np.ndarray, max_decimals: int = 6) -> int | None:
    """Smallest number of decimals (at most ``max_decimals``) that reproduces every value, or ``None``."""
    for d in range(max_decimals + 1):
        if np.allclose(values, np.round(values, d), rtol=0, atol=1e-6):
            return d
    return None
