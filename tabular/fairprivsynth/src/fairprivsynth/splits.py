"""Simple, leakage-safe train / validation / test splitting (:func:`split_data`, :class:`DataSplit`).

This is the convenience API for users and for :mod:`fairprivsynth.benchmark` / :mod:`fairprivsynth.optimization`.
The stratified fold construction used by cross-validation and ``evaluate_holdout`` lives in
:mod:`fairprivsynth.splitting`.

Roles of the three parts (enforced throughout the library):
  * train      -- the ONLY data a generator is fit on (preprocessor stats, model, latent bank)
  * validation -- model/candidate *selection* (optimizer constraint checks, MIA non-members during search)
  * test       -- touched once, for final reporting; never used for fitting or selection
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

from .exceptions import ConfigError, LeakageError
from .spec import DatasetSpec


@dataclass
class DataSplit:
    """Three disjoint parts of a table; the original index labels are preserved.

    Attributes:
        train: Rows a generator may be fit on.
        val: Rows for model / candidate selection, or ``None``.
        test: Rows for the final report only.
    """

    train: pd.DataFrame
    val: pd.DataFrame | None
    test: pd.DataFrame

    def assert_disjoint(self) -> None:
        """Raise :class:`LeakageError` if any two parts share an index label."""
        parts = {"train": self.train, "val": self.val, "test": self.test}
        names = [n for n, p in parts.items() if p is not None]
        for i, a in enumerate(names):
            for b in names[i + 1 :]:
                overlap = set(parts[a].index) & set(parts[b].index)
                if overlap:
                    raise LeakageError(f"{a} and {b} share {len(overlap)} rows (index labels)")

    def sizes(self) -> dict:
        """Row counts of the three parts."""
        return {"train": len(self.train), "val": 0 if self.val is None else len(self.val), "test": len(self.test)}


def _strata(df: pd.DataFrame, spec: DatasetSpec) -> pd.Series | None:
    has_label = spec.label is not None and not spec.label_is_dummy and spec.label in df
    has_sensitive = spec.sensitive is not None and not spec.sensitive_is_dummy and spec.sensitive in df
    if not (has_label and has_sensitive):
        # a missing role: stratify on the role that exists (classification-like labels only), else not at all
        if has_label and df[spec.label].nunique() <= 20:
            key = df[spec.label].astype(str)
        elif has_sensitive:
            key = df[spec.sensitive].astype(str)
        else:
            return None
        return key if key.value_counts().min() >= 2 else None
    lab = df[spec.label]
    if lab.nunique() > 20:  # regression-like target: stratify on sensitive only
        key = df[spec.sensitive].astype(str)
    else:
        key = lab.astype(str) + "|" + df[spec.sensitive].astype(str)
    if key.value_counts().min() >= 2:
        return key
    for alt in (lab.astype(str) if lab.nunique() <= 20 else None, df[spec.sensitive].astype(str)):
        if alt is not None and alt.value_counts().min() >= 2:
            return alt
    return None


def split_data(
    df: pd.DataFrame,
    spec: DatasetSpec,
    val_size: float = 0.2,
    test_size: float = 0.2,
    seed: int = 42,
    stratify: bool = True,
) -> DataSplit:
    """Split a table into train / validation / test parts, stratified by (label x sensitive group) when feasible.

    Stratification falls back to the label, then the sensitive attribute, then none, when a stratum has fewer than
    two rows. Labels with more than 20 distinct values (regression-like) are not used for stratification. A missing
    label or sensitive role is simply left out of the key.

    Args:
        df: Table to split. Original index labels are preserved unless they contain duplicates (then reset).
        spec: Dataset spec (only the label and sensitive columns are used).
        val_size: Validation share in [0, 1); 0 gives ``val=None``.
        test_size: Test share in (0, 1).
        seed: Random seed.
        stratify: Stratify the splits (see above).

    Returns:
        A :class:`DataSplit` whose parts are verified to be disjoint.

    Raises:
        ConfigError: If the sizes are out of range.
    """
    if df.index.has_duplicates:
        df = df.reset_index(drop=True)
    if not (0 <= val_size < 1 and 0 < test_size < 1 and val_size + test_size < 1):
        raise ConfigError(
            f"need 0 <= val_size < 1, 0 < test_size < 1 and val_size + test_size < 1; got val_size={val_size}, "
            f"test_size={test_size}"
        )
    strata = _strata(df, spec) if stratify else None
    rest, test = train_test_split(
        df, test_size=test_size, random_state=seed, stratify=strata.loc[df.index] if strata is not None else None
    )
    val = None
    train = rest
    if val_size > 0:
        rel = val_size / (1 - test_size)
        s2 = _strata(rest, spec) if stratify else None
        train, val = train_test_split(rest, test_size=rel, random_state=seed + 1, stratify=s2)
    out = DataSplit(train=train, val=val, test=test)
    out.assert_disjoint()
    return out
