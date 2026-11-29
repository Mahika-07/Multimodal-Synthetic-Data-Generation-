"""Fold construction for cross-validation and single holdout splits (dataset-agnostic, leakage-safe).

Stratification strategy (``stratify``):

* ``"auto"`` (default): classification -> joint (target x sensitive) if every joint cell has >= ``n_splits`` rows,
  else target only if every class has >= ``n_splits`` rows, else unstratified.  Regression -> quantile bins of the
  target (x sensitive when feasible).  Target-free -> sensitive attribute when feasible, else unstratified.
* ``"joint"`` / ``"target"`` / ``"sensitive"``: force that key; if any cell is too small for ``n_splits`` folds, an
  error is raised (never a silent fallback when the user asked for something specific).
* ``"none"``: plain shuffled KFold.

The chosen strategy and the reason are returned so every report can state them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold

from .exceptions import ConfigError, LeakageError
from .spec import DatasetSpec

STRATIFY_OPTIONS = ("auto", "joint", "target", "sensitive", "none")


def normalise_stratify(stratify) -> str:
    """Map ``True``/``False``/``None`` to ``"auto"``/``"none"`` and validate the option."""
    if stratify is True:
        return "auto"
    if stratify is False or stratify is None:
        return "none"
    if stratify not in STRATIFY_OPTIONS:
        raise ConfigError(f"stratify must be one of {STRATIFY_OPTIONS} (or True/False), got {stratify!r}")
    return stratify


def _target_key(df: pd.DataFrame, spec: DatasetSpec, target_type: str, n_bins: int = 5) -> pd.Series | None:
    if spec.label_is_dummy:
        return None
    y = df[spec.label]
    if target_type == "regression":
        yn = pd.to_numeric(y, errors="coerce")
        try:
            return pd.qcut(yn.rank(method="first"), q=n_bins, labels=False, duplicates="drop").astype(str)
        except ValueError:
            return None
    return y.astype(str)


def _ok(key: pd.Series | None, k: int) -> bool:
    return key is not None and key.nunique() >= 2 and int(key.value_counts().min()) >= k


def choose_strata(df: pd.DataFrame, spec: DatasetSpec, target_type: str, n_splits: int, stratify="auto") -> tuple:
    """Returns ``(key_or_None, strategy_name, reason)``."""
    mode = normalise_stratify(stratify)
    tkey = _target_key(df, spec, target_type)
    skey = None if spec.sensitive_is_dummy else df[spec.sensitive].astype(str)
    jkey = (tkey + "|" + skey) if (tkey is not None and skey is not None) else None
    candidates = {"joint": jkey, "target": tkey, "sensitive": skey}
    if mode == "none":
        return None, "none", "stratification disabled"
    if mode != "auto":
        key = candidates[mode]
        if key is None:
            raise ConfigError(
                f"stratify='{mode}' needs a {'target and sensitive attribute' if mode == 'joint' else mode}"
            )
        if not _ok(key, n_splits):
            vc = key.value_counts()
            raise ConfigError(
                f"stratify='{mode}': smallest stratum has {int(vc.min())} rows (< n_splits={n_splits}); "
                "use stratify='auto' or fewer folds"
            )
        return key, mode, f"user-requested {mode} stratification"
    order = ["joint", "target", "sensitive"] if not spec.label_is_dummy else ["sensitive"]
    skipped = []
    for name in order:
        key = candidates[name]
        if key is None:
            continue
        if _ok(key, n_splits):
            why = f"{name} stratification" + (
                f" (skipped {', '.join(skipped)}: a stratum had < {n_splits} rows)" if skipped else ""
            )
            if target_type == "regression" and name in ("joint", "target"):
                why += " on target quantile bins"
            return key, name, why
        skipped.append(name)
    return None, "none", f"no stratification feasible (strata with < {n_splits} rows: {skipped or 'no keys'})"


def make_folds(
    df: pd.DataFrame, spec: DatasetSpec, target_type: str, n_splits: int = 5, seed: int = 42, stratify="auto"
) -> tuple:
    """Returns ``(list_of_(train_idx, test_idx), info)`` with positional indices into ``df``."""
    if n_splits < 2:
        raise ConfigError("n_splits must be >= 2")
    if len(df) < 2 * n_splits:
        raise ConfigError(f"{len(df)} rows are too few for {n_splits}-fold cross-validation")
    key, name, why = choose_strata(df, spec, target_type, n_splits, stratify)
    if key is not None:
        it = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(
            np.zeros(len(df)), key.to_numpy()
        )
    else:
        it = KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(np.zeros(len(df)))
    folds = [(np.asarray(tr), np.asarray(te)) for tr, te in it]
    for tr, te in folds:  # hard leakage guard (not an assert: it must survive python -O)
        if set(tr) & set(te):
            raise LeakageError("internal error: a cross-validation fold shares rows between train and test")
    info = {
        "n_splits": n_splits,
        "random_state": seed,
        "strategy": name,
        "reason": why,
        "splitter": "StratifiedKFold" if key is not None else "KFold",
        "shuffle": True,
        "fold_sizes": [{"train": int(len(tr)), "test": int(len(te))} for tr, te in folds],
    }
    return folds, info


def holdout_split(
    df: pd.DataFrame, spec: DatasetSpec, target_type: str, test_size: float = 0.2, seed: int = 42, stratify="auto"
) -> tuple:
    """Single stratified train/held-out split. Returns ``(train_idx, test_idx, info)``."""
    from sklearn.model_selection import train_test_split

    if not 0 < test_size < 1:
        raise ConfigError("test_size must be in (0, 1)")
    n_test = int(np.ceil(test_size * len(df)))
    need = max(2, int(np.ceil(1 / max(min(test_size, 1 - test_size), 1e-9))))
    key, name, why = choose_strata(df, spec, target_type, need, stratify)
    idx = np.arange(len(df))
    tr, te = train_test_split(
        idx, test_size=test_size, random_state=seed, stratify=None if key is None else key.to_numpy()
    )
    info = {
        "test_size": test_size,
        "random_state": seed,
        "strategy": name,
        "reason": why,
        "n_train": int(len(tr)),
        "n_test": int(len(te)),
        "expected_n_test": n_test,
    }
    return np.sort(tr), np.sort(te), info
