"""Input validation and frame preparation.

* :func:`validate_frame` raises :class:`UnsupportedDataError` / :class:`SpecError` with an actionable message for
  everything the library does not support (datetime / timedelta / complex / nested-object columns, +-inf, duplicate
  column names, empty tables, ...).  Nothing is silently coerced.
* :func:`prepare_frame` applies the only two *row* exclusions the library performs (a missing label or a missing
  sensitive value) and returns an :class:`ExclusionReport` saying what was removed and why.  Columns excluded
  later (too many missing values) are added to the same report by the synthesizer.
* Missing ``label`` / ``sensitive`` roles are replaced by constant sentinel columns.

Supported column kinds: numeric (int / float, nullable variants), bool, string / object / category holding
scalars (str, int, float, bool).  Everything else must be converted by the caller.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .exceptions import UnsupportedDataError
from .spec import LABEL_SENTINEL, SENSITIVE_SENTINEL, DatasetSpec
from .utils import get_logger

log = get_logger("schema")

MIN_ROWS = 10


@dataclass
class ExclusionReport:
    """Everything the library removed or could not use, and why (never silent)."""

    n_rows_in: int = 0
    n_rows_used: int = 0
    rows_dropped: dict = field(default_factory=dict)  # reason -> count
    columns_dropped: dict = field(default_factory=dict)  # column -> reason
    constant_columns: list = field(default_factory=list)  # kept, but carry no information
    notes: list = field(default_factory=list)

    def to_dict(self) -> dict:
        """Plain dict of the report."""
        return {
            "n_rows_in": self.n_rows_in,
            "n_rows_used": self.n_rows_used,
            "rows_dropped": dict(self.rows_dropped),
            "columns_dropped": dict(self.columns_dropped),
            "constant_columns": list(self.constant_columns),
            "notes": list(self.notes),
        }


def _bad_cells(series: pd.Series) -> bool:
    """True if an object column holds non-scalar values (lists, dicts, sets, arrays, ...)."""
    if not pd.api.types.is_object_dtype(series):
        return False
    sample = series.dropna().head(2000)
    return any(isinstance(v, (list, tuple, set, dict, np.ndarray, pd.Series, bytes)) for v in sample)


def validate_frame(df: pd.DataFrame, spec: DatasetSpec | None = None, min_rows: int = MIN_ROWS) -> None:
    """Check that ``df`` is a supported table (and matches ``spec`` if given).

    Raises:
        UnsupportedDataError: For non-DataFrames, MultiIndex or non-string/duplicate column names, empty tables,
            fewer than ``min_rows`` rows, or unsupported columns (datetime/timedelta/period, complex, non-scalar
            cells, +-inf). The message says how to fix it.
        SpecError: If the spec names a column that does not exist.
    """
    if not isinstance(df, pd.DataFrame):
        raise UnsupportedDataError(
            f"expected a pandas DataFrame, got {type(df).__name__}. "
            "Load your data with pandas (e.g. pd.read_csv) first."
        )
    if isinstance(df.columns, pd.MultiIndex):
        raise UnsupportedDataError("MultiIndex columns are not supported; flatten them (e.g. '_'.join(col)).")
    if df.shape[1] == 0 or len(df) == 0:
        raise UnsupportedDataError(f"the table is empty (shape {df.shape}).")
    if not all(isinstance(c, str) for c in df.columns):
        bad = [c for c in df.columns if not isinstance(c, str)][:5]
        raise UnsupportedDataError(
            f"all column names must be strings; got non-string names {bad}. Use df.columns = df.columns.astype(str)."
        )
    dup = df.columns[df.columns.duplicated()].tolist()
    if dup:
        raise UnsupportedDataError(f"duplicate column names {sorted(set(dup))}; column names must be unique.")
    if len(df) < min_rows:
        raise UnsupportedDataError(
            f"only {len(df)} rows; at least {min_rows} are required to fit and evaluate a model."
        )
    problems = []
    for c in df.columns:
        s = df[c]
        if c in (LABEL_SENTINEL, SENSITIVE_SENTINEL):
            raise UnsupportedDataError(f"column name {c!r} is reserved for internal use; rename it.")
        if (
            pd.api.types.is_datetime64_any_dtype(s)
            or pd.api.types.is_timedelta64_dtype(s)
            or isinstance(s.dtype, pd.PeriodDtype)
        ):
            problems.append(
                f"{c!r}: datetime/timedelta/period (convert to numbers, e.g. year / seconds since epoch, or drop it)"
            )
        elif pd.api.types.is_complex_dtype(s):
            problems.append(f"{c!r}: complex numbers are not supported")
        elif _bad_cells(s):
            problems.append(f"{c!r}: cells hold lists/dicts/arrays/bytes (expand them into scalar columns or drop it)")
        elif pd.api.types.is_float_dtype(s) and np.isinf(s.to_numpy(dtype=float, na_value=np.nan)).any():
            problems.append(f"{c!r}: contains +-inf (replace with NaN or clip explicitly; the library will not guess)")
    if problems:
        raise UnsupportedDataError("unsupported column(s):\n  - " + "\n  - ".join(problems))
    if spec is not None:
        spec.validate_against(df.columns)
        n_feat = [c for c in df.columns if c not in (spec.label, spec.sensitive)]
        if not n_feat:
            raise UnsupportedDataError("no feature columns remain after removing the label and sensitive columns.")


def prepare_frame(df: pd.DataFrame, spec: DatasetSpec, min_rows: int = MIN_ROWS) -> tuple:
    """Validate, drop unusable rows, add sentinel columns.  Returns ``(prepared_df, ExclusionReport)``.

    ``spec`` may be the user spec or an already-resolved one (sentinels already substituted); the sentinel
    columns are added to the returned frame whenever the corresponding role is a dummy.
    """
    r = spec if (spec.label_is_dummy or spec.sensitive_is_dummy) else spec.resolved()
    user_spec = spec
    validate_frame(df, user_spec if not (spec.label_is_dummy or spec.sensitive_is_dummy) else None, min_rows)
    rep = ExclusionReport(n_rows_in=len(df))
    out = df.copy()
    if r.label_is_dummy:
        out[r.label] = 0
    if r.sensitive_is_dummy:
        out[r.sensitive] = 0
    drop_cols = [c for c in (r.label, r.sensitive) if c in out.columns]
    mask = out[drop_cols].isna().any(axis=1)
    if mask.any():
        for c in drop_cols:
            n = int(out[c].isna().sum())
            if n:
                rep.rows_dropped[f"missing {'label' if c == r.label else 'sensitive attribute'} ({c})"] = n
        out = out.loc[~mask]
        log.info(
            "[%s] dropped %d/%d rows with a missing label or sensitive attribute", r.name, int(mask.sum()), len(df)
        )
    out = out.reset_index(drop=True)
    if len(out) < min_rows:
        raise UnsupportedDataError(
            f"only {len(out)} rows remain after dropping rows with a missing label/sensitive "
            f"value; at least {min_rows} are required."
        )
    feats = [c for c in out.columns if c not in (r.label, r.sensitive)]
    rep.constant_columns = [c for c in feats if out[c].nunique(dropna=False) <= 1]
    if rep.constant_columns:
        rep.notes.append(f"constant columns {rep.constant_columns} carry no information (kept and reproduced as-is)")
    rep.n_rows_used = len(out)
    return out, rep
