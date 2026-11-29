"""Generic cleaning utilities (ported from the original implementation, pandas-3 compatible)."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

_CENSOR_RE = re.compile(r"^([<>])\s*([\d.]+)$")
_MISSING_TOKENS = {"": np.nan, "nan": np.nan, "NaN": np.nan, "None": np.nan, "?": np.nan, "-": np.nan}


def _is_textual(series: pd.Series) -> bool:
    return (
        pd.api.types.is_object_dtype(series)
        or pd.api.types.is_string_dtype(series)
        or isinstance(series.dtype, pd.CategoricalDtype)
    )


def clean_strings(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise common missing-value placeholders ('?', '', 'nan', ...) in string columns."""
    df = df.copy()
    for col in df.columns:
        if _is_textual(df[col]):
            s = df[col].astype(object).where(df[col].notna(), None)
            s = s.map(lambda v: v.strip() if isinstance(v, str) else v)
            df[col] = s.map(lambda v: np.nan if (isinstance(v, str) and v in _MISSING_TOKENS) else v)
    return df


def clean_censored_numeric(series: pd.Series):
    """Handle lab-style censored values ('>25.80', '<2').

    Returns ``(numeric_values, censor_flag)`` where censor_flag is +1 for '>X', -1 for '<X', 0 otherwise.
    """
    s = series.astype(str).str.strip()
    matches = s.str.extract(_CENSOR_RE)
    operator, magnitude = matches[0], matches[1]
    censor_flag = pd.Series(0, index=series.index, dtype=int)
    censor_flag[operator == ">"] = 1
    censor_flag[operator == "<"] = -1
    numeric_str = s.where(operator.isna(), magnitude)
    numeric_str = numeric_str.replace({"-": np.nan, "": np.nan, "nan": np.nan, "None": np.nan, "NaN": np.nan})
    values = pd.to_numeric(numeric_str, errors="coerce")
    return values, censor_flag


def missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Per-column missing count and percentage, sorted by missing share."""
    report = pd.DataFrame({"missing": df.isna().sum(), "missing_percent": 100 * df.isna().mean()})
    return report.sort_values("missing_percent", ascending=False)
