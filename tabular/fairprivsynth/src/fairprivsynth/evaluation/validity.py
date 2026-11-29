"""Data validity: schema consistency, missingness, valid categories, domain constraints."""

from __future__ import annotations

import numpy as np
import pandas as pd


def validity_report(real_df: pd.DataFrame, synth_df: pd.DataFrame, prep, spec) -> dict:
    """Schema, category and range checks of the synthetic rows (same check on real rows for reference)."""
    out: dict = {}
    expected = [c for c in prep.output_columns]
    missing_cols = [c for c in expected if c not in synth_df.columns]
    extra_cols = [c for c in synth_df.columns if c not in expected]
    dtype_mismatch = {}
    for c in expected:
        if c in synth_df.columns and c in real_df.columns:
            rn, sn = pd.api.types.is_numeric_dtype(real_df[c]), pd.api.types.is_numeric_dtype(synth_df[c])
            if rn != sn:
                dtype_mismatch[c] = {"real_numeric": bool(rn), "synth_numeric": bool(sn)}
    out["schema"] = {
        "missing_columns": missing_cols,
        "extra_columns": extra_cols,
        "dtype_mismatch": dtype_mismatch,
        "column_order_matches": list(synth_df.columns) == [c for c in expected if c in synth_df.columns],
        "consistent": not (missing_cols or extra_cols or dtype_mismatch),
    }

    cols = [c for c in expected if c in synth_df.columns and c in real_df.columns]
    rm, sm = real_df[cols].isna().mean(), synth_df[cols].isna().mean()
    diff = (sm - rm).abs()
    out["missingness"] = {
        "real_rate": rm[rm > 0].to_dict(),
        "synth_rate": sm[sm > 0].to_dict(),
        "max_abs_rate_difference": float(diff.max()) if len(diff) else 0.0,
        "nan_in_label_or_sensitive": int(synth_df[[spec.label, spec.sensitive]].isna().any(axis=1).sum())
        if spec.label in synth_df and spec.sensitive in synth_df
        else None,
    }

    invalid_rows = np.zeros(len(synth_df), dtype=bool)
    cat_report = {}
    sets = {c: set(v) - {"__missing__"} for c, v in prep.categorical_maps.items()}
    if prep.target_type == "classification":
        sets[spec.label] = set(prep.label_categories) - {"__missing__"}
    sets[spec.sensitive] = set(prep.sensitive_categories) - {"__missing__"}
    for c, allowed in sets.items():
        if c in synth_df.columns:
            bad = ~synth_df[c].dropna().astype(str).isin(allowed)
            bad_full = synth_df[c].notna() & ~synth_df[c].astype(str).isin(allowed)
            invalid_rows |= bad_full.to_numpy()
            cat_report[c] = int(bad.sum())
    out["categories"] = {
        "n_invalid_values_by_column": {c: n for c, n in cat_report.items() if n},
        "valid": not any(cat_report.values()),
    }

    dom = {}
    for c in prep.numeric_cols:
        if c not in synth_df.columns:
            continue
        v = pd.to_numeric(synth_df[c], errors="coerce")
        lo, hi = prep.numeric_ranges.get(c, (-np.inf, np.inf))
        tol = 1e-6 * max(1.0, abs(hi - lo) if np.isfinite(hi - lo) else 1.0)
        out_of_range = ((v < lo - tol) | (v > hi + tol)).fillna(False)
        non_int = (~np.isclose(v.dropna(), np.round(v.dropna()))).sum() if c in prep.integer_cols else 0
        invalid_rows |= out_of_range.to_numpy()
        if out_of_range.any() or non_int:
            dom[c] = {"n_out_of_range": int(out_of_range.sum()), "n_non_integer": int(non_int), "range": [lo, hi]}
    for c, (lo, hi) in spec.domain_constraints.items():
        if c in synth_df.columns:
            v = pd.to_numeric(synth_df[c], errors="coerce")
            bad = pd.Series(False, index=v.index)
            if lo is not None:
                bad |= v < lo
            if hi is not None:
                bad |= v > hi
            invalid_rows |= bad.to_numpy()
            if bad.any():
                dom[f"{c} (spec constraint)"] = {"n_out_of_range": int(bad.sum()), "bounds": [lo, hi]}
    out["domain"] = {
        "violations": dom,
        "ranges_are": "fit-time training min/max unless DatasetSpec.domain_constraints given",
        "ok": not dom,
    }
    out["valid_row_fraction"] = float(1 - invalid_rows.mean()) if len(synth_df) else None
    return out
