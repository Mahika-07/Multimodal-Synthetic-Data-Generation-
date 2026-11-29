import numpy as np
import pandas as pd
import pytest

from fairprivsynth import DatasetSpec, SpecError, UnsupportedDataError
from fairprivsynth.config import PreprocessingConfig
from fairprivsynth.datasets import MIXED_SPEC_KW, make_mixed_dataset
from fairprivsynth.profiling import DatasetProfile, infer_feature_types
from fairprivsynth.schema import prepare_frame, validate_frame


def test_type_inference_and_overrides():
    df = make_mixed_dataset(200)
    inferred = infer_feature_types(df, "outcome", "group", [])
    assert inferred["age"] == "continuous" and inferred["region_code"] == "continuous"  # original default
    assert inferred["occupation"] == "categorical" and inferred["member"] == "categorical"
    spec = DatasetSpec(**MIXED_SPEC_KW).resolved()
    prof = DatasetProfile(df, spec)
    assert prof.feature_types["region_code"] == "categorical"  # explicit override wins
    assert prof.feature_types["education"] == "ordinal"
    assert prof.feature_types["income"] == "continuous"


def test_integer_categorical_heuristic_is_opt_in():
    df = make_mixed_dataset(200)
    spec = DatasetSpec(label="outcome", sensitive="group").resolved()
    off = DatasetProfile(df, spec)
    on = DatasetProfile(df, spec, PreprocessingConfig(integer_categorical_max_unique=5))
    assert off.feature_types["smoker"] == "continuous" and on.feature_types["smoker"] == "categorical"
    assert on.feature_types["age"] == "continuous"  # 50 distinct values


@pytest.mark.parametrize(
    "kw,msg",
    [
        (dict(label="y", sensitive="y"), "different"),
        (dict(label="y", categorical=["a"], numerical=["a"]), "both"),
        (dict(label="y", categorical="a"), "list"),
        (dict(label="y", ordinal={"e": ["x"]}), ">= 2"),
        (dict(label="y", categorical=["y"]), "cannot also"),
    ],
)
def test_spec_validation_errors(kw, msg):
    with pytest.raises(SpecError, match=msg):
        DatasetSpec(**kw)


def test_spec_unknown_column_is_actionable():
    df = make_mixed_dataset(50)
    with pytest.raises(SpecError, match="not in the data"):
        validate_frame(df, DatasetSpec(label="nope"))


@pytest.mark.parametrize("bad", ["datetime", "list", "inf", "dupcols", "empty", "tiny"])
def test_unsupported_inputs_raise(bad):
    df = make_mixed_dataset(50)
    if bad == "datetime":
        df["when"] = pd.date_range("2020-01-01", periods=len(df))
    elif bad == "list":
        df["bag"] = [[1, 2]] * len(df)
    elif bad == "inf":
        df.loc[0, "income"] = np.inf
    elif bad == "dupcols":
        df = pd.concat([df, df[["age"]]], axis=1)
    elif bad == "empty":
        df = df.iloc[:0]
    elif bad == "tiny":
        df = df.iloc[:5]
    with pytest.raises(UnsupportedDataError):
        validate_frame(df, None)


def test_prepare_frame_reports_row_drops_and_constant_columns():
    df = make_mixed_dataset(100)
    df.loc[:4, "outcome"] = None
    df.loc[10:12, "group"] = None
    out, rep = prepare_frame(df, DatasetSpec(**MIXED_SPEC_KW))
    assert len(out) == 92 and rep.n_rows_in == 100 and rep.n_rows_used == 92
    assert sum(rep.rows_dropped.values()) == 8 and "constant_flag" in rep.constant_columns
    assert len(df) == 100  # input never modified


def test_missing_roles_get_sentinels():
    df = make_mixed_dataset(60).drop(columns=["outcome"])
    out, _ = prepare_frame(df, DatasetSpec())
    r = DatasetSpec().resolved()
    assert r.label_is_dummy and r.sensitive_is_dummy and set(r.sentinel_columns()) <= set(out.columns)
