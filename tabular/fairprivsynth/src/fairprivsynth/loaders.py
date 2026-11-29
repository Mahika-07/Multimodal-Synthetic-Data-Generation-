"""Loaders for the real benchmark datasets used in the original research (Adult, German credit, COMPAS, Heart,
Cirrhosis) and their :class:`~fairprivsynth.DatasetSpec` presets.

Network and optional dependencies: :func:`load_adult`, :func:`load_german`, :func:`load_heart` and
:func:`load_cirrhosis` download from the UCI Machine Learning Repository through ``ucimlrepo``
(``pip install "fairprivsynth[datasets]"``); :func:`load_compas` downloads the ProPublica CSV from GitHub.
Downloads happen only when a loader is called, never on import. :func:`load_heart_file` and :func:`load_german_file`
read local copies of the original UCI files and need no network.

Each dataset has its own license and citation requirements; see ``docs/datasets.md``. These datasets are not
distributed with the library. Per-dataset ingestion is deliberately not generalised; everything downstream of
these loaders is dataset-agnostic, so your own tables need no loader (use ``pandas.read_csv``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .cleaning import clean_strings
from .exceptions import ConfigError, UnsupportedDataError
from .spec import DatasetSpec
from .utils import get_logger

log = get_logger("loaders")

COMPAS_URL = "https://raw.githubusercontent.com/propublica/compas-analysis/master/compas-scores-two-years.csv"


def _uci(id_: int):
    try:
        from ucimlrepo import fetch_ucirepo
    except ImportError as e:  # pragma: no cover
        raise ImportError("pip install 'fairprivsynth[datasets]' to load UCI datasets") from e
    log.info("downloading UCI dataset id %d via ucimlrepo (network access)", id_)
    ds = fetch_ucirepo(id=id_)
    return pd.concat([ds.data.features, ds.data.targets], axis=1), ds.data.targets.columns[0]


def load_adult() -> pd.DataFrame:
    """Download UCI Adult (id 2) via ``ucimlrepo`` and clean it (label ``income``, sensitive ``sex``)."""
    df, label = _uci(2)
    df = clean_strings(df).rename(columns={label: "income"})
    if "gender" in df.columns and "sex" not in df.columns:
        df = df.rename(columns={"gender": "sex"})
    df["income"] = df["income"].astype(str).str.replace(".", "", regex=False).str.strip()
    return df.reset_index(drop=True)


def load_german() -> pd.DataFrame:
    """Download UCI Statlog German Credit (id 144) via ``ucimlrepo``; adds a binary ``sex`` column."""
    df, label = _uci(144)
    df = clean_strings(df).rename(columns={label: "target"})
    sex_col = next((c for c in df.columns if "personal" in c.lower() or c.lower() in ("attribute9", "attr9")), None)
    if sex_col:  # Attribute9 entangles sex with marital status: derive a clean binary sex column
        df["sex"] = df[sex_col].apply(lambda v: "male" if v in {"A91", "A93", "A94"} else "female")
    return df.reset_index(drop=True)


GERMAN_FEATURES = [f"Attribute{i}" for i in range(1, 21)]
GERMAN_MALE_CODES = {"A91", "A93", "A94"}


def _german_sex(attr9: pd.Series) -> pd.Series:
    """Original rule: Attribute9 (personal status and sex) A91/A93/A94 -> male, otherwise female."""
    return attr9.apply(lambda v: "male" if v in GERMAN_MALE_CODES else "female")


def load_german_file(path: str, drop_attribute9: bool = False) -> pd.DataFrame:
    """Offline equivalent of the original implementation's ``load_german()`` from a local copy of UCI's ``german.data``
    (1000 rows, 21 space-separated columns, no header). Produces the same frame as the ucimlrepo loader:
    ``Attribute1..Attribute20``, ``target`` (int: 1 = good, 2 = bad credit) and the derived ``sex`` column.

    ``drop_attribute9=True`` removes Attribute9 after deriving ``sex``: it encodes sex together with marital
    status, i.e. it is a perfect proxy of the sensitive attribute (the original implementation kept it)."""
    df = pd.read_csv(path, sep=r"\s+", header=None, names=GERMAN_FEATURES + ["target"])
    if df.shape != (1000, 21):
        raise UnsupportedDataError(f"expected UCI german.data with 1000 rows x 21 columns, got {df.shape}")
    df = clean_strings(df)
    df["sex"] = _german_sex(df["Attribute9"])
    if drop_attribute9:
        df = df.drop(columns=["Attribute9"])
    return df.reset_index(drop=True)


def load_compas() -> pd.DataFrame:
    """Download ProPublica's ``compas-scores-two-years.csv`` from GitHub (a subset of columns).

    No license is declared for this file in ProPublica's repository; check the reuse terms yourself.
    """
    cols = [
        "sex",
        "age",
        "race",
        "priors_count",
        "c_charge_degree",
        "juv_fel_count",
        "juv_misd_count",
        "juv_other_count",
        "two_year_recid",
    ]
    log.info("downloading COMPAS from %s (network access)", COMPAS_URL)
    return clean_strings(pd.read_csv(COMPAS_URL, usecols=cols)).reset_index(drop=True)


def load_heart() -> pd.DataFrame:
    """Download UCI Heart Disease (id 45) via ``ucimlrepo``; ``target`` = ``num > 0`` as a string."""
    df, target = _uci(45)
    df = clean_strings(df).rename(columns={target: "num"})
    df["target"] = (pd.to_numeric(df["num"], errors="coerce") > 0).astype(int).astype(str)
    return df.drop(columns=["num"]).reset_index(drop=True)


HEART_COLUMNS = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "num",
]


def load_heart_file(path: str) -> pd.DataFrame:
    """Offline equivalent of the original implementation's ``load_heart()`` from a local copy of the UCI Cleveland file
    (``processed.cleveland.data``: 303 rows, no header, '?' for missing) or a CSV with those 14 columns.

    Produces the same frame as ``ucimlrepo.fetch_ucirepo(id=45)`` + the original implementation's cleaning: 13 features with
    integer columns as int64 (``ca``/``thal`` float because of NaN, ``oldpeak`` float), and the binary label
    ``target`` = str(int(num > 0)).  The file is only read, never modified or downloaded.
    """
    with open(path) as fh:
        first = fh.readline()
    header = 0 if any(c.isalpha() for c in first.replace("?", "")) else None
    df = pd.read_csv(path, header=header, names=None if header == 0 else HEART_COLUMNS, na_values=["?"])
    df.columns = [str(c).strip().lower().lstrip("\ufeff") for c in df.columns]
    if "num" not in df.columns:
        raise UnsupportedDataError(f"expected a 'num' column (UCI Cleveland format); got {list(df.columns)}")
    df = clean_strings(df)
    for c in HEART_COLUMNS[:-1]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        if df[c].notna().all() and np.allclose(df[c], np.round(df[c])):
            df[c] = df[c].round().astype("int64")
    df["target"] = (pd.to_numeric(df["num"], errors="coerce") > 0).astype(int).astype(str)
    return df.drop(columns=["num"])[HEART_COLUMNS[:-1] + ["target"]].reset_index(drop=True)


def load_cirrhosis() -> pd.DataFrame:
    """Download UCI Cirrhosis Patient Survival Prediction (id 878) via ``ucimlrepo``."""
    df, label = _uci(878)
    df = clean_strings(df).rename(columns={label: "Status"})
    if "sex" in df.columns and "Sex" not in df.columns:
        df = df.rename(columns={"sex": "Sex"})
    return df.reset_index(drop=True)


DATASET_SPECS = {
    "adult": DatasetSpec(name="adult", label="income", sensitive="sex", min_group_count=20),
    "german": DatasetSpec(name="german", label="target", sensitive="sex", min_group_count=20),
    "compas": DatasetSpec(name="compas", label="two_year_recid", sensitive="race", min_group_count=50),
    "heart": DatasetSpec(name="heart", label="target", sensitive="sex", min_group_count=20),
    "cirrhosis": DatasetSpec(
        name="cirrhosis", label="Status", sensitive="Sex", ordinal_columns=["Stage"], min_group_count=15
    ),
}
LOADERS = {
    "adult": load_adult,
    "german": load_german,
    "compas": load_compas,
    "heart": load_heart,
    "cirrhosis": load_cirrhosis,
}


def load_dataset(name: str) -> tuple[pd.DataFrame, DatasetSpec]:
    """Load one of the benchmark datasets by name and return ``(df, spec)``.

    Args:
        name: ``"adult"``, ``"german"``, ``"compas"``, ``"heart"`` or ``"cirrhosis"`` (all downloaded).

    Returns:
        The cleaned table and a copy of its preset :class:`DatasetSpec` (safe to modify).

    Raises:
        ConfigError: If ``name`` is unknown.
        ImportError: If ``ucimlrepo`` is needed but not installed.
    """
    import copy

    if name not in DATASET_SPECS:
        raise ConfigError(f"unknown dataset {name!r}; choose from {sorted(DATASET_SPECS)}")
    spec = copy.deepcopy(DATASET_SPECS[name])
    return LOADERS[name](), spec
