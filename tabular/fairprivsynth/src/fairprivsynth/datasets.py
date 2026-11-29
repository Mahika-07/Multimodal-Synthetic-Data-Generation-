"""Offline sample dataset for examples and tests (synthetic, with a controllable group bias)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .spec import DatasetSpec

SAMPLE_SPEC = DatasetSpec(name="sample", label="approved", sensitive="sex", min_group_count=15)

#: Descriptions of the sample table's columns (it is generated, so these describe how each column is simulated).
SAMPLE_COLUMN_DESCRIPTIONS = {
    "age": "Simulated age in years (18 to 79, uniform).",
    "hours": "Simulated weekly working hours; higher on average for the 'Male' group, so it acts as a proxy for sex.",
    "score": "Simulated score that rises slightly with age; about 5% of values are missing.",
    "occupation": "Simulated occupation: clerk, tech, manager or service.",
    "region": "Simulated region: north, south or east.",
    "sex": "Simulated sex ('Male' 60%, 'Female' 40%); the sensitive attribute.",
    "approved": "Simulated outcome ('yes' / 'no'), more likely with higher age, hours and score, for managers and "
    "tech workers, and, through the built-in bias, for the 'Male' group.",
}


def make_sample_dataset(n: int = 1000, seed: int = 0, bias: float = 1.0, missing: float = 0.05) -> pd.DataFrame:
    """Mixed-type tabular data. ``bias`` adds a direct sex effect on the label and a sex-dependent proxy
    (``hours``). Columns: age(int), hours, score (with NaN), occupation, region, sex, approved."""
    rng = np.random.default_rng(seed)
    sex = rng.choice(["Male", "Female"], size=n, p=[0.6, 0.4])
    male = (sex == "Male").astype(float)
    age = rng.integers(18, 80, n)
    hours = np.clip(rng.normal(36 + 6 * bias * male, 8, n), 5, 80)
    occupation = rng.choice(["clerk", "tech", "manager", "service"], n, p=[0.3, 0.3, 0.15, 0.25])
    region = rng.choice(["north", "south", "east"], n)
    score = rng.normal(50 + 0.2 * (age - 40), 10, n)
    logit = (
        -3.0
        + 0.03 * (age - 40)
        + 0.05 * (hours - 36)
        + 0.04 * (score - 50)
        + 0.8 * (occupation == "manager")
        + 0.5 * (occupation == "tech")
        + bias * 0.8 * male
    )
    y = rng.random(n) < 1 / (1 + np.exp(-logit - 1.5))
    df = pd.DataFrame(
        {
            "age": age,
            "hours": hours.round(1),
            "score": score.round(2),
            "occupation": occupation,
            "region": region,
            "sex": sex,
            "approved": np.where(y, "yes", "no"),
        }
    )
    if missing > 0:
        df.loc[rng.random(n) < missing, "score"] = np.nan
    return df


MIXED_SPEC_KW = dict(
    label="outcome",
    sensitive="group",
    categorical=["region_code"],
    numerical=["income"],
    ordinal={"education": ["school", "college", "graduate"]},
    min_group_count=10,
)


def make_mixed_dataset(n: int = 400, seed: int = 0, regression: bool = False) -> pd.DataFrame:
    """Offline mixed-type table exercising every supported column kind:
    int age, float income (with NaN), binary int ``smoker``, integer-coded categorical ``region_code`` (must be
    declared categorical), ordinal string ``education`` (with NaN), bool ``member``, string ``occupation`` with a
    rare category and NaN, a constant column, a 3-group sensitive attribute, and a binary (or numeric) target."""
    rng = np.random.default_rng(seed)
    group = rng.choice(["A", "B", "C"], n, p=[0.5, 0.35, 0.15])
    age = rng.integers(20, 70, n)
    income = np.round(rng.lognormal(10 + 0.2 * (group == "A"), 0.4, n), 2)
    income[rng.random(n) < 0.08] = np.nan
    smoker = (rng.random(n) < 0.25).astype(int)
    region_code = rng.choice([11, 22, 33, 44], n)
    education = rng.choice(["school", "college", "graduate"], n, p=[0.4, 0.4, 0.2]).astype(object)
    education[rng.random(n) < 0.05] = None
    member = rng.random(n) < 0.6
    occupation = rng.choice(["clerk", "nurse", "engineer", "artist"], n, p=[0.35, 0.3, 0.33, 0.02]).astype(object)
    occupation[rng.random(n) < 0.03] = None
    edu_num = pd.Series(education).map({"school": 0, "college": 1, "graduate": 2}).fillna(1).to_numpy()
    lin = 0.03 * (age - 45) + 0.6 * edu_num - 0.5 * smoker + 0.4 * (group == "A") + 0.3 * member
    df = pd.DataFrame(
        {
            "age": age,
            "income": income,
            "smoker": smoker,
            "region_code": region_code,
            "education": education,
            "member": member,
            "occupation": occupation,
            "constant_flag": 1,
            "group": group,
        }
    )
    if regression:
        df["outcome"] = np.round(50 + 10 * lin + rng.normal(0, 5, n), 3)
    else:
        df["outcome"] = np.where(rng.random(n) < 1 / (1 + np.exp(-(lin - 0.5))), "approved", "denied")
    return df
