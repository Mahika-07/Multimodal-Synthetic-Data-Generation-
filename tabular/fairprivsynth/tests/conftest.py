import warnings

import pytest

from fairprivsynth import split_data
from fairprivsynth.datasets import SAMPLE_SPEC, make_sample_dataset

warnings.filterwarnings("ignore")


@pytest.fixture(scope="session")
def sample_df():
    return make_sample_dataset(600, seed=0)


@pytest.fixture(scope="session")
def sample_split(sample_df):
    return split_data(sample_df, SAMPLE_SPEC, val_size=0.0, test_size=0.25, seed=1)


@pytest.fixture
def fast():
    """Small/fast overrides (auto_size off so tests control epochs)."""
    return dict(
        training={"epochs": 6, "auto_size": False, "batch_size": 64, "patience": 6, "val_fraction": 0.15},
        model={"latent_dim": 6, "hidden_dim": 32},
    )


@pytest.fixture
def spec():
    return SAMPLE_SPEC
