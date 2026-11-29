"""Fixtures for integration tests that need real benchmark datasets.

These tests never download anything. They look for local copies of the original files and are skipped when a file is
missing. Point them at your copies with environment variables, or place the files in a ``data/`` directory at the
repository root (that directory is git-ignored; see ``docs/datasets.md`` for sources, licenses and citations):

* ``FAIRPRIVSYNTH_HEART``  -> UCI Heart Disease ``processed.cleveland.data`` (default ``data/heart_cleveland.data``)
* ``FAIRPRIVSYNTH_GERMAN`` -> UCI Statlog German Credit ``german.data`` (default ``data/german.data``)
"""

from __future__ import annotations

import os

import pytest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def _local_file(env_var: str, default_name: str) -> str:
    path = os.environ.get(env_var, os.path.join(REPO_ROOT, "data", default_name))
    if not os.path.exists(path):
        pytest.skip(f"local dataset file not available: {path} (set {env_var})")
    return path


@pytest.fixture(scope="session")
def heart_path() -> str:
    """Path to a local UCI Heart Disease (Cleveland) file; skips the test if absent."""
    return _local_file("FAIRPRIVSYNTH_HEART", "heart_cleveland.data")


@pytest.fixture(scope="session")
def german_path() -> str:
    """Path to a local UCI Statlog German Credit ``german.data`` file; skips the test if absent."""
    return _local_file("FAIRPRIVSYNTH_GERMAN", "german.data")
