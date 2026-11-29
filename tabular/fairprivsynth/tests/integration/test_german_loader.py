"""Offline German Credit loader against a local copy of UCI's ``german.data`` (integration; skipped if absent)."""

import pytest

from fairprivsynth.loaders import load_german_file

pytestmark = pytest.mark.integration


def test_german_loader(german_path):
    d = load_german_file(german_path)
    assert d.shape == (1000, 22) and d["target"].value_counts().to_dict() == {1: 700, 2: 300}
    assert d["sex"].value_counts().to_dict() == {"male": 690, "female": 310}
    assert "Attribute9" not in load_german_file(german_path, drop_attribute9=True).columns
