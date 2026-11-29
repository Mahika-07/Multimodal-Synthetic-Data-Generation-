"""The documented public API: root exports, aliases, version, and import without side effects."""

import os
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version

import pytest

import fairprivsynth
from fairprivsynth import EvalConfig, EvaluationConfig, FairPrivSynthesizer, TabularSynthesizer


def test_every_root_export_is_importable():
    for name in fairprivsynth.__all__:
        assert hasattr(fairprivsynth, name), name


def test_backward_compatible_aliases():
    assert FairPrivSynthesizer is TabularSynthesizer
    assert EvalConfig is EvaluationConfig


def test_version_is_single_sourced():
    assert isinstance(fairprivsynth.__version__, str) and fairprivsynth.__version__.count(".") >= 2
    try:
        assert version("fairprivsynth") == fairprivsynth.__version__
    except PackageNotFoundError:  # running from a source tree without installation
        pytest.skip("package metadata not installed")


@pytest.mark.parametrize(
    "module",
    [
        "fairprivsynth.synthesizer",
        "fairprivsynth.config",
        "fairprivsynth.spec",
        "fairprivsynth.splits",
        "fairprivsynth.splitting",
        "fairprivsynth.optimization",
        "fairprivsynth.benchmark",
        "fairprivsynth.variants",
        "fairprivsynth.datasets",
        "fairprivsynth.loaders",
        "fairprivsynth.plotting",
        "fairprivsynth.cli",
        "fairprivsynth.evaluation",
        "fairprivsynth.fairness",
        "fairprivsynth.privacy",
        "fairprivsynth.models",
    ],
)
def test_documented_submodules_import(module):
    __import__(module)


def test_import_has_no_side_effects(tmp_path):
    """Importing the package must not write files, download data or pull in optional dependencies."""
    code = (
        "import sys, fairprivsynth, fairprivsynth.loaders, fairprivsynth.plotting\n"
        "heavy = [m for m in ('matplotlib', 'networkx', 'ucimlrepo', 'openpyxl') if m in sys.modules]\n"
        "print(','.join(heavy))\n"
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
    r = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "", f"optional dependencies imported eagerly: {r.stdout}"
    assert list(tmp_path.iterdir()) == [], "import created files in the working directory"
