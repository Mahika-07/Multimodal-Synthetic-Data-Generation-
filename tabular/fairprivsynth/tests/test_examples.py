"""Every script in ``examples/`` runs offline from the repository root and writes only to its output directory."""

import os
import subprocess
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EXAMPLES = {
    "basic_usage.py": ["--epochs", "10"],
    "custom_dataset.py": ["--epochs", "8", "--n-splits", "2"],
    "fair_generation.py": ["--epochs", "65"],
    "privacy_mechanisms.py": ["--epochs", "10"],
    "copula_backend.py": [],
    "evaluation_and_cv.py": ["--epochs", "8", "--n-splits", "2"],
    "save_and_load.py": [],
    "optimize_configuration.py": [],
}


def test_every_example_is_covered():
    present = {f for f in os.listdir(os.path.join(ROOT, "examples")) if f.endswith(".py")}
    assert present == set(EXAMPLES)


@pytest.mark.slow
@pytest.mark.parametrize("script", sorted(EXAMPLES))
def test_example_runs(script, tmp_path):
    out = tmp_path / "out"
    cmd = [sys.executable, os.path.join(ROOT, "examples", script), "--out", str(out), *EXAMPLES[script]]
    r = subprocess.run(cmd, cwd=tmp_path, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-4000:]
    assert out.is_dir() and any(out.iterdir())
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out"], "example wrote outside its output directory"
    # every example writes its results through the central reporting (run folders with both reports)
    runs = [p.parent for p in out.rglob("experiment_report.md")]
    assert runs, "no run folder written"
    for run in runs:
        assert (run / "technical_report.md").is_file() and (run / "synthetic.csv").is_file()
