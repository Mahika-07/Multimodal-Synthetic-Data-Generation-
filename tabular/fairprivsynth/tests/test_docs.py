"""Documentation checks: relative links resolve, and the Python code blocks in README.md and docs/ execute.

The code-block test runs each Markdown file's ``python`` blocks in order, in one namespace, inside a temporary
working directory. To keep it fast, training length is capped for the duration of the test (the blocks are checked
for correctness, not for result quality). Blocks that need network access or local data files are skipped
automatically (they call a downloading loader or read ``data/``).
"""

import os
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MARKDOWN = sorted([ROOT / "README.md", *ROOT.glob("docs/*.md")])
NEEDS_EXTERNAL = ("load_heart_file(", "load_german_file(", "load_adult(", "load_compas(", "data/heart_cleveland")
LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")
BLOCK = re.compile(r"```python\n(.*?)```", re.S)


def _ids(paths):
    return [str(p.relative_to(ROOT)) for p in paths]


@pytest.mark.parametrize("md", MARKDOWN + sorted(ROOT.glob("research/**/*.md")),
                         ids=_ids(MARKDOWN + sorted(ROOT.glob("research/**/*.md"))))  # fmt: skip
def test_relative_links_resolve(md):
    broken = []
    for target in LINK.findall(md.read_text()):
        if re.match(r"^[a-z]+:", target) or target.startswith("#"):
            continue  # external URL or same-page anchor
        path = target.split("#")[0]
        if path and not (md.parent / path).exists():
            broken.append(target)
    assert not broken, f"broken links in {md.relative_to(ROOT)}: {broken}"


@pytest.fixture
def capped_training(monkeypatch):
    """Cap epochs so documentation snippets run in seconds (applies wherever the size tier is computed)."""
    import fairprivsynth.synthesizer as synthesizer
    from fairprivsynth.config import apply_size_tier as original

    def capped(cfg, n_rows):
        out, tier = original(cfg, n_rows)
        out.training.epochs = min(out.training.epochs, 6)
        out.training.patience = min(out.training.patience, 3)
        if out.fairness.ramp_epochs is not None:
            out.fairness.ramp_epochs, out.fairness.warmup = 2, 1
        return out, tier

    monkeypatch.setattr(synthesizer, "apply_size_tier", capped)


DOC_FILES = [p for p in MARKDOWN if BLOCK.search(p.read_text())]


@pytest.mark.slow
@pytest.mark.parametrize("md", DOC_FILES, ids=_ids(DOC_FILES))
def test_python_blocks_execute(md, tmp_path, monkeypatch, capped_training):
    blocks = BLOCK.findall(md.read_text())
    monkeypatch.chdir(tmp_path)
    namespace: dict = {"__name__": "__doc_example__"}
    ran = 0
    for code in blocks:
        if any(marker in code for marker in NEEDS_EXTERNAL):
            continue
        exec(compile(code, f"{md.name}:block{ran}", "exec"), namespace)
        ran += 1
    if ran == 0:
        pytest.skip("every block needs network access or a local data file")
    assert os.getcwd() == str(tmp_path)
