"""ERNIE is removed from the repo (user decision 8, 2026-10-23): no code, config, test or doc names it. History stays:
``reports/`` and ``scratchpads/`` are records, and ``docs/MIGRATION.md`` documents the removal itself. Results and maps
on disk are never deleted (they are not in git)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
ALLOWED = {"docs/MIGRATION.md", "docs/CANONICAL_RECIPE.md", "CLAUDE.md", "tests/guards/test_no_ernie.py"}  # the rule


def test_no_ernie_outside_history() -> None:
    if shutil.which("git") is None or not (REPO / ".git").exists():
        pytest.skip("not a git checkout")
    out = subprocess.run(["git", "grep", "-l", "-i", "ernie", "--", "kvt", "configs", "tests", "docs", "scripts",
                          "*.md", "pyproject.toml", ":!reports", ":!scratchpads"],
                         cwd=REPO, capture_output=True, text=True, check=False)
    assert out.returncode in (0, 1), out.stderr
    hits = sorted(set(out.stdout.split()) - ALLOWED)
    assert not hits, f"files naming ERNIE: {hits}"


def test_no_ernie_files_in_the_tree() -> None:
    """The working tree too (a podtest copy has no .git): no ERNIE model / pair config, chat format or golden."""
    for sub in ("kvt", "configs", "tests"):
        for p in (REPO / sub).rglob("*"):
            if p.is_file() and "ernie" in p.name.lower() and "__pycache__" not in p.parts and \
                    not p.name.startswith("test_no_ernie"):
                pytest.fail(f"ERNIE file left: {p.relative_to(REPO)}")
    from kvt.models import chat
    from kvt.models.gqa import FAMILIES

    assert not any("ernie" in n for n in (*chat.FORMATS, *FAMILIES))
