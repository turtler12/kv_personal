"""verify_env.py accepts the repo's own env and rejects a lock that pins a different version of an installed package."""

import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "venv" / "verify_env.py"


def _verify(repo: Path) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-I", str(SCRIPT), str(repo)], capture_output=True, text=True, timeout=300)


def test_repo_env_matches_lock():
    r = _verify(REPO)
    assert r.returncode == 0, r.stdout + r.stderr


def test_version_drift_is_reported(tmp_path):
    shutil.copy(REPO / "pyproject.toml", tmp_path)
    lock = (REPO / "uv.lock").read_text()
    pinned = 'name = "transformers"\nversion = "5.20.1"'
    assert pinned in lock
    (tmp_path / "uv.lock").write_text(lock.replace(pinned, 'name = "transformers"\nversion = "0.0.1"'))
    r = _verify(tmp_path)
    assert r.returncode == 1 and "transformers==5.20.1 is not in uv.lock" in r.stdout, r.stdout + r.stderr
