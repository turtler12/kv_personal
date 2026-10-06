from __future__ import annotations
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load():
    s = importlib.util.spec_from_file_location("la", ROOT / "launch_evaluation.py")
    assert s and s.loader
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def test_retry_root_and_bounds():
    m = load()
    assert m.REMOTE_ROOT.endswith("/qwen-granite-repeat-pass-bridge-v1/evaluation-v1")
    assert m.TIMEOUT_SECONDS == 900
