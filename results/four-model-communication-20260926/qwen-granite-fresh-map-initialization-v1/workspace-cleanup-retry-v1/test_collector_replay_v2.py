from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parent
ORIGINAL = ROOT / "collect_screen.py"
REPLAY = ROOT / "collector-replay-v2.py"
CONFIG = ROOT / "protocol-gh200-v1.json"
STAGED = ROOT / "upload-v1"


def load(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


collector = load(REPLAY, "fresh_map_screen_collector_replay_v2")


def test_repair_is_exact_launcher_filename_substitution() -> None:
    original = ORIGINAL.read_text()
    repaired = REPLAY.read_text()
    old = 'REMOTE_LAUNCHER = REMOTE_ROOT + "/code-v1/launch_screen.py"'
    new = 'REMOTE_LAUNCHER = REMOTE_ROOT + "/code-v1/launch_evaluation.py"'
    assert original.count(old) == 1
    assert new not in original
    assert repaired == original.replace(old, new)


def test_actual_frozen_config_and_all_code_bindings_validate() -> None:
    raw = CONFIG.read_bytes()
    config = json.loads(raw)
    assert hashlib.sha256(raw).hexdigest() == (
        "b991b32a5e352fbf91d80a1e3eaa3fc3f5cf28bd9329e41eed32bc0f1e88022d"
    )
    assert config["output_root"] == collector.REMOTE_ROOT + "/attempt-v1"
    assert config["code"]["launcher"]["path"] == collector.REMOTE_LAUNCHER

    expected_staged_names = {
        "driver": "evaluate_phase.py",
        "launcher": "launch_evaluation.py",
        "collector": "collect_screen.py",
    }
    assert set(config["code"]) == set(expected_staged_names)
    for role, name in expected_staged_names.items():
        staged_raw = (STAGED / name).read_bytes()
        binding = config["code"][role]
        assert binding == {
            "path": collector.REMOTE_ROOT + "/code-v1/" + name,
            "bytes": len(staged_raw),
            "sha256": hashlib.sha256(staged_raw).hexdigest(),
        }

    collector._validate_config(config, Path(config["output_root"]))


def test_old_launcher_contract_is_rejected() -> None:
    config = json.loads(CONFIG.read_bytes())
    config["code"]["launcher"]["path"] = (
        collector.REMOTE_ROOT + "/code-v1/launch_screen.py"
    )
    with pytest.raises(collector.ScreenCollectionError, match="config collection"):
        collector._validate_config(config, Path(config["output_root"]))
