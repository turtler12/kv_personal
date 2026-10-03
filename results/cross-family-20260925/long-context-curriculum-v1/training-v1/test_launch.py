import importlib.util
from contextlib import ExitStack
from pathlib import Path

import pytest


SPEC = importlib.util.spec_from_file_location("curriculum_launcher", Path(__file__).with_name("launch.py"))
assert SPEC is not None and SPEC.loader is not None
LAUNCH = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(LAUNCH)


@pytest.mark.parametrize("suffix", [".log", "-launch.json", "-supervisor-exit.json"])
def test_stale_artifact_prevents_any_process_start(tmp_path, monkeypatch, suffix):
    monkeypatch.setattr(LAUNCH, "HERE", tmp_path)
    (tmp_path / f"mps-v1{suffix}").write_text("preserved")
    spawned = []
    with ExitStack() as stack:
        with pytest.raises(ValueError, match="artifacts already exist"):
            LAUNCH.reserve_artifacts(stack, "mps-v1")
            spawned.append(True)
    assert not spawned
    assert (tmp_path / f"mps-v1{suffix}").read_text() == "preserved"
    assert len(list(tmp_path.iterdir())) == 1


def test_all_artifacts_reserved_before_spawn_point(tmp_path, monkeypatch):
    monkeypatch.setattr(LAUNCH, "HERE", tmp_path)
    with ExitStack() as stack:
        streams = LAUNCH.reserve_artifacts(stack, "mps-v1")
        assert len(list(tmp_path.iterdir())) == 3
        assert set(streams) == {"log", "launch", "exit"}
        LAUNCH.write_record(streams["launch"], {"driver_pid": 123})
    assert '"driver_pid": 123' in (tmp_path / "mps-v1-launch.json").read_text()
