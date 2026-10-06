from __future__ import annotations
import importlib.util
import json
from pathlib import Path
from types import ModuleType
import pytest

HERE = Path(__file__).resolve().parent


def load() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "matched_launch_test", HERE / "launch_evaluation.py"
    )
    assert spec and spec.loader
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_fixed_root_timeout_and_schema() -> None:
    m = load()
    assert m.TIMEOUT_SECONDS == 1800
    source = (HERE / "launch_evaluation.py").read_text()
    assert "qwen-granite-matched-fresh-coverage-evaluation-config/v1" in source
    assert "/qwen-granite-matched-fresh-coverage-v1/evaluation-v1" in source


def test_config_final_symlink_is_rejected(tmp_path: Path) -> None:
    m = load()
    target = tmp_path / "config.json"
    target.write_text("{}")
    link = tmp_path / "link.json"
    link.symlink_to(target)
    with pytest.raises(OSError):
        m.read_regular(link.absolute())


def test_launcher_reaches_prespawn_with_exact_generated_shape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    m = load()
    driver = tmp_path / "evaluate_phase.py"
    assert m.__file__ is not None
    launcher = Path(m.__file__).resolve()
    driver.write_text("x")

    def bind(p: Path) -> dict[str, object]:
        return {
            "path": str(p),
            "bytes": p.stat().st_size,
            "sha256": m.hashlib.sha256(p.read_bytes()).hexdigest(),
        }

    output = m.REMOTE_ROOT + "/attempt-v1"
    config = {
        "schema": "qwen-granite-matched-fresh-coverage-evaluation-config/v1",
        "timeout_seconds": 1800,
        "lock": {
            "path": str(m.LOCK_PATH),
            "device": m.LOCK_DEVICE,
            "inode": m.LOCK_INODE,
        },
        "cuda": {"gpu_uuid": m.GPU_UUID},
        "output_root": output,
        "flags": m.FLAGS,
        "code": {"driver": bind(driver), "launcher": bind(launcher)},
    }
    path = tmp_path / "protocol-gh200-v1.json"
    raw = json.dumps(config).encode()
    path.write_bytes(raw)
    reached = {}

    def fake_dispatch(*args: object, **kwargs: object) -> dict[str, object]:
        pre_spawn = args[-1]
        assert callable(pre_spawn)
        pre_spawn()
        reached["yes"] = True
        return {}

    monkeypatch.setattr(m, "_dispatch", fake_dispatch)
    m.main(
        ["--config", str(path), "--config-sha256", m.hashlib.sha256(raw).hexdigest()]
    )
    assert reached == {"yes": True}
