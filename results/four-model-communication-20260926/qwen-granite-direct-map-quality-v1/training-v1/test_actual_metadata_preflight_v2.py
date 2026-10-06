from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent
SUBJECT = HERE / "actual_metadata_preflight_v2.py"


def load() -> Any:
    spec = importlib.util.spec_from_file_location(
        "direct_map_preflight_v2_test", SUBJECT
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_actual_frozen_preflight_and_failure_are_bound() -> None:
    subject = load()
    base = subject.load_frozen_preflight()
    assert callable(base.main)
    assert (
        hashlib.sha256(subject.snapshot(subject.BASE)).hexdigest()
        == subject.BASE_SHA256
    )
    assert (
        hashlib.sha256(subject.snapshot(subject.FAILURE)).hexdigest()
        == subject.FAILURE_SHA256
    )


def test_changed_frozen_preflight_never_executes(tmp_path: Path) -> None:
    subject = load()
    marker = tmp_path / "executed"
    changed = tmp_path / "changed.py"
    changed.write_text(f"open({str(marker)!r}, 'w').write('bad')\n")

    with pytest.raises(RuntimeError, match="frozen v1 preflight changed"):
        subject.load_frozen_preflight(changed, subject.FAILURE)

    assert not marker.exists()


def test_exact_roster_binding_is_copied_to_private_stage(tmp_path: Path) -> None:
    subject = load()
    base = ModuleType("base")
    setattr(base, "remap_bindings", lambda value, staged, members: None)
    subject.install_roster_mapping(base)
    raw = subject.snapshot(subject.LOCAL_ROSTER)
    record = {
        "path": subject.REMOTE_ROSTER,
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }

    base.remap_bindings({"manifest": record}, tmp_path, set())

    mapped = Path(record["path"])
    assert mapped.parent == tmp_path
    assert mapped.read_bytes() == raw
    assert mapped != subject.LOCAL_ROSTER


@pytest.mark.parametrize("field,value", [("bytes", 1), ("sha256", "0" * 64)])
def test_roster_mapping_rejects_changed_binding(
    tmp_path: Path, field: str, value: object
) -> None:
    subject = load()
    base = ModuleType("base")
    setattr(base, "remap_bindings", lambda current, staged, members: None)
    subject.install_roster_mapping(base)
    raw = subject.snapshot(subject.LOCAL_ROSTER)
    record: dict[str, object] = {
        "path": subject.REMOTE_ROSTER,
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }
    record[field] = value

    with pytest.raises(RuntimeError, match="roster manifest binding changed"):
        base.remap_bindings({"manifest": record}, tmp_path, set())


def test_unrelated_binding_is_not_remapped(tmp_path: Path) -> None:
    subject = load()
    base = ModuleType("base")
    setattr(base, "remap_bindings", lambda current, staged, members: None)
    subject.install_roster_mapping(base)
    record = {"path": "/unrelated.json", "bytes": 2, "sha256": "0" * 64}

    base.remap_bindings({"other": record}, tmp_path, set())

    assert record["path"] == "/unrelated.json"
    assert not list(tmp_path.iterdir())
