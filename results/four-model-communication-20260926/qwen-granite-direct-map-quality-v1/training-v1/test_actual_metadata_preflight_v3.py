from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent
SUBJECT = HERE / "actual_metadata_preflight_v3.py"


def load() -> Any:
    spec = importlib.util.spec_from_file_location(
        "direct_map_preflight_v3_test", SUBJECT
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_exact_reviewed_v2_mapper_loads() -> None:
    subject = load()
    mapper = subject.load_mapper()
    assert callable(mapper.load_frozen_preflight)
    assert callable(mapper.install_roster_mapping)


def test_missing_main_v2_review_fails_before_driver_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    subject = load()
    missing = tmp_path / "missing-review.json"
    monkeypatch.setattr(subject, "MAIN_REVIEW", missing)
    base = ModuleType("base")
    setattr(
        base,
        "read_regular",
        lambda path: pytest.fail("driver read preceded review existence"),
    )
    builder = ModuleType("builder")
    setattr(builder, "REQUIRED_LOCAL_CODE", {})

    with pytest.raises(RuntimeError, match="driver receipt is absent"):
        subject.reviewed_v2_code(base, builder, {})


def test_changed_mapper_never_executes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    subject = load()
    marker = tmp_path / "executed"
    changed = tmp_path / "mapper.py"
    changed.write_text(f"open({str(marker)!r}, 'w').write('bad')\n")
    monkeypatch.setattr(subject, "MAPPER", changed)

    with pytest.raises(RuntimeError, match="reviewed v2 metadata mapper"):
        subject.load_mapper()

    assert not marker.exists()


def test_main_installs_two_argument_review_callback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    subject = load()
    observed: list[tuple[object, object, object]] = []
    base = ModuleType("base")
    setattr(base, "read_regular", lambda path: subject.V2_FAILURE.read_bytes())

    def base_main() -> None:
        callback = getattr(base, "require_review")
        callback("builder", "fixed")

    setattr(base, "main", base_main)
    mapper = ModuleType("mapper")
    setattr(mapper, "load_frozen_preflight", lambda: base)
    setattr(mapper, "install_roster_mapping", lambda current: None)
    monkeypatch.setattr(subject, "load_mapper", lambda: mapper)
    monkeypatch.setattr(
        subject,
        "reviewed_v2_code",
        lambda current, builder, fixed: observed.append((current, builder, fixed)),
    )

    subject.main()

    assert observed == [(base, "builder", "fixed")]
