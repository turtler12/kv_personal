from __future__ import annotations

import importlib.util
from pathlib import Path
import signal
import sys
import types
import weakref
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE.parent / "upload-v1/base_driver.py"


def load() -> Any:
    path = HERE / "evaluation_driver.py"
    spec = importlib.util.spec_from_file_location("descriptive_driver_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_measurement_copy_has_only_the_predeclared_parity_change() -> None:
    old = ORIGINAL.read_text()
    new = (HERE / "descriptive_base.py").read_text()
    expected = old.replace(
        '"""Two-host, frozen-endpoint natural continuation diagnostic. No training."""',
        '"""Descriptive-only copy of the frozen measurement path; no training."""', 1)
    expected = expected.replace(
        "    if not parity['passed']:\n"
        "        raise ValueError(f'native cached parity failed: {case[\"id\"]}: {parity}')\n",
        "    parity['original_strict_gate_passed'] = parity['passed']\n", 1)
    assert new == expected


def test_deadline_restores_signal_state() -> None:
    module = load()
    before = signal.getsignal(signal.SIGALRM)
    with module.deadline(10):
        assert signal.getitimer(signal.ITIMER_REAL)[0] > 0
    assert signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0)
    assert signal.getsignal(signal.SIGALRM) is before


def test_deadline_rejects_invalid_or_nested_alarm() -> None:
    module = load()
    with pytest.raises(ValueError, match="timeout changed"):
        with module.deadline(True):
            pass
    signal.setitimer(signal.ITIMER_REAL, 10)
    try:
        with pytest.raises(ValueError, match="unrelated alarm"):
            with module.deadline(1):
                pass
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


def test_binding_and_check_detect_file_mutation(tmp_path: Path) -> None:
    module = load()
    path = tmp_path / "evidence.json"
    path.write_text("{}\n")
    record = module.binding(path)
    assert module.check(record) == path
    path.write_text('{"changed":true}\n')
    with pytest.raises(ValueError, match="bound file changed"):
        module.check(record)


def test_primary_failure_frames_are_cleared_before_cleanup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    module = load()
    reference = None

    class Payload:
        pass

    def fail(*_args):
        nonlocal reference
        retained = Payload()
        reference = weakref.ref(retained)
        raise RuntimeError("authoritative primary")

    class Runtime:
        model = object()

    class Roster:
        NativeRuntime = staticmethod(lambda *_args: Runtime())
        parameter_manifest = staticmethod(lambda *_args: {"manifest_sha256": "a" * 64})

        @staticmethod
        def _final_cleanup(*_args):
            assert reference is not None and reference() is None
            return {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True}

    modules = {"torch": types.SimpleNamespace(), "transformers": types.SimpleNamespace(),
        "mesh_rendering": types.SimpleNamespace(), "roster_runtime": Roster,
        "transfer_controls": types.SimpleNamespace(), "mesh_adapter": types.SimpleNamespace()}
    monkeypatch.setattr(module, "_measure", fail)
    monkeypatch.setattr(module, "load_module", lambda *_args: types.SimpleNamespace())
    monkeypatch.setattr(module.importlib, "import_module", lambda name: modules[name])
    sys.modules["frozen_ablation_driver"] = types.ModuleType("frozen_ablation_driver")
    manifest = tmp_path / "manifest.json"
    captures = tmp_path / "captures.json"
    descriptive = tmp_path / "descriptive.py"
    for path in (manifest, captures):
        path.write_text("{}\n")
    descriptive.write_text("# bound\n")
    protocol = {"manifest": module.binding(manifest), "captures": module.binding(captures),
                "code": {"descriptive_base": module.binding(descriptive)}}
    with pytest.raises(RuntimeError, match="authoritative primary"):
        module.execute(protocol, {}, tmp_path, lambda _row: None)
    assert (tmp_path / "cleanup.json").is_file()
