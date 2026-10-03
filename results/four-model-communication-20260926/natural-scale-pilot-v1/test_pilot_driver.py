from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import pytest
import torch


HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
spec = importlib.util.spec_from_file_location("distillation_pilot_driver", HERE / "pilot_driver.py")
assert spec is not None and spec.loader is not None
driver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)


def _binding(path: Path) -> dict[str, Any]:
    return {"path": str(path.resolve()), "bytes": path.stat().st_size,
            "sha256": driver.sha(path)}


@pytest.mark.parametrize("mutation", ["hash", "size", "extra", "symlink"])
def test_check_rejects_binding_and_path_drift(tmp_path: Path, mutation: str) -> None:
    path = tmp_path / "input.json"
    path.write_text("{}\n")
    record = _binding(path)
    if mutation == "hash":
        record["sha256"] = "0" * 64
    elif mutation == "size":
        record["bytes"] += 1
    elif mutation == "extra":
        record["unexpected"] = True
    else:
        link = tmp_path / "link.json"
        link.symlink_to(path)
        record = {**record, "path": str(link)}
    with pytest.raises(ValueError, match="file binding changed"):
        driver.check(record)


class TinyAdapter(torch.nn.Module):
    def __init__(self, **dimensions: int) -> None:
        super().__init__()
        self.dimensions = dimensions or {
            "source_layers": 1, "source_width": 2, "target_layers": 1,
            "target_width": 2, "rank": 1, "residual_rank": 1,
        }
        self.weight = torch.nn.Parameter(torch.tensor([1.25], dtype=torch.float32))
        self.requested_device: str | None = None

    def to(self, device: Any = None, *args: Any, **kwargs: Any) -> TinyAdapter:
        del args, kwargs
        self.requested_device = str(device)
        return self


def test_checkpoint_roundtrip_and_lineage(monkeypatch: pytest.MonkeyPatch,
                                          tmp_path: Path) -> None:
    import mesh_adapter

    monkeypatch.setattr(mesh_adapter, "PositionAwareAdapter", TinyAdapter)
    parent = {"provenance": {"source": "qwen3", "target": "phi3"},
              "target_supervision": "capture"}
    protocol = {"data": {"sha256": "d" * 64}}
    adapter = TinyAdapter()
    record = driver.save_checkpoint(adapter, 2048, protocol, tmp_path, torch, parent)
    loaded = driver.load_endpoint(record, torch, 2048)
    assert loaded.requested_device == "cuda:0"
    assert torch.equal(loaded.weight, adapter.weight)
    saved = torch.load(Path(record["path"]), map_location="cpu", weights_only=True)
    assert saved["parent_checkpoint_sha256"] == driver.PARENT_SHA
    assert saved["training_data_sha256"] == "d" * 64
    assert saved["target_supervision_transition"] == {
        "from": "capture", "to": "online", "parent_checkpoint_sha256": driver.PARENT_SHA,
    }
    with pytest.raises(ValueError, match="endpoint reload lineage changed"):
        driver.load_endpoint(record, torch, 256)


class _TrainAdapter(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))


def _install_train_stubs(monkeypatch: pytest.MonkeyPatch, record: dict[str, Any],
                         scheduled_case: str) -> None:
    import base_driver
    import roster_runtime
    import train_core

    monkeypatch.setattr(base_driver, "load_adapter", lambda *_args: _TrainAdapter())
    monkeypatch.setattr(roster_runtime, "parameter_manifest", lambda *_args: {
        "manifest_sha256": "a" * 64, "finite": True,
    })
    monkeypatch.setattr(driver, "save_checkpoint", lambda *_args: record)
    monkeypatch.setattr(train_core, "build_optimizer", lambda *_args: SimpleNamespace())

    def invoke(_runtime: Any, _adapter: Any, _schedule: Any, load_step: Any,
               _optimizer: Any, _torch: Any, _sink: Any) -> Any:
        load_step({"step": 1, "block": 1, "case_id": scheduled_case})
        raise AssertionError("load_step unexpectedly accepted the case")

    monkeypatch.setattr(train_core, "train_2048", invoke)


def test_training_rejects_validation_case_before_capture_load(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    parent = tmp_path / "parent.pt"
    torch.save({"state_dict": {}, "provenance": {}}, parent)
    reference = tmp_path / "reference.jsonl"
    reference.write_text("{}\n" * 512)
    protocol = {"checkpoint": _binding(parent), "first_block_reference": _binding(reference)}
    payload = {
        "cases": [{"id": "train", "article_sha256": "1" * 64},
                  {"id": "validation", "article_sha256": "2" * 64}],
        "training_ids": ["train"],
        "training_order": [{"step": 1, "block": 1, "case_id": "validation"}],
    }
    _install_train_stubs(monkeypatch, protocol["checkpoint"], "validation")
    with pytest.raises(ValueError, match="validation entered optimization"):
        driver.train(None, protocol, payload, {}, {}, tmp_path, torch, lambda _row: None)


def test_training_crosschecks_capture_case_and_article(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    parent = tmp_path / "parent.pt"
    capture = tmp_path / "capture.pt"
    torch.save({"state_dict": {}, "provenance": {}}, parent)
    torch.save({"case_id": "different", "article_sha256": "1" * 64}, capture)
    reference = tmp_path / "reference.jsonl"
    reference.write_text("{}\n" * 512)
    protocol = {"checkpoint": _binding(parent), "first_block_reference": _binding(reference)}
    payload = {
        "cases": [{"id": "train", "article_sha256": "1" * 64}],
        "training_ids": ["train"],
        "training_order": [{"step": 1, "block": 1, "case_id": "train"}],
    }
    captures = {"train": {"file": _binding(capture)}}
    _install_train_stubs(monkeypatch, protocol["checkpoint"], "train")
    with pytest.raises(ValueError, match="source identity changed"):
        driver.train(None, protocol, payload, {}, captures, tmp_path, torch, lambda _row: None)


def test_recipient_requires_endpoint_barrier_before_validation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    import base_driver
    import roster_runtime

    class Runtime:
        model = object()

    monkeypatch.setattr(roster_runtime, "NativeRuntime", lambda *_args: Runtime())
    monkeypatch.setattr(roster_runtime, "parameter_manifest", lambda *_args: {})
    monkeypatch.setattr(driver, "train", lambda *_args: {"0": {}, "2048": {}})
    called = []
    monkeypatch.setattr(driver, "evaluate", lambda *_args: called.append(True))
    monkeypatch.setattr(base_driver, "cleanup", lambda *_args: None)
    with pytest.raises(ValueError, match="validation before endpoint freeze"):
        driver.recipient({}, {}, {}, {}, tmp_path, torch, object(), lambda _row: None)
    assert called == []
    assert json.loads((tmp_path / "recipient/stage-error.json").read_text())["error"] \
        == "validation before endpoint freeze"


def test_first_block_parity_rejects_changed_training_before_second_block(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    import train_core
    parent = tmp_path / "parent.pt"
    torch.save({"state_dict": {}, "provenance": {}}, parent)
    reference = tmp_path / "reference.jsonl"
    previous = {"step": 1, "case_id": "train", "ce": 1.0,
                "kl_native_to_mapped": 0.5, "normalized_prefix_cache_mse": 1.0, "loss": 1.52}
    reference.write_text((json.dumps(previous) + "\n") * 512)
    protocol = {"checkpoint": _binding(parent), "first_block_reference": _binding(reference)}
    _install_train_stubs(monkeypatch, protocol["checkpoint"], "train")
    def invoke(_runtime: Any, _adapter: Any, _schedule: Any, _load: Any,
               _optimizer: Any, _torch: Any, sink: Any) -> Any:
        sink({**previous, "ce": 1.1})
        raise AssertionError("numerical mismatch was accepted")
    monkeypatch.setattr(train_core, "train_2048", invoke)
    with pytest.raises(ValueError, match="first block numerical parity"):
        driver.train(None, protocol, {"cases": [], "training_order": []}, {}, {}, tmp_path,
                     torch, lambda _row: None)


@pytest.mark.parametrize("field", ["comparison_baselines", "first_block_parity", "optimizer",
    "objective", "validation_gates_per_bucket", "absolute_diagnostic_gates_per_bucket", "parity"])
def test_validate_rejects_changed_prospective_contract_before_import(
    tmp_path: Path, field: str,
) -> None:
    protocol = json.loads((HERE / "protocol-gh200-v1.json").read_text())
    protocol[field] = {}
    path = tmp_path / "mutated.json"
    path.write_text(json.dumps(protocol))
    with pytest.raises(ValueError, match="prospective pilot contract"):
        driver.validate(path, driver.sha(path))
