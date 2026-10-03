from __future__ import annotations
import copy
from contextlib import nullcontext
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
import pytest

HERE = Path(__file__).parent
for n in ("objective_switch", "prepare_data"):
    s = importlib.util.spec_from_file_location(n, HERE / f"{n}.py")
    assert s is not None and s.loader is not None
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    sys.modules[n] = m
s = importlib.util.spec_from_file_location(
    "continuation_driver", HERE / "pilot_driver.py"
)
assert s is not None and s.loader is not None
driver = importlib.util.module_from_spec(s)
s.loader.exec_module(driver)


def test_schedule_is_exact_additive_continuation():
    payload = json.loads((HERE / "cases-v1.json").read_text())
    rows = driver.training_schedule(payload)
    assert len(rows) == 1536 and rows[0] == {
        "continuation_step": 1,
        "cumulative_step": 513,
        "epoch": 33,
        "case_id": payload["case_ids"][0],
    }
    assert rows[-1] == {
        "continuation_step": 1536,
        "cumulative_step": 2048,
        "epoch": 128,
        "case_id": payload["case_ids"][-1],
    }
    assert [r["case_id"] for r in rows[:16]] * 96 == [r["case_id"] for r in rows]


def endpoint():
    return {
        "schema": "phi-granite-training-fit-continuation-adapter/v1",
        "step": 2048,
        "pilot_update": 2048,
        "continuation_updates": 1536,
        "arm": "pure_kl",
        "objective": sys.modules["objective_switch"].specification("pure_kl"),
        "dimensions": copy.deepcopy(driver.DIMENSIONS),
        "state_dict": {"x": object()},
        "starting_checkpoint_sha256": driver.START_SHA,
        "optimizer_state_resumed": False,
        "training_data_sha256": "data",
        "seed": 2026100108,
        "provenance": {"source_identity": "q", "target_identity": "p"},
        "quality_certified": False,
        "promotion_allowed": False,
    }


@pytest.mark.parametrize("mutation", ["optimizer", "step", "source", "extra"])
def test_endpoint_lineage_is_closed(mutation):
    value = endpoint()
    if mutation == "optimizer":
        value["optimizer_state_resumed"] = True
    elif mutation == "step":
        value["step"] = 1536
    elif mutation == "source":
        value["provenance"]["source_identity"] = "x"
    else:
        value["extra"] = 1
    with pytest.raises(ValueError, match="lineage"):
        driver.validate_endpoint_payload(
            value,
            "pure_kl",
            {"seed": 2026100108, "data": {"sha256": "data"}},
            {"models": {"phi3": {"identity": "q"}, "granite": {"identity": "p"}}},
        )


def test_runtime_constructor_failure_still_enters_owned_cleanup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    cleaned: list[Any] = []
    monkeypatch.setitem(sys.modules, "base_driver", SimpleNamespace(
        cleanup=lambda _torch, runtime, _path: cleaned.append(runtime)))
    monkeypatch.setitem(sys.modules, "mesh_rendering", SimpleNamespace())

    def fail_runtime(*_args: Any) -> None:
        raise RuntimeError("partial recipient load")

    monkeypatch.setitem(sys.modules, "roster_runtime", SimpleNamespace(
        NativeRuntime=fail_runtime, parameter_manifest=lambda *_args: {}))
    recipient = tmp_path / "recipient"
    recipient.mkdir()
    with pytest.raises(RuntimeError, match="partial recipient load"):
        driver.run_training_arm({}, {}, {}, {}, recipient, "pure_kl", SimpleNamespace(),
                                SimpleNamespace(), lambda _row: None)
    assert cleaned == [None]


def test_evaluate_preserves_parity_and_records_case_memory_barriers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    parity = {"exact_argmax": True, "nll_tolerance": 1e-4, "kl_tolerance": 1e-5}
    candidate, untrained = object(), object()
    calls = 0

    def measure(_runtime: Any, case: dict[str, Any], protocol: dict[str, Any],
                *_args: Any) -> dict[str, Any]:
        nonlocal calls
        assert protocol["parity"] == parity
        calls += 1
        return {"case_id": case["id"]}

    manifest = {"finite": True, "tensor_count": 1,
        "tensors": [{"name": "weight", "finite": True}]}
    manifest["manifest_sha256"] = driver.canonical(manifest)
    monkeypatch.setattr(driver, "load_candidate", lambda *_args: candidate)
    monkeypatch.setattr(driver, "lifetime_barrier", lambda _torch: {
        "sequence": ["gc.collect", "cuda.synchronize", "cuda.empty_cache", "cuda.synchronize"],
        "before": {"allocated": 1, "reserved": 1},
        "after": {"allocated": 1, "reserved": 1},
        "observed_peak_allocated": 1, "observed_peak_reserved": 1})
    monkeypatch.setitem(sys.modules, "base_driver", SimpleNamespace(measure_case=measure))
    monkeypatch.setitem(sys.modules, "resource_guard", SimpleNamespace(
        binding=lambda path: {"path": str(path), "bytes": path.stat().st_size,
                              "sha256": driver.sha(path)}))
    monkeypatch.setitem(sys.modules, "roster_runtime", SimpleNamespace(
        parameter_manifest=lambda _torch, value: manifest if value is candidate else {
            **manifest, "manifest_sha256": "b" * 64}))
    monkeypatch.setitem(sys.modules, "transfer_controls", SimpleNamespace(
        build_untrained_control=lambda *_args: (untrained, {"control": "test"})))
    monkeypatch.setitem(sys.modules, "mesh_adapter", SimpleNamespace(PositionAwareAdapter=object))
    torch = SimpleNamespace(no_grad=nullcontext, cuda=SimpleNamespace(empty_cache=lambda: None))
    recipient = tmp_path / "recipient"
    recipient.mkdir()
    payload = {"cases": [{"id": f"case-{index}", "study_split": "training"}
                         for index in range(16)]}
    result = driver.evaluate(object(), {"parity": parity}, payload, {}, {}, recipient,
                             {"sha256": "c" * 64}, "starting_checkpoint", torch,
                             lambda _row: None)
    assert calls == 16 and result["rows"] == 16
    assert len((recipient / "evaluation/starting_checkpoint/memory-observations.jsonl")
               .read_text().splitlines()) == 16


def test_source_verification_rejects_physical_change(tmp_path):
    p = tmp_path / "x.pt"
    p.write_bytes(b"abc")
    payload = {"case_ids": ["a"]}
    captures = {"a": {"file": {"path": str(p), "bytes": 3, "sha256": driver.sha(p)}}}
    driver.verify_sources(captures, payload, tmp_path / "receipt.json")
    p.write_bytes(b"abd")
    with pytest.raises(ValueError, match="binding"):
        driver.verify_sources(captures, payload, tmp_path / "receipt2.json")


def test_producer_and_comparator_share_cumulative_checkpoint_name(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    class Tensor:
        def detach(self) -> Tensor:
            return self

        def cpu(self) -> Tensor:
            return self

        def clone(self) -> Tensor:
            return self

    class Adapter:
        @staticmethod
        def state_dict() -> dict[str, Tensor]:
            return {"weight": Tensor()}

    torch = SimpleNamespace(save=lambda _value, stream: stream.write(b"checkpoint"))
    monkeypatch.setitem(sys.modules, "resource_guard", SimpleNamespace(
        binding=lambda path: {"path": str(path), "bytes": path.stat().st_size,
                              "sha256": driver.sha(path)}))
    record = driver.save_checkpoint(Adapter(), "pure_kl", {"data": {"sha256": "data"},
        "seed": 2026100108}, tmp_path, {"provenance": {}}, torch, 2048)
    assert Path(record["path"]).name == "step-02048.pt"
    assert json.loads((tmp_path / "step-02048.json").read_text()) == record


def test_actual_protocol_cpu_validation_boundary(monkeypatch):
    protocol_path = HERE / "protocol-h100-v1.json"
    protocol = json.loads(protocol_path.read_text())
    staged = HERE / "upload-v1"

    def local_check(record):
        remote = Path(record["path"])
        if remote.name in set(driver.CODE_FILES.values()):
            return HERE / remote.name
        if remote.name == "captures.json":
            return staged / "source-captures.json"
        candidate = staged / remote.name
        if candidate.exists():
            return candidate
        if record == protocol["starting_checkpoint"]:
            return staged / "PLAN.md"
        raise AssertionError(remote)

    guard = SimpleNamespace(
        LIMITS={
            key: protocol["cuda"][key]
            for key in protocol["cuda"]
            if key not in {"device", "gpu_uuid", "protected_pid"}
        },
        VERSIONS=protocol["runtime_versions"],
    )
    monkeypatch.setitem(sys.modules, "resource_guard", guard)
    monkeypatch.setattr(driver, "check", local_check)
    monkeypatch.setattr(
        driver.importlib.metadata,
        "version",
        lambda key: protocol["runtime_versions"][key],
    )
    parsed, payload = driver.validate(protocol_path, driver.sha(protocol_path))
    assert parsed["objectives"]["pure_kl"]["weight_sweep"] is False
    assert len(driver.training_schedule(payload)) == 1536
