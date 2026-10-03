from __future__ import annotations

import importlib.util
import hashlib
import json
import copy
from contextlib import nullcontext
from pathlib import Path
import signal
import sys
import time
from types import SimpleNamespace
from typing import Any
import weakref

import pytest


HERE = Path(__file__).resolve().parent
for name in ("objective_switch", "prepare_data"):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules[name] = module
SPEC = importlib.util.spec_from_file_location("ablation_driver", HERE / "pilot_driver.py")
assert SPEC is not None and SPEC.loader is not None
driver = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(driver)


def test_training_schedule_repeats_exact_sixteen_case_order_32_times() -> None:
    payload = json.loads((HERE / "cases-v1.json").read_text())
    schedule = driver.training_schedule(payload)
    assert len(schedule) == 512 and len({row["case_id"] for row in schedule}) == 16
    assert schedule[0] == {"step": 1, "epoch": 1, "case_id": payload["cases"][0]["id"]}
    assert schedule[-1] == {"step": 512, "epoch": 32,
                           "case_id": payload["cases"][15]["id"]}
    assert [row["case_id"] for row in schedule[:16]] * 32 == [row["case_id"] for row in schedule]


def test_stage_deadline_is_enforced_and_restored() -> None:
    previous = signal.getsignal(signal.SIGALRM)
    with pytest.raises(driver.StageTimeoutError, match="source stage exceeded"):
        with driver.stage_deadline(1, "source"):
            time.sleep(1.1)
    assert signal.getsignal(signal.SIGALRM) == previous
    assert signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0)


@pytest.mark.parametrize("mutation", ["dimensions", "data", "seed", "source", "target", "extra"])
def test_endpoint_lineage_rejects_scientific_identity_drift(mutation: str) -> None:
    objective = sys.modules["objective_switch"]
    protocol = {"seed": 2026100106, "data": {"sha256": "data-sha"}}
    manifest = {"models": {"qwen3": {"identity": "qwen-id"},
                           "phi3": {"identity": "phi-id"}}}
    saved = {"schema": "natural-training-fit-adapter/v1", "step": 512,
        "pilot_update": 512, "arm": "ce_kl_cache",
        "objective": objective.specification("ce_kl_cache"),
        "dimensions": copy.deepcopy(driver.DIMENSIONS), "state_dict": {"weight": object()},
        "starting_checkpoint_sha256": driver.START_SHA, "training_data_sha256": "data-sha",
        "seed": 2026100106, "provenance": {"source_identity": "qwen-id",
                                            "target_identity": "phi-id"},
        "quality_certified": False, "promotion_allowed": False}
    if mutation == "dimensions":
        saved["dimensions"]["rank"] = 128
    elif mutation == "data":
        saved["training_data_sha256"] = "foreign"
    elif mutation == "seed":
        saved["seed"] = 7
    elif mutation == "source":
        saved["provenance"]["source_identity"] = "foreign"
    elif mutation == "target":
        saved["provenance"]["target_identity"] = "foreign"
    else:
        saved["unexpected"] = True
    with pytest.raises(ValueError, match="lineage"):
        driver.validate_endpoint_payload(saved, "ce_kl_cache", protocol, manifest)


def test_recipient_freezes_three_endpoints_before_any_train_evaluation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    events: list[str] = []
    base = SimpleNamespace(
        frozen_after=lambda *_args: events.append("model-frozen"),
        cleanup=lambda *_args: events.append("cleanup"),
    )
    runtime = SimpleNamespace(model=object())
    roster = SimpleNamespace(
        NativeRuntime=lambda *_args: runtime,
        parameter_manifest=lambda *_args: {"manifest_sha256": "native", "finite": True},
    )
    monkeypatch.setitem(sys.modules, "base_driver", base)
    monkeypatch.setitem(sys.modules, "roster_runtime", roster)
    monkeypatch.setitem(sys.modules, "mesh_rendering", SimpleNamespace())

    def fake_train(*args: Any) -> tuple[dict[str, Any], str]:
        label = args[5]
        events.append(f"train:{label}")
        return {"path": f"/{label}.pt", "bytes": 1, "sha256": label.ljust(64, "0")}, "same-start"

    def fake_evaluate(*args: Any) -> dict[str, Any]:
        recipient = args[5]
        label = args[7]
        assert (recipient / "ENDPOINTS-FROZEN.json").is_file()
        events.append(f"eval:{label}")
        return {"rows": 16}

    monkeypatch.setattr(driver, "run_training_arm", fake_train)
    monkeypatch.setattr(driver, "evaluate", fake_evaluate)
    monkeypatch.setattr(driver, "verify_sources", lambda *_args: {"rows": 16})
    protocol = {"stage_timeout_seconds": {"training": 2700, "evaluation": 900},
                "starting_checkpoint": {"path": "/start.pt", "bytes": 1,
                                        "sha256": driver.START_SHA}}
    output = tmp_path / "output"
    output.mkdir()
    driver.recipient(protocol, {"cases": [], "case_ids": []}, {}, {}, output,
                     SimpleNamespace(), SimpleNamespace(), lambda _row: None)
    assert events[:3] == ["train:ce_kl_cache", "train:kl_cache", "train:pure_kl"]
    assert events[3:7] == ["eval:starting_checkpoint", "eval:ce_kl_cache",
                          "eval:kl_cache", "eval:pure_kl"]
    assert events[-2:] == ["model-frozen", "cleanup"]


def test_training_primary_frames_clear_before_cleanup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    reference = None

    class Retained:
        pass

    def fail(*_args: Any) -> None:
        nonlocal reference
        retained = Retained()
        reference = weakref.ref(retained)
        raise RuntimeError("authoritative training failure")

    def cleanup(*_args: Any) -> None:
        assert reference is not None and reference() is None

    monkeypatch.setitem(sys.modules, "base_driver", SimpleNamespace(cleanup=cleanup))
    monkeypatch.setitem(sys.modules, "mesh_rendering", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "roster_runtime", SimpleNamespace(
        NativeRuntime=lambda *_args: SimpleNamespace(model=object()),
        parameter_manifest=lambda *_args: {"manifest_sha256": "a" * 64, "finite": True}))
    monkeypatch.setattr(driver, "train_arm", fail)
    recipient = tmp_path / "recipient"
    recipient.mkdir()
    with pytest.raises(RuntimeError, match="authoritative training failure"):
        driver.run_training_arm({}, {}, {}, {}, recipient, "pure_kl", SimpleNamespace(),
                                SimpleNamespace(), lambda _row: None)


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


def test_evaluate_passes_exact_protocol_parity_to_production_measurement(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    parity = {"exact_argmax": True, "nll_tolerance": 1e-4, "kl_tolerance": 1e-5}
    candidate = SimpleNamespace(eval=lambda: candidate, requires_grad_=lambda _value: candidate)
    untrained = object()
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


def test_built_protocol_has_exact_matched_contrast_and_no_tensor_upload() -> None:
    protocol_path = HERE / "protocol-gh200-v1.json"
    if not protocol_path.exists():
        pytest.skip("bundle is built only after root freezes the protocol")
    protocol = json.loads(protocol_path.read_text())
    assert protocol["training_arms"] == list(driver.ARMS)
    assert protocol["evaluation_candidates"] == list(driver.CANDIDATES)
    assert protocol["updates_per_arm"] == 512
    assert protocol["starting_checkpoint"]["sha256"] == driver.START_SHA
    assert protocol["starting_checkpoint"]["bytes"] == driver.START_BYTES
    assert protocol["stage_timeout_seconds"] == {
        "source": 600, "training": 2700, "evaluation": 900}
    assert protocol["fit_criterion_per_bucket"] == {"maximum_mean_native_kl": 0.02}
    assert protocol["interpretation"]["baseline_must_fail_same_bucket"] is True
    assert protocol["audit_independent_acceptance"]["sha256"] == (
        "518be893ff696f32448dd898dc18db81de442a6855354ef5dc821daf75f7a31e")
    for key, name in driver.CODE_FILES.items():
        path = HERE / "upload-v1" / name
        assert protocol["code"][key]["bytes"] == path.stat().st_size
        assert protocol["code"][key]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = json.loads((HERE / "upload-manifest-v1.json").read_text())
    assert manifest["no_model_or_cache_tensor_upload"] is True
    assert not any(Path(row["path"]).suffix in {".pt", ".pth", ".bin", ".safetensors"}
                   for row in manifest["files"])
