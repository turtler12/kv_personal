from __future__ import annotations

import importlib.util
import hashlib
import json
import copy
from pathlib import Path
import signal
import sys
import time
from types import SimpleNamespace
from typing import Any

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


def test_training_schedule_is_one_pass_over_exact_first_512() -> None:
    payload = json.loads((HERE / "cases-v1.json").read_text())
    schedule = driver.training_schedule(payload)
    assert len(schedule) == len({row["case_id"] for row in schedule}) == 512
    assert schedule[0] == {"step": 1, "block": 1, "case_id": payload["cases"][0]["id"]}
    assert schedule[-1] == {"step": 512, "block": 4,
                           "case_id": payload["cases"][511]["id"]}
    assert all(case["study_split"] == "validation" for case in payload["cases"][512:])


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
    protocol = {"seed": 2026100105, "data": {"sha256": "data-sha"}}
    manifest = {"models": {"qwen3": {"identity": "qwen-id"},
                           "phi3": {"identity": "phi-id"}}}
    saved = {"schema": "natural-objective-ablation-adapter/v1", "step": 512,
        "pilot_update": 512, "arm": "unchanged_objective",
        "objective": objective.specification("unchanged_objective"),
        "dimensions": copy.deepcopy(driver.DIMENSIONS), "state_dict": {"weight": object()},
        "starting_checkpoint_sha256": driver.START_SHA, "training_data_sha256": "data-sha",
        "seed": 2026100105, "provenance": {"source_identity": "qwen-id",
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
        driver.validate_endpoint_payload(saved, "unchanged_objective", protocol, manifest)


def test_recipient_freezes_both_endpoints_before_any_dev(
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
        return {"rows": 64}

    monkeypatch.setattr(driver, "run_training_arm", fake_train)
    monkeypatch.setattr(driver, "evaluate", fake_evaluate)
    monkeypatch.setattr(driver, "verify_sources", lambda *_args: {"rows": 576})
    protocol = {"stage_timeout_seconds": {"training": 1800, "evaluation": 1200},
                "starting_checkpoint": {"path": "/start.pt", "bytes": 1,
                                        "sha256": driver.START_SHA}}
    output = tmp_path / "output"
    output.mkdir()
    driver.recipient(protocol, {"cases": [], "case_ids": []}, {}, {}, output,
                     SimpleNamespace(), SimpleNamespace(), lambda _row: None)
    assert events[:2] == ["train:unchanged_objective", "train:kl_cache_ablation"]
    assert events[2:5] == ["eval:starting_checkpoint", "eval:unchanged_objective",
                          "eval:kl_cache_ablation"]
    assert events[-2:] == ["model-frozen", "cleanup"]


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
        "source": 600, "training": 1800, "evaluation": 1200}
    assert protocol["relative_gates_per_bucket"][
        "no_worse_mean_nll_and_kl_than_starting_checkpoint"] is True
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
