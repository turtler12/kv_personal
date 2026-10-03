from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

import capture_phase as subject


def _config() -> dict:
    return {
        "schema": subject.CONFIG_SCHEMA,
        "worker_id": "h100",
        "seed": 2026100222,
        "helpers": {name: {} for name in subject.HELPERS},
        "data": {},
        "data_readiness": {},
        "data_construction": {},
        "exclusions": {},
        "fit_acceptance": {},
        "fit_config": {},
        "fit_result": {},
        "fit_source_manifest": {},
        "fit_physical_closure": {},
        "manifest": {},
        "plan": {},
        "plan_approval": {},
        "code": {},
        "cuda": {
            "allocator_limit_bytes": 44 << 30,
            "process_ceiling_bytes": 43 << 30,
            "process_rss_ceiling_bytes": 64 << 30,
            "disk_reserve_bytes": 30 << 30,
            "device": "cuda:0",
            "minimum_free_bytes": 50 << 30,
            "minimum_host_available_bytes": 64 << 30,
            "protected_pid": 68068,
            "gpu_uuid": "GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e",
        },
        "lock": {},
        "output_root": "/tmp/route",
        "timeout_seconds": 7200,
        "inner_timeout_seconds": 7080,
        "model": {
            "alias": "olmo2",
            "identity": subject.SOURCE_IDENTITY,
            "artifact_manifest_sha256": subject.SOURCE_ARTIFACT,
            "load_dtype": "float16",
            "execution_dtype": "float32",
        },
        "capture": {
            "total_cases": 2112,
            "reused_cases": 20,
            "new_cases": 2092,
            "content_dtype": "float32",
            "source_only": True,
            "scored_tokens": 64,
            "total_source_tokens": 830832,
            "total_raw_bytes": 871190495232,
            "new_source_tokens": 822999,
            "new_raw_bytes": 862976999424,
        },
        "tensor_budget": {
            "new_files": 2092,
            "new_bytes_maximum": 1 << 40,
            "disk_reserve_bytes": 30 << 30,
        },
        "flags": dict(subject.FLAGS),
    }


def test_config_contract_and_caps() -> None:
    subject.validate_config(_config())
    config = _config()
    config["capture"]["new_cases"] = 2091
    with pytest.raises(subject.CaptureError, match="capture contract"):
        subject.validate_config(config)
    config = _config()
    config["cuda"]["minimum_free_bytes"] = (50 << 30) - 1
    with pytest.raises(subject.CaptureError, match="CUDA resource contract"):
        subject.validate_config(config)
    config = _config()
    config["cuda"]["unexpected"] = 0
    with pytest.raises(subject.CaptureError, match="CUDA resource contract"):
        subject.validate_config(config)


def test_positive_fit_lineage_requires_improved_and_exact_content_bindings() -> None:
    acceptance_binding = {"path": "/remote/acceptance.json", "bytes": 3793, "sha256": "a" * 64}
    config_binding = {"path": "/remote/config.json", "bytes": 7647, "sha256": "b" * 64}
    config = {"fit_acceptance": acceptance_binding, "fit_config": config_binding}
    acceptance = {"classification": "FIT_IMPROVED"}
    result = {"fit_gate": {"classification": "FIT_IMPROVED"}}
    physical = {"classification": "FIT_IMPROVED"}
    readiness = {
        "positive_fit_classification": "FIT_IMPROVED",
        "fit_acceptance": {**acceptance_binding, "path": "/local/acceptance.json"},
        "fit_config": {**config_binding, "path": "/local/config.json"},
    }
    construction = {
        "fit_classification": "FIT_IMPROVED",
        "fit_acceptance": {**acceptance_binding, "path": "/local/acceptance.json"},
        "fit_config": {**config_binding, "path": "/local/config.json"},
    }
    subject.validate_positive_fit_lineage(
        config, acceptance, result, physical, readiness, construction
    )

    floor = dict(acceptance)
    floor["classification"] = "FIT_AT_NUMERICAL_FLOOR"
    with pytest.raises(subject.CaptureError, match="positive fit classification"):
        subject.validate_positive_fit_lineage(
            config, floor, result, physical, readiness, construction
        )

    wrong_classification = dict(construction)
    wrong_classification["fit_classification"] = "FIT_AT_NUMERICAL_FLOOR"
    with pytest.raises(subject.CaptureError, match="positive fit classification"):
        subject.validate_positive_fit_lineage(
            config, acceptance, result, physical, readiness, wrong_classification
        )

    wrong_binding = dict(readiness)
    wrong_binding["fit_acceptance"] = {**readiness["fit_acceptance"], "sha256": "c" * 64}
    with pytest.raises(subject.CaptureError, match="fit acceptance binding"):
        subject.validate_positive_fit_lineage(
            config, acceptance, result, physical, wrong_binding, construction
        )


def test_disk_guard_reserve_and_total(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    usage = type("Usage", (), {"free": (30 << 30) + 100})()
    monkeypatch.setattr(subject.shutil, "disk_usage", lambda _: usage)
    subject.disk_guard(tmp_path, 0, 100)
    with pytest.raises(subject.CaptureError, match="reserve"):
        subject.disk_guard(tmp_path, 0, 101)
    with pytest.raises(subject.CaptureError, match="1 TiB"):
        subject.disk_guard(tmp_path, 1 << 40, 1)


def test_reused_files_are_statted_without_hashing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    capture = tmp_path / "old.pt"
    capture.write_bytes(b"historical")
    file_record = {"path": str(capture), "bytes": 10, "sha256": "a" * 64}
    source = {
        "file": file_record,
        "shape": [32, 5, 8192],
        "dtype": "torch.float32",
        "article_sha256": "b" * 64,
        "source_model_identity": subject.SOURCE_IDENTITY,
        "source_artifact_manifest_sha256": subject.SOURCE_ARTIFACT,
        "source_geometry": {"prefix_tokens": 5},
        "prefix_ids_sha256": "c" * 64,
        "source_only_trace": [],
        "prefill_proof": {},
    }
    monkeypatch.setattr(
        subject,
        "sha256",
        lambda _: (_ for _ in ()).throw(AssertionError("historical file rehashed")),
    )
    observed = subject.validate_reused(
        {
            "reuse_ids": ["case"],
            "ordered_ids": ["case"],
            "by_id": {
                "case": {
                    "study_split": "training",
                    "render_checks": {"olmo2": {"prefix_tokens": 5}},
                }
            },
            "fit_source_manifest": {"case": source},
            "fit_physical_closure": {
                "tensor_bindings": {
                    **{
                        f"/remote/{index}.pt": {
                            "path": f"/remote/{index}.pt",
                            "bytes": index + 1,
                            "sha256": f"{index:064x}",
                        }
                        for index in range(42)
                    },
                    str(capture): file_record,
                }
            },
        }
    )
    assert observed["case"]["historical_content_rehashed"] is False
    assert observed["case"]["stat_identity"]["inode"] == capture.stat().st_ino


def test_actual_fit_physical_receipt_uses_path_to_binding_mapping() -> None:
    path = Path(__file__).parent.parent / "olmo-granite-adapter-fit-v1" / "physical-closure-v4.json"
    physical = json.loads(path.read_text())
    bindings = physical["tensor_bindings"]
    assert isinstance(bindings, dict)
    assert len(bindings) == 43
    assert all(value["path"] == key for key, value in bindings.items())


def test_render_case_checks_actual_token_ids() -> None:
    rendered = {
        "prefix_ids": [1, 2],
        "continuation_ids": [3, 4],
        "target_ids": [4],
        "prefix_tokens": 2,
    }
    case = {
        "id": "case",
        "render_checks": {
            "olmo2": {
                "prefix_ids": {"count": 2, "sha256": subject.canonical([1, 2])},
                "continuation_ids": {"count": 2, "sha256": subject.canonical([3, 4])},
                "target_ids": {"count": 1, "sha256": subject.canonical([4])},
                "prefix_tokens": 2,
            }
        },
    }
    runtime = type("Runtime", (), {"tokenizer": object()})()
    rendering = type("Rendering", (), {"render_natural": staticmethod(lambda *_a, **_k: rendered)})()
    assert subject.render_case(runtime, case, rendering) == rendered
    case["render_checks"]["olmo2"]["prefix_ids"]["sha256"] = "0" * 64
    with pytest.raises(subject.CaptureError, match="render changed"):
        subject.render_case(runtime, case, rendering)


def test_result_schemas_are_stable() -> None:
    assert subject.RESULT_SCHEMA == "olmo-granite-route-source-capture-result/v1"
    assert subject.NEW_CASES + subject.REUSED_CASES == subject.TOTAL_CASES
    assert subject.INNER_TIMEOUT < subject.TIMEOUT


def test_cpu_validation_stats_all_twenty_reused_files(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config()
    monkeypatch.setattr(subject, "load_inputs", lambda _: {"inputs": True})
    monkeypatch.setattr(
        subject,
        "validate_reused",
        lambda _: {f"case-{index}": {} for index in range(20)},
    )
    monkeypatch.setattr(
        subject,
        "load_helpers",
        lambda _: {name: object() for name in subject.HELPER_IMPORT_ORDER},
    )
    fake_torch = type(
        "Torch",
        (),
        {"cuda": type("Cuda", (), {"is_initialized": staticmethod(lambda: False)})()},
    )()
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    receipt = subject.validate_only(config, "a" * 64)
    assert receipt["reused_source_files_verified"] == 20
    assert receipt["cuda_initialized"] is False


def test_real_helper_imports_resolve_transfer_dependencies() -> None:
    helper_dir = (
        Path(__file__).parent.parent
        / "native-relative-transfer-v1"
        / "upload-v1"
    )
    config = {
        "helpers": {
            name: subject.binding(helper_dir / f"{name}.py")
            for name in subject.HELPER_IMPORT_ORDER
        }
    }
    modules = subject.load_helpers(config)
    assert list(modules) == list(subject.HELPER_IMPORT_ORDER)
    assert modules["transfer_runtime"].mesh_architectures is modules["mesh_architectures"]
