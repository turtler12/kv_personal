from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent
STUDY = HERE.parent


def load() -> Any:
    spec = importlib.util.spec_from_file_location(
        "fresh_dev_collect_evaluation", HERE / "collect_evaluation.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_path(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_exact_candidate_and_metadata_inventory() -> None:
    module = load()
    assert module.LABELS == (
        "fresh_normalized_depth_endpoint_00960",
        "fresh_evaluated_direct_primary_monotone_2ff7d727_endpoint_00960",
    )
    inventory = module.expected_metadata_inventory()
    assert len(inventory) == 30
    assert "run-v1/native/references.json" in inventory
    assert "run-v1/native/NATIVE-REFERENCES-FROZEN.json" in inventory
    assert not any(name.endswith(".pt") for name in inventory)
    module.validate_metadata_inventory(inventory)
    with pytest.raises(ValueError, match="metadata inventory"):
        module.validate_metadata_inventory(inventory | {"run-v1/native/00.pt"})


def _memory_records() -> list[dict[str, Any]]:
    return [
        {
            "case_id": f"case-{index:02d}",
            "memory_reference": {
                "storage": "cpu_memory",
                "case_id": f"case-{index:02d}",
                "bytes": 12_584_704,
                "content_sha256": f"{index:064x}",
            },
        }
        for index in range(64)
    ]


def test_native_inventory_requires_ram_only_and_no_tensor_files(tmp_path: Path) -> None:
    module = load()
    records = _memory_records()
    module.validate_native_inventory(tmp_path, records)
    (tmp_path / "unexpected.pt").write_bytes(b"not read")
    with pytest.raises(ValueError, match="tensor file"):
        module.validate_native_inventory(tmp_path, records)


def test_native_inventory_rejects_detached_digest_and_size(tmp_path: Path) -> None:
    module = load()
    records = _memory_records()
    records[0]["memory_reference"]["content_sha256"] = "short"
    with pytest.raises(ValueError, match="RAM-only"):
        module.validate_native_inventory(tmp_path, records)
    records = _memory_records()
    records[0]["memory_reference"]["bytes"] += 1
    with pytest.raises(ValueError, match="RAM-only"):
        module.validate_native_inventory(tmp_path, records)


def test_capture_producer_and_physical_stat_domains_are_distinct() -> None:
    module = load()
    producer = {
        "path": "/capture/0000.pt",
        "bytes": 10,
        "device": 1,
        "inode": 2,
        "mtime_ns": 3,
    }
    physical = {**producer, "mode": 0o100640}
    assert module._valid_producer_stat(producer)
    assert module._valid_stat(physical)
    assert not module._valid_stat(producer)
    assert not module._valid_producer_stat(physical)


def test_actual_frozen_dev64_contract() -> None:
    module = load()
    data = json.loads((STUDY / "cohort-v1/data-v1/cases-v1.json").read_text())
    cases, donors = module.validate_dev_contract(data)
    assert len(cases) == len(donors) == 64
    assert [case["id"] for case in cases] == data["validation_ids"]
    tampered = json.loads(json.dumps(data))
    tampered["wrong_source_ids"][cases[0]["id"]] = cases[0]["id"]
    with pytest.raises(ValueError, match="wrong-source"):
        module.validate_dev_contract(tampered)


def _runtime_fixture(module: Any) -> dict[str, Any]:
    config = {
        "cuda": dict(module.CUDA),
        "tensor_budget": {
            "native_reference_cpu_bytes_maximum": 1 << 30,
            "disk_reserve_bytes": 30 << 30,
        },
    }
    admission = {
        "schema": "qwen-granite-fresh-map-initialization-fresh-dev-evaluation-admission/v1",
        "gpu": {
            "uuid": module.CUDA["gpu_uuid"],
            "free_bytes": 60 << 30,
            "total_bytes": 96 << 30,
        },
        "host_memory": {"available_bytes": 100 << 30, "process_rss_bytes": 1 << 30},
        "processes": [],
        "own_bytes": 0,
        "free_disk_bytes": 100 << 30,
        "unix": 2.0,
    }
    controls = {
        "schema": "qwen-granite-fresh-map-initialization-fresh-dev-evaluation-runtime-controls/v1",
        "seed": 2026100222,
        "deterministic_algorithms": True,
        "cuda_visible_devices": module.CUDA["gpu_uuid"],
        "cublas_workspace_config": ":4096:8",
        "matmul_allow_tf32": False,
        "cudnn_allow_tf32": False,
        **module.FLAGS,
    }
    resources = []
    for index, stage in enumerate(module.expected_resource_stages()):
        resources.append(
            {
                "stage": stage,
                "gpu": dict(admission["gpu"]),
                "host_memory": dict(admission["host_memory"]),
                "processes": [{"pid": 123, "used_bytes": 1 << 30}],
                "own_bytes": 1 << 30,
                "free_disk_bytes": 100 << 30,
                "unix": 3.0 + index / 1000,
                "allocated_bytes": 1,
                "reserved_bytes": 2,
                "peak_allocated_bytes": 3,
                "peak_reserved_bytes": 4,
            }
        )
    records = [
        {
            **row,
            "article_sha256": f"{index + 100:064x}",
            "target_ids_sha256": f"{index + 200:064x}",
            "shape": [1, 64, 49159],
            "dtype": "torch.float32",
            "resident_bytes": 12_584_704,
            "in_memory_content_sha256": row["memory_reference"]["content_sha256"],
            "trace": [],
            "execution_proof": {},
        }
        for index, row in enumerate(_memory_records())
    ]
    manifest = {
        "schema": "qwen-granite-fresh-map-initialization-fresh-dev-native-reference-manifest/v1",
        "records": records,
        "cases": 64,
        "resident_cpu_tensor_bytes": 805_421_056,
        "resident_cpu_tensor_bytes_maximum": 1 << 30,
        "tensor_files": 0,
        "persisted_tensor_bytes": 0,
        "tensor_file_hashes": 0,
        **module.FLAGS,
    }
    frozen = {
        "schema": "qwen-granite-fresh-map-initialization-fresh-dev-native-references-frozen/v1",
        "manifest": {"path": "/x/references.json", "bytes": 1, "sha256": "a" * 64},
        "cases": 64,
        "resident_cpu_tensor_bytes": 805_421_056,
        "tensor_files": 0,
        "persisted_tensor_bytes": 0,
        "tensor_file_hashes": 0,
        "candidate_evaluation_observed": False,
        **module.FLAGS,
    }
    inventory = {
        "schema": "qwen-granite-fresh-map-initialization-fresh-dev-evaluation-tensor-inventory/v1",
        "records": [],
        "new_tensor_files_written": 0,
        "native_reference_tensor_files": 0,
        "native_reference_file_hashes": 0,
        "persisted_native_reference_bytes": 0,
        "historical_tensor_files_hashed": 0,
        **module.FLAGS,
    }
    serialized = {}
    pairs = {}
    for label in module.LABELS:
        before = {"manifest": label}
        serialized[label] = {
            "mapping": module.MAPPINGS[label],
            "mapping_sha256": module.MAPPING_SHA256[label],
            "floating_state_sha256": "f" * 64,
            "before": {"path": f"/{label}-before", "bytes": 1, "sha256": "b" * 64},
            "after": {"path": f"/{label}-after", "bytes": 1, "sha256": "c" * 64},
            "frozen": True,
            "optimizer_constructed": False,
        }
        pairs[label] = (before, dict(before))
    proof = {
        "schema": "qwen-granite-fresh-map-initialization-fresh-dev-seeded-controls-proof/v1",
        "candidate_order": list(module.LABELS),
        "controls": serialized,
        "floating_state_byte_identical": True,
        "selected_maps_distinct": True,
        **module.FLAGS,
    }
    return locals()


def test_runtime_evidence_enforces_199_rows_ram_bank_and_seeded_routes() -> None:
    module = load()
    f = _runtime_fixture(module)
    module.validate_runtime_evidence(
        admission=f["admission"],
        controls=f["controls"],
        resources=f["resources"],
        launch_pid=123,
        config=f["config"],
        result={
            "seeded_controls": f["serialized"],
            "seeded_float_state_byte_identical": True,
        },
        native_manifest=f["manifest"],
        native_freeze=f["frozen"],
        tensor_inventory=f["inventory"],
        seeded_controls=f["pairs"],
        seeded_proof=f["proof"],
        run_started_unix=1.0,
        work_completed_unix=300.0,
    )
    f["inventory"]["native_reference_file_hashes"] = 1
    with pytest.raises(ValueError, match="native freeze"):
        module.validate_runtime_evidence(
            admission=f["admission"],
            controls=f["controls"],
            resources=f["resources"],
            launch_pid=123,
            config=f["config"],
            result={
                "seeded_controls": f["serialized"],
                "seeded_float_state_byte_identical": True,
            },
            native_manifest=f["manifest"],
            native_freeze=f["frozen"],
            tensor_inventory=f["inventory"],
            seeded_controls=f["pairs"],
            seeded_proof=f["proof"],
            run_started_unix=1.0,
            work_completed_unix=300.0,
        )


def test_remote_and_offline_closure_never_hash_native_tensors() -> None:
    module = load()
    source = (HERE / "collect_evaluation.py").read_text()
    assert "new_native_reference_files_rehashed':0" in source
    assert "'checkpoint_files_statted':2" in source
    assert "native_bindings=[]" not in source
    assert "validate_native_stat_closure" not in source
    assert "PASS_FRESH_DEV_EVALUATION_PHYSICAL_CLOSURE" in source
    compile(module.REMOTE_CHECK, "<remote-check>", "exec")


def _proof_fixture(
    module: Any,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    prefix_ids = [10, 11]
    targets = list(range(100, 164))
    suffix_ids = [99, *targets[:-1]]
    continuation = [99, *targets]
    case = {
        "id": "case-a",
        "article_sha256": "a" * 64,
        "prefix_bucket": "approximately-256",
        "render_checks": {
            "qwen3": {"prefix_tokens": 3},
            "granite": {
                "prefix_tokens": 2,
                "prefix_ids": {"count": 2, "sha256": module.canonical(prefix_ids)},
                "continuation_ids": {
                    "count": 65,
                    "sha256": module.canonical(continuation),
                },
                "target_ids": {"count": 64, "sha256": module.canonical(targets)},
            },
        },
    }
    donor = {
        "id": "case-b",
        "render_checks": {"qwen3": {"prefix_tokens": 4}},
    }
    artifact = module.CUDA["gpu_uuid"].replace("GPU-", "")
    artifact = "6" * 64

    def trace(
        purpose: str, digest: str, *, cached: bool, prefix: bool = False
    ) -> list[dict[str, Any]]:
        return [
            {
                "purpose": purpose,
                "model_id": "granite",
                "model_artifacts_sha256": artifact,
                "process_id": 17,
                "input_tokens": 2 if prefix else 64 if cached else 66,
                "input_ids_sha256": digest,
                "cache_present": cached,
                "cache_seq_length": 2 if cached else 0,
                "prefix_tokens_forwarded": 0 if cached else 2,
                "used_native_prefix": not cached,
                "generated_native_prefix": not cached,
            }
        ]

    suffix = {
        "execution_kind": "cached_suffix",
        "prefix_tokens": 2,
        "cache_tokens_consumed": 2,
        "input_tokens": 64,
        "consumed_input_ids": suffix_ids,
        "input_ids_sha256": module.canonical([suffix_ids]),
        "target_ids": targets,
        "target_ids_sha256": module.canonical([targets]),
        "scored_tokens": 64,
    }
    prefix = {
        "input_tokens": 2,
        "consumed_input_ids": prefix_ids,
        "input_ids_sha256": module.canonical([prefix_ids]),
        "resulting_cache_tokens": 2,
    }
    memory = {
        "storage": "cpu_memory",
        "case_id": "case-a",
        "bytes": 12_584_704,
        "content_sha256": "d" * 64,
    }
    arms: dict[str, Any] = {}
    for name in module.ARMS:
        evidence: dict[str, Any] = {
            "suffix_trace": trace(name, suffix["input_ids_sha256"], cached=True),
            "suffix_proof": dict(suffix),
        }
        if name == "native_cached":
            evidence.update(
                prefix_trace=trace(
                    "native_prefix",
                    prefix["input_ids_sha256"],
                    cached=False,
                    prefix=True,
                ),
                prefix_proof=prefix,
                frozen_native_reference=memory,
            )
        else:
            source_id = "case-b" if name == "within_bucket_wrong_source" else "case-a"
            evidence["source_case_id"] = source_id
            if name == "physical_source_zero":
                control = {
                    "control": "physical_pre_adapter_source_zero",
                    "source_case_id": "case-a",
                    "recipient_case_id": "case-a",
                    "method": "zeros_like_float32",
                    "shape": [36, 3, 2048],
                    "dtype": "float32",
                    "nonzero_values": 0,
                    "applied_before_adapter": True,
                    "input_mutated": False,
                }
            elif name == "within_bucket_wrong_source":
                control = {
                    "control": "mismatched_shuffled_source",
                    "source_case_id": "case-b",
                    "recipient_case_id": "case-a",
                    "method": "linear_interpolate_align_corners_false",
                    "source_shape": [36, 4, 2048],
                    "result_shape": [36, 3, 2048],
                    "source_tokens": 4,
                    "target_source_tokens": 3,
                    "dtype": "float32",
                    "align_corners": False,
                    "input_mutated": False,
                    "wrong_source_case_id": "case-b",
                    "alignment_geometry_case_id": "case-a",
                }
            else:
                control = {
                    "control": "correct_source",
                    "source_case_id": "case-a",
                    "recipient_case_id": "case-a",
                }
            evidence["control_proof"] = control
        arms[name] = {"kl": 0.1, "nll_delta": 0.2, "evidence": evidence}
    row = {
        "case_id": "case-a",
        "article_sha256": "a" * 64,
        "bucket": "approximately-256",
        "parity": {"passed": True, "kl": 0.0, "nll_delta": 0.0, "argmax_matches": 64},
        "arms": arms,
        **module.FLAGS,
    }
    native_consumed = [*prefix_ids, *suffix_ids]
    native = {
        "target_ids_sha256": module.canonical(targets),
        "memory_reference": memory,
        "trace": trace(
            "frozen_native_full", module.canonical([native_consumed]), cached=False
        ),
        "execution_proof": {
            "execution_kind": "native_full",
            "prefix_tokens": 2,
            "cache_tokens_consumed": 0,
            "input_tokens": 66,
            "consumed_input_ids": native_consumed,
            "input_ids_sha256": module.canonical([native_consumed]),
            "target_ids": targets,
            "target_ids_sha256": module.canonical([targets]),
            "scored_tokens": 64,
        },
    }
    return case, donor, row, native


def test_exact_helper_shaped_proofs_and_coherent_hostiles() -> None:
    module = load()
    case, donor, row, native = _proof_fixture(module)
    module.validate_measurement_row(
        row,
        case,
        donor["id"],
        donor_case=donor,
        scope="dev",
        selection=None,
        native_reference=native["memory_reference"],
    )
    module.validate_token_proofs(
        native, row, case, launch_pid=17, target_artifact="6" * 64
    )
    row["arms"]["physical_source_zero"]["evidence"]["control_proof"]["shape"] = [
        36,
        4,
        2048,
    ]
    with pytest.raises(ValueError, match="source-zero"):
        module.validate_measurement_row(
            row,
            case,
            donor["id"],
            donor_case=donor,
            scope="dev",
            selection=None,
            native_reference=native["memory_reference"],
        )
    case, donor, row, native = _proof_fixture(module)
    row["arms"]["within_bucket_wrong_source"]["evidence"]["control_proof"][
        "source_shape"
    ] = [36, 3, 2048]
    with pytest.raises(ValueError, match="wrong source"):
        module.validate_measurement_row(
            row,
            case,
            donor["id"],
            donor_case=donor,
            scope="dev",
            selection=None,
            native_reference=native["memory_reference"],
        )
    case, donor, row, native = _proof_fixture(module)
    row["arms"]["mapped_correct_source"]["evidence"]["suffix_trace"][0][
        "cache_seq_length"
    ] = 3
    with pytest.raises(ValueError, match="cached suffix"):
        module.validate_token_proofs(
            native, row, case, launch_pid=17, target_artifact="6" * 64
        )


def test_actual_builder_shaped_stage_binds_ancestry_self_and_review(
    tmp_path: Path,
) -> None:
    module = load()
    builder_test = load_path(
        HERE / "test_build_evaluation_bundle.py", "fresh_eval_builder_fixture"
    )
    builder = builder_test.load(
        HERE / "build_evaluation_bundle.py", "fresh_eval_builder_for_collector"
    )
    files = builder_test.fixture(builder)
    for name, path in {
        "evaluate_phase.py": HERE / "evaluate_phase.py",
        "launch_evaluation.py": HERE / "bounded_launcher.py",
        "collect_evaluation.py": HERE / "collect_evaluation.py",
        "comparator.py": HERE / "compare_fresh_map.py",
    }.items():
        files[name] = path.read_bytes()
    config, payloads = builder.build_config(files)
    payloads = dict(payloads)
    payloads["protocol-gh200-v1.json"] = (
        json.dumps(config, sort_keys=True) + "\n"
    ).encode()
    payloads["operate_evaluation.py"] = (HERE / "operate_evaluation.py").read_bytes()
    review_sources = {
        "evaluate_phase.py": HERE / "evaluate_phase.py",
        "launch_evaluation.py": HERE / "bounded_launcher.py",
        "collect_evaluation.py": HERE / "collect_evaluation.py",
        "comparator.py": HERE / "compare_fresh_map.py",
        "operate_evaluation.py": HERE / "operate_evaluation.py",
    }
    review = {
        "schema": "qwen-granite-fresh-map-initialization-fresh-dev-evaluation-code-review/v1",
        "verdict": "APPROVE_FIXED_PAIRED_FRESH_MAP_EVALUATION_CODE",
        "approved": True,
        "files": {
            name: builder.binding(path.read_bytes(), path)
            for name, path in review_sources.items()
        },
        "reviewed_by": "/root/local_probe_review",
        **module.FLAGS,
    }
    payloads["evaluation-code-review-v1.json"] = (
        json.dumps(review, sort_keys=True) + "\n"
    ).encode()
    stage = tmp_path / "stage"
    stage.mkdir()
    remote = Path(config["code"]["driver"]["path"]).parent
    manifest_files = {}
    for name, raw in payloads.items():
        (stage / name).write_bytes(raw)
        manifest_files[name] = module.raw_binding(remote / name, raw)
    manifest = {
        "schema": "selected-layer-upload/v1",
        "remote_directory": str(remote),
        "contains_tensors": False,
        "files": manifest_files,
        **module.FLAGS,
    }
    installed = module.validate_upload_manifest(
        (json.dumps(manifest, sort_keys=True) + "\n").encode(),
        stage,
        remote,
        payloads["protocol-gh200-v1.json"],
        payloads,
    )
    assert installed["collect_evaluation.py"] == module.sha256(
        HERE / "collect_evaluation.py"
    )
    ancestry = module.staged_replay_inputs(config, stage, payloads)
    assert {
        "data_acceptance",
        "capture_acceptance",
        "capture_result",
        "capture_physical_closure",
        "training_acceptance",
        "training_result",
        "training_physical_closure",
        "proposal_review",
        "__evaluate_phase__",
    } <= set(ancestry)
    hostile = json.loads(payloads["evaluation-code-review-v1.json"])
    hostile["files"]["collect_evaluation.py"]["sha256"] = "0" * 64
    payloads["evaluation-code-review-v1.json"] = (
        json.dumps(hostile, sort_keys=True) + "\n"
    ).encode()
    (stage / "evaluation-code-review-v1.json").write_bytes(
        payloads["evaluation-code-review-v1.json"]
    )
    manifest["files"]["evaluation-code-review-v1.json"] = module.raw_binding(
        remote / "evaluation-code-review-v1.json",
        payloads["evaluation-code-review-v1.json"],
    )
    with pytest.raises(ValueError, match="code review binding"):
        module.validate_upload_manifest(
            (json.dumps(manifest, sort_keys=True) + "\n").encode(),
            stage,
            remote,
            payloads["protocol-gh200-v1.json"],
            payloads,
        )


def test_persisted_response_identity_rejects_same_size_replacement(
    tmp_path: Path,
) -> None:
    module = load()
    path = tmp_path / "response.json"
    path.write_bytes(b'{"ok":true}\n')
    raw, identity = module.read_regular_identity(path)
    module.revalidate_response(path, raw, identity)
    replacement = tmp_path / "replacement.json"
    replacement.write_bytes(b'{"no":true}\n')
    replacement.replace(path)
    with pytest.raises(RuntimeError, match="response changed"):
        module.revalidate_response(path, raw, identity)


def test_receipt_rollback_quarantines_and_restores_raced_competitor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = load()
    path = tmp_path / "receipt.json"
    path.write_bytes(b"owned")
    current = path.lstat()
    identity = (current.st_dev, current.st_ino)
    competitor = tmp_path / "competitor.json"
    competitor.write_bytes(b"raced")
    original = module.rename_directory_exclusive
    swapped = False

    def race(source: Path, destination: Path) -> None:
        nonlocal swapped
        if source == path and not swapped:
            swapped = True
            competitor.replace(path)
        original(source, destination)

    monkeypatch.setattr(module, "rename_directory_exclusive", race)
    with pytest.raises(RuntimeError, match="raced replacement"):
        module.rollback_published_file(path, identity)
    assert path.read_bytes() == b"raced"


def test_publication_rollback_attempts_tree_after_receipt_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = load()
    destination = tmp_path / "metadata"
    receipt = tmp_path / "receipt.json"
    calls: list[str] = []
    monkeypatch.setattr(module, "publish_metadata_tree", lambda *_: (1, 2))
    monkeypatch.setattr(module, "publish_exclusive", lambda *_: (3, 4))

    def fail_verify(*_args: Any) -> None:
        raise RuntimeError("primary")

    def fail_receipt(*_args: Any) -> None:
        raise RuntimeError("receipt cleanup")

    monkeypatch.setattr(module, "verify_published_tree", fail_verify)
    monkeypatch.setattr(module, "rollback_published_file", fail_receipt)
    monkeypatch.setattr(
        module, "rollback_published_tree", lambda *_: calls.append("tree")
    )
    with pytest.raises(RuntimeError, match="rollback was incomplete") as caught:
        module.publish_collection(destination, {"x": b"x"}, receipt, b"receipt")
    assert calls == ["tree"]
    assert isinstance(caught.value.__cause__, RuntimeError)
    assert str(caught.value.__cause__) == "primary"


def test_published_tree_rejects_and_preserves_concurrent_extra(tmp_path: Path) -> None:
    module = load()
    destination = tmp_path / "metadata"
    destination.mkdir()
    (destination / "expected.json").write_bytes(b"expected")
    current = destination.lstat()
    identity = (current.st_dev, current.st_ino)
    (destination / "competitor.json").write_bytes(b"competitor")
    with pytest.raises(RuntimeError, match="concurrent contents"):
        module.rollback_published_tree(
            destination, identity, {"expected.json": b"expected"}
        )
    assert (destination / "competitor.json").read_bytes() == b"competitor"
    with pytest.raises(RuntimeError, match="tree changed"):
        module.verify_published_tree(
            destination, {"expected.json": b"expected"}, identity
        )
    (destination / "competitor.json").unlink()
    (destination / "concurrent-empty-directory").mkdir()
    with pytest.raises(RuntimeError, match="tree changed"):
        module.verify_published_tree(
            destination, {"expected.json": b"expected"}, identity
        )
