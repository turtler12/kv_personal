from __future__ import annotations

import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("qwen_granite_fit_collector", HERE / "collect_probe.py")
assert SPEC and SPEC.loader
collector = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(collector)


def test_fit_gate_replays_all_frozen_classifications() -> None:
    improved = collector.replay_fit_gate([1.0, 1.0, 1.0, 1.0], [0.8, 0.8, 0.8, 1.1])
    assert improved["classification"] == "FIT_IMPROVED"
    assert improved["positive_cases"] == 3
    floor = collector.replay_fit_gate([1e-8] * 4, [5e-8] * 4)
    assert floor["classification"] == "FIT_AT_NUMERICAL_FLOOR"
    assert floor["baseline_assessable"] is False
    unsupported = collector.replay_fit_gate([1.0] * 4, [0.95] * 4)
    assert unsupported["classification"] == "FIT_NOT_DEMONSTRATED"
    assert unsupported["passed"] is False


def test_fit_gate_retains_tiny_negative_roundoff_but_rejects_material_negative() -> None:
    result = collector.replay_fit_gate([-1e-6] * 4, [0.0] * 4)
    assert result["classification"] == "FIT_NOT_DEMONSTRATED"
    assert result["passed"] is False
    with pytest.raises(ValueError, match="KL evidence"):
        collector.replay_fit_gate([-2e-5] * 4, [0.0] * 4)


def _inventory() -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    records: list[dict[str, Any]] = []
    observed: dict[str, dict[str, Any]] = {}
    specifications = (
        ("source_capture", "case_id", 20),
        ("target_capture", "case_id", 16),
        ("native_logits", "case_id", 4),
        ("adapter_checkpoint", "label", 3),
    )
    index = 0
    for kind, identity, count in specifications:
        for offset in range(count):
            path = f"/remote/{index:02d}.pt"
            binding = {"path": path, "bytes": index + 1, "sha256": f"{index:064x}"}
            records.append({"kind": kind, identity: f"{kind}-{offset}", "file": binding})
            observed[path] = binding
            index += 1
    inventory = {
        "schema": "qwen-granite-adapter-fit-tensor-inventory/v1",
        "records": records,
        "files": 43,
        "bytes": sum(row["file"]["bytes"] for row in records),
        "content_hashes_computed_once_at_finalization": True,
        **collector.FLAGS,
    }
    return inventory, observed


def test_tensor_inventory_closes_each_new_tensor_once() -> None:
    inventory, observed = _inventory()
    collector.validate_tensor_inventory(inventory, observed)
    duplicate = json.loads(json.dumps(inventory))
    duplicate["records"][1]["file"] = duplicate["records"][0]["file"]
    with pytest.raises(ValueError, match="inventory"):
        collector.validate_tensor_inventory(duplicate, observed)
    changed = dict(observed)
    first = inventory["records"][0]["file"]["path"]
    changed[first] = {**changed[first], "sha256": "f" * 64}
    with pytest.raises(ValueError, match="physical tensor"):
        collector.validate_tensor_inventory(inventory, changed)


def test_capture_index_uses_explicit_identity_order_not_serialized_key_order() -> None:
    ordered = ["case-z", "case-a"]
    expected = ["/remote/source/00.pt", "/remote/source/01.pt"]
    records = {
        "case-a": {"file": {"path": expected[1], "bytes": 2, "sha256": "b" * 64}},
        "case-z": {"file": {"path": expected[0], "bytes": 1, "sha256": "a" * 64}},
    }
    serialized = json.loads(json.dumps(records, sort_keys=True))
    assert list(serialized) == ["case-a", "case-z"]
    collector.validate_capture_index(serialized, ordered, expected)
    serialized["case-z"]["file"]["path"] = expected[1]
    with pytest.raises(ValueError, match="path binding"):
        collector.validate_capture_index(serialized, ordered, expected)


def test_local_data_and_selection_are_exact_bounded_qwen_train_cohorts() -> None:
    payload = json.loads((HERE / "cases-v1.json").read_text())
    selection = json.loads((HERE / "selection-v1.json").read_text())
    assert payload["schema"] == "qwen-granite-adapter-fit-data/v1"
    assert payload["source_alias"] == "qwen3"
    assert payload["target_alias"] == "granite"
    assert len(payload["cases"]) == 20
    indexed = {row["id"]: row for row in payload["cases"]}
    assert set(indexed) == set(selection["ordered_union_ids"])
    assert selection["ordered_union_ids"] == (
        selection["initialization_ids"] + selection["fit_ids"]
    )
    assert all(row["study_split"] == "training" for row in indexed.values())
    assert all({"qwen3", "granite"} <= set(row["render_checks"]) for row in indexed.values())


def test_checkpoint_labels_follow_emitted_metadata_override_semantics() -> None:
    metadata = [
        {"label": "seeded-untrained", "step": 0},
        {"label": "initialized-start", "step": 0},
        {"label": "fit-endpoint", "step": 64},
    ]
    records = [
        {"label": alias, **row}
        for alias, row in zip(
            ("seeded_untrained", "initialized_start", "fit_endpoint"),
            metadata,
            strict=True,
        )
    ]
    assert [row["label"] for row in records] == [
        "seeded-untrained",
        "initialized-start",
        "fit-endpoint",
    ]
    collector.validate_checkpoint_labels(records)
    records[0]["label"] = "seeded_untrained"
    with pytest.raises(ValueError, match="checkpoint inventory"):
        collector.validate_checkpoint_labels(records)


def test_parameter_manifest_replays_body_digest_and_tensor_inventory() -> None:
    tensors = [
        {
            "name": "decoder.0",
            "shape": [2, 3],
            "count": 6,
            "dtype": "torch.float32",
            "device": "cuda",
            "native_sha256": "a" * 64,
            "finite": True,
        }
    ]
    body = {"tensor_count": 1, "finite": True, "tensors": tensors}
    manifest = {**body, "manifest_sha256": collector._canonical(body)}
    collector.validate_parameter_manifest(manifest)
    changed = json.loads(json.dumps(manifest))
    changed["tensors"][0]["native_sha256"] = "b" * 64
    with pytest.raises(ValueError, match="digest"):
        collector.validate_parameter_manifest(changed)
    duplicate = json.loads(json.dumps(manifest))
    duplicate["tensors"].append(dict(duplicate["tensors"][0]))
    duplicate["tensor_count"] = 2
    duplicate["manifest_sha256"] = collector._canonical(
        {key: duplicate[key] for key in ("tensor_count", "finite", "tensors")}
    )
    with pytest.raises(ValueError, match="inventory"):
        collector.validate_parameter_manifest(duplicate)


def test_remote_checker_declares_plan_and_physical_closure_invariants() -> None:
    script = collector.REMOTE_CHECK
    for required in (
        "len(updates)!=64",
        "set(row['arms'])!=arm_names",
        "new_tensor_files_rehashed':43",
        "content_hashes_computed_once_at_finalization",
        "wrong-source resampling proof changed",
        "FIT_AT_NUMERICAL_FLOOR",
        "FIT_NOT_DEMONSTRATED",
        "original_lock_released",
        "69079040",
        "278282560",
        "GPU-6921986c-762e-7cca-b03f-abc354e13109",
        "protected_pid')!=25085",
        "'source_layers':36,'source_width':2048",
    ):
        assert required in script
    assert script.index("prehash-metadata-validated") > script.index("set(files)!=expected_metadata")
    assert script.index("physical_tensor_paths=set()") < script.index(
        "prehash-metadata-validated"
    )
    assert script.index("value=bind(path); observed") > script.index("prehash-metadata-validated")


def test_remote_physical_tensor_namespace_rejects_undeclared_extra_before_hash(
    tmp_path: Path,
) -> None:
    tree = ast.parse(collector.REMOTE_CHECK)
    check_index = next(
        index
        for index, node in enumerate(tree.body)
        if isinstance(node, ast.If)
        and "raise RuntimeError('physical tensor namespace changed')" in ast.unparse(node)
    )
    namespace_check = compile(
        ast.Module(body=tree.body[check_index - 2 : check_index + 1], type_ignores=[]),
        "remote_tensor_namespace",
        "exec",
    )
    parent = tmp_path / "attempt-v1"
    run = parent / "run-v1"
    run.mkdir(parents=True)
    declared_paths = set()
    for index in range(43):
        path = run / "tensors" / f"{index:02d}.pt"
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"tensor")
        declared_paths.add(str(path))
    context = {
        "parent": parent,
        "run": run,
        "declared_paths": declared_paths,
        "pathlib": __import__("pathlib"),
    }
    exec(namespace_check, context)
    extra = run / "undeclared.pt"
    extra.write_bytes(b"extra")
    with pytest.raises(RuntimeError, match="physical tensor namespace changed"):
        exec(namespace_check, context)


def _admission_predicate() -> Any:
    check = next(
        node
        for node in ast.parse(collector.REMOTE_CHECK).body
        if isinstance(node, ast.If)
        and "raise RuntimeError('admission changed')" in ast.unparse(node)
    )
    return compile(ast.Module(body=[check], type_ignores=[]), "remote_admission", "exec")


def _cuda_contract() -> dict[str, Any]:
    return {
        "gpu_uuid": "GPU-6921986c-762e-7cca-b03f-abc354e13109",
        "protected_pid": 25085,
        "minimum_free_bytes": 50 << 30,
        "minimum_host_available_bytes": 64 << 30,
        "process_rss_ceiling_bytes": 64 << 30,
        "process_ceiling_bytes": 43 << 30,
        "disk_reserve_bytes": 30 << 30,
    }


def _admission() -> dict[str, Any]:
    cuda = _cuda_contract()
    return {
        "schema": "qwen-granite-adapter-fit-admission/v1",
        "gpu": {"uuid": cuda["gpu_uuid"], "free_bytes": cuda["minimum_free_bytes"]},
        "host_memory": {
            "available_bytes": cuda["minimum_host_available_bytes"],
            "process_rss_bytes": 0,
        },
        "processes": [{"pid": cuda["protected_pid"], "used_bytes": 1}],
        "own_bytes": 0,
        "free_disk_bytes": cuda["disk_reserve_bytes"],
        "unix": 1.0,
    }


def test_gh200_admission_allows_only_protected_and_owned_processes() -> None:
    cuda = _cuda_contract()
    predicate = _admission_predicate()
    record = _admission()
    exec(predicate, {"admission": record, "cuda": cuda, "launch": {"pid": 9001}})
    owned = copy.deepcopy(record)
    owned["processes"].append({"pid": 9001, "used_bytes": 512 << 20})
    owned["own_bytes"] = 512 << 20
    exec(predicate, {"admission": owned, "cuda": cuda, "launch": {"pid": 9001}})
    unexpected = copy.deepcopy(record)
    unexpected["processes"].append({"pid": 9999, "used_bytes": 1})
    with pytest.raises(RuntimeError, match="admission changed"):
        exec(
            predicate,
            {"admission": unexpected, "cuda": cuda, "launch": {"pid": 9001}},
        )
    assert "{p['pid'] for p in row['processes']}!={cuda['protected_pid'],launch['pid']}" in collector.REMOTE_CHECK


def test_actual_scoring_and_execution_outputs_cross_consumer_boundary() -> None:
    scoring_path = (
        HERE.parent
        / "phi-granite-selected-layer-comparison-v1/admission-retry-v1/upload-v1/continuation_scoring.py"
    )
    spec = importlib.util.spec_from_file_location("fit_boundary_scoring", scoring_path)
    assert spec and spec.loader
    scoring = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scoring)
    fit_ids = ["short-a", "short-b", "long-a", "long-b"]
    cases: dict[str, dict[str, Any]] = {}
    captures: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    for index, case_id in enumerate(fit_ids):
        prefix = [10 + index, 20 + index]
        continuation = [30 + index] + [40 + index] * 64
        targets = continuation[1:]
        bucket = "short" if index < 2 else "long"
        cases[case_id] = {
            "prefix_bucket": bucket,
            "render_checks": {
                "granite": {
                    "prefix_ids": {"count": 2, "sha256": collector._canonical(prefix)},
                    "target_ids": {"count": 64, "sha256": collector._canonical(targets)},
                }
            },
        }
        captures[case_id] = {"shape": [36, 3 + index, 2048]}
    for index, case_id in enumerate(fit_ids):
        prefix = [10 + index, 20 + index]
        continuation = [30 + index] + [40 + index] * 64
        targets = continuation[1:]
        bucket = "short" if index < 2 else "long"
        native_logits = torch.zeros((1, 64, 64), dtype=torch.float32)
        arm_logits = native_logits.clone()
        metrics = scoring.score_logits(native_logits, arm_logits, targets, torch)

        def trace(purpose: str) -> list[dict[str, Any]]:
            return [
                {
                    "model_id": "granite",
                    "purpose": purpose,
                    "input_tokens": 64,
                    "input_ids_sha256": collector._canonical([continuation[:-1]]),
                    "cache_present": True,
                    "cache_seq_length": 2,
                    "prefix_tokens_forwarded": 0,
                    "used_native_prefix": False,
                    "generated_native_prefix": False,
                }
            ]

        def cached_arm(name: str, source_id: str, proof: dict[str, Any]) -> dict[str, Any]:
            observed = trace(name)
            suffix = scoring.validate_execution(
                observed,
                2,
                continuation,
                execution_kind="cached_suffix",
                model_id="granite",
                purpose=name,
            )
            return {
                "metrics": dict(metrics),
                "source_case_id": source_id,
                "control_proof": proof,
                "suffix_trace": observed,
                "suffix_proof": suffix,
            }

        prefix_trace = [
            {
                "model_id": "granite",
                "purpose": "native_prefix",
                "input_tokens": 2,
                "input_ids_sha256": collector._canonical([prefix]),
                "cache_present": False,
                "cache_seq_length": 0,
                "prefix_tokens_forwarded": 2,
                "used_native_prefix": True,
                "generated_native_prefix": True,
            }
        ]
        native = cached_arm("native_cached", case_id, {})
        native.pop("source_case_id")
        native.pop("control_proof")
        native["parity"] = {"kl": 0.0, "nll_delta": 0.0, "argmax_matches": 64, "passed": True}
        native["prefix_trace"] = prefix_trace
        native["prefix_proof"] = scoring.validate_prefill(
            prefix_trace, prefix, model_id="granite", purpose="native_prefix"
        )
        wrong_id = fit_ids[index ^ 1]
        arms = {
            "native_cached": native,
            "mapped_correct_source": cached_arm(
                "mapped_correct_source",
                case_id,
                {"control": "correct_source", "source_case_id": case_id, "recipient_case_id": case_id},
            ),
            "seeded_untrained": cached_arm(
                "seeded_untrained",
                case_id,
                {"control": "correct_source", "source_case_id": case_id, "recipient_case_id": case_id},
            ),
            "physical_source_zero": cached_arm(
                "physical_source_zero",
                case_id,
                {
                    "control": "physical_pre_adapter_source_zero",
                    "source_case_id": case_id,
                    "recipient_case_id": case_id,
                    "shape": captures[case_id]["shape"],
                    "nonzero_values": 0,
                    "applied_before_adapter": True,
                    "input_mutated": False,
                },
            ),
            "within_bucket_wrong_source": cached_arm(
                "within_bucket_wrong_source",
                wrong_id,
                {
                    "control": "mismatched_shuffled_source",
                    "source_case_id": wrong_id,
                    "wrong_source_case_id": wrong_id,
                    "recipient_case_id": case_id,
                    "alignment_geometry_case_id": case_id,
                    "source_shape": captures[wrong_id]["shape"],
                    "result_shape": captures[case_id]["shape"],
                },
            ),
        }
        rows.append(
            {
                "case_id": case_id,
                "article_sha256": f"{index:064x}",
                "prefix_bucket": bucket,
                "arms": arms,
                **collector.FLAGS,
            }
        )
    values = collector.validate_evaluation_rows(
        rows,
        fit_ids,
        cases,
        captures,
        {"kl_maximum": 1e-5, "nll_delta_maximum": 1e-4, "argmax_matches": 64},
    )
    assert values == [0.0] * 4
    rows[0]["arms"]["mapped_correct_source"]["suffix_trace"][0]["purpose"] = "native-full"
    with pytest.raises(ValueError, match="suffix trace"):
        collector.validate_evaluation_rows(
            rows,
            fit_ids,
            cases,
            captures,
            {"kl_maximum": 1e-5, "nll_delta_maximum": 1e-4, "argmax_matches": 64},
        )


def test_main_preserves_metadata_bytes_and_never_transports_tensors(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(collector, "ROOT", tmp_path)
    (tmp_path / "upload-manifest-v1.json").write_text(
        json.dumps(
            {
                "files": {
                    "fit_probe.py": {
                        "path": "/remote/fit_probe.py",
                        "bytes": 1,
                        "sha256": "a" * 64,
                    }
                }
            }
        )
    )
    content = "line1\r\nline2\n"
    data = content.encode("utf8")
    binding = {
        "path": "/remote/attempt-v1/run.log",
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }
    closure = {
        "schema": "qwen-granite-adapter-fit-physical-closure/v1",
        "verdict": "PASS_ADAPTER_FIT_PHYSICAL_CLOSURE",
        "files": {"run.log": binding},
    }
    response = SimpleNamespace(
        stdout=json.dumps({"files": {"run.log": content}, "closure": closure})
    )

    calls: list[tuple[Any, ...]] = []

    class Remote:
        def _remote_python(self, *args: Any, **kwargs: Any) -> Any:
            calls.append((*args, kwargs))
            return response

    monkeypatch.setattr(
        collector.operate,
        "transport",
        lambda: SimpleNamespace(_remote_python=Remote()._remote_python),
    )
    monkeypatch.setattr(collector.operate, "REMOTE", Path("/remote"))
    collector.main()
    assert (tmp_path / "retrieved-v1/run.log").read_bytes() == data
    receipt = json.loads((tmp_path / "physical-closure-v1.json").read_text())
    assert receipt["verdict"] == "PASS_ADAPTER_FIT_PHYSICAL_CLOSURE"
    assert "collector_sha256" in receipt
    assert calls[0][0] == "gh200"
    assert calls[0][-1]["timeout"] == 600
    assert not list((tmp_path / "retrieved-v1").rglob("*.pt"))


@pytest.mark.parametrize("existing", ["retrieved-v1", "physical-closure-v1.json", "collector-error-v1.json"])
def test_main_refuses_repeated_collection_before_transport(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, existing: str
) -> None:
    monkeypatch.setattr(collector, "ROOT", tmp_path)
    path = tmp_path / existing
    if path.suffix:
        path.write_text("{}")
    else:
        path.mkdir()
    called = False

    def transport() -> Any:
        nonlocal called
        called = True
        raise AssertionError("transport must not run")

    monkeypatch.setattr(collector.operate, "transport", transport)
    with pytest.raises(FileExistsError, match="already exists"):
        collector.main()
    assert called is False


def test_main_captures_bounded_remote_stderr_without_command_echo(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(collector, "ROOT", tmp_path)
    (tmp_path / "upload-manifest-v1.json").write_text(json.dumps({"files": {}}))

    class RemoteError(RuntimeError):
        returncode = 1
        stdout = ""
        stderr = "prefix-" + "x" * 70000 + "-capture order changed"

    class Remote:
        def _remote_python(self, *_args: Any, **_kwargs: Any) -> Any:
            raise RemoteError("command with very large embedded checker")

    monkeypatch.setattr(
        collector.operate,
        "transport",
        lambda: SimpleNamespace(_remote_python=Remote()._remote_python),
    )
    monkeypatch.setattr(collector.operate, "REMOTE", Path("/remote"))
    with pytest.raises(RuntimeError, match="collector-error-v1.json"):
        collector.main()
    receipt = json.loads((tmp_path / "collector-error-v1.json").read_text())
    assert receipt["error_type"] == "RemoteError"
    assert receipt["returncode"] == 1
    assert len(receipt["stderr_tail"]) == 65536
    assert receipt["stderr_tail"].endswith("capture order changed")
    assert "command with very large" not in json.dumps(receipt)
