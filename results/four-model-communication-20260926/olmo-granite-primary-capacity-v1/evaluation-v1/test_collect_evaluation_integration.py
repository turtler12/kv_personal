from __future__ import annotations

import base64
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any, Callable

import pytest


HERE = Path(__file__).resolve().parent


def load() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "primary_capacity_collect_integration", HERE / "collect_evaluation.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_file(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_local_replay_bindings_match_actual_producer_and_builder_contract() -> None:
    collector = load()
    producer = load_file(
        "primary_capacity_eval_producer_contract", HERE / "evaluate_phase.py"
    )
    builder = load_file(
        "primary_capacity_eval_builder_contract", HERE / "build_evaluation_bundle.py"
    )
    assert set(collector.LOCAL_REPLAY_BINDINGS) <= producer.TOP_KEYS
    assert "fresh_dev_cases" in collector.LOCAL_REPLAY_BINDINGS
    assert "data" not in producer.TOP_KEYS
    assert builder.file_sources()["data.json"].name == "cases-v1.json"


def encoded(value: Any) -> bytes:
    if isinstance(value, bytes):
        return value
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def binding(path: Path, raw: bytes) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def stat_identity(path: Path, index: int, size: int = 1) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": size,
        "device": 7,
        "inode": 10_000 + index,
        "mtime_ns": 1_700_000_000_000_000_000 + index,
    }


def proof_rows(
    module: ModuleType,
    case_id: str,
    case_index: int,
    native_file: dict[str, Any],
    launch_pid: int,
    artifact: str,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    prefix = [1000 + case_index, 2000 + case_index]
    suffix = list(range(3000 + case_index * 100, 3064 + case_index * 100))
    targets = suffix[1:] + [9000 + case_index]
    continuation = suffix + [targets[-1]]
    target = {
        "prefix_ids": {"count": len(prefix), "sha256": module.canonical(prefix)},
        "continuation_ids": {
            "count": len(continuation),
            "sha256": module.canonical(continuation),
        },
        "target_ids": {"count": 64, "sha256": module.canonical(targets)},
    }
    native_consumed = prefix + suffix
    native_input_hash = module.canonical([native_consumed])
    native = {
        "case_id": case_id,
        "file": native_file,
        "target_ids_sha256": target["target_ids"]["sha256"],
        "trace": [
            {
                "input_ids_sha256": native_input_hash,
                "model_id": "granite",
                "model_artifacts_sha256": artifact,
                "process_id": launch_pid,
                "purpose": "frozen_native_full",
                "cache_present": False,
                "used_native_prefix": True,
            }
        ],
        "execution_proof": {
            "consumed_input_ids": native_consumed,
            "target_ids": targets,
            "input_ids_sha256": native_input_hash,
            "target_ids_sha256": module.canonical([targets]),
            "execution_kind": "native_full",
        },
    }
    suffix_input_hash = module.canonical([suffix])
    suffix_proof = {
        "execution_kind": "cached_suffix",
        "scored_tokens": 64,
        "consumed_input_ids": suffix,
        "target_ids": targets,
        "input_ids_sha256": suffix_input_hash,
        "target_ids_sha256": module.canonical([targets]),
    }
    prefix_input_hash = module.canonical([prefix])
    prefix_proof = {
        "consumed_input_ids": prefix,
        "input_tokens": len(prefix),
        "resulting_cache_tokens": len(prefix),
        "input_ids_sha256": prefix_input_hash,
    }
    return target, native, {"suffix": suffix_proof, "prefix": prefix_proof}


def measurement(
    module: ModuleType,
    case: dict[str, Any],
    donor_id: str,
    native: dict[str, Any],
    proofs: dict[str, Any],
    launch_pid: int,
    artifact: str,
) -> dict[str, Any]:
    suffix = proofs["suffix"]

    def arm(name: str) -> dict[str, Any]:
        evidence: dict[str, Any] = {
            "source_case_id": case["id"],
            "control_proof": {
                "control": "correct_source",
                "source_case_id": case["id"],
                "recipient_case_id": case["id"],
            },
            "suffix_proof": deepcopy(suffix),
            "suffix_trace": [
                {
                    "input_ids_sha256": suffix["input_ids_sha256"],
                    "process_id": launch_pid,
                    "model_id": "granite",
                    "model_artifacts_sha256": artifact,
                    "purpose": name,
                    "cache_present": True,
                    "prefix_tokens_forwarded": 0,
                    "used_native_prefix": False,
                }
            ],
        }
        if name == "native_cached":
            prefix = proofs["prefix"]
            evidence |= {
                "frozen_native_reference": native["file"],
                "prefix_proof": deepcopy(prefix),
                "prefix_trace": [
                    {
                        "input_ids_sha256": prefix["input_ids_sha256"],
                        "process_id": launch_pid,
                        "model_id": "granite",
                        "model_artifacts_sha256": artifact,
                        "purpose": "native_prefix",
                        "cache_present": False,
                        "used_native_prefix": True,
                        "generated_native_prefix": True,
                    }
                ],
            }
        elif name == "physical_source_zero":
            evidence["control_proof"] = {
                "control": "physical_pre_adapter_source_zero",
                "nonzero_values": 0,
                "applied_before_adapter": True,
            }
        elif name == "within_bucket_wrong_source":
            evidence["source_case_id"] = donor_id
            evidence["control_proof"] = {
                "control": "mismatched_shuffled_source",
                "wrong_source_case_id": donor_id,
                "recipient_case_id": case["id"],
            }
        return {"kl": 0.1, "nll_delta": 0.01, "evidence": evidence}

    return {
        "case_id": case["id"],
        "article_sha256": case["article_sha256"],
        "bucket": case["prefix_bucket"],
        "parity": {
            "passed": True,
            "kl": 0.0,
            "nll_delta": 0.0,
            "argmax_matches": 64,
        },
        "arms": {name: arm(name) for name in module.ARMS},
        **module.FLAGS,
    }


def full_fixture(module: ModuleType) -> dict[str, Any]:
    remote = Path(
        "/home/ubuntu/model-mesh-20260926/olmo-granite-primary-capacity-v1/evaluation-v1"
    )
    attempt = remote / "attempt-v1"
    run = attempt / "run-v1"
    code = remote / "code-v1"
    launch_pid, monitor_pid = 45601, 45600
    artifact = "f" * 64
    cases: list[dict[str, Any]] = []
    donors: dict[str, str] = {}
    donor_evidence: list[dict[str, Any]] = []
    for index in range(64):
        bucket = "approximately-256" if index < 32 else "approximately-512"
        case = {
            "id": f"case-{index:02d}",
            "article_sha256": f"{index + 1:064x}",
            "prefix_bucket": bucket,
            "granite_prefix_quantile_stratum": f"q{index % 4 + 1}",
            "study_split": "candidate_validation",
            "render_checks": {"olmo2": {"prefix_ids": {"count": 2}}},
        }
        cases.append(case)
    for base in (0, 32):
        for offset in range(32):
            case, donor = cases[base + offset], cases[base + (offset + 1) % 32]
            donors[case["id"]] = donor["id"]
            donor_evidence.append(
                {
                    "case_id": case["id"],
                    "donor_case_id": donor["id"],
                    "method": "cyclic_next_within_bucket",
                    "prefix_bucket": case["prefix_bucket"],
                    "case_article_sha256": case["article_sha256"],
                    "donor_article_sha256": donor["article_sha256"],
                }
            )

    source_records = []
    source_stats = []
    native_records = []
    native_stats = []
    native_bindings = []
    rows_by_label = {label: [] for label in module.LABELS}
    for index, case in enumerate(cases):
        source_path = Path(f"/accepted/source/{case['id']}.pt")
        source_stat = stat_identity(source_path, index, 8192)
        source_stats.append(source_stat)
        source_records.append(
            {
                "case_id": case["id"],
                "study_split": "candidate_validation",
                "file": {"path": str(source_path), "bytes": 8192, "sha256": "1" * 64},
                "stat_identity": source_stat,
                "shape": [
                    32,
                    case["render_checks"]["olmo2"]["prefix_ids"]["count"],
                    8192,
                ],
                "dtype": "torch.float32",
            }
        )
        native_path = run / "native" / f"{index:02d}.pt"
        native_file = {
            "path": str(native_path),
            "bytes": 128,
            "sha256": f"{index + 2:064x}",
        }
        native_stat = stat_identity(native_path, 1000 + index, 128)
        target, native, proofs = proof_rows(
            module, case["id"], index, native_file, launch_pid, artifact
        )
        case["render_checks"]["granite"] = target
        native_records.append(native)
        native_stats.append(native_stat)
        native_bindings.append(native_file)
        for label in module.LABELS:
            rows_by_label[label].append(
                measurement(
                    module,
                    case,
                    donors[case["id"]],
                    native,
                    proofs,
                    launch_pid,
                    artifact,
                )
            )

    data = {
        "validation_cases": cases,
        "validation_ids": [case["id"] for case in cases],
        "validation_order_sha256": module.canonical([case["id"] for case in cases]),
        "wrong_source_ids": donors,
        "wrong_source_evidence": donor_evidence,
    }
    source_manifest = {
        "schema": "olmo-granite-primary-capacity-source-combined-manifest/v1",
        "records": source_records,
    }
    checkpoint_stats = [
        stat_identity(Path(f"/accepted/checkpoint/{name}.pt"), 2000 + index, 4096)
        for index, name in enumerate(("control", "treatment", "seeded"))
    ]
    model_manifest = {"schema": "model-manifest/v1", "tensors": [], "finite": True}
    bound_raw = {
        "fresh_dev_cases": encoded(data),
        "source_manifest": encoded(source_manifest),
        "checkpoint_stat_identities": b"",
        "accepted_target_model_manifest": encoded(model_manifest),
    }
    config: dict[str, Any] = {
        "cuda": {
            "gpu_uuid": "GPU-test",
            "protected_pid": 68068,
            "minimum_free_bytes": 50 << 30,
            "allocator_limit_bytes": 42 << 30,
            "process_ceiling_bytes": 43 << 30,
            "minimum_host_available_bytes": 64 << 30,
            "process_rss_ceiling_bytes": 64 << 30,
            "disk_reserve_bytes": 30 << 30,
        },
        "tensor_budget": {
            "native_reference_bytes_maximum": 1 << 30,
            "metadata_bytes_maximum": 256 << 20,
            "disk_reserve_bytes": 30 << 30,
        },
        "models": {"target": {"artifact_manifest_sha256": artifact}},
        "training_physical_closure": {
            "path": "/accepted/training-physical.json",
            "bytes": 1,
            "sha256": "9" * 64,
        },
    }
    for key, raw in bound_raw.items():
        config[key] = binding(Path(f"/accepted/{key}.json"), raw)
    checkpoint_anchor = {
        "schema": "olmo-granite-primary-capacity-evaluation-checkpoint-stat-anchors/v1",
        "training_physical_closure_sha256": config["training_physical_closure"][
            "sha256"
        ],
        "historical_files_hashed": 0,
        "files": checkpoint_stats,
        **module.FLAGS,
    }
    bound_raw["checkpoint_stat_identities"] = encoded(checkpoint_anchor)
    config["checkpoint_stat_identities"] = binding(
        Path("/accepted/checkpoint_stat_identities.json"),
        bound_raw["checkpoint_stat_identities"],
    )
    for key, row in zip(
        (
            "fixed_primary_control_endpoint_02048_checkpoint",
            "independent_rank64_treatment_endpoint_02048_checkpoint",
            "seeded_untrained_checkpoint",
        ),
        checkpoint_stats,
        strict=True,
    ):
        config[key] = {"path": row["path"], "bytes": row["bytes"], "sha256": "8" * 64}
    config_raw = encoded(config)
    config_sha = hashlib.sha256(config_raw).hexdigest()

    decoded: dict[str, bytes] = {
        name: b"log\n"
        for name in module.expected_metadata_inventory()
        if name.endswith(".log")
    }

    def put(name: str, value: Any) -> dict[str, Any]:
        raw = encoded(value)
        decoded[name] = raw
        return binding(attempt / name, raw)

    dispatch = {
        "schema": "olmo-granite-primary-capacity-evaluation-dispatch/v1",
        "monitor_pid": monitor_pid,
        "unix": 10.0,
        "config_sha256": config_sha,
        "output": str(run),
        **module.FLAGS,
    }
    monitor = {
        **dispatch,
        "schema": "olmo-granite-primary-capacity-evaluation-monitor-launch/v1",
        "arguments": [
            "/home/ubuntu/model-mesh-20260926/runtime/bin/python",
            str(code / "launch_evaluation.py"),
            "--config",
            str(code / "protocol-h100-v1.json"),
            "--config-sha256",
            config_sha,
            "--monitor",
        ],
    }
    launch = {
        "pid": launch_pid,
        "monitor_pid": monitor_pid,
        "started_unix": 11.0,
        "timeout_seconds": 1800,
        "config_sha256": config_sha,
        "cublas_workspace_config": ":4096:8",
        **module.FLAGS,
    }
    exit_row = {
        **launch,
        "finished_unix": 20.0,
        "returncode": 0,
        "timed_out": False,
        "signals_received": [],
        "signals_sent": [],
        "child_reaped": True,
    }
    run_row = {
        "schema": "olmo-granite-primary-capacity-evaluation-run/v1",
        "pid": launch_pid,
        "started_unix": 12.0,
        "config_sha256": config_sha,
        "worker_id": "h100",
    }
    put("dispatch.json", dispatch)
    put("monitor-launch.json", monitor)
    put("launch.json", launch)
    put("exit.json", exit_row)
    put("run-v1/RUN.json", run_row)
    put("run-v1/model-before.json", model_manifest)
    put("run-v1/model-after.json", model_manifest)
    put(
        "run-v1/cleanup.json",
        {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True},
    )

    refs = {
        "schema": "olmo-granite-primary-capacity-native-reference-manifest/v1",
        "records": native_records,
        "files": 64,
        "bytes": sum(row["file"]["bytes"] for row in native_records),
        **module.FLAGS,
    }
    refs_binding = put("run-v1/native/references.json", refs)
    freeze = {
        "schema": "olmo-granite-primary-capacity-native-references-frozen/v1",
        "manifest": refs_binding,
        "cases": 64,
        "bytes": refs["bytes"],
        "candidate_evaluation_observed": False,
        **module.FLAGS,
    }
    freeze_binding = put("run-v1/native/NATIVE-REFERENCES-FROZEN.json", freeze)
    inventory = {
        "schema": "olmo-granite-primary-capacity-evaluation-tensor-inventory/v1",
        "records": [
            {"case_id": row["case_id"], "file": row["file"]} for row in native_records
        ],
        "files": 64,
        "bytes": refs["bytes"],
        **module.FLAGS,
    }
    inventory_binding = put("run-v1/tensor-inventory.json", inventory)
    checkpoint_receipt = {
        "schema": "olmo-granite-primary-capacity-evaluation-checkpoint-identities/v1",
        "before": dict(
            zip(
                (
                    f"{module.LABELS[0]}_checkpoint",
                    f"{module.LABELS[1]}_checkpoint",
                    "seeded_untrained_checkpoint",
                ),
                checkpoint_stats,
                strict=True,
            )
        ),
        "after": dict(
            zip(
                (
                    f"{module.LABELS[0]}_checkpoint",
                    f"{module.LABELS[1]}_checkpoint",
                    "seeded_untrained_checkpoint",
                ),
                checkpoint_stats,
                strict=True,
            )
        ),
        "unchanged": True,
        **module.FLAGS,
    }
    checkpoint_binding = put("run-v1/checkpoint-identities.json", checkpoint_receipt)
    seeded = {"schema": "adapter-manifest/v1", "tensors": []}
    seeded_before = put("run-v1/evaluation/seeded-untrained-before.json", seeded)
    seeded_after = put("run-v1/evaluation/seeded-untrained-after.json", seeded)
    evaluations = {}
    for label in module.LABELS:
        adapter_manifest = {"schema": "adapter-manifest/v1", "label": label}
        before = put(f"run-v1/evaluation/{label}-adapter-before.json", adapter_manifest)
        after = put(f"run-v1/evaluation/{label}-adapter-after.json", adapter_manifest)
        measurement_raw = b"".join(encoded(row) for row in rows_by_label[label])
        decoded[f"run-v1/evaluation/{label}-measurements.jsonl"] = measurement_raw
        entry = {
            "label": label,
            "rows": 64,
            "measurements": binding(
                run / "evaluation" / f"{label}-measurements.jsonl", measurement_raw
            ),
            "adapter_before": before,
            "adapter_after": after,
            "adapter_frozen": True,
            "evaluation_seconds": 1.0,
            "case_ids": [case["id"] for case in cases],
            **module.FLAGS,
        }
        branch_name = f"run-v1/evaluation/{label}-branch-contributions.jsonl"
        if branch_name in module.expected_metadata_inventory():
            branch_rows = [
                {
                    "case_id": case["id"],
                    "norm": 1.0 + index,
                    "units": "scaled_target_cache_l2",
                    "finite": True,
                    "nonzero": True,
                    **module.FLAGS,
                }
                for index, case in enumerate(cases)
            ]
            branch_raw = b"".join(encoded(row) for row in branch_rows)
            decoded[branch_name] = branch_raw
            entry["branch_contributions"] = binding(attempt / branch_name, branch_raw)
            entry["branch_contribution_summary"] = {
                "cases": 64,
                "units": "scaled_target_cache_l2",
                "minimum_norm": 1.0,
                "maximum_norm": 64.0,
                "all_finite": True,
                "all_nonzero": True,
            }
        evaluations[label] = entry

    resource_stages = module.expected_resource_stages()
    resources = []
    for index, stage in enumerate(resource_stages):
        resources.append(
            {
                "stage": stage,
                "gpu": {
                    "uuid": "GPU-test",
                    "free_bytes": 60 << 30,
                    "total_bytes": 80 << 30,
                },
                "host_memory": {
                    "available_bytes": 80 << 30,
                    "process_rss_bytes": 1 << 30,
                },
                "processes": [
                    {"pid": 68068, "used_bytes": 1 << 30},
                    {"pid": launch_pid, "used_bytes": 2 << 30},
                ],
                "own_bytes": 2 << 30,
                "free_disk_bytes": 100 << 30,
                "unix": 13.0 + index / 1000,
                "allocated_bytes": 1 << 30,
                "reserved_bytes": 2 << 30,
                "peak_allocated_bytes": 2 << 30,
                "peak_reserved_bytes": 3 << 30,
            }
        )
    resource_raw = b"".join(encoded(row) for row in resources)
    decoded["run-v1/resources.jsonl"] = resource_raw
    resource_binding = binding(run / "resources.jsonl", resource_raw)
    controls = {
        "schema": "olmo-granite-primary-capacity-evaluation-runtime-controls/v1",
        "seed": 2026100222,
        "deterministic_algorithms": True,
        "cuda_visible_devices": "GPU-test",
        "cublas_workspace_config": ":4096:8",
        "matmul_allow_tf32": False,
        "cudnn_allow_tf32": False,
        **module.FLAGS,
    }
    admission = {
        "schema": "olmo-granite-primary-capacity-evaluation-admission/v1",
        "gpu": {"uuid": "GPU-test", "free_bytes": 60 << 30, "total_bytes": 80 << 30},
        "host_memory": {"available_bytes": 80 << 30, "process_rss_bytes": 0},
        "processes": [{"pid": 68068, "used_bytes": 1 << 30}],
        "own_bytes": 0,
        "free_disk_bytes": 100 << 30,
        "unix": 12.5,
    }
    put("run-v1/runtime-controls.json", controls)
    put("run-v1/admission.json", admission)
    result = {
        "schema": "olmo-granite-primary-capacity-evaluation-result/v1",
        "config_sha256": config_sha,
        "native_references": refs_binding,
        "native_references_frozen": freeze_binding,
        "tensor_inventory": inventory_binding,
        "checkpoint_identities": checkpoint_binding,
        "seeded_untrained_before": seeded_before,
        "seeded_untrained_after": seeded_after,
        "seeded_untrained_frozen": True,
        "candidate_order": list(module.LABELS),
        "native_references_frozen_before_candidates": True,
        "evaluations": evaluations,
        "resources": resource_binding,
        "model_before": binding(
            run / "model-before.json", decoded["run-v1/model-before.json"]
        ),
        "model_after": binding(
            run / "model-after.json", decoded["run-v1/model-after.json"]
        ),
        "cleanup": binding(run / "cleanup.json", decoded["run-v1/cleanup.json"]),
        "strict_zero": True,
        "evaluation_rows": 128,
        "training_performed": False,
        "dev_evaluation_performed": True,
        **module.FLAGS,
    }
    result_binding = put("run-v1/result.json", result)
    work = {
        "schema": "olmo-granite-primary-capacity-evaluation-work-complete/v1",
        "pid": launch_pid,
        "completed_unix": 19.0,
        "config_sha256": config_sha,
        "result": result_binding,
        "flags": dict(module.FLAGS),
    }
    put("run-v1/WORK-COMPLETE.json", work)
    assert set(decoded) == module.expected_metadata_inventory()
    files = {name: binding(attempt / name, raw) for name, raw in decoded.items()}
    installed = {"protocol-h100-v1.json": config_sha}
    receipt = {
        "schema": "olmo-granite-primary-capacity-evaluation-physical-closure/v1",
        "verdict": "PASS_PRIMARY_CAPACITY_EVALUATION_PHYSICAL_CLOSURE",
        "unix": 21.0,
        "config": binding(code / "protocol-h100-v1.json", config_raw),
        "result": files["run-v1/result.json"],
        "work": files["run-v1/WORK-COMPLETE.json"],
        "exit": files["exit.json"],
        "installed": installed,
        "prehash_metadata_validated": True,
        "source_files_statted": 64,
        "source_stat_identities": source_stats,
        "historical_source_files_rehashed": 0,
        "checkpoint_files_statted": 3,
        "checkpoint_stat_identities": checkpoint_stats,
        "historical_checkpoint_files_rehashed": 0,
        "new_native_reference_files_rehashed": 64,
        "new_native_reference_bytes_rehashed": sum(
            row["bytes"] for row in native_bindings
        ),
        "native_reference_bindings": native_bindings,
        "native_reference_stat_identities": native_stats,
        "task_pids_absent": [monitor_pid, launch_pid],
        "original_lock_released": True,
        "protected_pid_preserved": 68068,
        "strict_zero_cleanup": True,
        "contains_tensors": False,
        "files": files,
        **module.FLAGS,
    }
    raw_response = encoded(
        {
            "files": {
                name: base64.b64encode(raw).decode() for name, raw in decoded.items()
            },
            "closure": receipt,
        }
    )
    return {
        "decoded": decoded,
        "receipt": receipt,
        "config_raw": config_raw,
        "remote": remote,
        "bound": bound_raw,
        "installed": installed,
        "raw_response": raw_response,
    }


def replay(module: ModuleType, fixture: dict[str, Any]) -> None:
    decoded, receipt = module.decode_remote_payload(
        fixture["raw_response"], fixture["installed"], fixture["remote"]
    )
    module.validate_decoded_metadata(
        decoded,
        receipt,
        fixture["config_raw"],
        fixture["remote"],
        fixture["bound"],
    )


def test_full_producer_shaped_remote_transport_replays_all_semantics() -> None:
    module = load()
    fixture = full_fixture(module)
    replay(module, fixture)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda fixture, module: _mutate_json(
            fixture,
            "run-v1/evaluation/fixed_primary_control_endpoint_02048-measurements.jsonl",
            lambda rows: rows[0]["arms"]["physical_source_zero"]["evidence"][
                "control_proof"
            ].__setitem__("nonzero_values", 1),
            lines=True,
        ),
        lambda fixture, module: _mutate_json(
            fixture,
            "run-v1/evaluation/fixed_primary_control_endpoint_02048-measurements.jsonl",
            lambda rows: rows[0]["arms"]["mapped_correct_source"]["evidence"][
                "suffix_proof"
            ].__setitem__("scored_tokens", 63),
            lines=True,
        ),
        lambda fixture, module: _mutate_json(
            fixture, "exit.json", lambda value: value.__setitem__("monitor_pid", 99999)
        ),
        lambda fixture, module: _mutate_json(
            fixture,
            "monitor-launch.json",
            lambda value: value["arguments"].__setitem__(1, "/tmp/wrong-launcher.py"),
        ),
        lambda fixture, module: _mutate_json(
            fixture,
            "run-v1/resources.jsonl",
            lambda rows: rows[0].__setitem__("allocated_bytes", -1),
            lines=True,
        ),
        lambda fixture, module: fixture["receipt"]["native_reference_bindings"][
            0
        ].__setitem__("sha256", "0" * 64),
        lambda fixture, module: fixture["receipt"]["checkpoint_stat_identities"][
            0
        ].__setitem__("mtime_ns", 0),
    ],
    ids=(
        "source-zero",
        "token-count",
        "lifecycle",
        "monitor-arguments",
        "resource",
        "native-binding",
        "prerequisite-stat",
    ),
)
def test_full_replay_rejects_semantic_tampering(
    mutate: Callable[[dict[str, Any], ModuleType], None],
) -> None:
    module = load()
    fixture = full_fixture(module)
    mutate(fixture, module)
    _refresh_wire(fixture)
    with pytest.raises((ValueError, RuntimeError)):
        replay(module, fixture)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda rows, result: rows[0].__setitem__("norm", 0.0),
        lambda rows, result: rows[0].__setitem__("norm", float("nan")),
        lambda rows, result: result["evaluations"][
            "independent_rank64_treatment_endpoint_02048"
        ]["branch_contribution_summary"].__setitem__("minimum_norm", 2.0),
        lambda rows, result: rows.reverse(),
    ],
    ids=("zero-norm", "nan-norm", "summary", "case-order"),
)
def test_full_replay_rejects_branch_contribution_tampering(
    mutate: Callable[[list[dict[str, Any]], dict[str, Any]], None],
) -> None:
    module = load()
    fixture = full_fixture(module)
    _mutate_branch_evidence(fixture, module, mutate)
    with pytest.raises((ValueError, RuntimeError)):
        replay(module, fixture)


def _mutate_json(
    fixture: dict[str, Any],
    name: str,
    mutate: Callable[[Any], None],
    *,
    lines: bool = False,
) -> None:
    raw = fixture["decoded"][name]
    value = [json.loads(row) for row in raw.splitlines()] if lines else json.loads(raw)
    mutate(value)
    fixture["decoded"][name] = (
        b"".join(encoded(row) for row in value) if lines else encoded(value)
    )


def _refresh_wire(fixture: dict[str, Any]) -> None:
    attempt = fixture["remote"] / "attempt-v1"
    files = {
        name: binding(attempt / name, raw) for name, raw in fixture["decoded"].items()
    }
    fixture["receipt"]["files"] = files
    for key, name in {
        "result": "run-v1/result.json",
        "work": "run-v1/WORK-COMPLETE.json",
        "exit": "exit.json",
    }.items():
        fixture["receipt"][key] = files[name]
    fixture["raw_response"] = encoded(
        {
            "files": {
                name: base64.b64encode(raw).decode()
                for name, raw in fixture["decoded"].items()
            },
            "closure": fixture["receipt"],
        }
    )


def _mutate_branch_evidence(
    fixture: dict[str, Any],
    module: ModuleType,
    mutate: Callable[[list[dict[str, Any]], dict[str, Any]], None],
) -> None:
    label = "independent_rank64_treatment_endpoint_02048"
    name = f"run-v1/evaluation/{label}-branch-contributions.jsonl"
    rows = [json.loads(row) for row in fixture["decoded"][name].splitlines()]
    result = json.loads(fixture["decoded"]["run-v1/result.json"])
    mutate(rows, result)
    branch_raw = b"".join(
        (
            json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=True)
            + "\n"
        ).encode()
        for row in rows
    )
    fixture["decoded"][name] = branch_raw
    result["evaluations"][label]["branch_contributions"] = binding(
        fixture["remote"] / "attempt-v1" / name, branch_raw
    )
    result_raw = encoded(result)
    fixture["decoded"]["run-v1/result.json"] = result_raw
    work = json.loads(fixture["decoded"]["run-v1/WORK-COMPLETE.json"])
    work["result"] = binding(
        fixture["remote"] / "attempt-v1/run-v1/result.json", result_raw
    )
    fixture["decoded"]["run-v1/WORK-COMPLETE.json"] = encoded(work)
    _refresh_wire(fixture)
