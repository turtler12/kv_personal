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
        "cache_supervision_collect_integration", HERE / "collect_evaluation.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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
        "/home/ubuntu/model-mesh-20260926/qwen-granite-cache-supervision-v1/evaluation-v1"
    )
    attempt = remote / "attempt-v1"
    run = attempt / "run-v1"
    code = remote / "code-v1"
    launch_pid, monitor_pid = 45601, 45600
    artifact = "696ec44a0e05f3f599c9157a9daa70e5d08fa2a5723a5bf69e08020f9b121e0a"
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
        case["render_checks"] = {"granite": target}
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
        "schema": "qwen-granite-cache-supervision-source-combined-manifest/v1",
        "records": source_records,
    }
    checkpoint_stats = [
        stat_identity(Path(f"/accepted/checkpoint/{name}.pt"), 2000 + index, 4096)
        for index, name in enumerate(("control", "treatment", "seeded"))
    ]
    model_manifest = {"schema": "model-manifest/v1", "tensors": [], "finite": True}
    bound_raw = {
        "data": encoded(data),
        "source_manifest": encoded(source_manifest),
        "checkpoint_stat_identities": b"",
        "accepted_target_model_manifest": encoded(model_manifest),
    }
    placeholder = {"path": "/accepted/placeholder.json", "bytes": 1, "sha256": "7" * 64}
    config: dict[str, Any] = {key: deepcopy(placeholder) for key in module.TOP_KEYS}
    config.update(
        {
            "schema": module.CONFIG_SCHEMA,
            "worker_id": "gh200",
            "seed": 2026100222,
            "helpers": {
                name: binding(code / f"helper-{name}.py", name.encode())
                for name in module.HELPERS
            },
            "code": {
                name: binding(code / filename, filename.encode())
                for name, filename in {
                    "driver": "evaluate_phase.py",
                    "launcher": "launch_evaluation.py",
                    "collector": "collect_evaluation.py",
                }.items()
            },
            "cuda": deepcopy(module.CUDA),
            "dimensions": deepcopy(module.DIMENSIONS),
            "parity": {
                "argmax_matches": 64,
                "kl_maximum": 1e-5,
                "nll_delta_maximum": 1e-4,
            },
            "tensor_budget": {
                "native_reference_bytes_maximum": 1 << 30,
                "disk_reserve_bytes": 30 << 30,
            },
            "models": {
                "source": {
                    "alias": "qwen3",
                    "identity": "Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554",
                    "artifact_manifest_sha256": "52d0a66a307d90bb89140cf33f967debafade77164c925e0b3bf69ddc8f9d553",
                    "load_dtype": "float16",
                    "execution_dtype": "float32",
                },
                "target": {
                    "alias": "granite",
                    "identity": "ibm-granite/granite-3.3-8b-instruct@51dd4bc2ade4059a6bd87649d68aa11e4fb2529b",
                    "artifact_manifest_sha256": artifact,
                    "load_dtype": "bfloat16",
                    "execution_dtype": "float32",
                },
            },
            "lock": {
                "path": "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock",
                "device": 64769,
                "inode": 19190451,
            },
            "output_root": str(attempt),
            "timeout_seconds": 1800,
            "inner_timeout_seconds": 1680,
            "flags": deepcopy(module.FLAGS),
            "training_physical_closure": {
                "path": "/accepted/training-physical.json",
                "bytes": 1,
                "sha256": "9" * 64,
            },
        }
    )
    for key, raw in bound_raw.items():
        config[key] = binding(Path(f"/accepted/{key}.json"), raw)
    checkpoint_anchor = {
        "schema": "qwen-granite-cache-supervision-evaluation-checkpoint-stat-anchors/v1",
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
            "pure_kl_control_endpoint_03456_checkpoint",
            "kl_cache_0p02_treatment_endpoint_03456_checkpoint",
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
        "schema": "qwen-granite-cache-supervision-evaluation-dispatch/v1",
        "monitor_pid": monitor_pid,
        "unix": 10.0,
        "config_sha256": config_sha,
        "output": str(run),
        **module.FLAGS,
    }
    monitor = {
        **dispatch,
        "schema": "qwen-granite-cache-supervision-evaluation-monitor-launch/v1",
        "arguments": [],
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
        "schema": "qwen-granite-cache-supervision-evaluation-run/v1",
        "pid": launch_pid,
        "started_unix": 12.0,
        "config_sha256": config_sha,
        "worker_id": "gh200",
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
        "schema": "qwen-granite-cache-supervision-native-reference-manifest/v1",
        "records": native_records,
        "files": 64,
        "bytes": sum(row["file"]["bytes"] for row in native_records),
        **module.FLAGS,
    }
    refs_binding = put("run-v1/native/references.json", refs)
    freeze = {
        "schema": "qwen-granite-cache-supervision-native-references-frozen/v1",
        "manifest": refs_binding,
        "cases": 64,
        "bytes": refs["bytes"],
        "candidate_evaluation_observed": False,
        **module.FLAGS,
    }
    freeze_binding = put("run-v1/native/NATIVE-REFERENCES-FROZEN.json", freeze)
    inventory = {
        "schema": "qwen-granite-cache-supervision-evaluation-tensor-inventory/v1",
        "records": [
            {"case_id": row["case_id"], "file": row["file"]} for row in native_records
        ],
        "files": 64,
        "bytes": refs["bytes"],
        **module.FLAGS,
    }
    inventory_binding = put("run-v1/tensor-inventory.json", inventory)
    checkpoint_receipt = {
        "schema": "qwen-granite-cache-supervision-evaluation-checkpoint-identities/v1",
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
        evaluations[label] = entry

    resource_stages = module.expected_resource_stages()
    resources = []
    for index, stage in enumerate(resource_stages):
        resources.append(
            {
                "stage": stage,
                "gpu": {
                    "uuid": module.CUDA["gpu_uuid"],
                    "free_bytes": 60 << 30,
                    "total_bytes": 80 << 30,
                },
                "host_memory": {
                    "available_bytes": 80 << 30,
                    "process_rss_bytes": 1 << 30,
                },
                "processes": [{"pid": launch_pid, "used_bytes": 2 << 30}],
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
        "schema": "qwen-granite-cache-supervision-evaluation-runtime-controls/v1",
        "seed": 2026100222,
        "deterministic_algorithms": True,
        "cuda_visible_devices": module.CUDA["gpu_uuid"],
        "cublas_workspace_config": ":4096:8",
        "matmul_allow_tf32": False,
        "cudnn_allow_tf32": False,
        **module.FLAGS,
    }
    admission = {
        "schema": "qwen-granite-cache-supervision-evaluation-admission/v1",
        "gpu": {
            "uuid": module.CUDA["gpu_uuid"],
            "free_bytes": 60 << 30,
            "total_bytes": 80 << 30,
        },
        "host_memory": {"available_bytes": 80 << 30, "process_rss_bytes": 0},
        "processes": [],
        "own_bytes": 0,
        "free_disk_bytes": 100 << 30,
        "unix": 12.5,
    }
    put("run-v1/runtime-controls.json", controls)
    put("run-v1/admission.json", admission)
    result = {
        "schema": "qwen-granite-cache-supervision-evaluation-result/v1",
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
        "schema": "qwen-granite-cache-supervision-evaluation-work-complete/v1",
        "pid": launch_pid,
        "completed_unix": 19.0,
        "config_sha256": config_sha,
        "result": result_binding,
        "flags": dict(module.FLAGS),
    }
    put("run-v1/WORK-COMPLETE.json", work)
    assert set(decoded) == module.expected_metadata_inventory()
    files = {name: binding(attempt / name, raw) for name, raw in decoded.items()}
    installed = {"protocol-gh200-v1.json": config_sha}
    receipt = {
        "schema": "qwen-granite-cache-supervision-evaluation-physical-closure/v1",
        "verdict": "PASS_CACHE_SUPERVISION_EVALUATION_PHYSICAL_CLOSURE",
        "unix": 21.0,
        "config": binding(code / "protocol-gh200-v1.json", config_raw),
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
        "external_owner_baseline_preserved": True,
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


@pytest.mark.parametrize("field", ("extra", "lock", "model"))
def test_local_replay_rejects_coherently_rebound_protocol(field: str) -> None:
    module = load()
    fixture = full_fixture(module)
    config = json.loads(fixture["config_raw"])
    if field == "extra":
        config["unreviewed"] = True
    elif field == "lock":
        config["lock"]["inode"] += 1
    else:
        config["models"]["target"]["artifact_manifest_sha256"] = "0" * 64
    config_raw = encoded(config)
    fixture["config_raw"] = config_raw
    fixture["installed"]["protocol-gh200-v1.json"] = hashlib.sha256(
        config_raw
    ).hexdigest()
    fixture["receipt"]["installed"] = fixture["installed"]
    fixture["receipt"]["config"] = binding(
        fixture["remote"] / "code-v1/protocol-gh200-v1.json", config_raw
    )
    _refresh_wire(fixture)
    with pytest.raises(ValueError, match="config|model"):
        replay(module, fixture)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda fixture, module: _mutate_json(
            fixture,
            "run-v1/evaluation/pure_kl_control_endpoint_03456-measurements.jsonl",
            lambda rows: rows[0]["arms"]["physical_source_zero"]["evidence"][
                "control_proof"
            ].__setitem__("nonzero_values", 1),
            lines=True,
        ),
        lambda fixture, module: _mutate_json(
            fixture,
            "run-v1/evaluation/pure_kl_control_endpoint_03456-measurements.jsonl",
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
