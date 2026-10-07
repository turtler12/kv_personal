from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import pytest
import torch


ROOT = Path(__file__).resolve().parent
STUDY = ROOT.parent


def load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


film = load("film_diagnostic_under_test", ROOT / "diagnose_film.py")
comparison = load("film_comparison_under_test", ROOT / "compare_film.py")


def bind(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def accepted_config(tmp_path: Path) -> tuple[dict[str, Any], dict[str, bytes]]:
    screen = STUDY / "workspace-cleanup-retry-v1"
    training = STUDY / "matched-training-v1"
    reference = STUDY / "fresh-dev-evaluation-manifest-repair-v1"
    reference_config = json.loads((reference / "protocol-gh200-v1.json").read_bytes())
    proposal = reference / "NEXT-DIAGNOSTIC.md"
    proposal_review = tmp_path / "proposal-review.json"
    proposal_review.write_text(
        json.dumps(
            {
                "approved": True,
                "reviewed_by": "/root/local_probe_review",
                "proposal": bind(proposal),
            }
        )
    )
    comparator_review = tmp_path / "comparator-review.json"
    comparator_review.write_text(
        json.dumps(
            {
                "approved": True,
                "reviewed_by": "/root/local_probe_review",
                "comparator": bind(ROOT / "compare_film.py"),
            }
        )
    )
    paths = {
        "stage1_config": screen / "protocol-gh200-v1.json",
        "stage1_selection": screen / "upload-v1/measurement-selection.json",
        "stage1_physical_closure": screen / "physical-v1.json",
        "stage1_acceptance": screen / "screen-independent-acceptance-v1.json",
        "stage1_result": screen / "result-v1.json",
        "training_result": training / "training-result-v1.json",
        "training_physical_closure": training / "training-physical-closure-v1.json",
        "training_acceptance": training / "training-independent-acceptance-v1.json",
        "normalized_metadata": reference
        / "upload-v1/fresh-normalized-depth-metadata.json",
        "accepted_target_model_manifest": reference
        / "upload-v1/accepted-target-model-manifest.json",
        "proposal": proposal,
        "proposal_review": proposal_review,
        "film_comparator_review": comparator_review,
        "reference_evaluator": reference / "evaluate_phase.py",
    }
    endpoint = json.loads(paths["normalized_metadata"].read_bytes())
    anchor_path = tmp_path / "checkpoint-stat-identity.json"
    anchor_path.write_text(json.dumps({"file": endpoint["checkpoint_stat_identity"]}))
    config: dict[str, Any] = {
        "schema": film.SCHEMA,
        "worker_id": "gh200",
        "seed": film.SEED,
        "timeout_seconds": 600,
        "inner_timeout_seconds": 480,
        "flags": film.FLAGS,
        "normalized_checkpoint": endpoint["checkpoint"],
        "checkpoint_stat_identity": bind(anchor_path),
        "film_comparator": bind(ROOT / "compare_film.py"),
        "cuda": reference_config["cuda"],
        "helpers": reference_config["helpers"],
        "manifest": reference_config["manifest"],
        "models": reference_config["models"],
        "dimensions": reference_config["dimensions"],
        "parity": reference_config["parity"],
        "tensor_budget": reference_config["tensor_budget"],
        "lock": reference_config["lock"],
        "output_root": film.REMOTE_ROOT + "/attempt-v1",
        "code": {
            "driver": bind(ROOT / "diagnose_film.py"),
            "launcher": bind(ROOT / "bounded_launcher.py"),
            "collector": bind(ROOT / "collect_film.py"),
        },
    }
    config.update({key: bind(path) for key, path in paths.items()})
    context = {
        "stage1_selection": paths["stage1_selection"].read_bytes(),
        "stage1_physical_closure": paths["stage1_physical_closure"].read_bytes(),
        "checkpoint_stat_identity": anchor_path.read_bytes(),
        "accepted_target_model_manifest": paths[
            "accepted_target_model_manifest"
        ].read_bytes(),
        "normalized_metadata": paths["normalized_metadata"].read_bytes(),
    }
    return config, context


def test_actual_stage1_and_j_metadata_cpu_prerequisites(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, _ = accepted_config(tmp_path)
    validated = film.validate_prerequisites(config)
    assert len(validated["cases"]) == 32
    assert len(validated["sources"]) == 32
    assert set(validated["donors"]) == {case["id"] for case in validated["cases"]}
    assert all(
        validated["donors"][case["id"]] != case["id"] for case in validated["cases"]
    )
    config_path = tmp_path / "protocol.json"
    config_path.write_text(json.dumps(config))
    claimed = hashlib.sha256(config_path.read_bytes()).hexdigest()
    fake_reference = SimpleNamespace(
        load_helpers=lambda value: {name: object() for name in value["helpers"]}
    )
    monkeypatch.setattr(film, "_load_module", lambda record, name: fake_reference)
    receipt = film.cpu_validate(config_path, claimed)
    assert receipt["config_sha256"] == claimed
    assert receipt["historical_tensor_files_statted"] == 33
    assert receipt["tensor_values_loaded"] == 0
    assert receipt["historical_tensor_files_hashed"] == 0
    assert receipt["cuda_initialized"] is False


def test_prerequisites_reject_case_or_stat_rebinding(tmp_path: Path) -> None:
    config, _ = accepted_config(tmp_path)
    selection = json.loads(Path(config["stage1_selection"]["path"]).read_bytes())
    selection["measurement"]["cases"][0]["prefix_bucket"] = "approximately-512"
    changed = tmp_path / "selection.json"
    changed.write_text(json.dumps(selection))
    config["stage1_selection"] = bind(changed)
    with pytest.raises(
        film.FilmDiagnosticError, match="TRAIN.*(inventory|domain)|bucket"
    ):
        film.validate_prerequisites(config)


def test_zero_film_matches_complete_block_bypass() -> None:
    rendering = load(
        "mesh_rendering",
        STUDY.parent / "qwen-granite-generalization-v1/upload-v1/mesh_rendering.py",
    )
    adapter_module = load(
        "mesh_adapter",
        STUDY.parent / "qwen-granite-generalization-v1/upload-v1/mesh_adapter.py",
    )
    adapter = adapter_module.PositionAwareAdapter(2, 4, 2, 4, rank=3, residual_rank=2)
    latent = torch.arange(18, dtype=torch.float32).reshape(2, 3, 3) / 10
    plan = rendering.AlignmentPlan(
        target_index=torch.tensor([0, 0, 1, 1]),
        source_index=torch.tensor([0, 1, 1, 2]),
        weight=torch.tensor([0.25, 0.75, 0.6, 0.4]),
        edge_geometry=torch.randn(4, 8),
        target_tokens=2,
        source_tokens=3,
    )
    expected = adapter.align_latent(latent, plan)
    before = {
        name: value.detach().clone() for name, value in adapter.state_dict().items()
    }
    observed = film.film_block_bypass(adapter, latent, plan, torch)
    torch.testing.assert_close(observed, expected, rtol=1e-6, atol=1e-7)
    with film.film_condition((adapter,), film.CONDITIONS[1], torch):
        torch.testing.assert_close(adapter.align_latent(latent, plan), expected)
    assert all(
        torch.equal(value, adapter.state_dict()[name]) for name, value in before.items()
    )


class FakeAdapter:
    def __init__(self) -> None:
        self.dimensions = {"target_layers": 1, "rank": 1}

    def align_latent(self, latent: torch.Tensor, plan: Any) -> torch.Tensor:
        del plan
        return latent + 7


def _raw(case: dict[str, Any], condition: str) -> dict[str, Any]:
    parity = {"passed": True, "kl": 0.0, "nll_delta": 0.0, "argmax_matches": 64}
    arms = {}
    for index, name in enumerate(film.ARMS):
        arms[name] = {
            "metrics": {"kl_native_to_arm": float(index), "nll_delta": 0.1},
            "trace": {"condition_seen": condition},
        }
    arms["native_cached"]["parity"] = parity
    return {
        "case_id": case["id"],
        "article_sha256": case["article_sha256"],
        "arms": arms,
    }


def test_run_conditions_applies_one_condition_to_endpoint_and_seeded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cases = [
        {
            "id": f"case-{index:02d}",
            "article_sha256": f"{index:064x}",
            "prefix_bucket": "approximately-256" if index < 16 else "approximately-512",
        }
        for index in range(32)
    ]
    donors = film.fixed_donors(cases)
    endpoint, seeded = FakeAdapter(), FakeAdapter()
    original_endpoint = endpoint.align_latent.__func__
    original_seeded = seeded.align_latent.__func__
    observed: list[tuple[bool, bool]] = []

    def measure(*args: Any) -> dict[str, Any]:
        case, adapter, control = args[1], args[6], args[7]
        observed.append(
            (
                adapter.align_latent.__func__ is original_endpoint,
                control.align_latent.__func__ is original_seeded,
            )
        )
        condition = (
            film.CONDITIONS[0] if observed[-1] == (True, True) else film.CONDITIONS[1]
        )
        return _raw(case, condition)

    monkeypatch.setattr(film, "load_stage1_source", lambda record, torch_: record)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    resources = []
    rows = film.run_conditions(
        cases=cases,
        source_by_id={case["id"]: {"source": case["id"]} for case in cases},
        donors=donors,
        native_refs={},
        adapter=endpoint,
        seeded=seeded,
        runtime=object(),
        config={},
        mods={"fit_probe": SimpleNamespace(_measure=measure)},
        torch=torch,
        resource_sink=lambda condition, index: resources.append((condition, index)),
    )
    assert observed[:32] == [(True, True)] * 32
    assert observed[32:] == [(False, False)] * 32
    assert endpoint.align_latent.__func__ is original_endpoint
    assert seeded.align_latent.__func__ is original_seeded
    assert len(resources) == 64
    assert [
        row["film_condition"] for row in rows[film.CONDITIONS[1]][0]["arms"].values()
    ] == [film.CONDITIONS[1]] * 5


def valid_row(case: dict[str, Any], condition: str) -> dict[str, Any]:
    return {
        "case_id": case["id"],
        "article_sha256": case["article_sha256"],
        "bucket": case["prefix_bucket"],
        "condition": condition,
        "parity": {"passed": True},
        "arms": {
            name: {
                "film_condition": condition,
                "kl": 0.5
                if name in {"native_cached", "mapped_correct_source"}
                else 1.0,
                "nll_delta": 0.1
                if name in {"native_cached", "mapped_correct_source"}
                else 0.2,
                "evidence": {},
            }
            for name in film.ARMS
        },
        **film.FLAGS,
    }


def encode(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode() + b"\n"


def raw_binding(name: str, raw: bytes) -> dict[str, Any]:
    return {
        "path": "/remote/attempt-v1/" + name,
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def execution_proof(
    prefix: list[int], continuation: list[int], *, cached: bool
) -> dict[str, Any]:
    targets = continuation[1:]
    consumed = continuation[:-1] if cached else prefix + continuation[:-1]
    return {
        "execution_kind": "cached_suffix" if cached else "native_full",
        "prefix_tokens": len(prefix),
        "cache_tokens_consumed": len(prefix) if cached else 0,
        "input_tokens": len(consumed),
        "consumed_input_ids": consumed,
        "input_ids_sha256": film.canonical([consumed]),
        "target_ids": targets,
        "target_ids_sha256": film.canonical([targets]),
        "scored_tokens": 64,
    }


def trace(
    purpose: str,
    proof: dict[str, Any],
    *,
    pid: int,
    artifact: str,
    cache_present: bool,
    native_prefix: bool,
) -> list[dict[str, Any]]:
    return [
        {
            "cache_present": cache_present,
            "cache_seq_length": proof["prefix_tokens"] if cache_present else 0,
            "generated_native_prefix": native_prefix,
            "input_ids_sha256": proof["input_ids_sha256"],
            "input_tokens": proof["input_tokens"],
            "model_artifacts_sha256": artifact,
            "model_id": "granite",
            "prefix_tokens_forwarded": 0 if cache_present else proof["prefix_tokens"],
            "process_id": pid,
            "purpose": purpose,
            "used_native_prefix": native_prefix,
        }
    ]


def evidence_row(
    case: dict[str, Any],
    donor: dict[str, Any],
    condition: str,
    prefix: list[int],
    continuation: list[int],
    memory: dict[str, Any],
    artifact: str,
) -> dict[str, Any]:
    row = valid_row(case, condition)
    row["parity"] = {
        "passed": True,
        "kl": 0.0,
        "nll_delta": 0.0,
        "argmax_matches": 64,
    }
    suffix = execution_proof(prefix, continuation, cached=True)
    prefix_proof = {
        "input_tokens": len(prefix),
        "consumed_input_ids": prefix,
        "input_ids_sha256": film.canonical([prefix]),
        "resulting_cache_tokens": len(prefix),
    }
    row["arms"]["native_cached"]["evidence"] = {
        "prefix_trace": trace(
            "native_prefix",
            {
                **suffix,
                "input_ids_sha256": prefix_proof["input_ids_sha256"],
                "input_tokens": len(prefix),
            },
            pid=123,
            artifact=artifact,
            cache_present=False,
            native_prefix=True,
        ),
        "prefix_proof": prefix_proof,
        "suffix_trace": trace(
            "native_cached",
            suffix,
            pid=123,
            artifact=artifact,
            cache_present=True,
            native_prefix=False,
        ),
        "suffix_proof": suffix,
        "frozen_native_reference": memory,
    }
    correct = {
        "control": "correct_source",
        "source_case_id": case["id"],
        "recipient_case_id": case["id"],
    }
    qwen_tokens = case["render_checks"]["qwen3"]["prefix_tokens"]
    donor_tokens = donor["render_checks"]["qwen3"]["prefix_tokens"]
    wrong_method = (
        "identity_clone"
        if donor_tokens == qwen_tokens
        else "linear_interpolate_align_corners_false"
    )
    controls = {
        "mapped_correct_source": correct,
        "physical_source_zero": {
            "control": "physical_pre_adapter_source_zero",
            "source_case_id": case["id"],
            "recipient_case_id": case["id"],
            "method": "zeros_like_float32",
            "shape": [36, qwen_tokens, 2048],
            "dtype": "float32",
            "nonzero_values": 0,
            "applied_before_adapter": True,
            "input_mutated": False,
        },
        "within_bucket_wrong_source": {
            "control": "mismatched_shuffled_source",
            "source_case_id": donor["id"],
            "recipient_case_id": case["id"],
            "method": wrong_method,
            "source_shape": [36, donor_tokens, 2048],
            "result_shape": [36, qwen_tokens, 2048],
            "source_tokens": donor_tokens,
            "target_source_tokens": qwen_tokens,
            "dtype": "float32",
            "align_corners": False if wrong_method.startswith("linear_") else None,
            "input_mutated": False,
            "wrong_source_case_id": donor["id"],
            "alignment_geometry_case_id": case["id"],
        },
        "seeded_untrained": correct,
    }
    for name in film.ARMS[1:]:
        source_id = donor["id"] if name == "within_bucket_wrong_source" else case["id"]
        row["arms"][name]["evidence"] = {
            "source_case_id": source_id,
            "control_proof": controls[name],
            "suffix_trace": trace(
                name,
                suffix,
                pid=123,
                artifact=artifact,
                cache_present=True,
                native_prefix=False,
            ),
            "suffix_proof": suffix,
        }
    return row


def producer_metadata_fixture(
    config: dict[str, Any], context: dict[str, bytes]
) -> dict[str, bytes]:
    selection = json.loads(context["stage1_selection"])
    physical = json.loads(context["stage1_physical_closure"])
    anchor = json.loads(context["checkpoint_stat_identity"])["file"]
    cases = selection["measurement"]["cases"]
    token_domains = {}
    for index, case in enumerate(cases):
        prefix = [10_000 + index, 20_000 + index]
        continuation = [30_000 + 100 * index + token for token in range(65)]
        token_domains[case["id"]] = (prefix, continuation)
        granite = case["render_checks"]["granite"]
        granite["prefix_ids"] = {"count": 2, "sha256": film.canonical(prefix)}
        granite["continuation_ids"] = {
            "count": 65,
            "sha256": film.canonical(continuation),
        }
        granite["target_ids"] = {
            "count": 64,
            "sha256": film.canonical(continuation[1:]),
        }
    context["stage1_selection"] = encode(selection)
    config["stage1_selection"] = {
        **config["stage1_selection"],
        "bytes": len(context["stage1_selection"]),
        "sha256": hashlib.sha256(context["stage1_selection"]).hexdigest(),
    }
    donors = film.fixed_donors(cases)
    case_by_id = {case["id"]: case for case in cases}
    artifact = config["models"]["target"]["artifact_manifest_sha256"]
    per_reference = 64 * 49159 * 4
    memories = {
        case["id"]: {
            "storage": "cpu_memory",
            "case_id": case["id"],
            "bytes": per_reference,
            "content_sha256": hashlib.sha256(case["id"].encode()).hexdigest(),
        }
        for case in cases
    }
    rows = {
        condition: [
            evidence_row(
                case,
                case_by_id[donors[case["id"]]],
                condition,
                token_domains[case["id"]][0],
                token_domains[case["id"]][1],
                memories[case["id"]],
                artifact,
            )
            for case in cases
        ]
        for condition in film.CONDITIONS
    }
    metadata = {
        f"diagnostic/{condition}-measurements.jsonl": b"".join(
            encode(row) for row in rows[condition]
        )
        for condition in film.CONDITIONS
    }
    metadata["diagnostic/summary.json"] = encode(comparison.summarize(rows, cases))
    model = context["accepted_target_model_manifest"]
    endpoint = json.loads(context["normalized_metadata"])
    adapter = encode(
        {
            "schema": "qwen-granite-film-block-bypass-train-adapters-frozen/v1",
            "endpoint": endpoint["adapter_manifest"],
            "seeded_control": {
                "rows": [
                    {
                        "name": "selected",
                        "shape": [40],
                        "dtype": "torch.int64",
                        "sha256": "0" * 64,
                    }
                ],
                "sha256": film.canonical(
                    [
                        {
                            "name": "selected",
                            "shape": [40],
                            "dtype": "torch.int64",
                            "sha256": "0" * 64,
                        }
                    ]
                ),
            },
            **film.FLAGS,
        }
    )
    metadata["model-before.json"] = metadata["model-after.json"] = model
    metadata["diagnostic/adapter-before.json"] = metadata[
        "diagnostic/adapter-after.json"
    ] = adapter
    native_records = []
    for case in cases:
        prefix, continuation = token_domains[case["id"]]
        proof = execution_proof(prefix, continuation, cached=False)
        memory = memories[case["id"]]
        native_records.append(
            {
                "case_id": case["id"],
                "article_sha256": case["article_sha256"],
                "target_ids_sha256": film.canonical(continuation[1:]),
                "shape": [1, 64, 49159],
                "dtype": "torch.float32",
                "resident_bytes": per_reference,
                "in_memory_content_sha256": memory["content_sha256"],
                "trace": trace(
                    "frozen_native_full",
                    proof,
                    pid=123,
                    artifact=artifact,
                    cache_present=False,
                    native_prefix=True,
                ),
                "execution_proof": proof,
                "memory_reference": memory,
            }
        )
    metadata["native/references.json"] = encode(
        {
            "schema": "qwen-granite-film-block-bypass-train-native-reference-manifest/v1",
            "records": native_records,
            "cases": 32,
            "resident_cpu_tensor_bytes": film.NATIVE_BYTES,
            "resident_cpu_tensor_bytes_maximum": 1 << 30,
            "tensor_files": 0,
            "persisted_tensor_bytes": 0,
            "tensor_file_hashes": 0,
            **film.FLAGS,
        }
    )
    metadata["native/NATIVE-REFERENCES-FROZEN.json"] = encode(
        {
            "schema": "qwen-granite-film-block-bypass-train-native-references-frozen/v1",
            "manifest": raw_binding(
                "native/references.json", metadata["native/references.json"]
            ),
            "cases": 32,
            "resident_cpu_tensor_bytes": film.NATIVE_BYTES,
            "tensor_files": 0,
            "persisted_tensor_bytes": 0,
            "tensor_file_hashes": 0,
            "diagnostic_observed": False,
            **film.FLAGS,
        }
    )
    metadata["measurement-source-identities.json"] = encode(
        {
            "schema": "qwen-granite-film-block-bypass-train-source-identities/v1",
            "files": physical["measurement_source_stat_identities"],
            "files_statted": 32,
            "historical_tensor_files_hashed": 0,
            **film.FLAGS,
        }
    )
    metadata["checkpoint-identities.json"] = encode(
        {
            "schema": "qwen-granite-film-block-bypass-train-checkpoint-identities/v1",
            "before": anchor,
            "after": anchor,
            "unchanged": True,
            "files_statted": 1,
            "historical_tensor_files_hashed": 0,
            **film.FLAGS,
        }
    )
    run = {
        "schema": "qwen-granite-film-block-bypass-train-run/v1",
        "pid": 123,
        "started_unix": 1.0,
        "config_sha256": "a" * 64,
        "worker_id": "gh200",
        **film.FLAGS,
    }
    metadata["RUN.json"] = encode(run)
    metadata["admission.json"] = encode(
        {
            "schema": "qwen-granite-film-block-bypass-train-admission/v1",
            "gpu": {
                "uuid": config["cuda"]["gpu_uuid"],
                "free_bytes": 60 << 30,
                "total_bytes": 96 << 30,
            },
            "host_memory": {
                "available_bytes": 80 << 30,
                "process_rss_bytes": 1 << 30,
            },
            "processes": [],
            "own_bytes": 0,
            "free_disk_bytes": 40 << 30,
            "unix": 1.5,
            **film.FLAGS,
        }
    )
    metadata["runtime-controls.json"] = encode(
        {
            "schema": "qwen-granite-film-block-bypass-train-runtime-controls/v1",
            "seed": film.SEED,
            "cuda_visible_devices": config["cuda"]["gpu_uuid"],
            "cublas_workspace_config": ":4096:8",
            "deterministic_algorithms": True,
            "matmul_allow_tf32": False,
            "cudnn_allow_tf32": False,
            **film.FLAGS,
        }
    )
    stages = (
        ["target-model-loaded"]
        + [f"native-{index}" for index in range(1, 33)]
        + ["native-frozen", "endpoint-loaded"]
        + [f"{film.CONDITIONS[0]}-{index:02d}" for index in range(1, 33)]
        + [f"{film.CONDITIONS[0]}-complete"]
        + [f"{film.CONDITIONS[1]}-{index:02d}" for index in range(1, 33)]
        + [f"{film.CONDITIONS[1]}-complete", "completed"]
    )
    resource_rows = [
        {
            "stage": stage,
            "gpu": {
                "uuid": config["cuda"]["gpu_uuid"],
                "free_bytes": 60 << 30,
                "total_bytes": 96 << 30,
            },
            "host_memory": {
                "available_bytes": 80 << 30,
                "process_rss_bytes": 2 << 30,
            },
            "processes": [{"pid": 123, "used_bytes": 2 << 30}],
            "own_bytes": 2 << 30,
            "free_disk_bytes": 40 << 30,
            "unix": float(index + 2),
            "allocated_bytes": 1 << 30,
            "reserved_bytes": 2 << 30,
            "peak_allocated_bytes": 3 << 30,
            "peak_reserved_bytes": 4 << 30,
        }
        for index, stage in enumerate(stages)
    ]
    metadata["resources.jsonl"] = b"".join(encode(row) for row in resource_rows)
    metadata["cleanup.json"] = encode(
        {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True}
    )
    result = {
        "schema": film.RESULT_SCHEMA,
        "config_sha256": "a" * 64,
        "cases": 32,
        "conditions": list(film.CONDITIONS),
        "condition_rows": 64,
        "arm_rows": 320,
        "forwards": film.FORWARDS,
        "resource_rows": film.RESOURCE_ROWS,
        "summary": raw_binding(
            "diagnostic/summary.json", metadata["diagnostic/summary.json"]
        ),
        "measurements": {
            condition: raw_binding(
                f"diagnostic/{condition}-measurements.jsonl",
                metadata[f"diagnostic/{condition}-measurements.jsonl"],
            )
            for condition in film.CONDITIONS
        },
        "adapter_before": raw_binding("diagnostic/adapter-before.json", adapter),
        "adapter_after": raw_binding("diagnostic/adapter-after.json", adapter),
        "adapters_frozen": True,
        "native_references": raw_binding(
            "native/references.json", metadata["native/references.json"]
        ),
        "native_references_frozen": raw_binding(
            "native/NATIVE-REFERENCES-FROZEN.json",
            metadata["native/NATIVE-REFERENCES-FROZEN.json"],
        ),
        "measurement_source_identities": raw_binding(
            "measurement-source-identities.json",
            metadata["measurement-source-identities.json"],
        ),
        "checkpoint_identities": raw_binding(
            "checkpoint-identities.json", metadata["checkpoint-identities.json"]
        ),
        "resources": raw_binding("resources.jsonl", metadata["resources.jsonl"]),
        "model_before": raw_binding("model-before.json", model),
        "model_after": raw_binding("model-after.json", model),
        "cleanup": raw_binding("cleanup.json", metadata["cleanup.json"]),
        "historical_source_files_statted": 32,
        "historical_checkpoint_files_statted": 1,
        "historical_tensor_files_hashed": 0,
        "new_tensor_files_written": 0,
        "training_performed": False,
        "fresh_dev_values_read": False,
        "strict_zero": True,
        **film.FLAGS,
    }
    metadata["result.json"] = encode(result)
    metadata["WORK-COMPLETE.json"] = encode(
        {
            "schema": "qwen-granite-film-block-bypass-train-work-complete/v1",
            "pid": 123,
            "completed_unix": 200.0,
            "config_sha256": "a" * 64,
            "result": raw_binding("result.json", metadata["result.json"]),
            **film.FLAGS,
        }
    )
    assert set(metadata) == set(film.SUCCESS_FILES)
    return metadata


def test_replay_rejects_coherent_summary_tamper_before_acceptance(
    tmp_path: Path,
) -> None:
    config, context = accepted_config(tmp_path)
    metadata = producer_metadata_fixture(config, context)
    summary = json.loads(metadata["diagnostic/summary.json"])
    summary["cases"] = 31
    metadata["diagnostic/summary.json"] = encode(summary)
    with pytest.raises(film.FilmDiagnosticError, match="summary"):
        film.validate_outputs(
            config,
            metadata,
            accepted_context=context,
            comparator=comparison,
        )


def test_full_producer_shaped_replay_and_hostiles(tmp_path: Path) -> None:
    config, context = accepted_config(tmp_path)
    metadata = producer_metadata_fixture(config, context)
    summary = film.validate_outputs(
        config, metadata, accepted_context=context, comparator=comparison
    )
    assert summary["cases"] == 32

    changed = dict(metadata)
    changed["model-after.json"] = encode({"changed": True})
    with pytest.raises(film.FilmDiagnosticError, match="lifecycle"):
        film.validate_outputs(
            config, changed, accepted_context=context, comparator=comparison
        )

    changed = dict(metadata)
    resources = [json.loads(line) for line in changed["resources.jsonl"].splitlines()]
    resources[10]["peak_reserved_bytes"] = config["cuda"]["allocator_limit_bytes"] + 1
    changed["resources.jsonl"] = b"".join(encode(row) for row in resources)
    with pytest.raises(film.FilmDiagnosticError, match="resource"):
        film.validate_outputs(
            config, changed, accepted_context=context, comparator=comparison
        )

    def changed_rows() -> tuple[dict[str, bytes], list[dict[str, Any]]]:
        changed_metadata = dict(metadata)
        name = f"diagnostic/{film.CONDITIONS[0]}-measurements.jsonl"
        values = [json.loads(line) for line in changed_metadata[name].splitlines()]
        return changed_metadata, values

    changed, values = changed_rows()
    values[0]["arms"]["mapped_correct_source"]["evidence"] = {}
    changed[f"diagnostic/{film.CONDITIONS[0]}-measurements.jsonl"] = b"".join(
        encode(row) for row in values
    )
    with pytest.raises(film.FilmDiagnosticError, match="evidence"):
        film.validate_outputs(
            config, changed, accepted_context=context, comparator=comparison
        )

    changed, values = changed_rows()
    values[0]["arms"]["physical_source_zero"]["evidence"]["control_proof"]["shape"][
        1
    ] += 1
    changed[f"diagnostic/{film.CONDITIONS[0]}-measurements.jsonl"] = b"".join(
        encode(row) for row in values
    )
    with pytest.raises(film.FilmDiagnosticError, match="source-zero"):
        film.validate_outputs(
            config, changed, accepted_context=context, comparator=comparison
        )

    changed, values = changed_rows()
    values[0]["arms"]["within_bucket_wrong_source"]["evidence"]["source_case_id"] = (
        values[0]["case_id"]
    )
    changed[f"diagnostic/{film.CONDITIONS[0]}-measurements.jsonl"] = b"".join(
        encode(row) for row in values
    )
    with pytest.raises(film.FilmDiagnosticError, match="wrong-source"):
        film.validate_outputs(
            config, changed, accepted_context=context, comparator=comparison
        )

    changed = dict(metadata)
    native = json.loads(changed["native/references.json"])
    native["records"][0]["trace"][0]["model_artifacts_sha256"] = "0" * 64
    changed["native/references.json"] = encode(native)
    with pytest.raises(film.FilmDiagnosticError, match="native-full"):
        film.validate_outputs(
            config, changed, accepted_context=context, comparator=comparison
        )

    changed = dict(metadata)
    work = json.loads(changed["WORK-COMPLETE.json"])
    work["pid"] = 999
    changed["WORK-COMPLETE.json"] = encode(work)
    with pytest.raises(film.FilmDiagnosticError, match="lifecycle"):
        film.validate_outputs(
            config, changed, accepted_context=context, comparator=comparison
        )
