from __future__ import annotations

import base64
import importlib.util
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent


def load(name: str = "feasibility_collector_tested"):
    spec = importlib.util.spec_from_file_location(name, HERE / "collect_feasibility.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_phase(name: str = "feasibility_phase_for_collector"):
    spec = importlib.util.spec_from_file_location(name, HERE / "feasibility_phase.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def stage_upload(module, root: Path, remote: Path) -> dict[str, str]:
    stage = root / "upload-v1"
    stage.mkdir()
    files = {}
    installed = {}
    for name in sorted(module.EXPECTED_INSTALLED):
        raw = f"fixture:{name}\n".encode()
        (stage / name).write_bytes(raw)
        digest = hashlib.sha256(raw).hexdigest()
        files[name] = {
            "path": str(remote / "code-v1" / name),
            "bytes": len(raw),
            "sha256": digest,
        }
        installed[name] = digest
    (root / "upload-manifest-v1.json").write_text(
        json.dumps(
            {
                "schema": "selected-layer-upload/v1",
                "remote_directory": str(remote / "code-v1"),
                "contains_tensors": False,
                "files": files,
            }
        )
    )
    return installed


LINEAGE_SHAS = {
    "retry_amendment": "71b106822fc8b3df27ba9245f18589ff7f50c26a02fba455d49dcf25f8356abf",
    "previous_failure": "2ba6f508270cad3d90978c9e16c33a8a4b54f5fc07ba9bf824117f5583199c85",
    "bit_preservation_amendment": "cc9f00ea1aab9a714ff68928d3232b3cadef5b4c4510ea2771140427b8cd7380",
    "bit_preservation_approval": "3c3f7b05d74ce86ba923c8d6b79d396c059317714da5d12515db5d64c851dd7f",
    "bit_preservation_diagnostic_result": "789970ea37eb4f8d4b9bd73636d41be6f40e01e73d829706b6cd722bf5c7e6dc",
    "bit_preservation_diagnostic_physical_closure": "9bdf2e3f30c7e78ba8fe2cbbbf1faa4a8346cbe8b25ed49eee6556829c8b2b20",
    "bit_preservation_diagnostic_acceptance": "f95476ce2fa8674753fa144385377c00e62b7699dea6aef92c2c1e6da4fc02bc",
    "exact_zero_gate": "7322d6018f5facea94661a66e1637123956d659f9114581e121548d094b7be65",
    "original_exact_zero_gate": "6854c269bffb1f08de8633734f907903520f0f8d8e7f24c7c0a8bbb39e8a417b",
    "memory_amendment": "8246ed6e775a377445657842986265862405037f45e212ed88f019c678b2eff7",
    "memory_approval": "29443712e3527650aa1810b340c7e0b0787c2aff1385541fcf4592d030a1d180",
    "memory_failure": "005c4ca9e66ec2548388da04935e78722d09a93c9f57ecc2f6d79285a292934c",
    "allocator_amendment": "e55e3d833266451d52fb68690a2b9f7b454cf6a7ef22889d7bb04198a82d1c8d",
    "allocator_approval": "7a3a8586ebac906d5bdf8f8b2d3ecd2cde04a9c421ec1e567287b3e5a6a93a2b",
    "allocator_failure": "87ff44f6afc9e1d112999ee0334195d7aa51c6725def921f2d521abc0df1e01e",
    "allocator_raw_failure": "b40c771bf0d552d6beb631091ccd1de42efffadffc12daddb1e3f78da68e5805",
}


def binding(path: Path, raw: bytes, digest: str | None = None) -> dict:
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": digest or hashlib.sha256(raw).hexdigest(),
    }


def stat_identity(path: str, inode: int) -> dict:
    return {"path": path, "bytes": 1, "device": 2, "inode": inode, "mtime_ns": 4}


def transport_fixture(module, remote: Path, installed: dict[str, str]):
    transported = {name: b"{}\n" for name in module.expected_metadata()}
    transported["run.log"] = b"progress\rcomplete\n"
    files = {
        name: binding(remote / "attempt-v1" / name, raw)
        for name, raw in transported.items()
    }
    closure = {
        "schema": "olmo-granite-two-source-gate-feasibility-allocator42-physical-closure/v1",
        "verdict": "PASS_ALLOCATOR42_FEASIBILITY_PHYSICAL_CLOSURE",
        "unix": 6.0,
        "config": binding(remote / "code-v1/protocol-h100-v1.json", b"config"),
        "result": files["run-v1/result.json"],
        "work": files["run-v1/WORK-COMPLETE.json"],
        "exit": files["exit.json"],
        **{
            key: binding(remote / "code-v1" / module.LINEAGE_FILES[key], b"x", digest)
            for key, digest in LINEAGE_SHAS.items()
        },
        "installed": installed,
        "prehash_metadata_validated": True,
        "probe_receipts_verified": 4,
        "pre_cap_observations_verified": 4,
        "forward_backward_passes_verified": 8,
        "optimizer_steps_verified": 4,
        "source_files_statted": 2,
        "source_stat_identities": [
            stat_identity("/source-one.pt", 3),
            stat_identity("/source-two.pt", 4),
        ],
        "initialized_checkpoint_statted": True,
        "initialized_checkpoint_stat": stat_identity("/init.pt", 5),
        "seeded_control_checkpoint_statted": True,
        "seeded_control_checkpoint_stat": stat_identity("/seed.pt", 6),
        "historical_tensor_files_rehashed": 0,
        "tensor_files_created": 0,
        "new_tensor_files_rehashed": 0,
        "task_pids_absent": [7, 8],
        "original_lock_released": True,
        "protected_pid_preserved": 68068,
        "strict_zero_each_probe": True,
        "contains_tensors": False,
        "files": files,
        **module.FLAGS,
    }
    response = json.dumps(
        {
            "closure": closure,
            "files_base64": {
                name: base64.b64encode(raw).decode()
                for name, raw in transported.items()
            },
        }
    )
    return transported, closure, response


def expected(probe: int) -> dict:
    source = probe < 3
    return {
        "probe": probe,
        "arm": (
            "contemporaneous_primary_pure_kl"
            if probe % 2
            else "two_source_scalar_gate_pure_kl"
        ),
        "extreme": "maximum_source" if source else "maximum_target",
        "case_id": "source-case" if source else "target-case",
        "training_step": 1692 if source else 30,
        "olmo2_prefix_tokens": 639 if source else 579,
        "granite_prefix_tokens": 708 if source else 720,
    }


def probe(probe_number: int, module) -> dict:
    row = expected(probe_number)
    treatment = probe_number % 2 == 0

    def stat(path: str) -> dict:
        return {"path": path, "bytes": 1, "device": 2, "inode": 3, "mtime_ns": 4}

    optimizer_rows = [
        {
            "name": "adapter.weight",
            "shape": [2, 2],
            "step": 1.0,
            "exp_avg_present": True,
            "exp_avg_sq_present": True,
            "exp_avg_finite": True,
            "exp_avg_sq_finite": True,
            "exp_avg_sq_nonnegative": True,
            "exp_avg_dtype": "torch.float32",
            "exp_avg_sq_dtype": "torch.float32",
            "exp_avg_device": "cuda:0",
            "exp_avg_sq_device": "cuda:0",
            "exp_avg_data_ptr": 1,
            "exp_avg_sq_data_ptr": 2,
            "exp_avg_version": 1,
            "exp_avg_sq_version": 1,
        }
    ]
    if treatment:
        optimizer_rows.append(
            {
                **optimizer_rows[0],
                "name": "alpha",
                "shape": [40],
                "exp_avg_data_ptr": 3,
                "exp_avg_sq_data_ptr": 4,
            }
        )
    return {
        "schema": "olmo-granite-two-source-gate-feasibility-probe/v1",
        "probe": probe_number,
        "arm": row["arm"],
        "extreme": row["extreme"],
        "training_step": row["training_step"],
        "case_id": row["case_id"],
        "olmo2_prefix_tokens": row["olmo2_prefix_tokens"],
        "granite_prefix_tokens": row["granite_prefix_tokens"],
        "source_stat": stat("/source.pt" if probe_number < 3 else "/target.pt"),
        "initialized_checkpoint_stat": stat("/init.pt"),
        "seeded_control_checkpoint_stat": stat("/seed.pt"),
        "secondary_mapping_sha256": "s" * 64,
        "first_pass": {
            "schema": "olmo-granite-two-source-gate-feasibility-first-pass/v1",
            "identity_digests": {
                name: name[0] * 64
                for name in (
                    "feature",
                    "normalized_feature",
                    "encoded_latent",
                    "aligned_latent",
                    "decoded_content",
                    "mapped_cache",
                    "logits",
                    "kl",
                    "nll",
                )
            },
            "normal_gradient_digests": {"adapter.weight": "g" * 64},
            "normal_gradient_norm": 1.0,
            "alpha_gradient": (
                {"present": True, "finite": True, "norm": 0.5}
                if treatment
                else {"present": False, "finite": True, "norm": 0.0}
            ),
            "loss": 1.0,
            "nll": 2.0,
            "teacher_trace": [{}],
            "teacher_proof": {},
            "mapped_trace": [{}],
            "mapped_proof": {},
            "identity_matches_control": True,
            "normal_gradients_match_control": True,
            "pre_clip_grad_norm": 2.0,
            "clip_norm": 1.0,
            "clip_applied": True,
            "forward_backward_passes": 1,
            "optimizer_steps": 1,
            "peak_before_step": {
                "allocated_bytes": 10,
                "reserved_bytes": 20,
                "peak_allocated_bytes": 30,
                "peak_reserved_bytes": 40,
            },
        },
        "moments_resident_pass": {
            "schema": "olmo-granite-two-source-gate-feasibility-moments-resident-pass/v1",
            "loss": 1.0,
            "nll": 2.0,
            "finite_gradients": True,
            "parameter_versions_unchanged": True,
            "optimizer_state_unchanged": True,
            "adamw_step": 1,
            "forward_backward_passes": 1,
            "optimizer_steps": 0,
            "peak_with_moments": {
                "allocated_bytes": 10,
                "reserved_bytes": 20,
                "peak_allocated_bytes": 30,
                "peak_reserved_bytes": 40,
            },
        },
        "optimizer_state": {
            "schema": "olmo-granite-two-source-gate-feasibility-optimizer-state/v1",
            "parameters": len(optimizer_rows),
            "expected_step": 1,
            "rows": optimizer_rows,
            "fully_initialized": True,
            **module.FLAGS,
        },
        "source_only": True,
        "recipient_frozen": True,
        "source_frozen": True,
        **module.FLAGS,
    }


def test_four_probe_contract_and_second_pass_no_step():
    module = load()
    rows = [probe(number, module) for number in range(1, 5)]
    frozen = [expected(number) for number in range(1, 5)]
    phase = load_phase()
    for row, declared in zip(rows, frozen, strict=True):
        phase.validate_probe_receipt(row, declared)
    module.validate_probe_sequence(rows, frozen)
    changed = probe(2, module)
    changed["moments_resident_pass"]["optimizer_steps"] = 1
    with pytest.raises(ValueError, match="moments-resident"):
        module.validate_probe(changed, expected(2))
    changed = probe(2, module)
    changed["moments_resident_pass"]["peak_with_moments"]["reserved_bytes"] = 50
    changed["moments_resident_pass"]["peak_with_moments"]["peak_reserved_bytes"] = 40
    with pytest.raises(ValueError, match="moments-resident"):
        module.validate_probe(changed, expected(2))

    rows[1]["first_pass"]["identity_digests"]["feature"] = "z" * 64
    with pytest.raises(ValueError, match="alpha-zero"):
        module.validate_probe_sequence(rows, frozen)


def test_treatment_requires_finite_positive_alpha_gradient():
    module = load("feasibility_collector_alpha")
    changed = probe(2, module)
    changed["first_pass"]["alpha_gradient"]["norm"] = 0.0
    with pytest.raises(ValueError, match="alpha"):
        module.validate_probe(changed, expected(2))
    changed = probe(1, module)
    changed["first_pass"]["alpha_gradient"] = {
        "present": True,
        "finite": True,
        "norm": 1.0,
    }
    with pytest.raises(ValueError, match="control"):
        module.validate_probe(changed, expected(1))


def test_full_optimizer_roster_step_one():
    module = load("feasibility_collector_optimizer")
    state = probe(1, module)["optimizer_state"]
    module.validate_optimizer_state(state)
    state["rows"][0]["step"] = 2.0
    with pytest.raises(ValueError, match="AdamW"):
        module.validate_optimizer_state(state)
    state = probe(2, module)["optimizer_state"]
    state["rows"][1]["exp_avg_data_ptr"] = state["rows"][0]["exp_avg_sq_data_ptr"]
    with pytest.raises(ValueError, match="aliases"):
        module.validate_optimizer_state(state)
    state = probe(1, module)["optimizer_state"]
    state["moment_hashes"] = []
    with pytest.raises(ValueError, match="inventory"):
        module.validate_optimizer_state(state)
    state = probe(1, module)["optimizer_state"]
    state["rows"][0]["shape"] = [2, 0]
    with pytest.raises(ValueError, match="AdamW"):
        module.validate_optimizer_state(state)


def test_strict_zero_after_every_probe():
    module = load("feasibility_collector_cleanup")
    value: dict = {}
    for number in range(1, 5):
        value = {
            "allocated_bytes": 0,
            "reserved_bytes": 0,
            "strict_zero": True,
        }
        module.validate_cleanup(value, number)
    value["allocated_bytes"] = 1
    with pytest.raises(ValueError, match="strict-zero"):
        module.validate_cleanup(value, 4)


def test_execution_proof_separates_flat_and_batched_target_digests():
    module = load("feasibility_collector_tokens")
    row = probe(1, module)
    target_ids = list(range(1, 65))
    suffix_inputs = list(range(64))
    flat = module.canonical(target_ids)
    prefix = 708
    prefix_ids = list(range(1000, 1000 + prefix))
    for trace_key, proof_key, cached, purpose in (
        (
            "teacher_trace",
            "teacher_proof",
            False,
            "two_source_gate_feasibility_teacher",
        ),
        (
            "mapped_trace",
            "mapped_proof",
            True,
            "two_source_gate_feasibility_mapped",
        ),
    ):
        consumed = suffix_inputs if cached else prefix_ids + suffix_inputs
        input_sha = module.canonical([consumed])
        row["first_pass"][trace_key] = [
            {
                "model_id": module.TARGET_MODEL_ID,
                "model_artifacts_sha256": module.TARGET_ARTIFACT,
                "process_id": 7,
                "purpose": purpose,
                "input_tokens": 64 if cached else prefix + 64,
                "input_ids_sha256": input_sha,
                "cache_present": cached,
                "cache_seq_length": prefix if cached else 0,
                "prefix_tokens_forwarded": 0 if cached else prefix,
                "generated_native_prefix": not cached,
                "used_native_prefix": not cached,
            }
        ]
        row["first_pass"][proof_key] = {
            "target_ids": target_ids,
            "target_ids_sha256": module.canonical([target_ids]),
            "input_ids_sha256": input_sha,
            "input_tokens": 64 if cached else prefix + 64,
            "consumed_input_ids": consumed,
            "scored_tokens": 64,
            "execution_kind": "cached_suffix" if cached else "native_full",
            "prefix_tokens": prefix,
            "cache_tokens_consumed": prefix if cached else 0,
        }
    target = {
        "prefix_ids": {"count": prefix, "sha256": module.canonical(prefix_ids)},
        "continuation_ids": {
            "sha256": module.canonical(suffix_inputs + [target_ids[-1]])
        },
        "target_ids": {"sha256": flat},
    }
    module.validate_execution_proofs(row, target, 7)
    row["first_pass"]["mapped_proof"]["target_ids_sha256"] = flat
    with pytest.raises(ValueError, match="token proof"):
        module.validate_execution_proofs(row, target, 7)


def execution_row(module):
    row = probe(1, module)
    target_ids = list(range(1, 65))
    suffix_inputs = list(range(64))
    prefix = 708
    prefix_ids = list(range(1000, 1000 + prefix))
    for trace_key, proof_key, cached, purpose in (
        (
            "teacher_trace",
            "teacher_proof",
            False,
            "two_source_gate_feasibility_teacher",
        ),
        ("mapped_trace", "mapped_proof", True, "two_source_gate_feasibility_mapped"),
    ):
        consumed = suffix_inputs if cached else prefix_ids + suffix_inputs
        input_sha = module.canonical([consumed])
        row["first_pass"][trace_key] = [
            {
                "model_id": module.TARGET_MODEL_ID,
                "purpose": purpose,
                "process_id": 7,
                "input_tokens": 64 if cached else prefix + 64,
                "input_ids_sha256": input_sha,
                "cache_present": cached,
                "cache_seq_length": prefix if cached else 0,
                "prefix_tokens_forwarded": 0 if cached else prefix,
                "generated_native_prefix": not cached,
                "used_native_prefix": not cached,
                "model_artifacts_sha256": module.TARGET_ARTIFACT,
            }
        ]
        row["first_pass"][proof_key] = {
            "target_ids": target_ids,
            "target_ids_sha256": module.canonical([target_ids]),
            "input_ids_sha256": input_sha,
            "input_tokens": 64 if cached else prefix + 64,
            "consumed_input_ids": consumed,
            "scored_tokens": 64,
            "execution_kind": "cached_suffix" if cached else "native_full",
            "prefix_tokens": prefix,
            "cache_tokens_consumed": prefix if cached else 0,
        }
    return row, {
        "prefix_ids": {"count": prefix, "sha256": module.canonical(prefix_ids)},
        "continuation_ids": {
            "sha256": module.canonical(suffix_inputs + [target_ids[-1]])
        },
        "target_ids": {"sha256": module.canonical(target_ids)},
    }


def test_execution_proof_binds_native_prefix_and_target_identity():
    module = load("feasibility_collector_trace_identity")
    row, target = execution_row(module)
    module.validate_execution_proofs(row, target, 7)
    row["first_pass"]["teacher_proof"]["prefix_tokens"] -= 1
    with pytest.raises(ValueError, match="native-full"):
        module.validate_execution_proofs(row, target, 7)
    row, target = execution_row(module)
    row["first_pass"]["mapped_trace"][0]["model_artifacts_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="token proof"):
        module.validate_execution_proofs(row, target, 7)
    row, target = execution_row(module)
    row["first_pass"]["mapped_proof"]["input_ids_sha256"] = "f" * 64
    row["first_pass"]["mapped_trace"][0]["input_ids_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="token proof"):
        module.validate_execution_proofs(row, target, 7)
    row, target = execution_row(module)
    consumed = row["first_pass"]["mapped_proof"]["consumed_input_ids"]
    consumed[0] += 1
    digest = module.canonical([consumed])
    row["first_pass"]["mapped_proof"]["input_ids_sha256"] = digest
    row["first_pass"]["mapped_trace"][0]["input_ids_sha256"] = digest
    with pytest.raises(ValueError, match="token proof"):
        module.validate_execution_proofs(row, target, 7)


def test_source_stats_bind_each_case_not_membership_only():
    module = load("feasibility_collector_source_stats")
    rows = [probe(number, module) for number in range(1, 5)]
    frozen = [expected(number) for number in range(1, 5)]
    records = {
        "source-case": {"file": {"path": "/source.pt"}},
        "target-case": {"file": {"path": "/target.pt"}},
    }
    stats = {
        "/source.pt": rows[0]["source_stat"],
        "/target.pt": rows[2]["source_stat"],
    }
    module.validate_source_stat_bindings(rows, frozen, records, stats)
    rows[0]["source_stat"], rows[2]["source_stat"] = (
        rows[2]["source_stat"],
        rows[0]["source_stat"],
    )
    with pytest.raises(ValueError, match="source stat binding"):
        module.validate_source_stat_bindings(rows, frozen, records, stats)


def test_secondary_mapping_digest_is_config_derived():
    module = load("feasibility_collector_secondary_mapping")
    rows = [probe(number, module) for number in range(1, 5)]
    mapping = list(range(40))
    digest = module.canonical(mapping)
    for row in rows:
        row["secondary_mapping_sha256"] = digest
    module.validate_secondary_mapping(rows, mapping)
    rows[-1]["secondary_mapping_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="secondary mapping"):
        module.validate_secondary_mapping(rows, mapping)


def resource(stage: str, pid: int, protected: int) -> dict:
    return {
        "stage": stage,
        "gpu": {"uuid": "gpu", "free_bytes": 80, "total_bytes": 100},
        "host_memory": {"available_bytes": 1000, "process_rss_bytes": 1},
        "processes": [
            {"pid": protected, "used_bytes": 1},
            {"pid": pid, "used_bytes": 2},
        ],
        "own_bytes": 2,
        "free_disk_bytes": 1000,
        "unix": 1.0,
        "allocated_bytes": 1,
        "reserved_bytes": 1,
        "peak_allocated_bytes": 2,
        "peak_reserved_bytes": 2,
    }


def validate_resource_fixture(
    module: Any,
    rows: list[dict],
    config: dict,
    *,
    admission_total: int = 100,
    started: float = 1.0,
    completed: float = 1.0,
) -> None:
    admission = {
        "gpu": {"uuid": "gpu", "free_bytes": 80, "total_bytes": admission_total}
    }
    module.validate_resources(rows, config, 7, admission, started, completed)


def test_resources_exact_16_stages_and_owner_caps():
    module = load("feasibility_collector_resources")
    config = {
        "cuda": {
            "protected_pid": 68068,
            "gpu_uuid": "gpu",
            "minimum_host_available_bytes": 10,
            "process_rss_ceiling_bytes": 100,
            "disk_reserve_bytes": 10,
            "process_ceiling_bytes": 100,
            "allocator_limit_bytes": 100,
        }
    }
    rows = [resource(stage, 7, 68068) for stage in module.RESOURCE_STAGES]
    validate_resource_fixture(module, rows, config)
    rows[-1]["peak_reserved_bytes"] = 101
    with pytest.raises(ValueError, match="cap"):
        validate_resource_fixture(module, rows, config)
    rows = [resource(stage, 7, 68068) for stage in module.RESOURCE_STAGES]
    rows[0]["allocated_bytes"] = -1
    with pytest.raises(ValueError, match="cap"):
        validate_resource_fixture(module, rows, config)
    rows = [resource(stage, 7, 68068) for stage in module.RESOURCE_STAGES]
    rows[0]["allocated_bytes"] = 3
    with pytest.raises(ValueError, match="cap"):
        validate_resource_fixture(module, rows, config)
    rows = [resource(stage, 7, 68068) for stage in module.RESOURCE_STAGES]
    rows[0]["processes"][1]["extra"] = 0
    with pytest.raises(ValueError, match="cap"):
        validate_resource_fixture(module, rows, config)
    rows = [resource(stage, 7, 68068) for stage in module.RESOURCE_STAGES]
    rows[0]["gpu"] = {"uuid": "gpu", "free_bytes": 101, "total_bytes": 100}
    with pytest.raises(ValueError, match="cap"):
        validate_resource_fixture(module, rows, config)
    rows = [resource(stage, 7, 68068) for stage in module.RESOURCE_STAGES]
    rows[0]["host_memory"]["extra"] = 0
    with pytest.raises(ValueError, match="cap"):
        validate_resource_fixture(module, rows, config)
    rows = [resource(stage, 7, 68068) for stage in module.RESOURCE_STAGES]
    rows[0]["unix"] = float("nan")
    with pytest.raises(ValueError, match="cap"):
        validate_resource_fixture(module, rows, config)
    rows = [resource(stage, 7, 68068) for stage in module.RESOURCE_STAGES]
    rows[4]["gpu"]["total_bytes"] = 101
    with pytest.raises(ValueError, match="cap"):
        validate_resource_fixture(module, rows, config)
    rows = [resource(stage, 7, 68068) for stage in module.RESOURCE_STAGES]
    for index, row in enumerate(rows):
        row["unix"] = float(index + 2)
    rows[8]["unix"] = rows[7]["unix"] - 0.5
    with pytest.raises(ValueError, match="cap"):
        validate_resource_fixture(module, rows, config, started=1.0, completed=20.0)
    rows = [resource(stage, 7, 68068) for stage in module.RESOURCE_STAGES]
    rows[0]["unix"] = 0.5
    with pytest.raises(ValueError, match="cap"):
        validate_resource_fixture(module, rows, config, started=1.0, completed=20.0)


def test_admission_exact_baseline_and_resource_caps():
    module = load("feasibility_collector_admission")
    config = {
        "cuda": {
            "protected_pid": 68068,
            "gpu_uuid": "gpu",
            "minimum_free_bytes": 50,
            "minimum_host_available_bytes": 10,
            "process_rss_ceiling_bytes": 100,
            "disk_reserve_bytes": 10,
            "process_ceiling_bytes": 100,
        }
    }
    row = {
        "schema": "olmo-granite-two-source-gate-feasibility-admission/v1",
        "gpu": {"uuid": "gpu", "free_bytes": 80, "total_bytes": 100},
        "host_memory": {"available_bytes": 1000, "process_rss_bytes": 1},
        "processes": [{"pid": 68068, "used_bytes": 1}],
        "own_bytes": 0,
        "free_disk_bytes": 1000,
        "unix": 1.0,
        **module.FLAGS,
    }
    module.validate_admission(row, config)
    row["processes"].append({"pid": 7, "used_bytes": 0})
    with pytest.raises(ValueError, match="admission resource"):
        module.validate_admission(row, config)
    row["processes"] = [{"pid": 68068, "used_bytes": 1}]
    row["gpu"]["free_bytes"] = 101
    with pytest.raises(ValueError, match="admission resource"):
        module.validate_admission(row, config)


def test_runtime_controls_exact_contract():
    module = load("feasibility_collector_runtime_controls")
    config = {"cuda": {"gpu_uuid": "gpu", "allocator_limit_bytes": 100}}
    row = {
        "schema": "olmo-granite-two-source-gate-feasibility-runtime-controls/v1",
        "seed": 2026100222,
        "cuda_visible_devices": "gpu",
        "cublas_workspace_config": ":4096:8",
        "deterministic_algorithms": True,
        "matmul_allow_tf32": False,
        "cudnn_allow_tf32": False,
        "allocator_limit_bytes": 100,
        **module.FLAGS,
    }
    module.validate_runtime_controls(row, config)
    row["contradictory_control"] = True
    with pytest.raises(ValueError, match="runtime controls"):
        module.validate_runtime_controls(row, config)


def lifecycle(module):
    flags = dict(module.FLAGS)
    config_sha = "c" * 64
    result_binding = {"path": "/run/result.json", "bytes": 1, "sha256": "r" * 64}
    dispatch = {
        "schema": "olmo-granite-two-source-gate-feasibility-dispatch/v1",
        "monitor_pid": 8,
        "unix": 1.0,
        "config_sha256": config_sha,
        "output": "/run",
        **flags,
    }
    arguments = ["python", "launcher", "--monitor"]
    monitor = {
        **dispatch,
        "schema": "olmo-granite-two-source-gate-feasibility-monitor-launch/v1",
        "arguments": arguments,
    }
    launch = {
        "pid": 7,
        "monitor_pid": 8,
        "started_unix": 2.0,
        "timeout_seconds": 900,
        "config_sha256": config_sha,
        "cublas_workspace_config": ":4096:8",
        **flags,
    }
    end = {
        **launch,
        "finished_unix": 5.0,
        "returncode": 0,
        "timed_out": False,
        "signals_received": [],
        "signals_sent": [],
        "child_reaped": True,
    }
    run = {
        "schema": "olmo-granite-two-source-gate-feasibility-run/v1",
        "pid": 7,
        "started_unix": 3.0,
        "config_sha256": config_sha,
        "worker_id": "h100",
        **flags,
    }
    work = {
        "schema": "olmo-granite-two-source-gate-feasibility-work-complete/v1",
        "pid": 7,
        "completed_unix": 4.0,
        "config_sha256": config_sha,
        "result": result_binding,
        **flags,
    }
    return (
        dispatch,
        monitor,
        launch,
        end,
        run,
        work,
        config_sha,
        arguments,
        result_binding,
    )


def test_lifecycle_exact_crosslinks_and_chronology():
    module = load("feasibility_collector_lifecycle")
    values = lifecycle(module)
    module.validate_lifecycle(
        *values[:6],
        config_sha256=values[6],
        output="/run",
        monitor_arguments=values[7],
        result_binding=values[8],
    )
    values[3]["timed_out"] = True
    with pytest.raises(ValueError, match="lifecycle crosslink"):
        module.validate_lifecycle(
            *values[:6],
            config_sha256=values[6],
            output="/run",
            monitor_arguments=values[7],
            result_binding=values[8],
        )
    values = lifecycle(module)
    values[1]["unix"] = 1.5
    with pytest.raises(ValueError, match="lifecycle crosslink"):
        module.validate_lifecycle(
            *values[:6],
            config_sha256=values[6],
            output="/run",
            monitor_arguments=values[7],
            result_binding=values[8],
        )
    values = lifecycle(module)
    values[0]["unix"] = values[1]["unix"] = 2.5
    with pytest.raises(ValueError, match="lifecycle crosslink"):
        module.validate_lifecycle(
            *values[:6],
            config_sha256=values[6],
            output="/run",
            monitor_arguments=values[7],
            result_binding=values[8],
        )
    values = lifecycle(module)
    values[5]["completed_unix"] = 6.0
    with pytest.raises(ValueError, match="lifecycle crosslink"):
        module.validate_lifecycle(
            *values[:6],
            config_sha256=values[6],
            output="/run",
            monitor_arguments=values[7],
            result_binding=values[8],
        )


def test_metadata_inventory_has_no_tensor_paths():
    module = load("feasibility_collector_inventory")
    compile(module.REMOTE_CHECK, "<feasibility-remote-check>", "exec")
    names = module.expected_metadata()
    assert len(names) == 24
    assert not any(Path(name).suffix == ".pt" for name in names)
    assert len([name for name in names if "/probes/" in name]) == 4
    assert len([name for name in names if "/cleanups/" in name]) == 4
    assert len(module.EXPECTED_INSTALLED) == 32
    assert "set(installed)!=EXPECTED_INSTALLED" in module.REMOTE_CHECK
    assert "set(actual)!=EXPECTED_INSTALLED" in module.REMOTE_CHECK


@pytest.mark.parametrize(
    "mutation", ["missing", "extra", "hash", "symlink", "stage_extra"]
)
def test_upload_manifest_requires_exact_28_local_stage_members(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str
) -> None:
    module = load(f"feasibility_manifest_{mutation}")
    monkeypatch.setattr(module, "ROOT", tmp_path)
    remote = Path("/remote/feasibility-allocator42-v1")
    installed = stage_upload(module, tmp_path, remote)
    assert module.validate_upload_manifest(remote) == installed
    manifest_path = tmp_path / "upload-manifest-v1.json"
    manifest = json.loads(manifest_path.read_text())
    name = sorted(module.EXPECTED_INSTALLED)[0]
    if mutation == "missing":
        del manifest["files"][name]
        manifest_path.write_text(json.dumps(manifest))
    elif mutation == "extra":
        manifest["files"]["extra.py"] = dict(manifest["files"][name])
        manifest_path.write_text(json.dumps(manifest))
    elif mutation == "hash":
        manifest["files"][name]["sha256"] = "0" * 64
        manifest_path.write_text(json.dumps(manifest))
    elif mutation == "symlink":
        target = tmp_path / "upload-v1" / name
        target.unlink()
        target.symlink_to(tmp_path / "upload-v1" / sorted(module.EXPECTED_INSTALLED)[1])
    else:
        (tmp_path / "upload-v1/extra.py").write_text("extra")
    with pytest.raises(ValueError):
        module.validate_upload_manifest(remote)


def test_publication_is_staged_and_owned_rollback_preserves_competitor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = load("feasibility_publication_contract")
    destination = tmp_path / "retrieved"
    decoded = {"a.json": b"a", "run-v1/b.json": b"b"}

    real_open = Path.open
    writes = 0

    def fail_second_write(path: Path, *args, **kwargs):
        nonlocal writes
        if ".feasibility-metadata-" in str(path) and "x" in str(args[0]):
            writes += 1
            if writes == 2:
                raise OSError("injected mid-write failure")
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", fail_second_write)
    with pytest.raises(OSError, match="mid-write"):
        module.publish_metadata_tree(destination, decoded)
    assert not destination.exists()
    assert not list(tmp_path.glob(".feasibility-metadata-*"))
    monkeypatch.setattr(Path, "open", real_open)

    real_rename = module._rename_noreplace

    def competing_rename(source: Path, target: Path) -> None:
        target.mkdir()
        (target / "foreign.json").write_text("foreign")
        raise FileExistsError("competing destination")

    monkeypatch.setattr(module, "_rename_noreplace", competing_rename)
    with pytest.raises(FileExistsError, match="competing"):
        module.publish_metadata_tree(destination, decoded)
    assert (destination / "foreign.json").read_text() == "foreign"
    monkeypatch.setattr(module, "_rename_noreplace", real_rename)


def test_receipt_failure_removes_only_owned_published_tree(
    tmp_path: Path,
) -> None:
    module = load("feasibility_receipt_rollback")
    destination = tmp_path / "retrieved"
    identity = module.publish_metadata_tree(destination, {"a.json": b"a"})
    with pytest.raises(OSError, match="receipt"):
        try:
            raise OSError("receipt failure")
        except BaseException:
            module.remove_owned_tree(destination, identity)
            raise
    assert not destination.exists()
    competitor = tmp_path / "competitor"
    competitor.mkdir()
    with pytest.raises(RuntimeError, match="unowned"):
        module.remove_owned_tree(competitor, identity)
    assert competitor.exists()


@pytest.mark.parametrize("failure_point", ["mid_write", "receipt", "installed"])
def test_local_publication_failure_preserves_error_and_retry_reruns_remote(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure_point: str
) -> None:
    module = load(f"feasibility_local_retry_{failure_point}")
    monkeypatch.setattr(module, "ROOT", tmp_path)
    remote = Path("/remote/feasibility-allocator42-v1")
    installed = stage_upload(module, tmp_path, remote)
    transported, closure, _response = transport_fixture(module, remote, installed)
    calls = 0

    class Transport:
        def _remote_python(self, *_args, **_kwargs):
            nonlocal calls
            calls += 1
            return SimpleNamespace(
                stdout=json.dumps(
                    {
                        "closure": closure,
                        "files_base64": {
                            name: base64.b64encode(raw).decode()
                            for name, raw in transported.items()
                        },
                    }
                )
            )

    monkeypatch.setitem(
        sys.modules,
        "operate",
        SimpleNamespace(REMOTE=remote, transport=lambda: Transport()),
    )
    restore = None
    if failure_point == "installed":
        closure["installed"] = {**installed, "extra.py": "0" * 64}

        def restore_installed() -> None:
            closure["installed"] = installed

        restore = restore_installed
    elif failure_point == "mid_write":
        real_open = Path.open
        writes = 0

        def fail_write(path: Path, *args, **kwargs):
            nonlocal writes
            if ".feasibility-metadata-" in str(path) and args and "x" in str(args[0]):
                writes += 1
                if writes == 2:
                    raise OSError("mid-write")
            return real_open(path, *args, **kwargs)

        monkeypatch.setattr(Path, "open", fail_write)

        def restore_path_open() -> None:
            monkeypatch.setattr(Path, "open", real_open)

        restore = restore_path_open
    else:
        real_publish = module.publish_exclusive_file

        def fail_receipt(path: Path, raw: bytes) -> None:
            if path.name == "feasibility-allocator42-physical-closure-v1.json":
                raise OSError("receipt")
            real_publish(path, raw)

        monkeypatch.setattr(module, "publish_exclusive_file", fail_receipt)

        def restore_publish() -> None:
            monkeypatch.setattr(module, "publish_exclusive_file", real_publish)

        restore = restore_publish
    expected_error = ValueError if failure_point == "installed" else OSError
    with pytest.raises(expected_error):
        module.main()
    error_path = tmp_path / "feasibility-allocator42-collector-error-v1.json"
    original_error = error_path.read_bytes()
    assert not (tmp_path / "retrieved-feasibility-allocator42-v1").exists()
    assert not (tmp_path / "feasibility-allocator42-physical-closure-v1.json").exists()
    restore()
    module.main()
    assert calls == 2
    assert error_path.read_bytes() == original_error
    assert (tmp_path / "retrieved-feasibility-allocator42-v1").is_dir()
    assert (tmp_path / "feasibility-allocator42-physical-closure-v1.json").is_file()


def test_retry_closure_binds_exact_amendment_and_preserved_failure():
    module = load("feasibility_collector_retry_lineage")
    closure = {
        "retry_amendment": {
            "sha256": "71b106822fc8b3df27ba9245f18589ff7f50c26a02fba455d49dcf25f8356abf"
        },
        "previous_failure": {
            "sha256": "2ba6f508270cad3d90978c9e16c33a8a4b54f5fc07ba9bf824117f5583199c85"
        },
        "bit_preservation_amendment": {
            "sha256": "cc9f00ea1aab9a714ff68928d3232b3cadef5b4c4510ea2771140427b8cd7380"
        },
        "bit_preservation_approval": {
            "sha256": "3c3f7b05d74ce86ba923c8d6b79d396c059317714da5d12515db5d64c851dd7f"
        },
        "bit_preservation_diagnostic_result": {
            "sha256": "789970ea37eb4f8d4b9bd73636d41be6f40e01e73d829706b6cd722bf5c7e6dc"
        },
        "bit_preservation_diagnostic_physical_closure": {
            "sha256": "9bdf2e3f30c7e78ba8fe2cbbbf1faa4a8346cbe8b25ed49eee6556829c8b2b20"
        },
        "bit_preservation_diagnostic_acceptance": {
            "sha256": "f95476ce2fa8674753fa144385377c00e62b7699dea6aef92c2c1e6da4fc02bc"
        },
        "original_exact_zero_gate": {
            "sha256": "6854c269bffb1f08de8633734f907903520f0f8d8e7f24c7c0a8bbb39e8a417b"
        },
        "memory_amendment": {
            "sha256": "8246ed6e775a377445657842986265862405037f45e212ed88f019c678b2eff7"
        },
        "memory_approval": {
            "sha256": "29443712e3527650aa1810b340c7e0b0787c2aff1385541fcf4592d030a1d180"
        },
        "memory_failure": {
            "sha256": "005c4ca9e66ec2548388da04935e78722d09a93c9f57ecc2f6d79285a292934c"
        },
        "exact_zero_gate": {
            "sha256": "7322d6018f5facea94661a66e1637123956d659f9114581e121548d094b7be65"
        },
        "allocator_amendment": {
            "sha256": "e55e3d833266451d52fb68690a2b9f7b454cf6a7ef22889d7bb04198a82d1c8d"
        },
        "allocator_approval": {
            "sha256": "7a3a8586ebac906d5bdf8f8b2d3ecd2cde04a9c421ec1e567287b3e5a6a93a2b"
        },
        "allocator_failure": {
            "sha256": "87ff44f6afc9e1d112999ee0334195d7aa51c6725def921f2d521abc0df1e01e"
        },
        "allocator_raw_failure": {
            "sha256": "b40c771bf0d552d6beb631091ccd1de42efffadffc12daddb1e3f78da68e5805"
        },
    }
    module.validate_retry_bindings(closure)
    for key in closure:
        hostile = json.loads(json.dumps(closure))
        hostile[key]["sha256"] = "0" * 64
        with pytest.raises(ValueError, match="closure lineage"):
            module.validate_retry_bindings(hostile)


def test_main_uses_h100_and_new_phase_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    module = load("feasibility_collector_main")
    monkeypatch.setattr(module, "ROOT", tmp_path)
    calls = []
    remote = Path(
        "/home/ubuntu/model-mesh-20260926/olmo-granite-two-source-gate-v1/feasibility-allocator42-v1"
    )
    installed = stage_upload(module, tmp_path, remote)
    transported, closure, response = transport_fixture(module, remote, installed)

    class Transport:
        def _remote_python(self, *args, **kwargs):
            calls.append((args, kwargs))
            return SimpleNamespace(stdout=response)

    fake = SimpleNamespace(REMOTE=remote, transport=lambda: Transport())
    monkeypatch.setitem(sys.modules, "operate", fake)
    module.main()
    assert calls[0][0][0] == "h100"
    assert calls[0][0][2][0] == str(remote)
    assert (tmp_path / "feasibility-allocator42-physical-closure-v1.json").is_file()
    assert (
        tmp_path / "retrieved-feasibility-allocator42-v1/run.log"
    ).read_bytes() == b"progress\rcomplete\n"


@pytest.mark.parametrize(
    ("mutation", "value"),
    [
        ("extra_key", True),
        ("result_path", "/wrong/result.json"),
        ("source_stat", {"path": "/source-one.pt", "bytes": 1}),
        ("duplicate_pid", [7, 7]),
        ("file_path", "/wrong/RUN.json"),
    ],
)
def test_decoder_rejects_exact_closure_path_and_stat_mutations(
    tmp_path: Path, mutation: str, value
) -> None:
    module = load(f"feasibility_decoder_{mutation}")
    remote = Path("/remote/feasibility-allocator42-v1")
    installed = {name: "a" * 64 for name in module.EXPECTED_INSTALLED}
    transported, closure, _response = transport_fixture(module, remote, installed)
    if mutation == "extra_key":
        closure["extra"] = value
    elif mutation == "result_path":
        closure["result"]["path"] = value
    elif mutation == "source_stat":
        closure["source_stat_identities"][0] = value
    elif mutation == "duplicate_pid":
        closure["task_pids_absent"] = value
    else:
        closure["files"]["run-v1/RUN.json"]["path"] = value
    response = json.dumps(
        {
            "closure": closure,
            "files_base64": {
                name: base64.b64encode(raw).decode()
                for name, raw in transported.items()
            },
        }
    )
    with pytest.raises(ValueError, match="physical closure"):
        module.decode_remote_payload(response, installed, remote)


def test_actual_remote_receipt_suffix_roundtrips_through_local_decoder(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    module = load("feasibility_remote_roundtrip")
    remote = tmp_path / "remote"
    attempt = remote / "attempt-v1"
    run = attempt / "run-v1"
    config_path = remote / "code-v1/protocol-h100-v1.json"
    config_path.parent.mkdir(parents=True)
    config_path.write_bytes(b"config")
    metadata = {}
    for name in module.expected_metadata():
        path = attempt / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"{}\n")
        metadata[name] = path
    snapshots = {}

    def snapshot(path: Path) -> bytes:
        snapshots.setdefault(path, path.read_bytes())
        return snapshots[path]

    def bind(path: Path) -> dict:
        raw = snapshot(path)
        return binding(path, raw)

    installed = {name: "a" * 64 for name in module.EXPECTED_INSTALLED}
    bit_bindings = {
        key: binding(remote / "code-v1" / module.LINEAGE_FILES[key], b"x", digest)
        for key, digest in LINEAGE_SHAS.items()
    }
    suffix = module.REMOTE_CHECK[
        module.REMOTE_CHECK.index("bindings={name:bind(path)") :
    ]
    namespace = {
        "base64": base64,
        "attempt": attempt,
        "bind": bind,
        "bit_bindings": bit_bindings,
        "checkpoint_stats": [
            stat_identity("/init.pt", 5),
            stat_identity("/seed.pt", 6),
        ],
        "config": {"cuda": {"protected_pid": 68068}},
        "config_path": config_path,
        "failure_binding": bit_bindings["previous_failure"],
        "installed": installed,
        "json": json,
        "metadata": metadata,
        "pids": {7, 8},
        "retry_binding": bit_bindings["retry_amendment"],
        "run": run,
        "snapshot": snapshot,
        "source_stats": [
            stat_identity("/source-one.pt", 3),
            stat_identity("/source-two.pt", 4),
        ],
        "time": SimpleNamespace(time=lambda: 6.0),
        "FLAGS": module.FLAGS,
    }
    exec(compile(suffix, "<deployed-remote-receipt-suffix>", "exec"), namespace)
    stdout = capsys.readouterr().out
    transported, closure = module.decode_remote_payload(stdout, installed, remote)
    assert set(transported) == module.expected_metadata()
    assert closure["probe_receipts_verified"] == 4
    assert closure["pre_cap_observations_verified"] == 4
    assert closure["forward_backward_passes_verified"] == 8
    assert closure["optimizer_steps_verified"] == 4


def observation_fixture(module):
    probes = [probe(i, module) for i in range(1, 5)]
    resources = [resource(stage, 7, 68068) for stage in module.RESOURCE_STAGES]
    for i, row in enumerate(resources):
        row["unix"] = float(i + 1)
    config = {
        "cuda": {
            "protected_pid": 68068,
            "gpu_uuid": "gpu",
            "allocator_limit_bytes": 100,
            "process_ceiling_bytes": 100,
        }
    }
    observations = []
    for i, row in enumerate(probes, 1):
        observations.append(
            {
                "schema": "olmo-granite-two-source-gate-feasibility-pre-cap-observation/v1",
                "probe": i,
                "arm": row["arm"],
                "extreme": row["extreme"],
                "case_id": row["case_id"],
                "stage": module.RESOURCE_STAGES[i * 4 - 1],
                "peak_with_moments": dict(
                    row["moments_resident_pass"]["peak_with_moments"]
                ),
                "optimizer_state": json.loads(json.dumps(row["optimizer_state"])),
                "parameter_versions_unchanged": True,
                "optimizer_state_unchanged": True,
                "gate_saved_state_contract": "frozen_source_reference_and_two_int64_index_vectors"
                if i % 2 == 0
                else "not_applicable_control",
                "nvidia_smi": {
                    "gpu": dict(resources[i * 4 - 1]["gpu"]),
                    "processes": [dict(v) for v in resources[i * 4 - 1]["processes"]],
                    "own_bytes": 2,
                },
                "observed_unix": float(i * 4) - 0.5,
                **module.FLAGS,
            }
        )
    return observations, probes, resources, config


def test_pre_cap_observations_bind_actual_probe_moments_and_caps():
    module = load("recompute_observations")
    observations, probes, resources, config = observation_fixture(module)
    module.validate_pre_cap_observations(observations, probes, resources, config, 7)
    hostiles = [
        lambda x: x.update(quality_certified=True),
        lambda x: x.update(case_id="wrong-case"),
        lambda x: x.update(probe=True),
        lambda x: x.update(gate_saved_state_contract="saved_dense_delta"),
        lambda x: x.update(observed_unix=float("nan")),
        lambda x: x.update(observed_unix=999.0),
        lambda x: x["peak_with_moments"].update(peak_reserved_bytes=101),
        lambda x: x["optimizer_state"].update(expected_step=2),
        lambda x: x["nvidia_smi"].update(own_bytes=101),
        lambda x: x["nvidia_smi"].update(own_bytes=True),
        lambda x: x["nvidia_smi"]["processes"][1].update(pid=68068),
        lambda x: x["nvidia_smi"]["processes"][1].update(used_bytes=-1),
        lambda x: x["nvidia_smi"]["gpu"].update(free_bytes=101),
        lambda x: x["nvidia_smi"]["gpu"].update(total_bytes=99),
        lambda x: x.update(parameter_versions_unchanged=False),
    ]
    for change in hostiles:
        changed = json.loads(json.dumps(observations))
        change(changed[1])
        with pytest.raises(ValueError):
            module.validate_pre_cap_observations(changed, probes, resources, config, 7)
    # Coherent sample + receipt changes cannot waive the allocator cap.
    changed = json.loads(json.dumps(observations))
    new_probes = json.loads(json.dumps(probes))
    changed[1]["peak_with_moments"]["peak_reserved_bytes"] = 101
    new_probes[1]["moments_resident_pass"]["peak_with_moments"][
        "peak_reserved_bytes"
    ] = 101
    with pytest.raises(ValueError):
        module.validate_pre_cap_observations(changed, new_probes, resources, config, 7)
