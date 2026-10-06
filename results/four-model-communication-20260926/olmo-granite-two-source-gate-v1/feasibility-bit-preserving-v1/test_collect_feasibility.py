from __future__ import annotations

import base64
import importlib.util
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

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
    module.validate_resources(rows, config, 7)
    rows[-1]["peak_reserved_bytes"] = 101
    with pytest.raises(ValueError, match="cap"):
        module.validate_resources(rows, config, 7)
    rows = [resource(stage, 7, 68068) for stage in module.RESOURCE_STAGES]
    rows[0]["allocated_bytes"] = -1
    with pytest.raises(ValueError, match="cap"):
        module.validate_resources(rows, config, 7)
    rows = [resource(stage, 7, 68068) for stage in module.RESOURCE_STAGES]
    rows[0]["allocated_bytes"] = 3
    with pytest.raises(ValueError, match="cap"):
        module.validate_resources(rows, config, 7)
    rows = [resource(stage, 7, 68068) for stage in module.RESOURCE_STAGES]
    rows[0]["processes"][1]["extra"] = 0
    with pytest.raises(ValueError, match="cap"):
        module.validate_resources(rows, config, 7)
    rows = [resource(stage, 7, 68068) for stage in module.RESOURCE_STAGES]
    rows[0]["gpu"] = {"uuid": "gpu", "free_bytes": 101, "total_bytes": 100}
    with pytest.raises(ValueError, match="cap"):
        module.validate_resources(rows, config, 7)
    rows = [resource(stage, 7, 68068) for stage in module.RESOURCE_STAGES]
    rows[0]["host_memory"]["extra"] = 0
    with pytest.raises(ValueError, match="cap"):
        module.validate_resources(rows, config, 7)
    rows = [resource(stage, 7, 68068) for stage in module.RESOURCE_STAGES]
    rows[0]["unix"] = float("nan")
    with pytest.raises(ValueError, match="cap"):
        module.validate_resources(rows, config, 7)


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
    assert len(names) == 20
    assert not any(Path(name).suffix == ".pt" for name in names)
    assert len([name for name in names if "/probes/" in name]) == 4
    assert len([name for name in names if "/cleanups/" in name]) == 4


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
        "exact_zero_gate": {
            "sha256": "6854c269bffb1f08de8633734f907903520f0f8d8e7f24c7c0a8bbb39e8a417b"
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
    (tmp_path / "upload-manifest-v1.json").write_text(json.dumps({"files": {}}))
    calls = []
    transported = {name: "{}\n" for name in module.expected_metadata()}
    transported["run.log"] = "progress\rcomplete\n"
    closure = {
        "schema": "olmo-granite-two-source-gate-feasibility-bit-preserving-physical-closure/v1",
        "verdict": "PASS_BIT_PRESERVING_FEASIBILITY_PHYSICAL_CLOSURE",
        "probe_receipts_verified": 4,
        "forward_backward_passes_verified": 8,
        "optimizer_steps_verified": 4,
        "prehash_metadata_validated": True,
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
        "exact_zero_gate": {
            "sha256": "6854c269bffb1f08de8633734f907903520f0f8d8e7f24c7c0a8bbb39e8a417b"
        },
        "source_files_statted": 2,
        "initialized_checkpoint_statted": True,
        "seeded_control_checkpoint_statted": True,
        "historical_tensor_files_rehashed": 0,
        "tensor_files_created": 0,
        "new_tensor_files_rehashed": 0,
        "strict_zero_each_probe": True,
        "original_lock_released": True,
        "protected_pid_preserved": 68068,
        "task_pids_absent": [1, 2],
        "contains_tensors": False,
        "files": {
            name: {
                "bytes": len(text.encode()),
                "sha256": hashlib.sha256(text.encode()).hexdigest(),
            }
            for name, text in transported.items()
        },
        **module.FLAGS,
    }

    class Transport:
        def _remote_python(self, *args, **kwargs):
            calls.append((args, kwargs))
            return SimpleNamespace(
                stdout=json.dumps(
                    {
                        "closure": closure,
                        "files_base64": {
                            name: base64.b64encode(text.encode()).decode()
                            for name, text in transported.items()
                        },
                    }
                )
            )

    remote = Path(
        "/home/ubuntu/model-mesh-20260926/olmo-granite-two-source-gate-v1/feasibility-bit-preserving-v1"
    )
    fake = SimpleNamespace(REMOTE=remote, transport=lambda: Transport())
    monkeypatch.setitem(sys.modules, "operate", fake)
    module.main()
    assert calls[0][0][0] == "h100"
    assert calls[0][0][2][0] == str(remote)
    assert (tmp_path / "feasibility-bit-preserving-physical-closure-v1.json").is_file()
    assert (
        tmp_path / "retrieved-feasibility-bit-preserving-v1/run.log"
    ).read_bytes() == b"progress\rcomplete\n"
