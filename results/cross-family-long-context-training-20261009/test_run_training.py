from __future__ import annotations

import fcntl
import hashlib
import json
from pathlib import Path
import sys

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "research"))

from router.research.real_kv_transfer.cross_family_prefill import CacheTranslator  # noqa: E402

import run_training as runner  # noqa: E402
import prepare_campaign as campaign  # noqa: E402


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def test_admission_requires_matching_exclusively_held_campaign_and_all_gpu_locks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    machine = tmp_path / "machine-id"
    machine.write_bytes(b"fixture-a100\n")
    monkeypatch.setattr(runner, "A100_MACHINE_SHA256", hashlib.sha256(machine.read_bytes()).hexdigest())
    campaign_path = tmp_path / "campaign.lock"
    gpu_root = tmp_path / "locks"
    gpu_root.mkdir()
    campaign = campaign_path.open("a+")
    leases = [(gpu_root / f"onetriangle-gpu-{gpu}.lock").open("a+") for gpu in range(8)]
    fcntl.flock(campaign, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for lease in leases:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
    monkeypatch.setenv("LONG_CONTEXT_CAMPAIGN_LOCK_FD", str(campaign.fileno()))
    monkeypatch.setenv(
        "LONG_CONTEXT_GPU_LOCK_FDS_JSON",
        json.dumps({str(gpu): lease.fileno() for gpu, lease in enumerate(leases)}),
    )
    result = runner.verify_admission(
        campaign_lock=campaign_path, gpu_lock_root=gpu_root, machine_id_path=machine
    )
    assert result["cuda_initialized"] is False
    assert set(result["gpu_leases"]) == {str(gpu) for gpu in range(8)}

    monkeypatch.setenv(
        "LONG_CONTEXT_GPU_LOCK_FDS_JSON",
        json.dumps({str(gpu): lease.fileno() for gpu, lease in enumerate(leases[:-1])}),
    )
    with pytest.raises(RuntimeError, match="all eight"):
        runner.verify_admission(
            campaign_lock=campaign_path, gpu_lock_root=gpu_root, machine_id_path=machine
        )
    campaign.close()
    for lease in leases:
        lease.close()


def test_runtime_versions_require_pinned_a100_environment() -> None:
    result = runner.verify_runtime_versions(
        python_version=(3, 10, 19),
        version_getter=lambda name: runner.RUNTIME_VERSIONS[name],
    )
    assert result["python"] == "3.10.19"
    assert result["packages"] == runner.RUNTIME_VERSIONS
    assert runner.RUNTIME_VERSIONS == {
        "torch": "2.7.0",
        "transformers": "4.57.3",
        "accelerate": "1.14.0",
        "huggingface_hub": "0.36.0",
        "numpy": "1.26.4",
        "pillow": "11.3.0",
        "scipy": "1.15.3",
        "scikit-learn": "1.7.2",
        "jinja2": "3.1.6",
    }
    with pytest.raises(RuntimeError, match="versions differ"):
        runner.verify_runtime_versions(
            python_version=(3, 11, 0),
            version_getter=lambda name: runner.RUNTIME_VERSIONS[name],
        )
    with pytest.raises(RuntimeError, match="versions differ"):
        runner.verify_runtime_versions(
            python_version=(3, 10, 19),
            version_getter=lambda name: (
                "10.0.0" if name == "pillow" else runner.RUNTIME_VERSIONS[name]
            ),
        )
    with pytest.raises(RuntimeError, match="versions differ"):
        runner.verify_runtime_versions(
            python_version=(3, 10, 19),
            version_getter=lambda name: (
                "3.0.3" if name == "jinja2" else runner.RUNTIME_VERSIONS[name]
            ),
        )


def test_full_public_inventory_hashes_weights_and_rejects_extraneous_weight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = {}
    bindings = {}
    config = {}
    for which, (repository, revision) in runner.MODEL_IDENTITIES.items():
        folder = tmp_path / which
        folder.mkdir()
        files = []
        for name, content in (
            ("config.json", b"{}\n"),
            ("model-00001-of-00001.safetensors", f"{which}-weights".encode()),
            ("model.safetensors.index.json", b"{}\n"),
        ):
            path = folder / name
            path.write_bytes(content)
            files.append(
                {"file": name, "bytes": len(content), "sha256": runner.sha(path)}
            )
        if which == "source":
            extra = folder / "original" / "params.json"
            extra.parent.mkdir()
            extra.write_text("{}\n")
        manifest[which] = {
            "repository": repository,
            "revision": revision,
            "path": "/historical/path/is-not-used",
            "files": files,
        }
        bindings[which] = {
            "path": str(folder),
            "repository": repository,
            "revision": revision,
        }
        config[which] = str(folder)
    config["tokenizer_bindings"] = bindings
    public = tmp_path / "public.json"
    _write_json(public, manifest)
    monkeypatch.setattr(runner, "PUBLIC_MANIFEST_SHA256", runner.sha(public))
    result = runner.verify_public_model_inventory(public, config)
    assert result["source"]["weight_files"] == 2
    assert result["target"]["weight_files"] == 2

    (tmp_path / "target" / "unbound.safetensors").write_bytes(b"unexpected")
    with pytest.raises(ValueError, match="extraneous"):
        runner.verify_public_model_inventory(public, config)


def test_preparation_and_original_host_audit_bindings_are_rechecked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    preparation, audit = tmp_path / "prepare", tmp_path / "audit"
    public = tmp_path / "public.json"
    manifest = {}
    tokenizer_bindings = {}
    for which, (repository, revision) in runner.MODEL_IDENTITIES.items():
        folder = tmp_path / which
        folder.mkdir()
        (folder / "config.json").write_text(f"{which}\n")
        entry = {
            "file": "config.json",
            "bytes": (folder / "config.json").stat().st_size,
            "sha256": runner.sha(folder / "config.json"),
        }
        manifest[which] = {
            "repository": repository,
            "revision": revision,
            "path": str(folder),
            "files": [entry],
        }
        tokenizer_bindings[which] = {
            "path": str(folder),
            "repository": repository,
            "revision": revision,
            "files_sha256": {"config.json": entry["sha256"]},
        }
    _write_json(public, manifest)
    monkeypatch.setattr(runner, "PUBLIC_MANIFEST_SHA256", runner.sha(public))
    config = {
        "schema_version": campaign.SCHEMA,
        "public_model_manifest_sha256": runner.sha(public),
        "source": str(tmp_path / "source"),
        "target": str(tmp_path / "target"),
        "splits": runner.SPLITS,
        "budgets": list(runner.BUDGETS),
        "max_new_tokens": 8,
        "target_generation_eos_ids": [1, 2],
        "target_runtime_config": runner.TARGET_RUNTIME_CONFIG,
        "historical_freshness_policy": runner.HISTORICAL_FRESHNESS_POLICY,
        "placement_policy": "base_index % 3, shared across all budgets",
        "no_generation_or_geometry_retries": True,
        "source_manifest_sha256": "b" * 64,
        "source_files_sha256": {
            "prepare_cases.py": "c" * 64,
            "cross_family_prefill.py": "d" * 64,
        },
        "tokenizer_bindings": tokenizer_bindings,
    }
    preparer_path = tmp_path / "prepare_campaign.py"
    preparer_path.write_text("# fixture\n")
    config["source_files_sha256"]["prepare_campaign.py"] = runner.sha(preparer_path)
    _write_json(preparation / "config.json", config)
    private = {}
    for split in campaign.SPLITS:
        path = preparation / "private" / f"{split}-cases.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture\n")
        private[f"private/{split}-cases.jsonl"] = runner.sha(path)
    projection = {
        "schema_version": campaign.PROJECTION_SCHEMA,
        "config_sha256": runner.sha(preparation / "config.json"),
        "source_manifest_sha256": "b" * 64,
    }
    _write_json(preparation / "projection.json", projection)
    done = {
        "schema_version": runner.PREPARATION_SCHEMA,
        "status": "prepared_pending_freshness",
        "training_admissible": False,
        "config_sha256": runner.sha(preparation / "config.json"),
        "projection_sha256": runner.sha(preparation / "projection.json"),
        "source_manifest_sha256": "b" * 64,
        "private_artifacts_sha256": private,
    }
    _write_json(preparation / "DONE.json", done)
    attestation = {
        "schema_version": campaign.FRESHNESS_SCHEMA,
        "validation_passed": True,
        "status": "passed",
        "auditor_sha256": "a" * 64,
        "historical_union_sha256": campaign.HISTORICAL_UNION_SHA256,
        "extension_generation_audit_sha256": campaign.EXTENSION_AUDIT_SHA256,
        "excluded_identities": 2326,
        "fresh_identities": 388,
        "historical_overlap": 0,
        "projection_sha256": runner.sha(preparation / "projection.json"),
        "preparation_done_sha256": runner.sha(preparation / "DONE.json"),
        "config_sha256": runner.sha(preparation / "config.json"),
        "fresh_preparation_source_manifest_sha256": "b" * 64,
    }
    _write_json(audit / "ATTESTATION.json", attestation)
    _write_json(
        audit / "DONE.json",
        {
            "schema_version": campaign.FRESHNESS_SCHEMA,
            "status": "passed",
            "validation_passed": True,
            "attestation_sha256": runner.sha(audit / "ATTESTATION.json"),
            "projection_sha256": runner.sha(preparation / "projection.json"),
            "preparation_done_sha256": runner.sha(preparation / "DONE.json"),
        },
    )
    result = runner.verify_preparation(
        preparation=preparation,
        audit=audit,
        expected_auditor_sha256="a" * 64,
        public_manifest=public,
        preparer_path=preparer_path,
        preparer_module=campaign,
    )
    assert result["config"] == config
    assert result["public_model_inventory"]["target"]["files"] == 1

    audit_done = json.loads((audit / "DONE.json").read_text())
    audit_done["projection_sha256"] = "0" * 64
    _write_json(audit / "DONE.json", audit_done)
    with pytest.raises(ValueError, match="terminal input binding"):
        runner.verify_preparation(
            preparation=preparation,
            audit=audit,
            expected_auditor_sha256="a" * 64,
            public_manifest=public,
            preparer_path=preparer_path,
            preparer_module=campaign,
        )
    audit_done["projection_sha256"] = runner.sha(preparation / "projection.json")
    _write_json(audit / "DONE.json", audit_done)

    public.write_text("changed\n")
    with pytest.raises(ValueError, match="public model manifest"):
        runner.verify_preparation(
            preparation=preparation,
            audit=audit,
            expected_auditor_sha256="a" * 64,
            public_manifest=public,
            preparer_path=preparer_path,
            preparer_module=campaign,
        )


def test_verified_preparer_custom_import_preserves_source_origin() -> None:
    path = Path(campaign.__file__).resolve()
    loaded = runner._load_module(path, "_test_verified_preparer_origin")
    assert Path(loaded.__file__).resolve() == path
    assert callable(loaded.verify_freshness_attestation)


def test_fixed_preparation_config_rejects_policy_drift(tmp_path: Path) -> None:
    config = {
        "schema_version": runner.PREPARATION_SCHEMA,
        "splits": runner.SPLITS,
        "budgets": list(runner.BUDGETS),
        "max_new_tokens": 8,
        "target_runtime_config": runner.TARGET_RUNTIME_CONFIG,
        "historical_freshness_policy": runner.HISTORICAL_FRESHNESS_POLICY,
        "placement_policy": "base_index % 3, shared across all budgets",
        "no_generation_or_geometry_retries": True,
        "public_model_manifest_sha256": runner.PUBLIC_MANIFEST_SHA256,
        "target_generation_eos_ids": [1],
        "source_files_sha256": {
            "prepare_campaign.py": "a" * 64,
            "prepare_cases.py": "b" * 64,
            "cross_family_prefill.py": "c" * 64,
        },
        "tokenizer_bindings": {},
    }
    for which, identity in runner.MODEL_IDENTITIES.items():
        folder = (tmp_path / which).resolve()
        config[which] = str(folder)
        config["tokenizer_bindings"][which] = {
            "path": str(folder),
            "repository": identity[0],
            "revision": identity[1],
            "files_sha256": {"config.json": "d" * 64},
        }
    runner.verify_preparation_config(config)
    config["budgets"] = [8192]
    with pytest.raises(ValueError, match="config contract"):
        runner.verify_preparation_config(config)


def test_parent_is_hashed_before_weights_only_load_and_shapes_are_exact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mapper = CacheTranslator(2, 3, 2, 4, rank=64)
    parent = tmp_path / "parent.pt"
    payload = {
        "state_dict": mapper.state_dict(),
        "step": 512,
        "source": "/models/source",
        "target": "/models/target",
        "rank": 64,
        "alignment": "overlap",
        "config": {"source": "/models/source", "target": "/models/target", "rank": 64},
    }
    torch.save(payload, parent)
    monkeypatch.setattr(runner, "PARENT_SHA256", runner.sha(parent))
    loaded = runner.load_parent_state(parent, mapper)
    assert loaded["step"] == 512 and set(loaded["state_dict"]) == set(mapper.state_dict())

    bad = tmp_path / "bad.pt"
    state = dict(mapper.state_dict())
    state["up"] = torch.empty(1)
    torch.save({**payload, "state_dict": state}, bad)
    monkeypatch.setattr(runner, "PARENT_SHA256", runner.sha(bad))
    with pytest.raises(ValueError, match="shape differs: up"):
        runner.load_parent_state(bad, mapper)

    bad_metadata = tmp_path / "bad-metadata.pt"
    torch.save({**payload, "step": 511}, bad_metadata)
    monkeypatch.setattr(runner, "PARENT_SHA256", runner.sha(bad_metadata))
    with pytest.raises(ValueError, match="metadata differs"):
        runner.load_parent_state(bad_metadata, mapper)


def test_budget_loader_groups_four_contexts_and_rejects_changed_private_file(
    tmp_path: Path,
) -> None:
    preparation = tmp_path / "prepare"
    path = preparation / "private" / "train-cases.jsonl"
    path.parent.mkdir(parents=True)
    rows = [
        {
            "base_id": f"base-{base}",
            "context_name": f"context-{context}",
            "total_token_budget": budget,
        }
        for base in range(2)
        for budget in (8192, 16384)
        for context in range(4)
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    digest = runner.sha(path)
    groups = runner.load_budget_cases(
        preparation, split="train", budget=16384, expected_sha256=digest
    )
    assert len(groups) == 2 and all(len(group) == 4 for group in groups)
    path.write_text(path.read_text() + "{}\n")
    with pytest.raises(ValueError, match="changed"):
        runner.load_budget_cases(
            preparation, split="train", budget=16384, expected_sha256=digest
        )


def test_update_metadata_and_residual_checkpoint_are_exclusive_and_immutable(
    tmp_path: Path,
) -> None:
    mapper = CacheTranslator(2, 3, 2, 4, rank=2)
    checkpoint = tmp_path / "checkpoints" / "update-00001.pt"
    digest = runner.write_checkpoint_new(
        checkpoint, mapper, parent_sha256="a" * 64, update=1, budget=8192
    )
    assert runner.sha(checkpoint) == digest
    assert checkpoint.stat().st_mode & 0o777 == 0o400
    payload = torch.load(checkpoint, weights_only=True)
    assert set(payload["state_dict"]) == {"down", "up"}
    with pytest.raises(FileExistsError):
        runner.write_checkpoint_new(
            checkpoint, mapper, parent_sha256="a" * 64, update=1, budget=8192
        )

    metadata = tmp_path / "updates" / "update-00001.json"
    runner.write_new_json(metadata, {"update": 1})
    assert metadata.stat().st_mode & 0o777 == 0o400
    with pytest.raises(FileExistsError):
        runner.write_new_json(metadata, {"update": 2})


def test_numerical_policy_and_mapper_state_invariants_are_explicit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(runner, "NUMERICAL_SEED", 12345)
    policy = runner.configure_numerical_policy()
    assert policy == {
        "torch_num_threads": 8,
        "torch_seed": 12345,
        "python_random_seed": 12345,
        "float32_matmul_precision": "highest",
        "cuda_matmul_allow_tf32": False,
        "cuda_initialized": False,
    }
    mapper = CacheTranslator(2, 3, 2, 4, rank=2)
    frozen = {
        name: runner._tensor_hash(tensor)
        for name, tensor in mapper.state_dict().items()
        if name not in runner.TRAINABLE_FIELDS
    }
    before = runner.mapper_state_report(mapper, frozen)
    assert before["all_floating_state_finite"]
    assert before["frozen_state_bit_identical"]
    with torch.no_grad():
        mapper.down.add_(1)
        mapper.up.add_(1)
    after = runner.mapper_state_report(mapper, frozen)
    assert after["frozen_state_bit_identical"]
    assert after["trainable_state_sha256"] != before["trainable_state_sha256"]
    with torch.no_grad():
        mapper.y_scale[0] = torch.nan
    assert not runner.mapper_state_report(mapper, frozen)["all_floating_state_finite"]


def test_runtime_binding_requires_exact_yarn_and_target_placement() -> None:
    expected_runtime = {
        "max_position_embeddings": 65536,
        "rope_scaling": {
            "type": "yarn",
            "factor": 2.0,
            "original_max_position_embeddings": 32768,
        },
    }
    target = type("Target", (), {})()
    target.config = type(
        "Config",
        (),
        {
            "max_position_embeddings": 65536,
            "rope_scaling": {
                "rope_type": "yarn",
                "factor": 2.0,
                "original_max_position_embeddings": 32768,
            },
        },
    )()
    runtime = type(
        "Runtime",
        (),
        {
            "source": type("Source", (), {"hf_device_map": {"": 0}})(),
            "target": target,
            "target_device_map": runner.contiguous_balanced_qwen_device_map(80),
        },
    )()
    report = runner.validate_runtime_binding(
        runtime, {"target_runtime_config": expected_runtime}
    )
    assert report["actual_target_device_map"] == report["expected_target_device_map"]
    runtime.target_device_map = {"model.layers.0": 1}
    with pytest.raises(RuntimeError, match="placement"):
        runner.validate_runtime_binding(
            runtime, {"target_runtime_config": expected_runtime}
        )
