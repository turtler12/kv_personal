"""CPU-only boundary tests for joined evaluation host admission."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
from types import SimpleNamespace
from typing import Any

import pytest
import torch

import admit_training_checkpoints_v3 as checkpoints
import evaluation_host_admission_v2 as admission
import evaluation_rows_v3 as rows
import final_evaluation_gate_v1 as gate


def _sha_text(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _arm(tmp_path: Path, budget: int, residual: dict[str, str]) -> checkpoints.AdmittedArm:
    path = tmp_path / f"arm-{budget}.pt"
    path.write_bytes(f"arm:{budget}".encode())
    return checkpoints.AdmittedArm(
        budget=budget, checkpoint_path=path, checkpoint_sha256=rows.sha(path),
        done_sha256=_sha_text(f"done:{budget}"), parent_sha256=rows.PARENT_SHA256,
        source_provenance_sha256=_sha_text(f"source:{budget}"), residual_state_sha256=residual,
        update_rows_sha256=_sha_text(f"updates:{budget}"),
    )


def _campaign(tmp_path: Path, residual: dict[str, str] | None = None) -> checkpoints.CampaignAdmission:
    selected = residual or {"down": _sha_text("down"), "up": _sha_text("up")}
    return checkpoints.CampaignAdmission(
        parent_path=tmp_path / "parent.pt", parent_sha256=rows.PARENT_SHA256,
        controller_done_sha256=_sha_text("controller"), supervisor_done_sha256=_sha_text("supervisor"),
        deployment_config_sha256=_sha_text("deployment"),
        arms={budget: _arm(tmp_path, budget, selected) for budget in rows.BUDGETS},
        training_launch_receipt_sha256=_sha_text("launch"), capacity_done_sha256=_sha_text("capacity"),
    )


def _host(
    tmp_path: Path, campaign: checkpoints.CampaignAdmission, *, config: dict[str, Any] | None = None,
    public_inventory: dict[str, Any] | None = None,
) -> admission.HostAdmission:
    source = tmp_path / "bundle" / "source.py"
    source.parent.mkdir(exist_ok=True)
    source.write_text("# reviewed\n")
    source_manifest = source.parent / "source-manifest.json"
    source_files = {"source.py": rows.sha(source)}
    source_manifest.write_text(json.dumps({"files": source_files}, sort_keys=True) + "\n")
    evidence = {
        "config": config or {"target_runtime_config": {"max_position_embeddings": 65536}},
        "freshness_attestation_sha256": _sha_text("freshness"),
        "public_model_inventory": public_inventory or {},
    }
    leases = {
        "campaign_lock": {"fd": 10, "device": 1, "inode": 2},
        "gpu_leases": {str(gpu): {"fd": 20 + gpu, "device": 1, "inode": 30 + gpu}
                       for gpu in range(8)},
    }
    return admission.HostAdmission(
        root=tmp_path, campaign=campaign, preparation_kwargs={}, preparation_evidence=evidence,
        public_inventory=evidence["public_model_inventory"], source_manifest=source_manifest,
        source_manifest_sha256=rows.sha(source_manifest), source_files=source_files,
        host_proof={"machine_id_sha256": gate.MACHINE_SHA256, "runtime_versions": {},
                    "leases": leases, "numerical_policy": {}, "cuda_initialized": False},
    )


def test_source_bundle_requires_external_pin_and_actual_import_origins(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    root = tmp_path.resolve()
    folder = root / "evaluation-src-v2"
    folder.mkdir()
    monkeypatch.setattr(admission, "ROOT", root)
    originals: dict[Any, str] = {}
    files: dict[str, str] = {}
    for module in (admission, admission.checkpoints, admission.rows, admission.gate, admission.supervisor,
                   admission.adapter, admission.runtime_module, admission.training):
        module_file = module.__file__
        assert module_file is not None
        name = Path(module_file).name
        originals[module] = module_file
        target = folder / name
        if name in {"run_training_v8.py", "admit_training_checkpoints_v3.py"}:
            shutil.copyfile(module_file, target)
        else:
            target.write_text(f"# fixture for {name}\n")
        monkeypatch.setattr(module, "__file__", str(target))
        files[name] = rows.sha(target)
    monkeypatch.setattr(admission.gate, "source_index", lambda: {"bundle": "verified"})
    monkeypatch.setattr(admission, "TRAINER_SHA256", files["run_training_v8.py"])
    monkeypatch.setattr(admission, "CHECKPOINT_ADMITTER_SHA256", files["admit_training_checkpoints_v3.py"])
    manifest = folder / "source-manifest.json"
    manifest.write_text(json.dumps({"files": files, "version": "evaluation-src-v2"}, sort_keys=True) + "\n")
    digest = rows.sha(manifest)
    assert admission.verify_source_bundle(manifest, digest) == files
    with pytest.raises(ValueError, match="external evaluation source manifest"):
        admission.verify_source_bundle(manifest, "0" * 64)
    rogue = folder / "unmanifested.py"
    rogue.write_text("raise RuntimeError('must not load')\n")
    with pytest.raises(ValueError, match="source closure"):
        admission.verify_source_bundle(manifest, digest)
    rogue.unlink()
    monkeypatch.setattr(admission.adapter, "__file__", originals[admission.adapter])
    with pytest.raises(ValueError, match="outside the verified bundle"):
        admission.verify_source_bundle(manifest, digest)


def test_unresolved_successor_pin_refuses_before_source_or_private_reads(tmp_path, monkeypatch):
    monkeypatch.setattr(admission, "CHECKPOINT_ADMITTER_SHA256", None)
    monkeypatch.setattr(rows, "sha", lambda *_: pytest.fail("hash before unresolved-pin refusal"))
    with pytest.raises(ValueError, match="source pins are unresolved"):
        admission.verify_source_bundle(tmp_path / "source-manifest.json", "a" * 64)


def test_cpu_host_admission_uses_external_training_pins_before_any_cuda_or_case_access(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    root = tmp_path.resolve()
    monkeypatch.setattr(admission, "ROOT", root)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(admission.torch.cuda, "is_initialized", lambda: False)
    events: list[Any] = []
    monkeypatch.setattr(admission.training, "sha", lambda path: gate.MACHINE_SHA256)
    monkeypatch.setattr(admission, "verify_source_bundle", lambda path, digest: events.append(
        ("source", path, digest)) or {"evaluation_host_admission_v2.py": _sha_text("source")})
    monkeypatch.setattr(admission.training, "verify_runtime_versions", lambda: events.append(
        ("versions",)) or {"cuda_initialized": False})
    campaign = _campaign(tmp_path)
    terminals = {key: _sha_text(key) for key in checkpoints.TERMINAL_KEYS}

    def admit(*args, **kwargs):
        events.append(("training", kwargs["expected_terminal_sha256"]))
        assert kwargs["expected_terminal_sha256"] is terminals
        return campaign

    monkeypatch.setattr(admission.checkpoints, "admit_complete_campaign", admit)
    supplied = {name: str(root / name) for name in admission.PREPARATION_NAMES}
    supplied["expected-auditor-sha256"] = _sha_text("auditor")
    deployment = root / "pending-training-deployment-config-v4.json"
    deployment.write_text(json.dumps({"preparation_arguments": supplied}) + "\n")
    config = {"target_runtime_config": {"max_position_embeddings": 65536}}
    monkeypatch.setattr(admission.training, "verify_preparation", lambda **kwargs: events.append(
        ("preparation", kwargs)) or {"config": config, "public_model_inventory": {},
                                      "freshness_attestation_sha256": _sha_text("fresh")})
    source_manifest = (root / "evaluation-src" / "source-manifest.json").resolve()
    admitted = admission.admit_host(
        root=root, source_manifest=source_manifest, expected_source_manifest_sha256=_sha_text("manifest"),
        expected_training_terminal_sha256=terminals, require_gpu_leases=False)
    assert admitted.campaign is campaign and admitted.host_proof["cuda_initialized"] is False
    assert [event[0] for event in events] == ["source", "versions", "training", "preparation"]
    assert admitted.preparation_kwargs["preparation"] == root / "preparation"
    assert all("cases_by_budget" not in repr(event) for event in events)


def test_tokenizer_loader_rehashes_public_files_and_stays_cpu(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    config: dict[str, Any] = {"target_runtime_config": {}}
    inventory: dict[str, Any] = {}
    for which in ("source", "target"):
        folder = tmp_path / which
        folder.mkdir()
        token_file = folder / "tokenizer.json"
        token_file.write_text(f"{which}-tokenizer\n")
        digest = rows.sha(token_file)
        config[which] = str(folder)
        config.setdefault("tokenizer_bindings", {})[which] = {"files_sha256": {"tokenizer.json": digest}}
        inventory[which] = {"files_sha256": {"tokenizer.json": digest}}
    host = _host(tmp_path, _campaign(tmp_path), config=config, public_inventory=inventory)
    loaded: list[str] = []

    def from_pretrained(path, **kwargs):
        assert kwargs == {"local_files_only": True, "trust_remote_code": False, "use_fast": True}
        loaded.append(path)
        return f"tokenizer:{Path(path).name}"

    import transformers
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", from_pretrained)
    monkeypatch.setattr(admission.torch.cuda, "is_initialized", lambda: False)
    assert host.tokenizer_loader(config) == ("tokenizer:source", "tokenizer:target")
    assert loaded == [str(tmp_path / "source"), str(tmp_path / "target")]
    (tmp_path / "target" / "tokenizer.json").write_text("tampered\n")
    with pytest.raises(ValueError, match="tokenizer bytes changed"):
        host.tokenizer_loader(config)


def test_expected_reset_proofs_and_fixed_fifteen_are_independently_recomputed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    state = {"down": torch.tensor([[1.0, 2.0]]), "up": torch.tensor([[3.0]]),
             "frozen": torch.tensor([4.0, 5.0])}
    residual = {name: checkpoints.tensor_sha256(state[name] + 10) for name in ("down", "up")}
    campaign = _campaign(tmp_path, residual)
    host = _host(tmp_path, campaign)
    monkeypatch.setattr(admission.checkpoints, "_load_parent", lambda path, digest: {"state_dict": state})
    proofs = admission.expected_configuration_proofs(host)
    assert set(proofs) == set(rows.CHECKPOINT_CONFIGURATIONS)
    frozen_hash = checkpoints.tensor_sha256(state["frozen"])
    parent_mapper_hash = rows.hash_json({name: checkpoints.tensor_sha256(tensor)
                                         for name, tensor in state.items()})
    assert proofs["untouched-parent"]["mapper_state_sha256"] == parent_mapper_hash
    for name, proof in proofs.items():
        assert proof["reset"]["full_parent_reset"] is True
        assert proof["reset"]["frozen_state_sha256"] == {"frozen": frozen_hash}
        if name != "untouched-parent":
            assert proof["reset"]["residual_state_sha256"] == residual
    fixed = admission.fixed_provenance(host, proofs)
    assert all(set(value) == gate.FIXED_PROVENANCE_FIELDS for value in fixed.values())
    assert len(gate.FIXED_PROVENANCE_FIELDS) == 15
    assert fixed["untouched-parent"]["configuration_proof_sha256"] == rows.hash_json(
        proofs["untouched-parent"])
    campaign.arms[8192].checkpoint_path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="admitted residual changed"):
        admission.expected_configuration_proofs(host)


def test_post_cuda_runtime_guard_rechecks_leases_occupancy_sources_and_runtime(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    campaign = _campaign(tmp_path)
    host = _host(tmp_path, campaign)
    monkeypatch.setattr(admission.training, "sha", lambda path: gate.MACHINE_SHA256)
    monkeypatch.setattr(admission.training, "verify_execution_policy", lambda: {"policy": True})

    def locked(fd, path):
        if path == host.root / "campaign.lock":
            return host.host_proof["leases"]["campaign_lock"]
        gpu = path.stem.rsplit("-", 1)[1]
        return host.host_proof["leases"]["gpu_leases"][gpu]

    monkeypatch.setattr(admission.training, "_verify_locked_fd", locked)
    inventory = "\n".join(
        f"{index}, {uuid}, NVIDIA A100-SXM4-40GB"
        for index, uuid in enumerate(admission.supervisor.GPU_UUIDS))
    process_rows = "\n".join(f"{uuid}, {os.getpid()}" for uuid in admission.supervisor.GPU_UUIDS)
    responses = [inventory, process_rows]
    monkeypatch.setattr(admission.subprocess, "check_output", lambda *args, **kwargs: responses.pop(0))
    monkeypatch.setattr(admission.runtime_module, "verify_vjp_runtime",
                        lambda runtime, config: {"placement": "verified"})
    monkeypatch.setattr(admission.torch.cuda, "memory_allocated", lambda device: 100 + device)
    monkeypatch.setattr(admission.torch.cuda, "memory_reserved", lambda device: 200 + device)
    monkeypatch.setattr(admission.torch.cuda, "max_memory_allocated", lambda device: 300 + device)
    monkeypatch.setattr(admission.torch.cuda, "max_memory_reserved", lambda device: 400 + device)
    proof = admission.runtime_guard(host, SimpleNamespace())
    assert proof["runtime_binding"] == {"placement": "verified"}
    assert proof["leases"] == host.host_proof["leases"]
    assert proof["gpu_memory"]["7"] == {
        "allocated_bytes": 107, "reserved_bytes": 207,
        "peak_allocated_bytes": 307, "peak_reserved_bytes": 407,
    }

    host.source_manifest.write_text(json.dumps({"files": host.source_files, "changed": True}) + "\n")
    with pytest.raises(ValueError, match="source manifest changed"):
        admission.runtime_guard(host, SimpleNamespace())
    host.source_manifest.write_text(json.dumps({"files": host.source_files}, sort_keys=True) + "\n")

    responses[:] = [inventory, f"{admission.supervisor.GPU_UUIDS[0]}, {os.getpid() + 1}"]
    with pytest.raises(ValueError, match="another GPU workload"):
        admission.runtime_guard(host, SimpleNamespace())
