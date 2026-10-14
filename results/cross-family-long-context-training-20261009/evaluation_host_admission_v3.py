#!/usr/bin/env python3
"""Join the real A100 host, completed training, source and public-model proofs.

No private case is loaded here. Admission runs inside a fresh GPU worker; its bound host object is reused
by the post-stage in-process verifier. Its required terminal/source digests are
external reviewed inputs, not defaults inferred from untrusted files.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Mapping

import torch

import admit_training_checkpoints_v4 as checkpoints
import evaluation_rows_v3 as rows
import final_evaluation_gate_v2 as gate
import gpu_lease_supervisor as supervisor
import long_context_evaluation_adapter_v4 as adapter
import long_context_runtime_v7 as runtime_module
import run_training_v9 as training


ROOT = Path("/home/ubuntu/cross-family-long-context-training-20261009")
SCHEMA = "scale72-long-context-evaluation-host-admission/v3"
TRAINER_SHA256: str | None = "9b4751d18acbbb2e974d39e6efda51827e495d64c42b16293f657d082ba05bde"
CHECKPOINT_ADMITTER_SHA256: str | None = "b26c6893877c0a1b2a9634338780562cbd2fd0f0a35af2c3bece99a212f9174f"
PREPARATION_NAMES = {
    "preparation": "preparation", "audit": "audit", "public-manifest": "public_manifest",
    "preparer": "preparer_path", "source-manifest": "source_manifest", "selection": "selection_path",
    "selection-done": "selection_done", "selection-reservation": "selection_reservation",
    "selector-source": "selector_source",
}


def verify_source_bundle(source_manifest: Path, expected_sha256: str) -> dict[str, str]:
    rows.require(rows.is_sha256(TRAINER_SHA256) and rows.is_sha256(CHECKPOINT_ADMITTER_SHA256),
                 "successor training/admitter source pins are unresolved")
    rows.require(rows.is_sha256(expected_sha256) and source_manifest.is_absolute()
                 and source_manifest.resolve() == source_manifest and source_manifest.name == "source-manifest.json"
                 and rows.sha(source_manifest) == expected_sha256, "external evaluation source manifest differs")
    folder = source_manifest.parent
    rows.require(folder.parent == ROOT, "evaluation source must be a direct campaign child")
    manifest = json.loads(source_manifest.read_bytes())
    rows.require(folder.name == "evaluation-src-v3" and manifest.get("version") == "evaluation-src-v3",
                 "successor evaluation source namespace differs")
    files = manifest.get("files")
    rows.require(isinstance(files, dict) and bool(files), "evaluation source inventory is absent")
    for name, digest in files.items():
        path = folder / name
        rows.require(isinstance(name, str) and not Path(name).is_absolute() and ".." not in Path(name).parts
                     and path.resolve() == path and path.is_file() and rows.is_sha256(digest)
                     and rows.sha(path) == digest, "evaluation source bytes differ")
    actual = {str(path.relative_to(folder)) for path in folder.rglob("*") if path.is_file() or path.is_symlink()}
    rows.require(actual == set(files) | {"source-manifest.json"}, "evaluation source closure has extra or missing files")
    for module in (sys.modules[__name__], checkpoints, rows, gate, supervisor, adapter, runtime_module, training):
        module_path = module.__file__
        rows.require(isinstance(module_path, str), "admission helper has no file origin")
        assert isinstance(module_path, str)
        path = Path(module_path).resolve()
        rows.require(path.is_relative_to(folder) and files.get(str(path.relative_to(folder))) == rows.sha(path),
                     "imported evaluator dependency is outside the verified bundle")
    rows.require(files.get("run_training_v9.py") == TRAINER_SHA256
                 and files.get("admit_training_checkpoints_v4.py") == CHECKPOINT_ADMITTER_SHA256,
                 "admission helper versions differ")
    gate.source_index()
    return files


def _preparation_kwargs(config: Mapping[str, Any]) -> dict[str, Any]:
    supplied = config["preparation_arguments"]
    return {**{target: Path(supplied[name]) for name, target in PREPARATION_NAMES.items()},
            "expected_auditor_sha256": supplied["expected-auditor-sha256"]}


@dataclass(frozen=True)
class HostAdmission:
    root: Path
    campaign: checkpoints.CampaignAdmission
    preparation_kwargs: Mapping[str, Any]
    preparation_evidence: Mapping[str, Any]
    public_inventory: Mapping[str, Any]
    source_manifest: Path
    source_manifest_sha256: str
    source_files: Mapping[str, str]
    host_proof: Mapping[str, Any]

    def tokenizer_loader(self, config: Mapping[str, Any]) -> tuple[Any, Any]:
        cuda_before = torch.cuda.is_initialized()
        from transformers import AutoTokenizer
        rows.require(config == self.preparation_evidence["config"], "tokenizer preparation binding changed")
        loaded = []
        for which in ("source", "target"):
            folder = Path(config[which])
            inventory = self.public_inventory[which]["files_sha256"]
            for name, digest in config["tokenizer_bindings"][which]["files_sha256"].items():
                rows.require(inventory.get(name) == digest and rows.sha(folder / name) == digest,
                             "public tokenizer bytes changed after admission")
            loaded.append(AutoTokenizer.from_pretrained(str(folder), local_files_only=True,
                                                        trust_remote_code=False, use_fast=True))
        rows.require(torch.cuda.is_initialized() is cuda_before, "tokenizer loading changed CUDA initialization state")
        return loaded[0], loaded[1]

    def materialization_kwargs(self) -> dict[str, Any]:
        return {**self.preparation_kwargs, "tokenizer_loader": self.tokenizer_loader}

    def public_proof(self) -> dict[str, Any]:
        return {"schema_version": SCHEMA, "source_manifest_sha256": self.source_manifest_sha256,
                "training": self.campaign.public_proof(), "host": dict(self.host_proof),
                "public_inventory": self.public_inventory,
                "preparation": {key: value for key, value in self.preparation_evidence.items() if key != "config"}}


def admit_host(
    *, root: Path, source_manifest: Path, expected_source_manifest_sha256: str,
    expected_training_terminal_sha256: Mapping[str, str], require_gpu_leases: bool,
) -> HostAdmission:
    rows.require(root == ROOT and root.resolve() == root and not torch.cuda.is_initialized()
                 and require_gpu_leases is True,
                 "fresh process on the fixed A100 campaign is required")
    rows.require(training.sha(Path("/etc/machine-id")) == gate.MACHINE_SHA256, "wrong executing host")
    source_files = verify_source_bundle(source_manifest, expected_source_manifest_sha256)
    versions = training.verify_runtime_versions()
    rows.require(os.environ.get("CUDA_VISIBLE_DEVICES") == "0,1,2,3,4,5,6,7"
                 and os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID", "GPU visibility/order differs")
    adapter.verify_pre_cuda_method()
    leases = training.verify_admission(campaign_lock=root / "campaign.lock")
    numerical = training.configure_numerical_policy()
    deployment_path = root / "mapper-training-deployment-config-v5.json"
    campaign = checkpoints.admit_complete_campaign(
        root / "mapper-training-v5", parent_path=root / "selected-parent-v1/step-00512.pt",
        source_resolution_receipt=root / "mapper-training-source-resolution-v5.json",
        supervisor_done=root / "mapper-training-supervisor-v5/DONE.json", deployment_config=deployment_path,
        expected_terminal_sha256=expected_training_terminal_sha256)
    config = json.loads(deployment_path.read_bytes())
    prep_kwargs = _preparation_kwargs(config)
    evidence = campaign.preparation_evidence
    rows.require(not torch.cuda.is_initialized(), "host admission initialized CUDA")
    return HostAdmission(
        root, campaign, prep_kwargs, evidence, evidence["public_model_inventory"],
        source_manifest, expected_source_manifest_sha256, source_files,
        {"machine_id_sha256": gate.MACHINE_SHA256, "runtime_versions": versions,
         "leases": leases, "numerical_policy": numerical, "cuda_initialized": False})


def expected_configuration_proofs(host: HostAdmission) -> dict[str, dict[str, Any]]:
    """Independently derive required states from admitted original-host tensors.

    These are expected proofs. The execution component must perform and compare
    actual full-parent reset/overlay before emitting any measured row.
    """
    campaign = host.campaign
    parent = checkpoints._load_parent(campaign.parent_path, campaign.parent_sha256)
    state = parent["state_dict"]
    hashes = {name: checkpoints.tensor_sha256(tensor) for name, tensor in state.items()}
    frozen = {name: digest for name, digest in hashes.items() if name not in checkpoints.TRAINABLE_FIELDS}
    parent_residual = {name: hashes[name] for name in sorted(checkpoints.TRAINABLE_FIELDS)}
    proofs = {}
    for name in rows.CHECKPOINT_CONFIGURATIONS:
        arm = None if name == "untouched-parent" else campaign.arms[int(name.split("-")[1])]
        if arm is not None:
            rows.require(rows.sha(arm.checkpoint_path) == arm.checkpoint_sha256, "admitted residual changed")
        residual = dict(parent_residual if arm is None else arm.residual_state_sha256)
        reset = {
            "schema_version": checkpoints.SCHEMA,
            "configuration": "untouched-parent" if arm is None else f"arm-train-{arm.budget:05d}",
            "parent_sha256": campaign.parent_sha256, "parent_residual_state_sha256": parent_residual,
            "residual_checkpoint_sha256": None if arm is None else arm.checkpoint_sha256,
            "residual_state_sha256": residual, "frozen_state_sha256": frozen,
            "frozen_state_unchanged": True, "full_parent_reset": True,
        }
        proofs[name] = {"reset": reset, "mapper_state_sha256": rows.hash_json({**frozen, **residual})}
    return proofs


def fixed_provenance(host: HostAdmission, proofs: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, str]]:
    campaign = host.campaign
    common = {
        "evaluation_policy_sha256": rows.POLICY_SHA256, "evaluation_adapter_sha256": rows.ADAPTER_SHA256,
        "runtime_source_sha256": rows.RUNTIME_SHA256, "source_inventory_sha256": host.source_manifest_sha256,
        "model_inventory_sha256": rows.hash_json(host.public_inventory),
        "target_runtime_config_sha256": rows.hash_json(host.preparation_evidence["config"]["target_runtime_config"]),
        "full_freshness_attestation_sha256": host.preparation_evidence["freshness_attestation_sha256"],
        "training_lineage_sha256": rows.hash_json(campaign.public_proof()),
        "capacity_proof_sha256": campaign.capacity_done_sha256,
        "qualification_proof_sha256": training.CANONICAL_QUALIFICATION_DONE_SHA256,
        "parent_checkpoint_sha256": campaign.parent_sha256,
        "checkpoint_admission_sha256": rows.hash_json(campaign.public_proof()),
    }
    result = {}
    for name in rows.CHECKPOINT_CONFIGURATIONS:
        arm = None if name == "untouched-parent" else campaign.arms[int(name.split("-")[1])]
        result[name] = {**common, "checkpoint_sha256": campaign.parent_sha256 if arm is None else arm.checkpoint_sha256,
                        "mapper_state_sha256": proofs[name]["mapper_state_sha256"],
                        "configuration_proof_sha256": rows.hash_json(proofs[name])}
        rows.require(set(result[name]) == gate.FIXED_PROVENANCE_FIELDS, "fixed provenance inventory differs")
    return result


def live_resource_guard(host: HostAdmission) -> Mapping[str, Any]:
    """Recheck actual source/host/leases/occupancy, including before final reads."""
    rows.require(training.sha(Path("/etc/machine-id")) == gate.MACHINE_SHA256, "machine identity changed")
    rows.require(rows.sha(host.source_manifest) == host.source_manifest_sha256,
                 "evaluation source manifest changed")
    for name, digest in host.source_files.items():
        rows.require(rows.sha(host.source_manifest.parent / name) == digest, "evaluation source changed")
    training.verify_execution_policy()
    leases = host.host_proof["leases"]
    rows.require(isinstance(leases, dict), "GPU execution requires admitted inherited leases")
    campaign = leases["campaign_lock"]
    rows.require(training._verify_locked_fd(campaign["fd"], host.root / "campaign.lock") == campaign,
                 "campaign lease identity changed")
    for gpu, proof in leases["gpu_leases"].items():
        rows.require(training._verify_locked_fd(proof["fd"], Path(f"/tmp/onetriangle-gpu-{gpu}.lock")) == proof,
                     "GPU lease identity changed")
    inventory = subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,uuid,name", "--format=csv,noheader,nounits"], text=True)
    actual = [line.split(", ") for line in inventory.strip().splitlines()]
    rows.require(actual == [[str(i), uuid, "NVIDIA A100-SXM4-40GB"]
                            for i, uuid in enumerate(supervisor.GPU_UUIDS)], "physical GPU inventory changed")
    apps = subprocess.check_output([
        "nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"], text=True)
    for line in apps.strip().splitlines():
        uuid, pid = line.split(", ")
        rows.require(uuid in supervisor.GPU_UUIDS and int(pid) == os.getpid(), "another GPU workload is active")
    memory = {str(device): {"allocated_bytes": torch.cuda.memory_allocated(device),
                            "reserved_bytes": torch.cuda.memory_reserved(device),
                            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device)} for device in range(8)}
    return {"machine_id_sha256": gate.MACHINE_SHA256, "leases": leases,
            "physical_gpu_inventory": actual, "gpu_memory": memory}


def final_wrapper_source_sha256(host: HostAdmission) -> dict[str, str]:
    names = {"gate": "final_evaluation_gate_v2.py", "admitter": "admit_evaluation_cases_v3.py",
             "materializer": "materialize_admitted_evaluation_v5.py",
             "checkpoint_admitter": "admit_training_checkpoints_v4.py",
             "host_admission": "evaluation_host_admission_v3.py", "executor": "execute_evaluation_stage_v3.py",
             "development_wrapper": "run_evaluation_campaign_v3.py",
             "development_verifier": "audit_evaluation_stage_v3.py",
             "final_verifier": "audit_final_evaluation_stage_v3.py", "wrapper": "run_final_evaluation_v3.py"}
    result = {}
    for key, name in names.items():
        digest = rows.sha(host.source_manifest.parent / name)
        rows.require(host.source_files.get(name) == digest, "final wrapper dependency changed")
        result[key] = digest
    return result


def runtime_guard(host: HostAdmission, runtime: Any) -> Mapping[str, Any]:
    """Add the frozen-model/actual placement check after CUDA model loading."""
    resources = live_resource_guard(host)
    binding = runtime_module.verify_vjp_runtime(runtime, host.preparation_evidence["config"])
    return {**resources, "runtime_binding": binding}
