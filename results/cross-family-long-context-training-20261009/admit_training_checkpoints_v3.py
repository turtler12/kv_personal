"""CPU-only admission and local overlay for completed v8 training arms.

This module deliberately does not read evaluation cases and never exports mapper
tensors.  It verifies the immutable training chain, then returns paths and
hashes that an executing-host evaluator may use to reset the selected parent
and apply one residual checkpoint locally.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import subprocess
import sys
from types import ModuleType
from typing import Any, Mapping, Sequence

import torch


SCHEMA = "scale72-long-context-training-checkpoint-admission/v3"
TRAINING_SCHEMA = "scale72-long-context-training-run/v8"
CONTROLLER_SCHEMA = "pending-long-context-training-controller/v4"
PARENT_SHA256 = "6862f4c1a5b83dfe325a73ba066155d4b8ba02c0af4d4667dcfe47124f03cad2"
DEPLOYMENT_CONFIG_SHA256: str | None = "c0bb35a35f8381da785e57212bd4224785a653cb4854add8751ae2791c90eb69"
TEMPLATE_MANIFEST_SHA256: str | None = "2cddcfc43612d9c2c68b69555fa4b49f04a670c11f8b0929dfefa1046bcf5606"
TRAINING_RUNNER_SHA256: str | None = "d89a2c922fbe4f68988f3c61e2db20fdbb9978ff179b50bfef4d58ba00d6a374"
CAPACITY_VERIFIER_SHA256 = "4357192694bd133ed603dfe2313802366ec918cfe6678d50e545d298e1477768"
CAPACITY_RUNNER_SHA256 = "a9fce41a83bf8f7814855b5e9117f93bb16cce42d4a549c31c5ad663b21d4882"
CAPACITY_SOURCE_MANIFEST_SHA256 = "dacaa9ec955980e9f347eb4e8feb8100fe1944b18f5fa471403cc568a35f2858"
PARENT_AUTHORIZED_SOURCE_MANIFEST_SHA256 = "046693ee164ff2e629dfaa69e2ad0253e90bdb75ac2d7ad83d396e610d6cfb27"
CONTROLLER_SHA256: str | None = "c0e2fad09f6c9bdf7c9e972177ed57540d6b354318741cd31adccbb9425c777d"
COMPLETED_CAPACITY_DONE_SHA256 = "5d22874980e636fab8c9f78c1bbad218144972f6e7d41af088a0c3ed7108c21b"
CANONICAL_QUALIFICATION_DONE_SHA256 = "d13f7b00a96dd3f2c1e31e58541c45a8d98b47886d6a58e4e711d62ffeced644"
VJP_QUALIFICATION_DONE_SHA256 = "51a0d94b03057ca116294aed3acd99c8714fb988483d7adf45742e30c709e064"
PARENT_BYTES = 2814780726
PARENT_SOURCE_HOST = "ubuntu@209.20.157.40"
PARENT_DESTINATION_HOST = "ubuntu@82.70.210.241"
PARENT_SOURCE_PATH = "/home/ubuntu/cross-family-scale72-20261003/expanded-facts-v1/train/checkpoints/step-00512.pt"
PARENT_DESTINATION_PATH = "/home/ubuntu/cross-family-long-context-training-20261009/selected-parent-v1/step-00512.pt"
USER_APPROVAL_SHA256 = "ceac5b09a090b88fbd00aa9b0cc268506f94d43dd5bca3adb542164ed207bb1d"
TRANSFER_RECEIPT_SHA256 = "1b8aea76771de1ff768dee038f5cc55cd33b0ffb1444c0fdebc6f7ada4b441ac"
A100_MACHINE_SHA256 = "897db150b007660a26b6bb3b8820c1ba7773755bbcdbe5bd90fd8306b63a8718"
BUDGETS = (8192, 16384, 32768, 49152, 65536)
CONTEXT_ORDER = ("original", "counterfactual", "permuted", "permuted_counterfactual")
UPDATE_INPUT_FIELDS = frozenset({"base_id_sha256", "context_names", "source_tokens", "target_prefix_tokens"})
TRAINABLE_FIELDS = frozenset({"down", "up"})
PARENT_FIELDS = frozenset({"state_dict", "step", "source", "target", "rank", "alignment", "config"})
RUNTIME_SOURCE_FILES = frozenset(
    {
        "run_training_v8.py",
        "verify_training_capacity_v4.py",
        "canonical_mapper.py",
        "long_context_runtime_v6.py",
        "long_context_runtime_v7.py",
        "attention_recompute_v1.py",
        "cross_family_alignment_fast.py",
        "cross_family_multigpu.py",
        "cross_family_training.py",
        "cross_family_prefill.py",
    }
)
RUNTIME_SOURCE_PATHS = {
    "run_training_v8.py": "run_training_v8.py",
    "verify_training_capacity_v4.py": "verify_training_capacity_v4.py",
    "canonical_mapper.py": "canonical_mapper.py",
    "long_context_runtime_v6.py": "long_context_runtime_v6.py",
    "long_context_runtime_v7.py": "long_context_runtime_v7.py",
    "attention_recompute_v1.py": "attention_recompute_v1.py",
    "cross_family_alignment_fast.py": "research/router/research/real_kv_transfer/cross_family_alignment_fast.py",
    "cross_family_multigpu.py": "research/router/research/real_kv_transfer/cross_family_multigpu.py",
    "cross_family_training.py": "research/router/research/real_kv_transfer/cross_family_training.py",
    "cross_family_prefill.py": "research/router/research/real_kv_transfer/cross_family_prefill.py",
}
PREPARATION_RECEIPT_FIELDS = (
    "config_sha256",
    "projection_sha256",
    "preparation_done_sha256",
    "freshness_attestation_sha256",
    "freshness_done_sha256",
    "public_model_manifest_sha256",
    "selection_sha256",
    "selection_done_sha256",
    "selection_reservation_sha256",
    "selector_source_sha256",
    "source_manifest_sha256",
)
ATTENTION_COUNTERS = {
    "wrapper_calls": 2880,
    "masked_calls": 2560,
    "delegated_calls": 320,
    "checkpointed_calls": 2560,
    "kernel_forward_calls": 2560,
    "kernel_recompute_calls": 2560,
}
VJP_POLICY = {
    "schema": "scale72-detached-receiver-cache-vjp/v1",
    "receiver_cache": "detached-bf16-key-value-leaves",
    "receiver_backward": "autograd-grad-cache-leaves-only",
    "cotangent_storage": "detached-cpu-original-dtype",
    "mapper_replay": "exact-canonical-mapper-to-kv-transform",
    "replay_order": "reverse-layer-reverse-token-chunk",
    "token_chunk_size": 1024,
    "max_live_mapper_chunk_graphs": 1,
    "source_offload": False,
    "model_placement_change": False,
    "native_baseline_change": False,
}
RECIPE = {
    "updates": 64,
    "contexts_per_update": 4,
    "questions_per_update": 32,
    "token_chunk_size": 1024,
    "rank": 64,
    "alignment": "overlap",
    "optimizer": {
        "name": "AdamW",
        "lr": 3.75e-6,
        "eps": 1e-6,
        "weight_decay": 0.001,
        "foreach": False,
        "parameters": ["down", "up"],
    },
}
NUMERICAL_POLICY = {
    "torch_num_threads": 8,
    "torch_seed": 202610090,
    "python_random_seed": 202610090,
    "float32_matmul_precision": "highest",
    "cuda_matmul_allow_tf32": False,
    "cuda_initialized": False,
}
EXECUTION_POLICY = {
    "environment": "PYTORCH_CUDA_ALLOC_CONF",
    "value": "expandable_segments:True",
    "bf16_reduced_precision_reduction": True,
    "empty_cache_between_budgets": False,
}
TARGET_RUNTIME_CONFIG = {
    "max_position_embeddings": 65536,
    "rope_scaling": {"type": "yarn", "factor": 2.0,
                     "original_max_position_embeddings": 32768},
}
TERMINAL_KEYS = frozenset({"controller_done", "supervisor_done", "training_launch_receipt"})


def target_device_map() -> dict[str, int]:
    result = {"model.embed_tokens": 1}
    layer = 0
    for device, count in enumerate((10, 12, 12, 12, 12, 11, 11), start=1):
        for _ in range(count):
            result[f"model.layers.{layer}"] = device
            layer += 1
    return {**result, "model.norm": 7, "lm_head": 7}


def expected_vjp_counters(prefix_tokens: Sequence[Any]) -> dict[str, int]:
    """Recompute the exact 32-question/80-layer replay receipt from prefixes."""

    if (
        not isinstance(prefix_tokens, list)
        or len(prefix_tokens) != 4
        or any(type(value) is not int or value <= 0 for value in prefix_tokens)
    ):
        raise ValueError("training VJP prefix geometry differs")
    chunks = 8 * 80 * sum((value + 1023) // 1024 for value in prefix_tokens)
    return {
        "receiver_backward_calls": 32,
        "receiver_leaf_groups": 2560,
        "receiver_leaf_tensors": 5120,
        "cotangent_tensors_cpu": 5120,
        "mapper_replay_chunks": chunks,
        "mapper_vjp_calls": chunks,
        "live_mapper_chunks": 0,
        "max_live_mapper_chunks": 1,
    }


def _timestamp(value: Any) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError("terminal timestamp is invalid")
    return float(value)


def _require_receipt_pin(path: Path, expected: Any) -> None:
    if (not _is_sha256(expected) or path.is_symlink() or not path.is_file()
            or sha256_file(path) != expected):
        raise ValueError(f"externally verified terminal receipt differs: {path}")


def _load_pinned_python(path: Path, expected_sha256: str) -> ModuleType:
    """Execute only already hash-verified, stdlib-only admission code; no pycache."""
    _require_receipt_pin(path, expected_sha256)
    body = path.read_bytes()
    if hashlib.sha256(body).hexdigest() != expected_sha256:
        raise ValueError("admission source changed while being read")
    module = ModuleType(f"_training_admission_{expected_sha256}")
    module.__file__ = str(path)
    exec(compile(body, str(path), "exec"), module.__dict__)
    return module


def verify_failed_predecessor(
    root: Path, controller_source: Path, receipt_path: Path, expected_receipt_sha256: Any,
) -> dict[Path, str]:
    """Rehash preserved v3 failure metadata bound by the admitted v4 controller.

    Process exit is the historical launch-time observation in that pinned
    receipt; current PID reuse must not be confused with a resumed old worker.
    No training/evaluation input or checkpoint is opened here.
    """
    if not _is_sha256(CONTROLLER_SHA256):
        raise ValueError("controller source pin is unresolved")
    assert isinstance(CONTROLLER_SHA256, str)
    controller = _load_pinned_python(controller_source, CONTROLLER_SHA256)
    expected = getattr(controller, "FAILED_PREDECESSOR_SHA256", None)
    names = {
        "pending-training-controller-v3/DONE.json", "mapper-training-supervisor-v3/FAILED.json",
        "mapper-training-supervisor-v3/smoke-08192-started.json",
        "mapper-training-supervisor-v3/smoke-08192-exit.json",
        "mapper-training-supervisor-v3/smoke-08192.log", "mapper-training-launch-v3.json",
        "mapper-training-phases-v3.json", "training-src-v7/source-manifest.json",
    }
    if (not isinstance(expected, dict) or set(expected) != names
            or not all(_is_sha256(value) for value in expected.values())):
        raise ValueError("controller failed-predecessor source contract differs")
    _require_receipt_pin(receipt_path, expected_receipt_sha256)
    proof = _read_json(receipt_path)
    if not _same_json(proof, {"schema": CONTROLLER_SCHEMA, "artifact_sha256": expected,
            "processes_exited": True, "phase_outputs_absent": True,
            "failure_before_phase_reservation": True}):
        raise ValueError("failed-predecessor receipt differs from frozen controller")
    snapshots = {root / name: value for name, value in expected.items()}
    snapshots[receipt_path] = expected_receipt_sha256
    for path, digest in snapshots.items():
        _require_receipt_pin(path, digest)
    old_output, old_supervisor = root / "mapper-training-v3", root / "mapper-training-supervisor-v3"
    if (not old_output.is_dir() or old_output.resolve() != old_output
            or {path.name for path in old_output.iterdir()} != {"RESERVED.json"}
            or (old_output / "RESERVED.json").is_symlink()
            or not (old_output / "RESERVED.json").is_file()
            or {path.name for path in old_supervisor.iterdir()} != {
                "RESERVED.json", "ADMITTED.json", "FAILED.json", "smoke-08192-started.json",
                "smoke-08192-exit.json", "smoke-08192.log"}):
        raise ValueError("failed training-v3 produced an unexpected successor phase")
    return snapshots


_CAPACITY_REPLAY = r"""
import contextlib, hashlib, importlib, json, os, pathlib, sys
request = json.load(sys.stdin)
source = pathlib.Path.cwd()
manifest = source / 'source-manifest.json'
verifier_path = source / 'verify_training_capacity_v4.py'
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
if (str(source) != request['resolved_source'] or os.environ.get('CUDA_VISIBLE_DEVICES') != ''
        or sha(manifest) != request['resolved_manifest_sha256']
        or sha(verifier_path) != request['verifier_sha256']):
    raise ValueError('isolated capacity source/environment differs')
with contextlib.redirect_stdout(sys.stderr):
    import torch
    if torch.cuda.is_initialized():
        raise ValueError('capacity replay initialized CUDA before admission')
    verifier = importlib.import_module('verify_training_capacity_v4')
    if (pathlib.Path(verifier.__file__).resolve() != verifier_path
            or verifier.CAPACITY_DONE_SHA256 != request['capacity_done_sha256']
            or verifier.CAPACITY_RUNNER_SHA256 != request['capacity_runner_sha256']
            or verifier.CAPACITY_SOURCE_MANIFEST_SHA256 != request['capacity_source_manifest_sha256']):
        raise ValueError('resolved capacity verifier origin/pins differ')
    proof = verifier.verify_training_capacity(
        capacity_root=pathlib.Path(request['capacity_root']),
        capacity_source=pathlib.Path(request['capacity_source']),
        capacity_source_manifest=pathlib.Path(request['capacity_source_manifest']))
    if (torch.cuda.is_initialized() or sha(manifest) != request['resolved_manifest_sha256']
            or sha(verifier_path) != request['verifier_sha256']):
        raise ValueError('capacity replay changed source or initialized CUDA')
print(json.dumps({'schema': 'scale72-capacity-replay-subprocess/v1',
    'resolved_manifest_sha256': request['resolved_manifest_sha256'],
    'verifier_sha256': request['verifier_sha256'],
    'capacity_done_sha256': request['capacity_done_sha256'],
    'cuda_initialized': False, 'proof': proof}, sort_keys=True, allow_nan=False))
"""


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("duplicate capacity replay JSON key")
        value[key] = item
    return value


def _invalid_json_constant(value: str) -> None:
    raise ValueError(f"nonfinite capacity replay JSON constant: {value}")


def replay_capacity(config: Mapping[str, Any], resolved_manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Replay the resolved verifier in an isolated, CPU-only source namespace."""
    source = Path(config["resolved_source"])
    source_proof = {
        "capacity_done_sha256": resolved_manifest.get("capacity_done_sha256"),
        "resolved_manifest_sha256": sha256_file(source / "source-manifest.json"),
    }
    checked, _ = verify_resolved_source_bundle(config=config, source_resolved=source_proof)
    if checked != resolved_manifest:
        raise ValueError("capacity replay requires the actual verified resolved source")
    path = source / "verify_training_capacity_v4.py"
    request = {**source_proof, "resolved_source": str(source),
        "verifier_sha256": resolved_manifest["files"][path.name],
        "capacity_runner_sha256": CAPACITY_RUNNER_SHA256,
        "capacity_source_manifest_sha256": CAPACITY_SOURCE_MANIFEST_SHA256,
        **{name: str(config[name]) for name in ("capacity_root", "capacity_source", "capacity_source_manifest")}}
    environment = {key: value for key, value in os.environ.items() if not key.startswith("PYTHON")}
    environment.update(CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1",
        PYTHONPATH=os.pathsep.join((str(source), str(source / "research"))),
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", USE_TF="0", USE_FLAX="0")
    completed = subprocess.run([sys.executable, "-B", "-s", "-c", _CAPACITY_REPLAY],
        cwd=source, env=environment, input=json.dumps(request, allow_nan=False),
        text=True, capture_output=True, check=False, timeout=300)
    if completed.returncode != 0:
        stderr_sha256 = hashlib.sha256(completed.stderr.encode()).hexdigest()
        raise ValueError(f"isolated capacity replay failed (exit={completed.returncode}, stderr_sha256={stderr_sha256})")
    try:
        envelope = json.loads(completed.stdout, object_pairs_hook=_unique_json_object,
                              parse_constant=_invalid_json_constant)
    except (ValueError, TypeError) as error:
        raise ValueError("isolated capacity replay returned invalid JSON") from error
    expected = {"schema": "scale72-capacity-replay-subprocess/v1",
        "resolved_manifest_sha256": source_proof["resolved_manifest_sha256"],
        "verifier_sha256": request["verifier_sha256"],
        "capacity_done_sha256": source_proof["capacity_done_sha256"], "cuda_initialized": False}
    if (not isinstance(envelope, dict) or set(envelope) != set(expected) | {"proof"}
            or any(type(envelope[key]) is not type(value) or envelope[key] != value for key, value in expected.items())
            or not isinstance(envelope["proof"], dict)):
        raise ValueError("isolated capacity replay source/terminal binding differs")
    proof = envelope["proof"]
    receipts = proof.get("capacity_budget_receipts")
    if (proof.get("capacity_done_sha256") != source_proof["capacity_done_sha256"]
            or proof.get("capacity_only") is not True or not isinstance(receipts, dict)
            or set(receipts) != {str(budget) for budget in BUDGETS}
            or any(not isinstance(item, dict) or set(item) != {"done_sha256", "result_sha256"}
                   or not all(_is_sha256(value) for value in item.values()) for item in receipts.values())):
        raise ValueError("isolated capacity replay proof or five-budget receipt differs")
    # JSON object keys are strings; retain the existing in-process verifier ABI.
    proof["capacity_budget_receipts"] = {int(budget): item for budget, item in receipts.items()}
    if verify_resolved_source_bundle(config=config, source_resolved=source_proof)[0] != checked:
        raise ValueError("capacity replay source changed during subprocess verification")
    return proof


def _validate_runtime_binding(binding: Any) -> None:
    if not isinstance(binding, Mapping):
        raise ValueError("training runtime binding is missing")
    mlp = binding.get("qwen_mlp")
    attention = binding.get("attention_recompute")
    vjp_policy = binding.get("detached_cache_vjp_policy")
    vjp_counters = binding.get("detached_cache_vjp_counters")
    placement = target_device_map()
    if (binding.get("source_device_map") != {"": 0}
            or binding.get("source_parameter_devices") != ["cuda:0"]
            or binding.get("expected_target_device_map") != placement
            or binding.get("actual_target_device_map") != placement
            or binding.get("prepared_target_runtime_config") != TARGET_RUNTIME_CONFIG
            or binding.get("actual_target_runtime_config") != TARGET_RUNTIME_CONFIG
            or binding.get("bf16_reduced_precision_reduction") is not True
            or binding.get("placement_change_only") is not True
            or not isinstance(mlp, Mapping)
            or mlp.get("layers") != 80
            or mlp.get("chunk_wrapper_installed") is not False
            or mlp.get("core_forward_sha256") != "03df2d7685cf8446594448cbd33ef676a2b088779d99d9803abe3bed2ec7ad9b"
            or mlp.get("class_source_sha256") != "b730c73312e802d9d8b7234a5bf789ee8b1737bd85909f6d910550f51fcedbbf"
            or not isinstance(attention, Mapping)
            or attention.get("registered") is not True
            or attention.get("mask_is_sdpa_mask") is not True
            or attention.get("module_source_sha256") != "1e6054688156ebcd0cbe54ba07aaab5e0174e24ac588be1e161f3b809981dde3"):
        raise ValueError("training rebalanced native runtime binding differs")
    if not _same_json(vjp_policy, VJP_POLICY) or not _same_json(vjp_counters, {
        "receiver_backward_calls": 0,
        "receiver_leaf_groups": 0,
        "receiver_leaf_tensors": 0,
        "cotangent_tensors_cpu": 0,
        "mapper_replay_chunks": 0,
        "mapper_vjp_calls": 0,
        "live_mapper_chunks": 0,
        "max_live_mapper_chunks": 0,
    }):
        raise ValueError("training detached-cache VJP runtime binding differs")
    layers = mlp.get("hooked_original_forward_layers")
    if not isinstance(layers, list) or len(layers) != 80:
        raise ValueError("training native MLP coverage differs")
    for index, layer in enumerate(layers):
        if (not isinstance(layer, Mapping) or layer.get("layer") != index
                or layer.get("device") != placement[f"model.layers.{index}"]
                or layer.get("original_forward") != "Qwen2MLP.forward"
                or not isinstance(layer.get("hook"), str) or not layer["hook"]):
            raise ValueError("training native MLP layer binding differs")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def hash_json(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _same_json(value: Any, expected: Any) -> bool:
    try:
        return json.dumps(value, sort_keys=True, allow_nan=False) == json.dumps(expected, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError):
        return False


def _update_input(value: Mapping[str, Any], budget: int) -> dict[str, Any]:
    result = {key: value.get(key) for key in UPDATE_INPUT_FIELDS}
    if (not _is_sha256(result["base_id_sha256"])
            or result["context_names"] != list(CONTEXT_ORDER)
            or not isinstance(result["source_tokens"], list) or len(result["source_tokens"]) != 4
            or any(type(n) is not int or not 0 < n <= 131072 for n in result["source_tokens"])
            or not isinstance(result["target_prefix_tokens"], list) or len(result["target_prefix_tokens"]) != 4
            or any(type(n) is not int or not 0 < n <= budget - 9 for n in result["target_prefix_tokens"])):
        raise ValueError("training update input identity/context/geometry differs")
    return result


def load_prepared_update_geometry(
    config: Mapping[str, Any], cpu_proof: Mapping[str, Any],
) -> tuple[dict[tuple[str, int], list[dict[str, Any]]], dict[str, str], dict[Path, str]]:
    """Join train/smoke metadata to the already admitted preparation, without final reads."""
    root = Path(config["root"])
    preparation = Path(config["preparation_arguments"]["preparation"])
    freshness = Path(config["preparation_arguments"]["audit"])
    if (preparation != root / "preparation-v4" or preparation.resolve() != preparation
            or freshness != root / "freshness-proof-v2" or freshness.resolve() != freshness
            or any((folder / "FAILED.json").exists() for folder in (preparation, freshness))):
        raise ValueError("prepared training input namespace/completion differs")
    snapshots: dict[Path, str] = {}
    for folder, key in ((preparation, "preparation_done_sha256"), (freshness, "freshness_done_sha256")):
        path, digest = folder / "DONE.json", cpu_proof.get(key)
        _require_receipt_pin(path, digest)
        assert isinstance(digest, str)
        snapshots[path] = digest
    done = _read_json(preparation / "DONE.json")
    if (done.get("status") != "prepared_pending_freshness" or done.get("training_admissible") is not False
            or not _is_sha256(done.get("config_sha256")) or not _is_sha256(done.get("projection_sha256"))):
        raise ValueError("prepared training input terminal differs")
    snapshots.update({preparation / "config.json": done["config_sha256"],
                      preparation / "projection.json": done["projection_sha256"]})
    for path, digest in snapshots.items():
        _require_receipt_pin(path, digest)
    projection = _read_json(preparation / "projection.json")
    private = done.get("private_artifacts_sha256")
    identities = projection.get("identities")
    if (not isinstance(private, dict) or set(private) != {
            f"private/{split}-cases.jsonl" for split in ("smoke", "train", "development", "final")}
            or not all(_is_sha256(digest) for digest in private.values())
            or projection.get("private_artifacts_sha256") != private
            or projection.get("config_sha256") != done["config_sha256"]
            or not isinstance(identities, list)
            or projection.get("identity_projection_sha256") != hash_json(identities)
            or done.get("identity_projection_sha256") != projection["identity_projection_sha256"]):
        raise ValueError("prepared training identity/private-file projection differs")
    expected: dict[tuple[str, int], list[dict[str, Any]]] = {}
    seen_hashes: set[str] = set()
    for split, count in (("smoke", 2), ("train", 64)):
        selected = [item for item in identities if isinstance(item, dict) and item.get("split") == split]
        if (len(selected) != count or [item.get("base_index") for item in selected] != list(range(count))
                or any(type(item.get("base_index")) is not int or not _is_sha256(item.get("base_id_sha256"))
                       for item in selected)):
            raise ValueError("prepared training identity product differs")
        base_hashes = [item["base_id_sha256"] for item in selected]
        if len(set(base_hashes)) != count or seen_hashes.intersection(base_hashes):
            raise ValueError("prepared train/smoke bases are not distinct")
        seen_hashes.update(base_hashes)
        path = preparation / "private" / f"{split}-cases.jsonl"
        if path.parent.resolve() != path.parent:
            raise ValueError("prepared train/smoke path escapes its namespace")
        snapshots[path] = private[f"private/{split}-cases.jsonl"]
        _require_receipt_pin(path, snapshots[path])
        groups: dict[int, dict[str, list[dict[str, Any]]]] = {budget: {} for budget in BUDGETS}
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for line in stream:
                digest.update(line)
                case = json.loads(line)
                if not isinstance(case, dict):
                    raise ValueError("prepared training case metadata differs")
                budget, index, base = case.get("total_token_budget"), case.get("base_index"), case.get("base_id")
                if (case.get("split") != split or type(budget) is not int or budget not in BUDGETS
                        or type(case.get("bucket")) is not int or case["bucket"] != budget
                        or type(index) is not int or not 0 <= index < count or not isinstance(base, str)
                        or hashlib.sha256(base.encode()).hexdigest() != base_hashes[index]
                        or type(case.get("max_question_suffix_tokens")) is not int
                        or case["max_question_suffix_tokens"] <= 0
                        or type(case.get("target_prefix_tokens")) is not int
                        or type(case.get("max_new_tokens")) is not int or case["max_new_tokens"] != 8
                        or type(case.get("unused_budget_tokens")) is not int
                        or case["unused_budget_tokens"] < 0
                        or case["unused_budget_tokens"] != budget - case["target_prefix_tokens"]
                        - case["max_question_suffix_tokens"] - 8):
                    raise ValueError("prepared training case identity/budget differs")
                # Retain only scalar/hash metadata. Text/questions/tokens stay on this host.
                groups[budget].setdefault(base_hashes[index], []).append({
                    "context_name": case.get("context_name"), "source_tokens": case.get("source_tokens"),
                    "target_prefix_tokens": case["target_prefix_tokens"]})
        if digest.hexdigest() != snapshots[path]:
            raise ValueError("prepared training private file changed while reading")
        for budget, by_base in groups.items():
            if list(by_base) != base_hashes:
                raise ValueError("prepared training base order/coverage differs")
            updates = [_update_input({"base_id_sha256": base,
                "context_names": [row["context_name"] for row in contexts],
                "source_tokens": [row["source_tokens"] for row in contexts],
                "target_prefix_tokens": [row["target_prefix_tokens"] for row in contexts]}, budget)
                for base, contexts in by_base.items()]
            expected[(split, budget)] = updates[:1] if split == "smoke" else updates
    bindings = {"config_sha256": done["config_sha256"], "projection_sha256": done["projection_sha256"],
                "preparation_done_sha256": cpu_proof["preparation_done_sha256"],
                "freshness_done_sha256": cpu_proof["freshness_done_sha256"]}
    return expected, bindings, snapshots


def tensor_sha256(tensor: torch.Tensor) -> str:
    raw = tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"required immutable JSON is absent: {path}")
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"JSON object required: {path}")
    return value


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _finite_state(state: Mapping[str, torch.Tensor]) -> bool:
    return all(
        not tensor.is_floating_point() or bool(torch.isfinite(tensor).all())
        for tensor in state.values()
    )


def _load_parent(path: Path, expected_sha256: str) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file() or sha256_file(path) != expected_sha256:
        raise ValueError("selected parent bytes differ")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or set(payload) != PARENT_FIELDS:
        raise ValueError("selected parent payload schema differs")
    state = payload.get("state_dict")
    if (
        payload.get("step") != 512
        or payload.get("rank") != 64
        or payload.get("alignment") != "overlap"
        or not isinstance(payload.get("source"), str)
        or not isinstance(payload.get("target"), str)
        or not isinstance(payload.get("config"), Mapping)
        or not isinstance(state, Mapping)
        or set(TRAINABLE_FIELDS) - set(state)
        or any(not isinstance(name, str) or not isinstance(tensor, torch.Tensor) for name, tensor in state.items())
        or not _finite_state(state)
    ):
        raise ValueError("selected parent metadata or state differs")
    return payload


def verify_selected_parent_transfer(parent: Path) -> dict[str, Any]:
    """Validate the pinned user authorization and selected-file transfer chain."""

    approval_path = parent.parent / "USER-APPROVAL.json"
    receipt_path = parent.parent / "TRANSFER-VERIFIED.json"
    if (
        str(parent) != PARENT_DESTINATION_PATH
        or parent.is_symlink()
        or not approval_path.is_file()
        or approval_path.is_symlink()
        or sha256_file(approval_path) != USER_APPROVAL_SHA256
        or not receipt_path.is_file()
        or receipt_path.is_symlink()
        or sha256_file(receipt_path) != TRANSFER_RECEIPT_SHA256
    ):
        raise ValueError("selected parent authorization/transfer files differ")
    approval = _read_json(approval_path)
    receipt = _read_json(receipt_path)
    approval_fields = {
        "recorded_at", "user_message", "responding_to", "source_host",
        "destination_host", "authorized_source_manifest_sha256",
        "authorized_parent_source", "authorized_parent_destination",
        "authorized_parent_bytes", "authorized_parent_sha256", "scope", "choice",
        "prior_automatic_review_denials_disclosed",
    }
    receipt_fields = {
        "schema", "status", "source_host", "destination_host", "source_path",
        "destination_path", "bytes", "sha256", "approval_sha256",
        "source_verified_epoch", "destination_verified_epoch", "source_preserved",
        "transfer_method", "destination_machine_sha256", "mode",
    }
    epochs = (receipt.get("source_verified_epoch"), receipt.get("destination_verified_epoch"))
    if (
        set(approval) != approval_fields
        or isinstance(approval.get("recorded_at"), bool)
        or not isinstance(approval.get("recorded_at"), (int, float))
        or not math.isfinite(float(approval["recorded_at"]))
        or approval["recorded_at"] <= 0
        or approval.get("user_message") != "start it all"
        or approval.get("source_host") != PARENT_SOURCE_HOST
        or approval.get("destination_host") != PARENT_DESTINATION_HOST
        or approval.get("authorized_source_manifest_sha256") != PARENT_AUTHORIZED_SOURCE_MANIFEST_SHA256
        or approval.get("authorized_parent_source") != PARENT_SOURCE_PATH
        or approval.get("authorized_parent_destination") != PARENT_DESTINATION_PATH
        or approval.get("authorized_parent_bytes") != PARENT_BYTES
        or approval.get("authorized_parent_sha256") != PARENT_SHA256
        or approval.get("choice") != "selected_mapper_continuations"
        or approval.get("prior_automatic_review_denials_disclosed") is not True
        or set(receipt) != receipt_fields
        or receipt.get("schema") != "selected-parent-transfer-v1"
        or receipt.get("status") != "complete"
        or receipt.get("source_host") != PARENT_SOURCE_HOST
        or receipt.get("destination_host") != PARENT_DESTINATION_HOST
        or receipt.get("source_path") != PARENT_SOURCE_PATH
        or receipt.get("destination_path") != PARENT_DESTINATION_PATH
        or receipt.get("bytes") != PARENT_BYTES
        or receipt.get("sha256") != PARENT_SHA256
        or receipt.get("approval_sha256") != USER_APPROVAL_SHA256
        or any(isinstance(epoch, bool) or not isinstance(epoch, (int, float)) or not math.isfinite(float(epoch)) or epoch <= 0 for epoch in epochs)
        or receipt.get("source_preserved") is not True
        or receipt.get("transfer_method") != "scp-3-selected-file-only"
        or receipt.get("destination_machine_sha256") != A100_MACHINE_SHA256
        or receipt.get("mode") != "0400"
        or not parent.is_file()
        or parent.stat().st_size != PARENT_BYTES
        or stat.S_IMODE(parent.stat().st_mode) != 0o400
        or sha256_file(parent) != PARENT_SHA256
    ):
        raise ValueError("selected parent authorization/transfer contract differs")
    return {
        "approval_sha256": USER_APPROVAL_SHA256,
        "transfer_receipt_sha256": TRANSFER_RECEIPT_SHA256,
        "parent_sha256": PARENT_SHA256,
    }


def verify_resolved_source_bundle(
    *, config: Mapping[str, Any], source_resolved: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, str]]:
    """Rehash the fixed template and resolved source; allow only the capacity pin edit."""

    template = Path(str(config.get("template")))
    resolved = Path(str(config.get("resolved_source")))
    template_manifest_path = template / "source-manifest.json"
    resolved_manifest_path = resolved / "source-manifest.json"
    if (
        template.is_symlink()
        or resolved.is_symlink()
        or not template.is_dir()
        or not resolved.is_dir()
        or sha256_file(template_manifest_path) != TEMPLATE_MANIFEST_SHA256
    ):
        raise ValueError("fixed template or resolved source namespace differs")
    template_manifest = _read_json(template_manifest_path)
    resolved_manifest = _read_json(resolved_manifest_path)
    template_files = template_manifest.get("files")
    resolved_files = resolved_manifest.get("files")
    capacity_done = resolved_manifest.get("capacity_done_sha256")
    if (
        template_manifest.get("version") != "training-template-v8"
        or not isinstance(template_files, Mapping)
        or resolved_manifest.get("version") != "training-src-v8-resolved"
        or resolved_manifest.get("template_manifest_sha256") != TEMPLATE_MANIFEST_SHA256
        or not _is_sha256(capacity_done)
        or capacity_done != COMPLETED_CAPACITY_DONE_SHA256
        or source_resolved.get("capacity_done_sha256") != capacity_done
        or not isinstance(resolved_files, Mapping)
        or set(resolved_files) != set(template_files)
        or sha256_file(resolved_manifest_path) != source_resolved.get("resolved_manifest_sha256")
    ):
        raise ValueError("template/resolved source manifest contract differs")
    actual_files = {
        str(path.relative_to(resolved))
        for path in resolved.rglob("*")
        if path.is_file() or path.is_symlink()
    }
    if actual_files != set(resolved_files) | {"source-manifest.json"}:
        raise ValueError("resolved source contains missing or unexpected files")
    sentinel = "CAPACITY_DONE_SHA256: str | None = None"
    replacement = f'CAPACITY_DONE_SHA256: str | None = "{capacity_done}"'
    for relative, expected_template_sha in template_files.items():
        if not isinstance(relative, str) or not _is_sha256(expected_template_sha):
            raise ValueError("template source inventory differs")
        template_path = template / relative
        resolved_path = resolved / relative
        if (
            Path(relative).is_absolute()
            or ".." in Path(relative).parts
            or template_path.is_symlink()
            or resolved_path.is_symlink()
            or not template_path.is_file()
            or not resolved_path.is_file()
            or sha256_file(template_path) != expected_template_sha
            or sha256_file(resolved_path) != resolved_files[relative]
        ):
            raise ValueError(f"source bytes differ: {relative}")
        template_bytes = template_path.read_bytes()
        resolved_bytes = resolved_path.read_bytes()
        if relative == "verify_training_capacity_v4.py":
            if expected_template_sha != CAPACITY_VERIFIER_SHA256:
                raise ValueError("fixed capacity verifier source pin differs")
            template_text = template_bytes.decode()
            resolved_text = resolved_bytes.decode()
            if template_text.count(sentinel) != 1 or resolved_text.count(replacement) != 1:
                raise ValueError("capacity verifier literal inventory differs")
            if resolved_text.replace(replacement, sentinel) != template_text:
                raise ValueError("capacity verifier changed beyond the admitted DONE literal")
        elif resolved_bytes != template_bytes:
            raise ValueError(f"resolved source changed from fixed template: {relative}")
    provenance = {
        basename: str(resolved_files[relative])
        for basename, relative in RUNTIME_SOURCE_PATHS.items()
    }
    return resolved_manifest, provenance


def verify_capacity_done_chain(
    *,
    resolved_manifest: Mapping[str, Any],
    source_resolved: Mapping[str, Any],
    cpu_proof: Mapping[str, Any],
    launch_receipt: Mapping[str, Any],
    arm_capacity_policy: Mapping[str, Any],
    capacity_done_path: Path,
) -> str:
    """Require one real capacity terminal digest across every admission layer."""

    expected = resolved_manifest.get("capacity_done_sha256")
    values = (
        source_resolved.get("capacity_done_sha256"),
        cpu_proof.get("capacity_done_sha256"),
        launch_receipt.get("capacity_done_sha256"),
        arm_capacity_policy.get("capacity_done_sha256"),
    )
    if (
        not _is_sha256(expected)
        or any(value != expected for value in values)
        or capacity_done_path.is_symlink()
        or not capacity_done_path.is_file()
        or sha256_file(capacity_done_path) != expected
    ):
        raise ValueError("capacity DONE digest differs across the training admission chain")
    assert isinstance(expected, str)
    return expected


def _verify_checkpoint(
    path: Path,
    *,
    expected_sha256: str,
    expected_parent_sha256: str,
    expected_update: int,
    expected_budget: int,
    expected_state: Mapping[str, torch.Tensor],
) -> dict[str, str]:
    if path.is_symlink() or not path.is_file() or sha256_file(path) != expected_sha256:
        raise ValueError(f"checkpoint bytes differ: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    expected_fields = {"schema_version", "parent_sha256", "update", "budget", "state_dict"}
    state = payload.get("state_dict") if isinstance(payload, Mapping) else None
    if (
        not isinstance(payload, Mapping)
        or set(payload) != expected_fields
        or payload.get("schema_version") != TRAINING_SCHEMA
        or payload.get("parent_sha256") != expected_parent_sha256
        or type(payload.get("update")) is not int or payload["update"] != expected_update
        or type(payload.get("budget")) is not int or payload["budget"] != expected_budget
        or not isinstance(state, Mapping)
        or set(state) != TRAINABLE_FIELDS
    ):
        raise ValueError(f"checkpoint contract differs: {path}")
    for name in sorted(TRAINABLE_FIELDS):
        tensor = state[name]
        if (
            not isinstance(tensor, torch.Tensor)
            or tuple(tensor.shape) != tuple(expected_state[name].shape)
            or tensor.dtype != expected_state[name].dtype
            or (tensor.is_floating_point() and not bool(torch.isfinite(tensor).all()))
        ):
            raise ValueError(f"checkpoint tensor differs: {path}:{name}")
    return {name: tensor_sha256(state[name]) for name in sorted(TRAINABLE_FIELDS)}


def _validate_state_report(report: Any, *, require_changed: bool = False) -> None:
    if (
        not isinstance(report, Mapping)
        or report.get("all_floating_state_finite") is not True
        or report.get("frozen_state_bit_identical") is not True
        or not isinstance(report.get("frozen_state_sha256"), Mapping)
        or not isinstance(report.get("trainable_state_sha256"), Mapping)
        or set(report["trainable_state_sha256"]) != TRAINABLE_FIELDS
        or any(not _is_sha256(value) for value in report["frozen_state_sha256"].values())
        or any(not _is_sha256(value) for value in report["trainable_state_sha256"].values())
    ):
        raise ValueError("mapper state receipt differs")
    if require_changed and not report["frozen_state_bit_identical"]:
        raise ValueError("frozen mapper state changed")


@dataclass(frozen=True)
class AdmittedArm:
    budget: int
    checkpoint_path: Path
    checkpoint_sha256: str
    done_sha256: str
    parent_sha256: str
    source_provenance_sha256: str
    residual_state_sha256: Mapping[str, str]
    update_rows_sha256: str

    def public_proof(self) -> dict[str, Any]:
        return {
            "budget": self.budget,
            "checkpoint_sha256": self.checkpoint_sha256,
            "done_sha256": self.done_sha256,
            "parent_sha256": self.parent_sha256,
            "source_provenance_sha256": self.source_provenance_sha256,
            "residual_state_sha256": dict(self.residual_state_sha256),
            "update_rows_sha256": self.update_rows_sha256,
        }


@dataclass(frozen=True)
class CampaignAdmission:
    parent_path: Path
    parent_sha256: str
    controller_done_sha256: str
    supervisor_done_sha256: str
    deployment_config_sha256: str
    arms: Mapping[int, AdmittedArm]
    training_launch_receipt_sha256: str
    capacity_done_sha256: str

    def public_proof(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA,
            "parent_sha256": self.parent_sha256,
            "controller_done_sha256": self.controller_done_sha256,
            "supervisor_done_sha256": self.supervisor_done_sha256,
            "deployment_config_sha256": self.deployment_config_sha256,
            "training_launch_receipt_sha256": self.training_launch_receipt_sha256,
            "capacity_done_sha256": self.capacity_done_sha256,
            "recipe": RECIPE,
            "arms": {str(budget): self.arms[budget].public_proof() for budget in BUDGETS},
        }


def verify_training_arm(
    arm_root: Path,
    *,
    budget: int,
    parent_sha256: str,
    parent_state: Mapping[str, torch.Tensor],
    expected_source_provenance: Mapping[str, str],
    expected_updates: Sequence[Mapping[str, Any]],
    mode: str = "train",
) -> AdmittedArm:
    """Verify a fixed phase: 64 training updates or one smoke update."""

    if (mode not in {"train", "smoke"} or budget not in BUDGETS
            or arm_root.name != f"{mode}-{budget:05d}" or arm_root.is_symlink()):
        raise ValueError("training arm budget or directory differs")
    updates = 64 if mode == "train" else 1
    if (len(expected_updates) != updates
            or any(not isinstance(item, Mapping) or set(item) != UPDATE_INPUT_FIELDS for item in expected_updates)
            or len({_update_input(item, budget)["base_id_sha256"] for item in expected_updates}) != updates):
        raise ValueError("prepared training update product differs")
    if (arm_root / "FAILED.json").exists() or (arm_root / "PARTIAL.json").exists():
        raise ValueError("training arm contains a failure/partial marker")
    reservation_path = arm_root / "RESERVED.json"
    models_path = arm_root / "MODELS.json"
    done_path = arm_root / "DONE.json"
    reservation = _read_json(reservation_path)
    models = _read_json(models_path)
    done = _read_json(done_path)
    provenance = reservation.get("runtime_source_provenance")
    capacity_policy = reservation.get("capacity_admission_policy")
    capacity = reservation.get("public_capacity")
    parent_transfer = reservation.get("parent_transfer")
    if (
        reservation.get("schema_version") != TRAINING_SCHEMA
        or reservation.get("mode") != mode
        or reservation.get("budget") != budget
        or reservation.get("token_chunk_size") != RECIPE["token_chunk_size"]
        or reservation.get("parent_sha256") != parent_sha256
        or provenance != dict(expected_source_provenance)
        or set(provenance or {}) != RUNTIME_SOURCE_FILES
        or any(not _is_sha256(value) for value in (provenance or {}).values())
        or (provenance or {}).get("run_training_v8.py") != TRAINING_RUNNER_SHA256
        or reservation.get("numerical_policy") != NUMERICAL_POLICY
        or reservation.get("execution_policy") != EXECUTION_POLICY
        or reservation.get("expected_target_device_map") != target_device_map()
        or not isinstance(capacity_policy, Mapping)
        or capacity_policy.get("capacity_runner_sha256") != CAPACITY_RUNNER_SHA256
        or capacity_policy.get("capacity_source_manifest_sha256") != CAPACITY_SOURCE_MANIFEST_SHA256
        or capacity_policy.get("canonical_qualification_done_sha256") != CANONICAL_QUALIFICATION_DONE_SHA256
        or capacity_policy.get("vjp_qualification_done_sha256") != VJP_QUALIFICATION_DONE_SHA256
        or not _is_sha256(capacity_policy.get("capacity_done_sha256"))
        or not isinstance(capacity, Mapping)
        or capacity.get("capacity_done_sha256") != capacity_policy.get("capacity_done_sha256")
        or not isinstance(parent_transfer, Mapping)
        or parent_transfer.get("parent_sha256") != parent_sha256
        or parent_transfer.get("choice") != "selected_mapper_continuations"
        or any(not _is_sha256(reservation.get(field)) for field in PREPARATION_RECEIPT_FIELDS)
    ):
        raise ValueError("training reservation differs")
    assert isinstance(provenance, Mapping)
    parent_metadata = models.get("parent_metadata")
    if (
        models.get("schema_version") != TRAINING_SCHEMA
        or models.get("reservation_sha256") != sha256_file(reservation_path)
        or models.get("runtime_source_provenance") != provenance
        or not isinstance(parent_metadata, Mapping)
        or parent_metadata.get("step") != 512
        or parent_metadata.get("rank") != 64
        or parent_metadata.get("alignment") != "overlap"
    ):
        raise ValueError("training model receipt differs")
    _validate_runtime_binding(models.get("runtime_binding"))
    _validate_state_report(models.get("state_before"))
    parent_frozen_hashes = {
        name: tensor_sha256(tensor)
        for name, tensor in parent_state.items()
        if name not in TRAINABLE_FIELDS
    }
    parent_residual_hashes = {
        name: tensor_sha256(parent_state[name]) for name in sorted(TRAINABLE_FIELDS)
    }
    if (
        models["state_before"]["frozen_state_sha256"] != parent_frozen_hashes
        or models["state_before"]["trainable_state_sha256"] != parent_residual_hashes
    ):
        raise ValueError("initial mapper state receipt differs from selected parent")

    update_paths = sorted((arm_root / "updates").glob("update-*.json"))
    checkpoint_paths = sorted((arm_root / "checkpoints").glob("update-*.pt"))
    expected_update_paths = [arm_root / "updates" / f"update-{i:05d}.json" for i in range(1, updates + 1)]
    expected_checkpoint_paths = [arm_root / "checkpoints" / f"update-{i:05d}.pt" for i in range(1, updates + 1)]
    if update_paths != expected_update_paths or checkpoint_paths != expected_checkpoint_paths:
        raise ValueError("training arm update/checkpoint inventory differs")

    rows: list[dict[str, Any]] = []
    residual_hashes: dict[str, str] | None = None
    for update, (row_path, checkpoint_path) in enumerate(
        zip(update_paths, checkpoint_paths, strict=True), start=1
    ):
        row = _read_json(row_path)
        if not _same_json(_update_input(row, budget), expected_updates[update - 1]):
            raise ValueError(f"training update differs from prepared input: {update}")
        if (
            row.get("schema_version") != TRAINING_SCHEMA
            or type(row.get("update")) is not int
            or row.get("update") != update
            or row.get("checkpoint") != f"checkpoints/update-{update:05d}.pt"
            or not _is_sha256(row.get("checkpoint_sha256"))
            or row.get("attention_recompute_counters") != ATTENTION_COUNTERS
            or not isinstance(row.get("attention_recompute_policy"), Mapping)
            or row["attention_recompute_policy"].get("schema") != "scale72-attention-recompute-policy/v1"
            or row["attention_recompute_policy"].get("alias") != "sdpa_recompute_kv"
            or row["attention_recompute_policy"].get("transformers_version") != "4.57.3"
            or row["attention_recompute_policy"].get("checkpoint_use_reentrant") is not False
            or row["attention_recompute_policy"].get("checkpoint_boundary") != "attention-interface-after-cache-update"
            or row["attention_recompute_policy"].get("scope") != "qwen-target-only"
            or row["attention_recompute_policy"].get("module_source_sha256") != provenance["attention_recompute_v1.py"]
            or any(type(count) is not int for count in row["attention_recompute_counters"].values())
            or not isinstance(row.get("context_names"), list)
            or len(row["context_names"]) != 4
            or not isinstance(row.get("source_tokens"), list)
            or len(row["source_tokens"]) != 4
            or not isinstance(row.get("target_prefix_tokens"), list)
            or len(row["target_prefix_tokens"]) != 4
            or not isinstance(row.get("objective"), Mapping)
            or row["objective"].get("contexts") != 4
            or row["objective"].get("questions") != 32
            or row["objective"].get("supervised_tokens") != 64
        ):
            raise ValueError(f"training update row differs: {update}")
        objective = row["objective"]
        expected_vjp = expected_vjp_counters(row["target_prefix_tokens"])
        if (
            not _same_json(row.get("detached_cache_vjp_policy"), VJP_POLICY)
            or not _same_json(row.get("detached_cache_vjp_counters"), expected_vjp)
            or row.get("runtime_binding_unchanged") is not True
        ):
            raise ValueError(f"training VJP update receipt differs: {update}")
        if (any(type(objective.get(key)) not in (int, float)
                or not math.isfinite(objective[key]) or objective[key] < 0
                for key in ("ce", "mse", "hinge", "loss", "gradient_norm"))
                or not math.isclose(objective["loss"], objective["ce"] + .05 * objective["mse"]
                                    + .1 * objective["hinge"], rel_tol=1e-9, abs_tol=1e-12)):
            raise ValueError(f"training objective receipt differs: {update}")
        _validate_state_report(row.get("post_step_state"))
        if row["post_step_state"]["frozen_state_sha256"] != parent_frozen_hashes:
            raise ValueError(f"frozen mapper state changed in update receipt: {update}")
        residual_hashes = _verify_checkpoint(
            checkpoint_path,
            expected_sha256=row["checkpoint_sha256"],
            expected_parent_sha256=parent_sha256,
            expected_update=update,
            expected_budget=budget,
            expected_state=parent_state,
        )
        if row["post_step_state"]["trainable_state_sha256"] != residual_hashes:
            raise ValueError(f"checkpoint state hashes differ from update row: {update}")
        rows.append(row)
    assert residual_hashes is not None
    if (
        done.get("schema_version") != TRAINING_SCHEMA
        or done.get("status") != "complete"
        or done.get("mode") != mode
        or done.get("budget") != budget
        or type(done.get("updates")) is not int
        or done.get("updates") != updates
        or done.get("reservation_sha256") != sha256_file(reservation_path)
        or done.get("models_sha256") != sha256_file(models_path)
        or done.get("final_checkpoint_sha256") != rows[-1]["checkpoint_sha256"]
        or done.get("runtime_source_provenance") != provenance
        or done.get("attention_recompute_updates_sha256")
        != hash_json([row["attention_recompute_counters"] for row in rows])
        or done.get("attention_recompute_policy") != rows[-1]["attention_recompute_policy"]
        or done.get("detached_cache_vjp_updates_sha256")
        != hash_json([row["detached_cache_vjp_counters"] for row in rows])
        or not _same_json(done.get("detached_cache_vjp_policy"), VJP_POLICY)
        or done.get("runtime_binding_unchanged") is not True
        or done.get("residual_state_changed") != {"down": True, "up": True}
        or done.get("numerical_policy") != reservation.get("numerical_policy")
        or done.get("execution_policy") != EXECUTION_POLICY
        or not isinstance(done.get("finished_at"), (int, float))
        or not math.isfinite(float(done["finished_at"]))
        or float(done["finished_at"]) <= float(reservation.get("started_at", math.inf))
    ):
        raise ValueError("training terminal receipt differs")
    _validate_state_report(done.get("state_after"), require_changed=True)
    if done["state_after"]["frozen_state_sha256"] != parent_frozen_hashes:
        raise ValueError("terminal frozen mapper state differs from selected parent")
    if done["state_after"]["trainable_state_sha256"] != residual_hashes:
        raise ValueError("terminal mapper state differs from update-64 checkpoint")
    if any(residual_hashes[name] == parent_residual_hashes[name] for name in TRAINABLE_FIELDS):
        raise ValueError("terminal residual did not change from the selected parent")
    return AdmittedArm(
        budget=budget,
        checkpoint_path=checkpoint_paths[-1],
        checkpoint_sha256=rows[-1]["checkpoint_sha256"],
        done_sha256=sha256_file(done_path),
        parent_sha256=parent_sha256,
        source_provenance_sha256=hash_json(provenance),
        residual_state_sha256=residual_hashes,
        update_rows_sha256=hash_json([sha256_file(path) for path in update_paths]),
    )


def required_production_evidence(
    campaign_root: Path,
    *,
    controller_done: Path,
    supervisor_done: Path,
    deployment_config: Path,
) -> list[str]:
    """List concrete absent evidence; no future terminal digest is invented."""

    paths: Sequence[Path] = (
        controller_done,
        supervisor_done,
        deployment_config,
        *(campaign_root / f"train-{budget:05d}" / "DONE.json" for budget in BUDGETS),
    )
    return [str(path) for path in paths if not path.is_file() or path.is_symlink()]


def admit_complete_campaign(
    campaign_root: Path,
    *,
    parent_path: Path,
    controller_done: Path,
    supervisor_done: Path,
    deployment_config: Path,
    expected_terminal_sha256: Mapping[str, str],
) -> CampaignAdmission:
    """Replay a complete chain anchored by externally verified terminal digests.

    The caller obtains the three terminal pins from root-verified evidence; this
    function never manufactures a trusted pin by hashing its own untrusted input.
    Only the named train/smoke case files are read for a preparation-bound
    metadata join. No evaluation cases, public model weights, or CUDA runtime
    are opened here.
    Selected-parent and residual tensors are checked in place on the executing
    host only, after source, capacity and terminal admission has passed.
    """
    if (set(expected_terminal_sha256) != TERMINAL_KEYS
            or any(not _is_sha256(value) for value in expected_terminal_sha256.values())):
        raise ValueError("three externally verified terminal receipt pins are required")
    if not all(
        _is_sha256(value)
        for value in (
            DEPLOYMENT_CONFIG_SHA256,
            TEMPLATE_MANIFEST_SHA256,
            CONTROLLER_SHA256,
        )
    ):
        raise RuntimeError("training checkpoint admission remains closed; deployment pins unresolved")
    assert isinstance(DEPLOYMENT_CONFIG_SHA256, str)
    assert isinstance(TEMPLATE_MANIFEST_SHA256, str)
    assert isinstance(CONTROLLER_SHA256, str)
    missing = required_production_evidence(
        campaign_root, controller_done=controller_done, supervisor_done=supervisor_done,
        deployment_config=deployment_config)
    if missing:
        raise RuntimeError("training checkpoint admission remains closed; missing: " + ", ".join(missing))
    _require_receipt_pin(deployment_config, DEPLOYMENT_CONFIG_SHA256)
    _require_receipt_pin(controller_done, expected_terminal_sha256["controller_done"])
    _require_receipt_pin(supervisor_done, expected_terminal_sha256["supervisor_done"])
    config = _read_json(deployment_config)
    root = Path(config["root"])
    resolved = Path(config["resolved_source"])
    controller_root = controller_done.parent
    supervisor_root = supervisor_done.parent
    expected_paths = {
        campaign_root: root / "mapper-training-v4",
        controller_root: root / "pending-training-controller-v4",
        supervisor_root: root / "mapper-training-supervisor-v4",
        resolved: root / "training-src-v8",
    }
    if (config.get("schema") != "pending-long-context-training-deployment/v4"
            or config.get("machine_sha256") != A100_MACHINE_SHA256
            or config.get("template_manifest_sha256") != TEMPLATE_MANIFEST_SHA256
            or config.get("capacity_done_sha256") != COMPLETED_CAPACITY_DONE_SHA256
            or any(actual != expected or actual.resolve() != actual for actual, expected in expected_paths.items())
            or config.get("training_output") != str(campaign_root)
            or config.get("training_supervisor") != str(supervisor_root)
            or config.get("parent_transfer_receipt") != str(parent_path.parent / "TRANSFER-VERIFIED.json")):
        raise ValueError("training deployment namespace/identity differs")
    for folder in (controller_root, supervisor_root, campaign_root, resolved):
        if any((folder / name).exists() for name in ("FAILED.json", "PARTIAL.json", "RESOLUTION-FAILED.json")):
            raise ValueError("training chain contains a failed or partial attempt")
    controller_source = root / "pending-training-controller-src-v4/pending_training_controller_v4.py"
    _require_receipt_pin(controller_source, CONTROLLER_SHA256)
    controller = _read_json(controller_done)
    predecessor_snapshots = verify_failed_predecessor(root, controller_source,
        controller_root / "FAILED-PREDECESSOR.json", controller.get("failed_predecessor_sha256"))
    supervisor = _read_json(supervisor_done)
    controller_reserved = _read_json(controller_root / "RESERVED.json")
    source_resolved_path = controller_root / "SOURCE-RESOLVED.json"
    cpu_admission_path = controller_root / "CPU-ADMISSION.json"
    capacity_terminal_path = controller_root / "CAPACITY-TERMINAL.json"
    source_resolved = _read_json(source_resolved_path)
    cpu_admission = _read_json(cpu_admission_path)
    capacity_terminal = _read_json(capacity_terminal_path)
    if (controller.get("schema") != CONTROLLER_SCHEMA
            or controller.get("status") != "training_supervisor_admitted"
            or controller_reserved.get("schema") != CONTROLLER_SCHEMA
            or controller_reserved.get("deployment_config_sha256") != DEPLOYMENT_CONFIG_SHA256
            or controller_reserved.get("template_manifest_sha256") != TEMPLATE_MANIFEST_SHA256
            or controller_reserved.get("capacity_launch_receipt_sha256") != config["capacity_launch_receipt_sha256"]
            or controller_reserved.get("gpu_work_launched") is not False
            or controller.get("source_resolved_sha256") != sha256_file(source_resolved_path)
            or controller.get("cpu_admission_sha256") != sha256_file(cpu_admission_path)
            or controller.get("capacity_terminal_sha256") != sha256_file(capacity_terminal_path)):
        raise ValueError("training controller terminal receipt differs")
    resolved_manifest, provenance = verify_resolved_source_bundle(config=config, source_resolved=source_resolved)
    capacity = replay_capacity(config, resolved_manifest)
    capacity_root = Path(config["capacity_root"])
    cap_supervisor = Path(config["capacity_supervisor"])
    cap_links = {
        "capacity_launch_receipt_sha256": Path(config["capacity_launch_receipt"]),
        "capacity_phase_manifest_sha256": Path(config["capacity_phase_manifest"]),
        "capacity_supervisor_reservation_sha256": cap_supervisor / "RESERVED.json",
        "capacity_supervisor_admitted_sha256": cap_supervisor / "ADMITTED.json",
        "capacity_worker_started_sha256": cap_supervisor / "public-capacity-started.json",
        "capacity_worker_exit_sha256": cap_supervisor / "public-capacity-exit.json",
        "capacity_supervisor_done_sha256": cap_supervisor / "DONE.json",
        "capacity_done_sha256": capacity_root / "DONE.json",
    }
    for key, path in cap_links.items():
        _require_receipt_pin(path, capacity_terminal.get(key))
    if (capacity_terminal.get("schema") != CONTROLLER_SCHEMA
            or capacity_terminal.get("capacity_processes_exited") is not True
            or capacity_terminal.get("capacity_done_sha256") != capacity["capacity_done_sha256"]
            or capacity_terminal.get("capacity_launch_receipt_sha256") != config["capacity_launch_receipt_sha256"]
            or capacity_terminal.get("capacity_phase_manifest_sha256") != config["capacity_phase_manifest_sha256"]
            or capacity_terminal.get("capacity_supervisor_pid") != config["capacity_supervisor_pid"]
            or capacity_terminal.get("capacity_worker_pid") != config["capacity_worker_pid"]
            or capacity_terminal.get("completed_budgets") != [
                {"budget": budget, **capacity["capacity_budget_receipts"][budget]} for budget in BUDGETS]
            or (cap_supervisor / "FAILED.json").exists()
            or _read_json(cap_supervisor / "DONE.json").get("phases") != 1):
        raise ValueError("capacity supervisor terminal binding differs")
    cap_exit = _read_json(cap_supervisor / "public-capacity-exit.json")
    if type(cap_exit.get("exit_code")) is not int or cap_exit["exit_code"] != 0:
        raise ValueError("capacity supervisor exit differs")
    _require_receipt_pin(Path(config["qualification_done"]), CANONICAL_QUALIFICATION_DONE_SHA256)

    cpu_proof = cpu_admission.get("proof")
    cpu_vjp = cpu_proof.get("vjp_qualification") if isinstance(cpu_proof, Mapping) else None
    diagnostic_path = controller_root / "CPU-ADMISSION-SUBPROCESS.json"
    _require_receipt_pin(diagnostic_path, cpu_admission.get("subprocess_diagnostic_sha256"))
    diagnostic = _read_json(diagnostic_path)
    if (not isinstance(cpu_proof, Mapping)
            or cpu_admission.get("schema") != CONTROLLER_SCHEMA
            or cpu_proof.get("qualification_configurations") != 12
            or cpu_proof.get("cuda_initialized") is not False
            or cpu_proof.get("execution_policy") != EXECUTION_POLICY
            or cpu_proof.get("resolved_manifest_sha256") != source_resolved.get("resolved_manifest_sha256")
            or cpu_proof.get("runtime_source_provenance") != provenance
            or not isinstance(cpu_vjp, Mapping)
            or cpu_vjp.get("done_sha256") != VJP_QUALIFICATION_DONE_SHA256
            or cpu_vjp.get("configurations") != 16
            or cpu_vjp.get("precisions") != ["fp32", "bf16"]
            or cpu_vjp.get("all_predeclared_configurations_passed") is not True
            or cpu_vjp.get("capacity_claimed") is not False
            or type(diagnostic.get("exit_code")) is not int or diagnostic["exit_code"] != 0
            or diagnostic.get("deployment_config_sha256") != DEPLOYMENT_CONFIG_SHA256
            or diagnostic.get("resolved_manifest_sha256") != source_resolved.get("resolved_manifest_sha256")
            or diagnostic.get("command") != cpu_admission.get("command")):
        raise ValueError("isolated controller CPU admission differs")
    for field in ("stdout", "stderr"):
        text = diagnostic.get(field)
        if (not isinstance(text, str) or hashlib.sha256(text.encode()).hexdigest() != diagnostic.get(field + "_sha256")
                or diagnostic.get(field + "_sha256") != cpu_admission.get(field + "_sha256")):
            raise ValueError("isolated CPU admission diagnostic hash differs")
    lines = [line for line in diagnostic["stdout"].splitlines() if line.strip()]
    if not lines or json.loads(lines[-1]) != cpu_proof:
        raise ValueError("isolated CPU admission output differs from saved proof")
    cpu_sources = cpu_proof.get("capacity_source_sha256")
    if not isinstance(cpu_sources, Mapping) or set(cpu_sources) != set(capacity["capacity_result_source_sha256"]):
        raise ValueError("controller CPU capacity source closure differs")
    for name, digest in capacity["capacity_result_source_sha256"].items():
        record = cpu_sources[name]
        if not isinstance(record, Mapping) or set(record) != {"path", "sha256"}:
            raise ValueError("controller CPU capacity source entry differs")
        historical = Path(capacity["capacity_result_source_inventory"][name]["path"])
        relative = historical.relative_to(Path(config["capacity_source"]).parent)
        if record["path"] != str(resolved / relative) or record["sha256"] != digest:
            raise ValueError("controller CPU capacity source namespace/digest differs")

    phases = config.get("phases")
    expected_names = [f"{mode}-{budget:05d}" for mode in ("smoke", "train") for budget in BUDGETS]
    if (not isinstance(phases, list) or len(phases) != 10
            or [phase.get("name") for phase in phases if isinstance(phase, Mapping)] != expected_names):
        raise ValueError("training deployment phase contract differs")
    phase_manifest_path = Path(config["training_phase_manifest"])
    launch_receipt_path = Path(config["training_launch_receipt"])
    _require_receipt_pin(launch_receipt_path, expected_terminal_sha256["training_launch_receipt"])
    phase_manifest = _read_json(phase_manifest_path)
    launch = _read_json(launch_receipt_path)
    super_reserved_path = supervisor_root / "RESERVED.json"
    super_admitted_path = supervisor_root / "ADMITTED.json"
    reserved, admitted = _read_json(super_reserved_path), _read_json(super_admitted_path)
    if (set(supervisor) != {"completed", "phases"} or type(supervisor.get("phases")) is not int
            or supervisor["phases"] != 10 or phase_manifest.get("phases") != phases
            or phase_manifest.get("source") != str(resolved)
            or phase_manifest.get("source_manifest_sha256") != source_resolved.get("resolved_manifest_sha256")
            or controller.get("training_phase_manifest_sha256") != sha256_file(phase_manifest_path)
            or controller.get("training_launch_receipt_sha256") != sha256_file(launch_receipt_path)
            or controller.get("training_supervisor_reservation_sha256") != sha256_file(super_reserved_path)
            or controller.get("training_supervisor_admitted_sha256") != sha256_file(super_admitted_path)
            or launch.get("schema") != CONTROLLER_SCHEMA or launch.get("one_attempt_only") is not True
            or launch.get("phases") != 10 or type(launch.get("pid")) is not int
            or launch["pid"] <= 0 or launch["pid"] != reserved.get("pid")
            or controller.get("training_supervisor_pid") != launch["pid"]
            or reserved.get("phase_manifest_sha256") != sha256_file(phase_manifest_path)
            or launch.get("phase_manifest_sha256") != sha256_file(phase_manifest_path)
            or reserved.get("source_manifest_sha256") != source_resolved.get("resolved_manifest_sha256")
            or launch.get("source_manifest_sha256") != source_resolved.get("resolved_manifest_sha256")):
        raise ValueError("training supervisor terminal chain differs")
    supervisor_module = _load_pinned_python(resolved / "gpu_lease_supervisor.py",
                                          resolved_manifest["files"]["gpu_lease_supervisor.py"])
    supervisor_module.verify_gpu_rows(admitted.get("gpus"), admitted.get("processes"))
    lock_inodes = admitted.get("lock_inodes")
    expected_locks = {str(root / "campaign.lock"), *[f"/tmp/onetriangle-gpu-{i}.lock" for i in range(8)]}
    if (not isinstance(lock_inodes, Mapping) or set(lock_inodes) != expected_locks
            or any(type(value) is not int or value <= 0 for value in lock_inodes.values())):
        raise ValueError("training supervisor lease receipt differs")
    previous_end = _timestamp(admitted.get("time"))
    if (_timestamp(reserved.get("started")) > previous_end
            or _timestamp(launch.get("started")) > previous_end
            or _timestamp(controller.get("completed")) < previous_end):
        raise ValueError("training launch chronology differs")
    for name, phase in zip(expected_names, phases, strict=True):
        started = _read_json(supervisor_root / f"{name}-started.json")
        exited = _read_json(supervisor_root / f"{name}-exit.json")
        if (started.get("command") != phase.get("command")
                or type(started.get("pid")) is not int or started["pid"] <= 0
                or type(exited.get("exit_code")) is not int or exited["exit_code"] != 0
                or _timestamp(started.get("started")) < previous_end
                or _timestamp(exited.get("ended")) < _timestamp(started.get("started"))):
            raise ValueError(f"training supervisor phase differs: {name}")
        terminal = _read_json(campaign_root / name / "DONE.json")
        if not _timestamp(started["started"]) <= _timestamp(terminal.get("finished_at")) <= _timestamp(exited["ended"]):
            raise ValueError(f"training phase completion falls outside worker lifetime: {name}")
        previous_end = _timestamp(exited["ended"])
    if _timestamp(supervisor.get("completed")) < max(previous_end, _timestamp(controller["completed"])):
        raise ValueError("training supervisor completion precedes its phases")

    expected_updates, preparation_bindings, preparation_snapshots = load_prepared_update_geometry(config, cpu_proof)
    verify_selected_parent_transfer(parent_path)
    parent = _load_parent(parent_path, PARENT_SHA256)
    parent_state = parent["state_dict"]
    common_lineage = None
    arms: dict[int, AdmittedArm] = {}
    for mode in ("smoke", "train"):
        for budget in BUDGETS:
            phase_root = campaign_root / f"{mode}-{budget:05d}"
            reservation = _read_json(phase_root / "RESERVED.json")
            if any(reservation.get(key) != digest for key, digest in preparation_bindings.items()):
                raise ValueError("training reservation differs from independently bound preparation")
            lineage = {field: reservation.get(field) for field in PREPARATION_RECEIPT_FIELDS}
            lineage.update({field: reservation.get(field) for field in (
                "parent_transfer", "capacity_admission_policy", "numerical_policy", "execution_policy")})
            if common_lineage is None:
                common_lineage = lineage
            elif lineage != common_lineage:
                raise ValueError("training phases do not share one preparation/capacity/parent lineage")
            if hash_json(reservation.get("public_capacity")) != hash_json(json.loads(json.dumps(capacity))):
                raise ValueError("training reservation differs from independently replayed capacity evidence")
            if (capacity.get("capacity_public_manifest_sha256") != reservation.get("public_model_manifest_sha256")
                    or capacity.get("capacity_target_runtime_config") != TARGET_RUNTIME_CONFIG
                    or capacity.get("capacity_target_placement") != target_device_map()
                    or capacity.get("capacity_allocator_policy") != EXECUTION_POLICY
                    or any(provenance.get(name) != digest for name, digest
                           in capacity["capacity_shared_helper_sha256"].items())):
                raise ValueError("training model/runtime helpers differ from capacity qualification")
            admitted_arm = verify_training_arm(phase_root, budget=budget, parent_sha256=PARENT_SHA256,
                parent_state=parent_state, expected_source_provenance=provenance,
                expected_updates=expected_updates[(mode, budget)], mode=mode)
            if mode == "train":
                arms[budget] = admitted_arm
    assert common_lineage is not None
    for path, digest in preparation_snapshots.items():
        _require_receipt_pin(path, digest)
    for path, digest in predecessor_snapshots.items():
        _require_receipt_pin(path, digest)
    if (cpu_proof.get("parent_transfer") != common_lineage["parent_transfer"]
            or cpu_proof.get("preparation_done_sha256") != common_lineage["preparation_done_sha256"]
            or cpu_proof.get("freshness_done_sha256") != common_lineage["freshness_done_sha256"]):
        raise ValueError("controller CPU admission differs from completed training phases")
    arm_capacity_policy = common_lineage["capacity_admission_policy"]
    if not isinstance(arm_capacity_policy, Mapping):
        raise ValueError("training arm capacity policy differs")
    capacity_done_hash = verify_capacity_done_chain(
        resolved_manifest=resolved_manifest, source_resolved=source_resolved,
        cpu_proof=cpu_proof, launch_receipt=launch,
        arm_capacity_policy=arm_capacity_policy,
        capacity_done_path=capacity_root / "DONE.json")
    # Rehash terminal anchors and source closure after the in-place tensor checks.
    verify_resolved_source_bundle(config=config, source_resolved=source_resolved)
    for key, path in (("controller_done", controller_done), ("supervisor_done", supervisor_done),
                      ("training_launch_receipt", launch_receipt_path)):
        _require_receipt_pin(path, expected_terminal_sha256[key])
    return CampaignAdmission(parent_path=parent_path, parent_sha256=PARENT_SHA256,
        controller_done_sha256=expected_terminal_sha256["controller_done"],
        supervisor_done_sha256=expected_terminal_sha256["supervisor_done"],
        deployment_config_sha256=DEPLOYMENT_CONFIG_SHA256, arms=arms,
        training_launch_receipt_sha256=expected_terminal_sha256["training_launch_receipt"],
        capacity_done_sha256=capacity_done_hash)


def reset_and_apply_configuration(
    mapper: torch.nn.Module,
    *,
    parent_path: Path,
    parent_sha256: str,
    arm: AdmittedArm | None,
) -> dict[str, Any]:
    """Reset the complete parent, then optionally overlay admitted down/up locally."""

    parent = _load_parent(parent_path, parent_sha256)
    parent_state = parent["state_dict"]
    actual = mapper.state_dict()
    if set(actual) != set(parent_state) or any(
        tuple(actual[name].shape) != tuple(parent_state[name].shape)
        or actual[name].dtype != parent_state[name].dtype
        for name in actual
    ):
        raise ValueError("mapper inventory or shape differs from selected parent")
    mapper.load_state_dict(parent_state, strict=True)
    reset_state = mapper.state_dict()
    parent_state_hashes = {name: tensor_sha256(tensor) for name, tensor in parent_state.items()}
    if {name: tensor_sha256(tensor) for name, tensor in reset_state.items()} != parent_state_hashes:
        raise RuntimeError("full selected-parent reset is not bit-identical")
    frozen_before = {
        name: tensor_sha256(tensor)
        for name, tensor in reset_state.items()
        if name not in TRAINABLE_FIELDS
    }
    parent_residual = {name: tensor_sha256(reset_state[name]) for name in sorted(TRAINABLE_FIELDS)}
    overlay_hashes: Mapping[str, str] | None = None
    if arm is not None:
        if arm.parent_sha256 != parent_sha256 or arm.budget not in BUDGETS:
            raise ValueError("admitted arm lineage differs")
        overlay_hashes = _verify_checkpoint(
            arm.checkpoint_path,
            expected_sha256=arm.checkpoint_sha256,
            expected_parent_sha256=parent_sha256,
            expected_update=64,
            expected_budget=arm.budget,
            expected_state=parent_state,
        )
        if dict(overlay_hashes) != dict(arm.residual_state_sha256):
            raise ValueError("admitted residual proof differs")
        checkpoint = torch.load(arm.checkpoint_path, map_location="cpu", weights_only=True)
        with torch.no_grad():
            for name in sorted(TRAINABLE_FIELDS):
                actual[name].copy_(checkpoint["state_dict"][name].to(device=actual[name].device, dtype=actual[name].dtype))
    final_state = mapper.state_dict()
    frozen_after = {
        name: tensor_sha256(tensor)
        for name, tensor in final_state.items()
        if name not in TRAINABLE_FIELDS
    }
    if frozen_after != frozen_before or not _finite_state(final_state):
        raise RuntimeError("frozen mapper state changed or final state is nonfinite")
    final_residual = {name: tensor_sha256(final_state[name]) for name in sorted(TRAINABLE_FIELDS)}
    if overlay_hashes is not None and final_residual != dict(overlay_hashes):
        raise RuntimeError("residual overlay differs after application")
    return {
        "schema_version": SCHEMA,
        "configuration": "untouched-parent" if arm is None else f"arm-train-{arm.budget:05d}",
        "parent_sha256": parent_sha256,
        "parent_residual_state_sha256": parent_residual,
        "residual_checkpoint_sha256": None if arm is None else arm.checkpoint_sha256,
        "residual_state_sha256": final_residual,
        "frozen_state_sha256": frozen_after,
        "frozen_state_unchanged": True,
        "full_parent_reset": True,
    }
