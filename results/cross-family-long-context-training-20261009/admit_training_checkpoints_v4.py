"""In-process admission and local overlay for completed direct v9 training arms.

This module deliberately does not read evaluation cases and never exports mapper
tensors.  It verifies the immutable training chain, then returns paths and
hashes that an executing-host evaluator may use to reset the selected parent
and apply one residual checkpoint locally.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import ast
import importlib
import hashlib
import json
import math
from pathlib import Path
import stat
import sys
from types import ModuleType
from typing import Any, Iterator, Mapping, Sequence

import torch


SCHEMA = "scale72-long-context-training-checkpoint-admission/v4"
TRAINING_SCHEMA = "scale72-long-context-training-run/v9"
DEPLOYMENT_SCHEMA = "direct-long-context-training-deployment/v5"
PARENT_SHA256 = "6862f4c1a5b83dfe325a73ba066155d4b8ba02c0af4d4667dcfe47124f03cad2"
DEPLOYMENT_CONFIG_SHA256: str | None = "ddd042fec07bacae425eeefd09c10b13a6479254f23c42b5adcbe9fa40ce66c2"
TEMPLATE_MANIFEST_SHA256: str | None = "2cddcfc43612d9c2c68b69555fa4b49f04a670c11f8b0929dfefa1046bcf5606"
TRAINING_RUNNER_SHA256: str | None = "9b4751d18acbbb2e974d39e6efda51827e495d64c42b16293f657d082ba05bde"
CAPACITY_VERIFIER_SHA256 = "4357192694bd133ed603dfe2313802366ec918cfe6678d50e545d298e1477768"
CAPACITY_RUNNER_SHA256 = "a9fce41a83bf8f7814855b5e9117f93bb16cce42d4a549c31c5ad663b21d4882"
CAPACITY_SOURCE_MANIFEST_SHA256 = "dacaa9ec955980e9f347eb4e8feb8100fe1944b18f5fa471403cc568a35f2858"
PARENT_AUTHORIZED_SOURCE_MANIFEST_SHA256 = "046693ee164ff2e629dfaa69e2ad0253e90bdb75ac2d7ad83d396e610d6cfb27"
SOURCE_MANIFEST_SHA256 = "a22129acdc5b4a61d81836d20cebccb0c166cb71ba4b3e4dccb0853965ff617c"
SOURCE_RESOLUTION_SHA256 = "59af50c8b956cf0c1755b0a1165d815bb2e50e6474782e6a7f8ab37c47080e38"
TRAINING_LAUNCH_SHA256 = "4af8900cd19adea4c22c89001eda994da98a908e4459ed559bce44668b166a35"
PHASE_MANIFEST_SHA256 = "460306aed346e37e8732ce9934c53a899b697101f1089787a0f777be91410901"
BUILDER_SHA256 = "bb17d0acda1c90ccc1d356b8455d90c2e697ec53345765dfd8dfe3b308389818"
DEPLOYER_SHA256 = "267f3837d66535ba0d2c07f76a656df8db36e21f4a358017de2c4e5aa0dd7778"
EIGHT_UPDATE_APPROVAL_SHA256 = "178d44a34b3481b39a388af33eb75166b8e60672043d0453396c5f6d417e8677"
SUPERVISOR_SHA256 = "ff98ab1b33f5f10673b1950451e18dfbef04ca687323bd3e62fe420bec94feb2"
ROOT = Path("/home/ubuntu/cross-family-long-context-training-20261009")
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
        "run_training_v9.py",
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
    "run_training_v9.py": "run_training_v9.py",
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
    "updates": 8,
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
TERMINAL_KEYS = frozenset({"source_resolution_receipt", "supervisor_done", "training_launch_receipt"})


STOP_SHA256 = {'pending-training-controller-launch-v4.json': 'c60e908d8b27ebe1dee13ca9a2e3f9b9f448a5b7f47fe2c728aa3bf6b929646b',
 'pending-training-controller-v4/CAPACITY-TERMINAL.json': '46d0ec856cfed1bcd3e83f0e71f70a3bd024f52d837ffafb53c7cf405c9348f8',
 'pending-training-controller-v4/FAILED-PREDECESSOR.json': 'b0e546adfc62374d109c7d801e44f830b66d47ac33bc414ef05c7915c4133068',
 'pending-training-controller-v4/FAILED.json': 'cc8407dc77d610cb0e8a631126078ff93fb87ee0ea423477fa1682644ea42886',
 'pending-training-controller-v4/SOURCE-RESOLVED.json': 'c91231951d7accaf7b8e09e5873944b4df41baea5320fc049fba9a406a7397aa',
 'pending-training-deployment-reserved-v4.json': '804cefbd3165c15b15234e5d53725cbed0a8448ef1a9cacc0b3fc6067f5063ff',
 'pending-training-template-preflight-v4.json': 'dc89328f3d3a1e1d51681867195e0da4ab183a8604c42eeaaa619823279c0645',
 'training-src-v8/source-manifest.json': '3d106e845b32af5c8488b58385b95cb6554b19476dd64f7dab93c829276c82a4',
 'user-cpu-stop-v4.json': 'f45d6c0ae79683ba0ba738b9158d70c344ed7f0b58a14887a8b7f964e7642cab'}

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


def require_recorded_process_exited(pid: Any, command: Any) -> dict[str, Any]:
    """Refuse the recorded live process; distinguish exit, zombies and PID reuse."""
    if type(pid) is not int or pid <= 0 or not isinstance(command, list) or len(command) < 2 \
            or any(not isinstance(item, str) or not item for item in command):
        raise ValueError("recorded process identity differs")
    folder = Path("/proc") / str(pid)
    result = {"pid": pid, "recorded_command_sha256": hash_json(command)}
    try:
        first = (folder / "stat").read_text()
        argv = [item.decode("utf-8", errors="surrogateescape")
                for item in (folder / "cmdline").read_bytes().split(b"\0") if item]
        second = (folder / "stat").read_text()
    except FileNotFoundError:
        return {**result, "status": "exited_proc_absent"}
    except OSError as error:
        raise ValueError("cannot verify recorded process exit") from error
    before, after = first.rsplit(")", 1)[-1].split(), second.rsplit(")", 1)[-1].split()
    # starttime is field 22, index 19 after the parenthesized comm (field 2).
    if len(before) < 20 or len(after) < 20 or before[19] != after[19]:
        raise ValueError("process identity changed while checking exit")
    state = after[0]
    if state in {"Z", "X", "x"}:
        return {**result, "status": "exited_zombie_or_dead", "observed_state": state}
    if not argv:
        raise ValueError("live process command is unavailable; exit is unproven")
    if argv == command:
        raise ValueError("recorded supervisor/worker has not exited")
    return {**result, "status": "pid_reused_by_unrelated_command", "observed_state": state,
            "observed_command_sha256": hash_json(argv)}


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


def verify_stopped_predecessor(root: Path, launch: Mapping[str, Any]) -> dict[Path, str]:
    """Bind preserved v4 stop and successful prior preflight, never a new controller."""
    if not _same_json(launch.get("stopped_predecessor_sha256"), STOP_SHA256):
        raise ValueError("stopped-v4 artifact map differs")
    snapshots = {root / name: digest for name, digest in STOP_SHA256.items()}
    for path, digest in snapshots.items():
        _require_receipt_pin(path, digest)
    stopped = _read_json(root / "user-cpu-stop-v4.json")
    failed = _read_json(root / "pending-training-controller-v4/FAILED.json")
    preflight = _read_json(root / "pending-training-template-preflight-v4.json")
    if (stopped.get("gpu_training_launch_exists") is not False
            or stopped.get("all_previous_outputs_preserved") is not True
            or failed.get("gpu_launch_receipt_exists") is not False
            or failed.get("status") != "failed_no_retry"
            or type(preflight.get("exit_code")) is not int or preflight["exit_code"] != 0
            or preflight.get("template_manifest_sha256") != TEMPLATE_MANIFEST_SHA256
            or preflight.get("actual_capacity_done_sha256") != COMPLETED_CAPACITY_DONE_SHA256
            or preflight.get("preparation_before_capacity_import") is not True):
        raise ValueError("preserved v4 stop/preflight semantics differ")
    for name in ("mapper-training-v4", "mapper-training-supervisor-v4", "mapper-training-launch-v4.json",
                 "mapper-training-phases-v4.json", "pending-training-controller-v4/DONE.json",
                 "pending-training-controller-v4/CPU-ADMISSION.json"):
        path = root / name
        if path.exists() or path.is_symlink():
            raise ValueError("stopped v4 attempt unexpectedly advanced")
    old_proof = _read_json(root / "pending-training-controller-v4/FAILED-PREDECESSOR.json")
    old_files = old_proof.get("artifact_sha256")
    if (not isinstance(old_files, dict) or len(old_files) != 8
            or old_proof.get("processes_exited") is not True
            or old_proof.get("phase_outputs_absent") is not True
            or old_proof.get("failure_before_phase_reservation") is not True):
        raise ValueError("preserved earlier failed-attempt proof differs")
    for name, digest in old_files.items():
        if not isinstance(name, str) or Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError("unsafe earlier failed-attempt artifact path")
        _require_receipt_pin(root / name, digest)
        snapshots[root / name] = digest
    if ({path.name for path in (root / "mapper-training-v3").iterdir()} != {"RESERVED.json"}
            or {path.name for path in (root / "mapper-training-supervisor-v3").iterdir()} != {
                "RESERVED.json", "ADMITTED.json", "FAILED.json", "smoke-08192-started.json",
                "smoke-08192-exit.json", "smoke-08192.log"}):
        raise ValueError("earlier failed training attempt unexpectedly advanced")
    # Launch-time process exit is in pinned metadata; later PID reuse is not a new attempt.
    return snapshots


@contextmanager
def _isolated_training_modules(source: Path, manifest: Mapping[str, Any]) -> Iterator[None]:
    """Temporarily replace only public source modules, restoring exact prior state."""
    files = manifest["files"]
    roots = {Path(name).stem for name in files if "/" not in name and name.endswith(".py")}
    roots.update({"router", "research", "real_kv_transfer"})
    here = Path(__file__).resolve().parent
    def owned(name: str, module: Any) -> bool:
        if name.split(".", 1)[0] in roots:
            return True
        origin = getattr(module, "__file__", None)
        return isinstance(origin, str) and any(Path(origin).resolve().is_relative_to(folder)
                                               for folder in (source, here))
    before_modules = {name: module for name, module in sys.modules.copy().items() if owned(name, module)}
    before_path, before_bytecode = list(sys.path), sys.dont_write_bytecode
    before_cuda = torch.cuda.is_initialized()
    try:
        for name in before_modules:
            sys.modules.pop(name, None)
        sys.path[:] = [str(source), str(source / "research"), *before_path]
        sys.dont_write_bytecode = True
        importlib.invalidate_caches()
        yield
        for name, module in sys.modules.copy().items():
            if not owned(name, module):
                continue
            origin = getattr(module, "__file__", None)
            if origin is None:
                locations = getattr(module, "__path__", None)
                if not locations or any(not Path(item).resolve().is_relative_to(source) for item in locations):
                    raise ValueError(f"isolated source namespace has no verified origin: {name}")
                continue
            path = Path(origin).resolve()
            if (not path.is_relative_to(source) or path.is_symlink()
                    or files.get(path.relative_to(source).as_posix()) != sha256_file(path)):
                raise ValueError(f"isolated source module origin or bytes differ: {name}")
        if torch.cuda.is_initialized() != before_cuda:
            raise ValueError("metadata replay changed CUDA initialization state")
    finally:
        for name, module in sys.modules.copy().items():
            if owned(name, module):
                sys.modules.pop(name, None)
        sys.modules.update(before_modules)
        sys.path[:] = before_path
        sys.dont_write_bytecode = before_bytecode
        importlib.invalidate_caches()


def replay_worker_admission(
    config: Mapping[str, Any], resolved_manifest: Mapping[str, Any], source_resolved: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Reconstruct preparation then full capacity in this GPU worker, without child processes."""
    source = Path(config["source"])
    checked, _ = verify_resolved_source_bundle(config=config, source_resolved=source_resolved)
    if not _same_json(checked, resolved_manifest):
        raise ValueError("worker replay requires the verified resolved source")
    with _isolated_training_modules(source, resolved_manifest):
        trainer = importlib.import_module("run_training_v9")
        if (Path(trainer.__file__).resolve() != source / "run_training_v9.py"
                or sha256_file(Path(trainer.__file__)) != TRAINING_RUNNER_SHA256):
            raise ValueError("worker preparation source origin differs")
        arguments = config["preparation_arguments"]
        keys = {"preparation": "preparation", "audit": "audit", "public-manifest": "public_manifest",
            "preparer": "preparer_path", "source-manifest": "source_manifest", "selection": "selection_path",
            "selection-done": "selection_done", "selection-reservation": "selection_reservation",
            "selector-source": "selector_source"}
        trainer.verify_runtime_versions()
        trainer.verify_execution_policy()
        evidence = trainer.verify_preparation(**{target: Path(arguments[name]) for name, target in keys.items()},
            expected_auditor_sha256=arguments["expected-auditor-sha256"])
        verifier = importlib.import_module("verify_training_capacity_v4")
        path = source / "verify_training_capacity_v4.py"
        if (Path(verifier.__file__).resolve() != path or sha256_file(path) != resolved_manifest["files"][path.name]
                or verifier.CAPACITY_DONE_SHA256 != COMPLETED_CAPACITY_DONE_SHA256
                or verifier.CAPACITY_RUNNER_SHA256 != CAPACITY_RUNNER_SHA256
                or verifier.CAPACITY_SOURCE_MANIFEST_SHA256 != CAPACITY_SOURCE_MANIFEST_SHA256):
            raise ValueError("worker capacity verifier origin/pins differ")
        capacity = verifier.verify_training_capacity(**{
            name.replace("-", "_"): Path(arguments[name])
            for name in ("capacity-root", "capacity-source", "capacity-source-manifest")})
        verifier.verify_training_capacity_compatibility(capacity,
            current_source_inventory=evidence["admission_source_inventory"], training_config=evidence["config"],
            expected_target_placement=target_device_map(), execution_policy=EXECUTION_POLICY)
        # Copy only plain metadata across the temporary source namespace boundary.
        evidence = json.loads(json.dumps(evidence, allow_nan=False))
        capacity = json.loads(json.dumps(capacity, allow_nan=False))
    receipts = capacity.get("capacity_budget_receipts")
    if (capacity.get("capacity_done_sha256") != COMPLETED_CAPACITY_DONE_SHA256
            or capacity.get("capacity_only") is not True or not isinstance(receipts, dict)
            or set(receipts) != {str(budget) for budget in BUDGETS}
            or any(not isinstance(item, dict) or set(item) != {"done_sha256", "result_sha256"}
                   or not all(_is_sha256(value) for value in item.values()) for item in receipts.values())):
        raise ValueError("replayed complete capacity product differs")
    capacity["capacity_budget_receipts"] = {int(key): value for key, value in receipts.items()}
    if not _same_json(verify_resolved_source_bundle(config=config, source_resolved=source_resolved)[0], checked):
        raise ValueError("source changed during inline worker replay")
    return evidence, capacity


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
    config: Mapping[str, Any], preparation_proof: Mapping[str, Any],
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
        path, digest = folder / "DONE.json", preparation_proof.get(key)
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
            expected[(split, budget)] = updates
    bindings = {"config_sha256": done["config_sha256"], "projection_sha256": done["projection_sha256"],
                "preparation_done_sha256": preparation_proof["preparation_done_sha256"],
                "freshness_done_sha256": preparation_proof["freshness_done_sha256"]}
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
    if path.resolve() != path or path.is_symlink() or not path.is_file() or sha256_file(path) != expected_sha256:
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
        or parent.resolve() != parent
        or parent.parent.resolve() != parent.parent
        or parent.is_symlink()
        or not approval_path.is_file()
        or approval_path.resolve() != approval_path
        or approval_path.is_symlink()
        or sha256_file(approval_path) != USER_APPROVAL_SHA256
        or not receipt_path.is_file()
        or receipt_path.resolve() != receipt_path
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
    """Verify every donor byte, added trainer9, and the single AST-checked capacity literal."""
    root = Path(config["root"])
    template, resolved = root / "training-template-v8", Path(config["source"])
    if (root != ROOT or resolved != root / "training-src-v9"
            or template.resolve() != template or resolved.resolve() != resolved):
        raise ValueError("template/resolved source namespace differs")
    _require_receipt_pin(template / "source-manifest.json", TEMPLATE_MANIFEST_SHA256)
    _require_receipt_pin(resolved / "source-manifest.json", SOURCE_MANIFEST_SHA256)
    template_manifest = _read_json(template / "source-manifest.json")
    manifest = _read_json(resolved / "source-manifest.json")
    before, after = template_manifest.get("files"), manifest.get("files")
    if (template_manifest.get("version") != "training-template-v8" or not isinstance(before, dict)
            or manifest.get("version") != "training-src-v9-resolved" or not isinstance(after, dict)
            or set(after) != set(before) | {"run_training_v9.py"}
            or manifest.get("template_manifest_sha256") != TEMPLATE_MANIFEST_SHA256
            or manifest.get("capacity_done_sha256") != COMPLETED_CAPACITY_DONE_SHA256
            or after.get("run_training_v9.py") != TRAINING_RUNNER_SHA256
            or after.get("gpu_lease_supervisor.py") != SUPERVISOR_SHA256):
        raise ValueError("template/resolved source manifest contract differs")
    expected_proof = {"schema": DEPLOYMENT_SCHEMA, "template_manifest_sha256": TEMPLATE_MANIFEST_SHA256,
        "resolved_manifest_sha256": SOURCE_MANIFEST_SHA256, "capacity_done_sha256": COMPLETED_CAPACITY_DONE_SHA256,
        "files": len(after), "added_files_sha256": {"run_training_v9.py": TRAINING_RUNNER_SHA256},
        "capacity_verifier_ast_only_literal_change": True,
        "capacity_verifier": {"template_sha256": CAPACITY_VERIFIER_SHA256,
            "resolved_sha256": after["verify_training_capacity_v4.py"]},
        "donor_files_preserved_except_capacity_literal": True}
    if not _same_json(source_resolved, expected_proof):
        raise ValueError("direct source-resolution proof differs")
    for folder, files in ((template, before), (resolved, after)):
        actual = {str(path.relative_to(folder)) for path in folder.rglob("*") if path.is_file() or path.is_symlink()}
        if actual != set(files) | {"source-manifest.json"}:
            raise ValueError("public source inventory contains missing/extra files")
        for name, digest in files.items():
            if not isinstance(name, str) or Path(name).is_absolute() or ".." in Path(name).parts:
                raise ValueError("unsafe public source filename")
            _require_receipt_pin(folder / name, digest)
    sentinel = "CAPACITY_DONE_SHA256: str | None = None"
    replacement = f'CAPACITY_DONE_SHA256: str | None = "{COMPLETED_CAPACITY_DONE_SHA256}"'
    for name in before:
        original, changed = (template / name).read_bytes(), (resolved / name).read_bytes()
        if name != "verify_training_capacity_v4.py":
            if changed != original:
                raise ValueError(f"donor source changed: {name}")
            continue
        if before[name] != CAPACITY_VERIFIER_SHA256:
            raise ValueError("capacity verifier donor pin differs")
        left, right = original.decode(), changed.decode()
        if left.count(sentinel) != 1 or right.count(replacement) != 1 or right.replace(replacement, sentinel) != left:
            raise ValueError("capacity verifier changed beyond its literal")
        tree = ast.parse(right)
        matches = [node for node in tree.body if isinstance(node, ast.AnnAssign)
                   and isinstance(node.target, ast.Name) and node.target.id == "CAPACITY_DONE_SHA256"]
        if len(matches) != 1 or not isinstance(matches[0].value, ast.Constant) or matches[0].value.value != COMPLETED_CAPACITY_DONE_SHA256:
            raise ValueError("capacity verifier AST literal differs")
        matches[0].value = ast.Constant(value=None)
        if ast.dump(tree, include_attributes=False) != ast.dump(ast.parse(left), include_attributes=False):
            raise ValueError("capacity verifier AST changed beyond DONE")
    return manifest, {name: after[relative] for name, relative in RUNTIME_SOURCE_PATHS.items()}


def verify_capacity_done_chain(
    *,
    resolved_manifest: Mapping[str, Any],
    source_resolved: Mapping[str, Any],
    replayed_capacity: Mapping[str, Any],
    launch_receipt: Mapping[str, Any],
    arm_capacity_policy: Mapping[str, Any],
    capacity_done_path: Path,
) -> str:
    """Require one real capacity terminal digest across every admission layer."""

    expected = resolved_manifest.get("capacity_done_sha256")
    values = (
        source_resolved.get("capacity_done_sha256"),
        replayed_capacity.get("capacity_done_sha256"),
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
    if path.resolve() != path or path.is_symlink() or not path.is_file() or sha256_file(path) != expected_sha256:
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
    source_resolution_receipt_sha256: str
    supervisor_done_sha256: str
    deployment_config_sha256: str
    arms: Mapping[int, AdmittedArm]
    training_launch_receipt_sha256: str
    capacity_done_sha256: str
    preparation_evidence: Mapping[str, Any]
    process_exit_evidence: Mapping[str, Any]

    def public_proof(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA,
            "parent_sha256": self.parent_sha256,
            "source_resolution_receipt_sha256": self.source_resolution_receipt_sha256,
            "supervisor_done_sha256": self.supervisor_done_sha256,
            "deployment_config_sha256": self.deployment_config_sha256,
            "training_launch_receipt_sha256": self.training_launch_receipt_sha256,
            "capacity_done_sha256": self.capacity_done_sha256,
            "verification_execution": "in_process_gpu_worker",
            "separate_verification_process": False,
            "recorded_training_processes_exited": True,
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
    """Verify all prepared bases, then the fixed first eight or one smoke update."""

    if (mode not in {"train", "smoke"} or budget not in BUDGETS
            or arm_root.name != f"{mode}-{budget:05d}" or arm_root.is_symlink()):
        raise ValueError("training arm budget or directory differs")
    updates = 8 if mode == "train" else 1
    available = 64 if mode == "train" else 2
    if (len(expected_updates) != available
            or any(not isinstance(item, Mapping) or set(item) != UPDATE_INPUT_FIELDS for item in expected_updates)
            or len({_update_input(item, budget)["base_id_sha256"] for item in expected_updates}) != available):
        raise ValueError("prepared training update product differs")
    base_hashes = [_update_input(item, budget)["base_id_sha256"] for item in expected_updates]
    selection = {"policy": "first_8_of_64_in_prepared_file_order" if mode == "train" else "first_1_in_prepared_file_order",
        "available_prepared_bases": available, "effective_updates": updates, "unused_prepared_bases": available - updates,
        "prepared_base_order_sha256": hash_json(base_hashes),
        "selected_base_order_sha256": hash_json(base_hashes[:updates]), "selected_base_id_sha256": base_hashes[:updates]}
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
        or not _same_json(reservation.get("update_selection"), selection)
        or reservation.get("token_chunk_size") != RECIPE["token_chunk_size"]
        or reservation.get("parent_sha256") != parent_sha256
        or provenance != dict(expected_source_provenance)
        or set(provenance or {}) != RUNTIME_SOURCE_FILES
        or any(not _is_sha256(value) for value in (provenance or {}).values())
        or (provenance or {}).get("run_training_v9.py") != TRAINING_RUNNER_SHA256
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

    for directory in (arm_root / "updates", arm_root / "checkpoints"):
        if not directory.is_dir() or directory.is_symlink() or directory.resolve() != directory:
            raise ValueError("update/checkpoint directory is not canonical")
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
        or not _same_json(done.get("update_selection"), selection)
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
        raise ValueError("terminal mapper state differs from fixed terminal checkpoint")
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
    campaign_root: Path, *, source_resolution_receipt: Path, supervisor_done: Path, deployment_config: Path,
) -> list[str]:
    """List absent completed direct-launch evidence, without manufacturing terminals."""
    paths = (source_resolution_receipt, supervisor_done, deployment_config,
        *(campaign_root / f"{mode}-{budget:05d}" / "DONE.json" for mode in ("smoke", "train") for budget in BUDGETS))
    return [str(path) for path in paths if not path.is_file() or path.is_symlink()]


def admit_complete_campaign(
    campaign_root: Path, *, parent_path: Path, source_resolution_receipt: Path,
    supervisor_done: Path, deployment_config: Path, expected_terminal_sha256: Mapping[str, str],
) -> CampaignAdmission:
    """Admit complete direct v5 training from three real externally verified roots.

    The source-resolution and launch roots are already fixed actual artifacts.
    The supervisor DONE remains required external input until all ten phases
    complete. No controller DONE, CPU-admission receipt or child process exists.
    Only named train/smoke inputs and original-host tensors are accessed after
    source and terminal admission; development/final inputs are never opened.
    """
    if (set(expected_terminal_sha256) != TERMINAL_KEYS
            or not all(_is_sha256(value) for value in expected_terminal_sha256.values())
            or expected_terminal_sha256["source_resolution_receipt"] != SOURCE_RESOLUTION_SHA256
            or expected_terminal_sha256["training_launch_receipt"] != TRAINING_LAUNCH_SHA256):
        raise ValueError("three actual externally verified direct-training roots required")
    root = ROOT
    supervisor_root, resolved = root / "mapper-training-supervisor-v5", root / "training-src-v9"
    launch_path = root / "mapper-training-launch-v5.json"
    phase_path = root / "mapper-training-phases-v5.json"
    deployment_reserved = root / "mapper-training-deployment-reserved-v5.json"
    training_reserved = campaign_root / "RESERVED.json"
    if (campaign_root != root / "mapper-training-v5"
            or source_resolution_receipt != root / "mapper-training-source-resolution-v5.json"
            or supervisor_done != supervisor_root / "DONE.json"
            or deployment_config != root / "mapper-training-deployment-config-v5.json"
            or parent_path != Path(PARENT_DESTINATION_PATH)
            or any(path.resolve() != path for path in (campaign_root, supervisor_root, resolved, root))):
        raise ValueError("direct-training namespace differs")
    missing = required_production_evidence(campaign_root, source_resolution_receipt=source_resolution_receipt,
                                          supervisor_done=supervisor_done, deployment_config=deployment_config)
    if missing:
        raise RuntimeError("training checkpoint admission remains closed; missing: " + ", ".join(missing))
    snapshots = {source_resolution_receipt: SOURCE_RESOLUTION_SHA256, launch_path: TRAINING_LAUNCH_SHA256,
        supervisor_done: expected_terminal_sha256["supervisor_done"], deployment_config: DEPLOYMENT_CONFIG_SHA256,
        phase_path: PHASE_MANIFEST_SHA256}
    for path, digest in snapshots.items():
        _require_receipt_pin(path, digest)
    for folder in (campaign_root, supervisor_root, resolved):
        if any((folder / name).exists() or (folder / name).is_symlink()
               for name in ("FAILED.json", "PARTIAL.json", "RESOLUTION-FAILED.json")):
            raise ValueError("training chain contains a failed or partial attempt")
    if (root / "mapper-training-deployment-failed-v5.json").exists():
        raise ValueError("direct deployment contains a failure")
    config, source_resolved = _read_json(deployment_config), _read_json(source_resolution_receipt)
    launch, phase_manifest, supervisor = _read_json(launch_path), _read_json(phase_path), _read_json(supervisor_done)
    if (config.get("schema") != DEPLOYMENT_SCHEMA or config.get("root") != str(root)
            or config.get("source") != str(resolved) or config.get("machine_sha256") != A100_MACHINE_SHA256
            or config.get("source_manifest_sha256") != SOURCE_MANIFEST_SHA256
            or config.get("source_template_manifest_sha256") != TEMPLATE_MANIFEST_SHA256
            or config.get("trainer_sha256") != TRAINING_RUNNER_SHA256
            or config.get("capacity_done_sha256") != COMPLETED_CAPACITY_DONE_SHA256
            or config.get("updates_per_train_arm") != 8 or config.get("updates_per_smoke_arm") != 1
            or config.get("prepared_training_bases") != 64
            or config.get("selection") != "first_8_of_64_in_prepared_file_order"
            or config.get("user_approval_sha256") != EIGHT_UPDATE_APPROVAL_SHA256):
        raise ValueError("direct-training configuration identity differs")
    common = {
        "schema": DEPLOYMENT_SCHEMA, "source_manifest_sha256": SOURCE_MANIFEST_SHA256,
        "deployment_config_sha256": DEPLOYMENT_CONFIG_SHA256,
        "user_approval_sha256": EIGHT_UPDATE_APPROVAL_SHA256,
        "source_template_manifest_sha256": TEMPLATE_MANIFEST_SHA256,
        "capacity_done_sha256": COMPLETED_CAPACITY_DONE_SHA256,
        "successful_preflight_v4_sha256": STOP_SHA256["pending-training-template-preflight-v4.json"],
        "stopped_predecessor_sha256": STOP_SHA256, "existing_evidence_sha256": config["existing_evidence_sha256"],
        "builder_sha256": BUILDER_SHA256, "deployer_sha256": DEPLOYER_SHA256,
        "phases": 10, "updates_per_train_arm": 8, "updates_per_smoke_arm": 1,
        "one_attempt_only": True, "separate_cpu_only_job": False, "worker_startup_verification_retained": True,
        "successor_full_preflight_performed": False, "controller_created": False,
    }
    for value in (launch, _read_json(deployment_reserved), _read_json(training_reserved)):
        if not _same_json({key: value.get(key) for key in common}, common):
            raise ValueError("direct launch/reservation common lineage differs")
    for path, key in ((deployment_reserved, "deployment_reservation_sha256"),
                      (training_reserved, "training_reservation_sha256")):
        _require_receipt_pin(path, launch.get(key))
        snapshots[path] = launch[key]
    expected_command = [str(root / "runtime-v3/bin/python"), str(resolved / "gpu_lease_supervisor.py"),
                        "--root", str(root), "--manifest", str(phase_path), "--output", str(supervisor_root)]
    if (launch.get("status") != "gpu_supervisor_spawned" or launch.get("command") != expected_command
            or launch.get("source_resolution_sha256") != SOURCE_RESOLUTION_SHA256
            or launch.get("phase_manifest_sha256") != PHASE_MANIFEST_SHA256
            or launch.get("supervisor_sha256") != SUPERVISOR_SHA256
            or launch.get("gpu_leases_acquired_by") != "gpu_lease_supervisor.py"
            or launch.get("gpu_admission_pending") is not True):
        raise ValueError("direct GPU launch identity differs")
    predecessor_snapshots = verify_stopped_predecessor(root, launch)
    for name, digest in config["existing_evidence_sha256"].items():
        if Path(name).is_absolute() or ".." in Path(name).parts or not name.endswith(".json"):
            raise ValueError("unsafe historical metadata path")
        _require_receipt_pin(root / name, digest)
        snapshots[root / name] = digest
    approval_path = root / "user-eight-update-approval-v1.json"
    _require_receipt_pin(approval_path, EIGHT_UPDATE_APPROVAL_SHA256)
    snapshots[approval_path] = EIGHT_UPDATE_APPROVAL_SHA256
    approval = _read_json(approval_path)
    if (approval.get("updates_per_arm") != 8 or approval.get("budgets") != list(BUDGETS)
            or approval.get("parent_reset_and_fresh_optimizers") is not True
            or approval.get("no_separate_cpu_only_validation_jobs") is not True):
        raise ValueError("eight-update authorization differs")
    resolved_manifest, provenance = verify_resolved_source_bundle(config=config, source_resolved=source_resolved)
    expected_names = [f"{mode}-{budget:05d}" for mode in ("smoke", "train") for budget in BUDGETS]
    phases = config.get("phases")
    if (not isinstance(phases, list) or [phase.get("name") for phase in phases] != expected_names
            or not _same_json(phase_manifest, {"source": str(resolved),
                "source_manifest_sha256": SOURCE_MANIFEST_SHA256, "phases": phases})
            or {path.name for path in campaign_root.iterdir()} != {"RESERVED.json", *expected_names}):
        raise ValueError("fixed ten-phase/output product differs")
    parent_reservation = _read_json(training_reserved)
    if (parent_reservation.get("expected_child_outputs") != expected_names
            or parent_reservation.get("phase_manifest_sha256") != PHASE_MANIFEST_SHA256
            or parent_reservation.get("source_resolution_sha256") != SOURCE_RESOLUTION_SHA256
            or parent_reservation.get("status") != "parent_namespace_reserved_before_supervisor_launch"):
        raise ValueError("training parent reservation differs")
    reserved_path, admitted_path = supervisor_root / "RESERVED.json", supervisor_root / "ADMITTED.json"
    reserved, admitted = _read_json(reserved_path), _read_json(admitted_path)
    for path in (reserved_path, admitted_path):
        snapshots[path] = sha256_file(path)
    expected_super_files = {"RESERVED.json", "ADMITTED.json", "DONE.json"} | {
        f"{name}{suffix}" for name in expected_names for suffix in ("-started.json", "-exit.json", ".log")}
    if ({path.name for path in supervisor_root.iterdir()} != expected_super_files
            or set(supervisor) != {"completed", "phases"} or type(supervisor.get("phases")) is not int
            or supervisor["phases"] != 10 or type(launch.get("pid")) is not int or launch["pid"] <= 0
            or launch["pid"] != reserved.get("pid")
            or reserved.get("phase_manifest_sha256") != PHASE_MANIFEST_SHA256
            or reserved.get("source_manifest_sha256") != SOURCE_MANIFEST_SHA256):
        raise ValueError("training supervisor terminal product differs")
    supervisor_module = _load_pinned_python(resolved / "gpu_lease_supervisor.py", SUPERVISOR_SHA256)
    supervisor_module.verify_gpu_rows(admitted.get("gpus"), admitted.get("processes"))
    locks = admitted.get("lock_inodes")
    if (not isinstance(locks, Mapping) or set(locks) != {str(root / "campaign.lock"),
            *[f"/tmp/onetriangle-gpu-{index}.lock" for index in range(8)]}
            or any(type(value) is not int or value <= 0 for value in locks.values())):
        raise ValueError("nine-lease training admission differs")
    previous_end = _timestamp(admitted.get("time"))
    if not (_timestamp(_read_json(deployment_reserved).get("created_at"))
            <= _timestamp(parent_reservation.get("created")) <= _timestamp(launch.get("started"))
            <= _timestamp(reserved.get("started")) <= previous_end):
        raise ValueError("direct-training reservation/launch chronology differs")
    recorded_processes = {"supervisor": (launch["pid"], expected_command)}
    for phase in phases:
        name = phase["name"]
        started_path, exited_path = supervisor_root / f"{name}-started.json", supervisor_root / f"{name}-exit.json"
        started, exited = _read_json(started_path), _read_json(exited_path)
        if (started.get("command") != phase["command"] or type(started.get("pid")) is not int
                or started["pid"] <= 0 or type(exited.get("exit_code")) is not int or exited["exit_code"] != 0
                or _timestamp(started.get("started")) < previous_end
                or _timestamp(exited.get("ended")) < _timestamp(started.get("started"))):
            raise ValueError(f"training worker terminal differs: {name}")
        phase_reserved = _read_json(campaign_root / name / "RESERVED.json")
        terminal = _read_json(campaign_root / name / "DONE.json")
        if not (_timestamp(started["started"]) <= _timestamp(phase_reserved.get("started_at"))
                < _timestamp(terminal.get("finished_at")) <= _timestamp(exited["ended"])):
            raise ValueError(f"training phase lifetime differs: {name}")
        previous_end = _timestamp(exited["ended"])
        recorded_processes[name] = (started["pid"], phase["command"])
        for path in (started_path, exited_path, campaign_root / name / "RESERVED.json", campaign_root / name / "DONE.json"):
            snapshots[path] = sha256_file(path)
    if _timestamp(supervisor.get("completed")) < previous_end:
        raise ValueError("supervisor completion precedes its phases")
    process_exit_evidence = {name: require_recorded_process_exited(pid, command)
                             for name, (pid, command) in recorded_processes.items()}

    # Full worker-order metadata reconstruction is inline, never a CPU subprocess.
    preparation, capacity = replay_worker_admission(config, resolved_manifest, source_resolved)
    cap_root = root / "public-capacity-v9"
    capacity_terminal = _read_json(root / "pending-training-controller-v4/CAPACITY-TERMINAL.json")
    if (capacity_terminal.get("capacity_processes_exited") is not True
            or capacity_terminal.get("completed_budgets") != [
                {"budget": budget, **capacity["capacity_budget_receipts"][budget]} for budget in BUDGETS]):
        raise ValueError("replayed capacity differs from completed prelaunch metadata")
    for key, name in {
        "capacity_supervisor_reservation_sha256": "RESERVED.json", "capacity_supervisor_admitted_sha256": "ADMITTED.json",
        "capacity_supervisor_done_sha256": "DONE.json", "capacity_worker_started_sha256": "public-capacity-started.json",
        "capacity_worker_exit_sha256": "public-capacity-exit.json",
    }.items():
        path = root / "public-capacity-supervisor-v9" / name
        _require_receipt_pin(path, capacity_terminal.get(key))
        snapshots[path] = capacity_terminal[key]
    if _read_json(root / "public-capacity-supervisor-v9/public-capacity-exit.json").get("exit_code") != 0:
        raise ValueError("completed capacity worker exit differs")
    expected_updates, preparation_bindings, preparation_snapshots = load_prepared_update_geometry(config, preparation)
    verify_selected_parent_transfer(parent_path)
    parent_state = _load_parent(parent_path, PARENT_SHA256)["state_dict"]
    common_lineage = None
    arms: dict[int, AdmittedArm] = {}
    for mode in ("smoke", "train"):
        for budget in BUDGETS:
            phase_root = campaign_root / f"{mode}-{budget:05d}"
            reservation = _read_json(phase_root / "RESERVED.json")
            if any(reservation.get(key) != preparation.get(key) for key in PREPARATION_RECEIPT_FIELDS):
                raise ValueError("phase preparation differs from independently reconstructed metadata")
            if any(reservation.get(key) != value for key, value in preparation_bindings.items()):
                raise ValueError("phase preparation differs from independent private-input join")
            lineage = {field: reservation.get(field) for field in PREPARATION_RECEIPT_FIELDS}
            lineage.update({field: reservation.get(field) for field in (
                "parent_transfer", "capacity_admission_policy", "numerical_policy", "execution_policy")})
            if common_lineage is None:
                common_lineage = lineage
            elif not _same_json(lineage, common_lineage):
                raise ValueError("training phases do not share one admitted lineage")
            if hash_json(reservation.get("public_capacity")) != hash_json(json.loads(json.dumps(capacity))):
                raise ValueError("phase capacity differs from full inline proof replay")
            if (capacity.get("capacity_public_manifest_sha256") != reservation.get("public_model_manifest_sha256")
                    or capacity.get("capacity_target_runtime_config") != TARGET_RUNTIME_CONFIG
                    or capacity.get("capacity_target_placement") != target_device_map()
                    or capacity.get("capacity_allocator_policy") != EXECUTION_POLICY
                    or any(provenance.get(name) != digest for name, digest in capacity["capacity_shared_helper_sha256"].items())):
                raise ValueError("training runtime/model differs from capacity")
            arm = verify_training_arm(phase_root, budget=budget, parent_sha256=PARENT_SHA256,
                parent_state=parent_state, expected_source_provenance=provenance,
                expected_updates=expected_updates[(mode, budget)], mode=mode)
            if mode == "train":
                arms[budget] = arm
    assert common_lineage is not None
    capacity_hash = verify_capacity_done_chain(resolved_manifest=resolved_manifest, source_resolved=source_resolved,
        replayed_capacity=capacity, launch_receipt=launch, arm_capacity_policy=common_lineage["capacity_admission_policy"],
        capacity_done_path=cap_root / "DONE.json")
    for path, digest in {**snapshots, **predecessor_snapshots, **preparation_snapshots}.items():
        _require_receipt_pin(path, digest)
    verify_resolved_source_bundle(config=config, source_resolved=source_resolved)
    return CampaignAdmission(parent_path=parent_path, parent_sha256=PARENT_SHA256,
        source_resolution_receipt_sha256=expected_terminal_sha256["source_resolution_receipt"],
        supervisor_done_sha256=expected_terminal_sha256["supervisor_done"],
        deployment_config_sha256=str(DEPLOYMENT_CONFIG_SHA256), arms=arms,
        training_launch_receipt_sha256=expected_terminal_sha256["training_launch_receipt"],
        capacity_done_sha256=capacity_hash, preparation_evidence=preparation,
        process_exit_evidence=process_exit_evidence)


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
            expected_update=8,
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
