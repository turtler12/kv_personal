# pyright: reportMissingImports=false, reportUnknownMemberType=false
"""Replay the first residual-only update without altering a campaign.

Replay mode runs in a fresh process with one immutable historical source tree.
Aggregate mode compares private CPU scratch tensors after all four replays.
Those tensors remain on the original host as immutable diagnostic evidence.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any

import torch


ROOT = Path("/home/ubuntu/cross-family-scale72-20261003")
SCHEMA = "scale72-first-update-reproducibility-diagnostic/v1"
CASE_ID = "train-202620030-0038-t256"
COUNTERFACTUAL_ID = CASE_ID + "-counterfactual"
CAPTURE_FILES = ("0409.pt", "0409-counterfactual.pt")
EXPECTED = {
    "campaign-v10": {
        "source_version": "src-v9",
        "config_sha256": "a922615518cfe66e3a5dc36a6b71eda60514b68daa5b7651a18f23a7cb73305e",
        "done_sha256": "1de7039bb8107878c5544d639ef6d1c50e0f74038e078c20dc19f2f4aa496a71",
        "source_manifest_sha256": "1d36e5c8b4902213ce48499c7dd96ead8ac412a5070c43a6161a9ba9c276428e",
        "steps": 512,
        "events_sha256": "8cf9b799e0f39aca63ac1006f7635c93d42410541c4c7db7e6b5363fff0ae5e1",
        "training_event_lines": 1537,
        "training_events_sha256": "86d6fe15b2663b7180988cf7f2ce97158bf13fc1fc3ba7a305e5c7e26bccbd7b",
        "events_through_step1_sha256": "3dba2862cd45fe3841e8ee556b80c135b42317c07519ff9e0521306c389d8176",
    },
    "campaign-v11": {
        "source_version": "src-v10",
        "config_sha256": "2ee9c2627fbe5cca0e8795e5e1d6b3dc71160161e1fbd3551dabd590e4227b36",
        "done_sha256": "4209b6e59013295d3bc395b86f12419ca2a63d88f39a606241b450de1f465ca5",
        "source_manifest_sha256": "58a3d5c807d21be5fff3a0a279b2fb6935fda5df1f11e59f19dd7d5463e951f6",
        "steps": 1024,
        "events_sha256": "6aba394d6dc33d30bf91c46deb79bca3322c45c99cbe02ba79eb263923ec7aa8",
        "training_event_lines": 2049,
        "training_events_sha256": "6aba394d6dc33d30bf91c46deb79bca3322c45c99cbe02ba79eb263923ec7aa8",
        "events_through_step1_sha256": "b7e80577822fff4bcc582f5ac856bbb24c1ac66bd5ef39719432f4203e9307c8",
    },
}
SHARED = {
    "train_sha256": "81895b15a43d7ab86b35f4481ab68c0ef997263927502900dbbd586d8e994856",
    "counterfactual_sha256": "7ad4859da6636530ceef3ef6ed1c5751e1692999a9c0bc33e4ed5a5caf60b513",
    "capture_manifest_sha256": "3b2d420c0cac14470112728557321c47f98dee392915f3b3df4ef7ca01bbe3f8",
    "capture_contexts_sha256": "992842169fdd84b8c83b211b752561a5a12f3f04a40af3763efa91eae44b9585",
    "v10_step0_sha256": "3bdd0fd9b4381efb5ab9cbdd817f50f8c0861daac0490037bb16cf79c60f3fc1",
}
TRIALS = {
    "A1": ("campaign-v10", "src-v9"),
    "A2": ("campaign-v10", "src-v9"),
    "B1": ("campaign-v11", "src-v10"),
    "B2": ("campaign-v11", "src-v10"),
}
TENSOR_GROUPS = ("raw_gradient", "clipped_gradient", "post_update", "exp_avg", "exp_avg_sq")
PARAMETERS = ("down", "up")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def write_exclusive(path: Path, value: Any) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False, default=str)
        stream.write("\n")


def tensor_sha(tensor: torch.Tensor) -> str:
    digest = hashlib.sha256()
    value = tensor.detach().to(device="cpu").contiguous()
    for layer in value:
        digest.update(layer.numpy().tobytes(order="C"))
    return digest.hexdigest()


def tensor_summary(tensor: torch.Tensor) -> dict[str, Any]:
    value = tensor.detach()
    if value.ndim < 1:
        raise ValueError("diagnostic tensor must have at least one dimension")
    layer_norms = [float(torch.linalg.vector_norm(layer.float()).item()) for layer in value]
    finite = bool(torch.isfinite(value).all().item())
    return {
        "shape": list(value.shape),
        "dtype": str(value.dtype),
        "elements": int(value.numel()),
        "finite": finite,
        "nonzero": int(torch.count_nonzero(value).item()),
        "sha256": tensor_sha(value),
        "l2": math.sqrt(sum(norm * norm for norm in layer_norms)),
        "max_abs": float(value.abs().max().item()),
        "per_layer_l2": layer_norms,
    }


def compare_tensors(left: torch.Tensor, right: torch.Tensor) -> dict[str, Any]:
    if left.shape != right.shape or left.dtype != right.dtype:
        raise ValueError("comparison tensor geometry differs")
    count = int(left.numel())
    differing = 0
    absolute_sum = 0.0
    squared_error = 0.0
    left_squared = 0.0
    right_squared = 0.0
    dot = 0.0
    maximum = 0.0
    per_layer_maximum = []
    per_layer_l2 = []
    for a_layer, b_layer in zip(left, right, strict=True):
        a = a_layer.reshape(-1).to(dtype=torch.float64)
        b = b_layer.reshape(-1).to(dtype=torch.float64)
        delta = a - b
        differing += int(torch.count_nonzero(a_layer != b_layer).item())
        absolute_sum += float(delta.abs().sum().item())
        squared_error += float(delta.square().sum().item())
        left_squared += float(a.square().sum().item())
        right_squared += float(b.square().sum().item())
        dot += float((a * b).sum().item())
        maximum = max(maximum, float(delta.abs().max().item()))
        per_layer_maximum.append(float(delta.abs().max().item()))
        per_layer_l2.append(float(torch.linalg.vector_norm(delta).item()))
    left_norm = math.sqrt(left_squared)
    right_norm = math.sqrt(right_squared)
    denominator = left_norm * right_norm
    return {
        "exact": differing == 0,
        "different_elements": differing,
        "different_fraction": differing / count,
        "mean_absolute_error": absolute_sum / count,
        "max_absolute_error": maximum,
        "rmse": math.sqrt(squared_error / count),
        "relative_l2_to_left": math.sqrt(squared_error) / left_norm if left_norm else None,
        "cosine_similarity": dot / denominator if denominator else None,
        "per_layer_max_absolute_error": per_layer_maximum,
        "per_layer_l2_error": per_layer_l2,
    }


def _verify_source(root: Path, campaign: str, source_version: str) -> dict[str, Any]:
    expected = EXPECTED[campaign]
    if source_version != expected["source_version"]:
        raise ValueError("campaign/source-version pairing differs")
    source = root / source_version
    manifest_path = source / "deployment-manifest.json"
    if sha(manifest_path) != expected["source_manifest_sha256"]:
        raise ValueError("source deployment manifest differs")
    manifest = read(manifest_path)
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("source deployment manifest has no files")
    for relative, digest in files.items():
        if sha(source / relative) != digest:
            raise ValueError(f"immutable source differs: {relative}")
    return {"version": source_version, "manifest_sha256": sha(manifest_path), "files": files}


def _verify_inputs(root: Path, campaign: str, source_version: str) -> dict[str, Any]:
    expected = EXPECTED[campaign]
    campaign_root = root / campaign
    config_path = campaign_root / "config.json"
    done_path = campaign_root / "train/DONE.json"
    if sha(config_path) != expected["config_sha256"] or sha(done_path) != expected["done_sha256"]:
        raise ValueError("campaign config or training receipt differs")
    config = read(config_path)
    if int(config["steps"]) != expected["steps"] or config.get("rank") != 64:
        raise ValueError("campaign steps/rank differ")
    policy = config.get("mapper_training_policy")
    if not isinstance(policy, dict) or policy.get("mode") != "residual-only":
        raise ValueError("campaign is not residual-only")
    event_path = campaign_root / "events.jsonl"
    if sha(event_path) != expected["events_sha256"]:
        raise ValueError("historical event log differs")
    event_lines = event_path.read_bytes().splitlines(keepends=True)
    training_prefix_digest = hashlib.sha256(
        b"".join(event_lines[: int(expected["training_event_lines"])])
    ).hexdigest()
    if training_prefix_digest != expected["training_events_sha256"]:
        raise ValueError("historical completed-training event prefix differs")
    prefix_digest = hashlib.sha256(b"".join(event_lines[:1026])).hexdigest()
    if prefix_digest != expected["events_through_step1_sha256"]:
        raise ValueError("historical event prefix through step 1 differs")
    event_rows = [json.loads(line) for line in event_path.read_text().splitlines()]
    training_rows = [row for row in event_rows if row.get("stage") == "training"]
    first = training_rows[0]
    if (
        first.get("step") != 1
        or first.get("case_id") != CASE_ID
        or first.get("questions") != 16
        or first.get("supervised_tokens") != 32
    ):
        raise ValueError("historical first training row differs")
    shared_paths = {
        "train": campaign_root / "data/train.json",
        "counterfactual": campaign_root / "prepare/derived-counterfactual-cases.json",
        "capture_manifest": campaign_root / "train/capture-manifest.json",
        "capture_contexts": campaign_root / "train/paired-capture-contexts.json",
    }
    for name, path in shared_paths.items():
        if sha(path) != SHARED[f"{name}_sha256"]:
            raise ValueError(f"shared input differs: {name}")
    v10_root = root / "campaign-v10"
    checkpoint = v10_root / "train/checkpoints/step-00000.pt"
    if sha(checkpoint) != SHARED["v10_step0_sha256"]:
        raise ValueError("V10 step-0 checkpoint differs")
    manifest = {item["file"]: item for item in read(v10_root / "train/capture-manifest.json")}
    contexts = read(v10_root / "train/paired-capture-contexts.json")
    for file_name, case_id in zip(CAPTURE_FILES, (CASE_ID, COUNTERFACTUAL_ID), strict=True):
        capture = v10_root / "train/captures" / file_name
        if file_name not in manifest or sha(capture) != manifest[file_name]["sha256"]:
            raise ValueError(f"capture differs: {file_name}")
        matches = [row for row in contexts if row["file"] == file_name]
        if len(matches) != 1 or matches[0]["case_id"] != case_id:
            raise ValueError(f"capture context differs: {file_name}")
    source = _verify_source(root, campaign, source_version)
    return {
        "config_sha256": sha(config_path),
        "done_sha256": sha(done_path),
        "v10_step0_sha256": sha(checkpoint),
        "shared_sha256": {name: sha(path) for name, path in shared_paths.items()},
        "capture_sha256": {name: manifest[name]["sha256"] for name in CAPTURE_FILES},
        "source": source,
        "events_sha256": sha(event_path),
        "training_events_sha256": training_prefix_digest,
        "training_event_lines": expected["training_event_lines"],
        "events_through_step1_sha256": prefix_digest,
        "historical_first_training_row": first,
        "checkpoint_sha256_declared_by_v10_done": read(v10_root / "train/DONE.json")[
            "checkpoint_sha256"
        ]["step-00000.pt"],
    }


def _load_case(path: Path, case_id: str) -> dict[str, Any]:
    matches = [case for case in read(path) if case.get("id") == case_id]
    if len(matches) != 1:
        raise ValueError(f"expected exactly one case {case_id}")
    return matches[0]


def _clone_cpu(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().to(device="cpu", dtype=torch.float32).contiguous().clone()


def replay(root: Path, output: Path, campaign: str, source_version: str, trial: str) -> None:
    if root != ROOT or output.parent != root / "first-update-diagnostic-v1":
        raise ValueError("unexpected diagnostic root/output")
    if TRIALS.get(trial) != (campaign, source_version):
        raise ValueError("unexpected trial/campaign/source pairing")
    output.mkdir(parents=False, exist_ok=False)
    started = time.time()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0,1,2,3":
        raise ValueError("replay requires exact four-GPU visibility")
    lock_fd_text = os.environ.get("DIAGNOSTIC_LOCK_FD")
    if lock_fd_text is None:
        raise ValueError("replay requires the inherited campaign lock")
    lock_fd = int(lock_fd_text)
    if os.fstat(lock_fd).st_ino != (root / "h100-campaign.lock").stat().st_ino:
        raise ValueError("inherited descriptor is not the campaign lock")
    for name in ("CUBLAS_WORKSPACE_CONFIG", "CUDA_LAUNCH_BLOCKING", "NVIDIA_TF32_OVERRIDE"):
        if os.environ.get(name) is not None:
            raise ValueError(f"historical numerical environment requires {name} unset")
    bindings = _verify_inputs(root, campaign, source_version)

    from router.research.real_kv_transfer import cross_family_scale, cross_family_scale72

    expected_module = (
        root / source_version / "research/router/research/real_kv_transfer/cross_family_scale72.py"
    ).resolve()
    if Path(cross_family_scale72.__file__).resolve() != expected_module:
        raise ValueError("imported driver does not come from the selected immutable source")
    config = read(root / campaign / "config.json")
    torch.set_num_threads(8)
    torch.manual_seed(int(config["seed"]))
    random.seed(int(config["seed"]))
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    checkpoint_path = root / "campaign-v10/train/checkpoints/step-00000.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("step") != 0 or checkpoint.get("state_dict") is None:
        raise ValueError("invalid V10 step-0 checkpoint payload")
    namespace = argparse.Namespace(
        source=Path(config["source"]), target=Path(config["target"]), rank=int(config["rank"])
    )
    runtime = cross_family_scale72._load_runtime(namespace, checkpoint)
    del checkpoint
    parameters = cross_family_scale72._mapper_optimizer_parameters(runtime.mapper, "residual-only")
    if [name for name, item in runtime.mapper.named_parameters() if item.requires_grad] != ["down", "up"]:
        raise ValueError("residual-only trainability differs")
    if runtime.source.training or runtime.target.training:
        raise ValueError("frozen language models are not in eval mode")
    if any(item.requires_grad for item in runtime.source.parameters()) or any(
        item.requires_grad for item in runtime.target.parameters()
    ):
        raise ValueError("frozen language model parameters require gradients")
    if (
        torch.get_float32_matmul_precision() != "highest"
        or torch.backends.cuda.matmul.allow_tf32
        or torch.are_deterministic_algorithms_enabled()
    ):
        raise ValueError("historical numerical policy differs")
    optimizer = torch.optim.AdamW(
        parameters, lr=float(config["lr"]), eps=1e-6, weight_decay=0.001, foreach=False
    )
    v10 = root / "campaign-v10"
    case = _load_case(v10 / "data/train.json", CASE_ID)
    counterfactual_case = _load_case(
        v10 / "prepare/derived-counterfactual-cases.json", COUNTERFACTUAL_ID
    )
    captures = [
        torch.load(v10 / "train/captures" / name, map_location="cpu", weights_only=True)
        for name in CAPTURE_FILES
    ]
    if [capture.get("case_id") for capture in captures] != [CASE_ID, COUNTERFACTUAL_ID]:
        raise ValueError("capture payload case IDs differ")
    pre = {name: _clone_cpu(getattr(runtime.mapper, name)) for name in PARAMETERS}
    snapshots: dict[str, dict[str, torch.Tensor]] = {}
    real_clip = torch.nn.utils.clip_grad_norm_
    clip_calls = 0

    def observed_clip(items: Any, *args: Any, **kwargs: Any) -> torch.Tensor:
        nonlocal clip_calls
        clip_calls += 1
        materialized = list(items)
        snapshots["raw_gradient"] = {
            name: _clone_cpu(getattr(runtime.mapper, name).grad) for name in PARAMETERS
        }
        result = real_clip(materialized, *args, **kwargs)
        snapshots["clipped_gradient"] = {
            name: _clone_cpu(getattr(runtime.mapper, name).grad) for name in PARAMETERS
        }
        return result

    torch.nn.utils.clip_grad_norm_ = observed_clip
    try:
        metrics = cross_family_scale.train_update(
            runtime,
            case,
            captures[0],
            optimizer,
            float(config["mse_weight"]),
            counterfactual=(counterfactual_case, captures[1]),
        )
    finally:
        torch.nn.utils.clip_grad_norm_ = real_clip
    if clip_calls != 1 or set(snapshots) != {"raw_gradient", "clipped_gradient"}:
        raise RuntimeError("production clipping hook was not called exactly as expected")
    cross_family_scale72._assert_mapper_training_gradients(runtime.mapper, "residual-only")
    if metrics["questions"] != 16 or metrics["supervised_tokens"] != 32:
        raise ValueError("first update supervision geometry differs")
    if not all(math.isfinite(float(metrics[name])) for name in ("loss", "ce", "mse", "gradient_norm")):
        raise ValueError("nonfinite first-update metrics")
    historical = bindings["historical_first_training_row"]
    historical_comparison = {
        name: {
            "replay": float(metrics[name]),
            "historical": float(historical[name]),
            "difference": float(metrics[name]) - float(historical[name]),
        }
        for name in ("loss", "ce", "mse", "gradient_norm")
    }
    snapshots["post_update"] = {
        name: _clone_cpu(getattr(runtime.mapper, name)) for name in PARAMETERS
    }
    optimizer_steps: dict[str, float] = {}
    for name in PARAMETERS:
        parameter = getattr(runtime.mapper, name)
        state = optimizer.state[parameter]
        snapshots.setdefault("exp_avg", {})[name] = _clone_cpu(state["exp_avg"])
        snapshots.setdefault("exp_avg_sq", {})[name] = _clone_cpu(state["exp_avg_sq"])
        optimizer_steps[name] = float(state["step"].item())
    if optimizer_steps != {"down": 1.0, "up": 1.0}:
        raise ValueError("AdamW state did not advance exactly one step")
    summaries = {
        "pre_update": {name: tensor_summary(pre[name]) for name in PARAMETERS},
        **{
            group: {name: tensor_summary(snapshots[group][name]) for name in PARAMETERS}
            for group in TENSOR_GROUPS
        },
    }
    scratch = output / "private-scratch.pt"
    torch.save({"pre_update": pre, **snapshots}, scratch)
    result = {
        "schema_version": SCHEMA,
        "mode": "replay",
        "trial": trial,
        "campaign_runtime": campaign,
        "source_version": source_version,
        "same_v10_step0_and_capture_pair": True,
        "production_train_update_used": True,
        "one_adamw_update_applied_to_scratch_runtime_only": True,
        "case_id": CASE_ID,
        "counterfactual_case_id": COUNTERFACTUAL_ID,
        "metrics": metrics,
        "historical_metric_comparison": historical_comparison,
        "clip_observer_calls": clip_calls,
        "optimizer_steps": optimizer_steps,
        "summaries": summaries,
        "runtime": {
            "placement": cross_family_scale72._runtime_placement(runtime),
            "torch_version": str(torch.__version__),
            "transformers_version": str(__import__("transformers").__version__),
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "cuda_version": getattr(getattr(torch, "version", None), "cuda", None),
            "cuda_environment": {
                name: os.environ.get(name)
                for name in ("CUBLAS_WORKSPACE_CONFIG", "CUDA_LAUNCH_BLOCKING", "NVIDIA_TF32_OVERRIDE")
            },
            "sdpa_backends": {
                "flash": torch.backends.cuda.flash_sdp_enabled(),
                "memory_efficient": torch.backends.cuda.mem_efficient_sdp_enabled(),
                "math": torch.backends.cuda.math_sdp_enabled(),
                "cudnn": torch.backends.cuda.cudnn_sdp_enabled(),
            },
            "source_eval": not runtime.source.training,
            "target_eval": not runtime.target.training,
            "source_frozen": all(not item.requires_grad for item in runtime.source.parameters()),
            "target_frozen": all(not item.requires_grad for item in runtime.target.parameters()),
            "source_attention_implementation": getattr(runtime.source.config, "_attn_implementation", None),
            "target_attention_implementation": getattr(runtime.target.config, "_attn_implementation", None),
        },
        "bindings": {
            **bindings,
            "diagnostic_script_sha256": sha(Path(__file__)),
            "scratch_sha256": sha(scratch),
        },
        "started": started,
        "finished": time.time(),
        "scope": "Diagnostic replay only; no quality, latency, or acceptance claim.",
    }
    write_exclusive(output / "result.json", result)
    write_exclusive(
        output / "DONE.json",
        {
            "trial": trial,
            "result_sha256": sha(output / "result.json"),
            "scratch_sha256": sha(scratch),
            "finished": time.time(),
        },
    )
    gc.collect()
    torch.cuda.empty_cache()


def aggregate(root: Path, output: Path) -> None:
    if root != ROOT or output != root / "first-update-diagnostic-v1":
        raise ValueError("unexpected aggregate root/output")
    if (output / "aggregate.json").exists() or (output / "DONE.json").exists():
        raise FileExistsError("aggregate output already exists")
    results: dict[str, Any] = {}
    scratch: dict[str, Any] = {}
    for trial in TRIALS:
        trial_root = output / trial
        done_path = trial_root / "DONE.json"
        result_path = trial_root / "result.json"
        scratch_path = trial_root / "private-scratch.pt"
        done = read(done_path)
        if done["trial"] != trial or done["result_sha256"] != sha(result_path):
            raise ValueError(f"invalid replay receipt: {trial}")
        if done["scratch_sha256"] != sha(scratch_path):
            raise ValueError(f"invalid replay scratch binding: {trial}")
        result = read(result_path)
        if result["trial"] != trial or result["bindings"]["scratch_sha256"] != sha(scratch_path):
            raise ValueError(f"invalid replay result: {trial}")
        results[trial] = result
        if not all(
            result["summaries"][group][name]["finite"]
            for group in ("pre_update", *TENSOR_GROUPS)
            for name in PARAMETERS
        ):
            raise ValueError(f"nonfinite replay tensor: {trial}")
        scratch[trial] = torch.load(scratch_path, map_location="cpu", weights_only=True, mmap=True)
        if set(scratch[trial]) != {"pre_update", *TENSOR_GROUPS}:
            raise ValueError(f"unexpected scratch tensor groups: {trial}")
        for group in ("pre_update", *TENSOR_GROUPS):
            if set(scratch[trial][group]) != set(PARAMETERS):
                raise ValueError(f"unexpected scratch parameters: {trial}/{group}")
            for name in PARAMETERS:
                tensor = scratch[trial][group][name]
                if not bool(torch.isfinite(tensor).all().item()):
                    raise ValueError(f"nonfinite actual scratch tensor: {trial}/{group}/{name}")
                if tensor_summary(tensor) != result["summaries"][group][name]:
                    raise ValueError(f"scratch tensor summary differs: {trial}/{group}/{name}")
    pairs = {
        "within_A": ("A1", "A2"),
        "within_B": ("B1", "B2"),
        "cross_A1_B1": ("A1", "B1"),
        "cross_A1_B2": ("A1", "B2"),
        "cross_A2_B1": ("A2", "B1"),
        "cross_A2_B2": ("A2", "B2"),
    }
    comparisons: dict[str, Any] = {}
    for label, (left, right) in pairs.items():
        comparisons[label] = {
            group: {
                name: compare_tensors(scratch[left][group][name], scratch[right][group][name])
                for name in PARAMETERS
            }
            for group in ("pre_update", *TENSOR_GROUPS)
        }
    metric_comparisons = {
        label: {
            name: {
                "left": results[left]["metrics"][name],
                "right": results[right]["metrics"][name],
                "difference": results[right]["metrics"][name] - results[left]["metrics"][name],
            }
            for name in ("loss", "ce", "mse", "gradient_norm")
        }
        for label, (left, right) in pairs.items()
    }
    artifact = {
        "schema_version": SCHEMA,
        "mode": "aggregate",
        "diagnostic_completed": True,
        "trials": {
            trial: {
                "campaign_runtime": value["campaign_runtime"],
                "source_version": value["source_version"],
                "result_sha256": sha(output / trial / "result.json"),
                "tensor_hashes": {
                    group: {name: value["summaries"][group][name]["sha256"] for name in PARAMETERS}
                    for group in ("pre_update", *TENSOR_GROUPS)
                },
            }
            for trial, value in results.items()
        },
        "tensor_comparisons": comparisons,
        "metric_comparisons": metric_comparisons,
        "bindings": {
            "diagnostic_script_sha256": sha(Path(__file__)),
            "trial_done_sha256": {
                trial: sha(output / trial / "DONE.json") for trial in TRIALS
            },
        },
        "private_scratch_retained_on_original_host": {
            trial: {
                "path": str(output / trial / "private-scratch.pt"),
                "sha256": sha(output / trial / "private-scratch.pt"),
            }
            for trial in TRIALS
        },
        "finished": time.time(),
        "scope": "Diagnostic comparison only; no quality, latency, or acceptance claim.",
    }
    write_exclusive(output / "aggregate.json", artifact)
    write_exclusive(
        output / "DONE.json",
        {
            "diagnostic_completed": True,
            "aggregate_sha256": sha(output / "aggregate.json"),
            "private_scratch_retained": True,
            "finished": time.time(),
        },
    )


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    sub = value.add_subparsers(dest="mode", required=True)
    replay_parser = sub.add_parser("replay")
    replay_parser.add_argument("--root", type=Path, required=True)
    replay_parser.add_argument("--output", type=Path, required=True)
    replay_parser.add_argument("--campaign", choices=tuple(EXPECTED), required=True)
    replay_parser.add_argument("--source-version", choices=("src-v9", "src-v10"), required=True)
    replay_parser.add_argument("--trial", choices=tuple(TRIALS), required=True)
    aggregate_parser = sub.add_parser("aggregate")
    aggregate_parser.add_argument("--root", type=Path, required=True)
    aggregate_parser.add_argument("--output", type=Path, required=True)
    return value


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    root = args.root.resolve()
    output = args.output.resolve()
    if args.mode == "replay":
        replay(root, output, args.campaign, args.source_version, args.trial)
    else:
        if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
            raise ValueError("aggregate mode must hide CUDA")
        aggregate(root, output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
