# pyright: reportMissingImports=false, reportUnknownMemberType=false
"""Staged Llama-3.1-8B to Qwen2.5-72B KV-transfer campaign."""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import random
import time
import traceback
from typing import Any

import torch
from transformers import AutoConfig, AutoTokenizer

from .cross_family_multigpu import (
    CrossFamilyMultiGpuRuntime,
    _model_input_device,
    _target_layer_device,
)
from .cross_family_optimized import OptimizedSerialRuntime, SERIAL_VARIANTS
from .cross_family_scale import checkpoint, metric, rope_preflight, sha, train_update
from .cross_family_scale_data import (
    expand_questions,
    generate_splits,
    identity,
    token_hash,
)
from .cross_family_scale_eval import evaluate, evaluate_one
from .cross_family_sparse_experiment import run_paired_rows
from .cross_family_speed_experiments import (
    _EvaluationAdapter,
    _fingerprints,
    build_length_diagnostics,
)


SCHEMA_VERSION = "llama31-8b-qwen25-72b-scale/v1"
LENGTHS = (1024, 2048, 4096, 8192)
TRAIN_BUCKETS = (128, 256, 512, 1024)
SUPPORTED_TRAINING_STEPS = (512, 1024)
MIN_DEVELOPMENT_ACCURACY = 0.95
DEVELOPMENT_BASES_PER_LENGTH = 8
TARGET_LAYER_COUNTS = (27, 27, 26)
TRAIN_COUNT_CHOICES = (64, 128)
MAPPER_TRAINING_CHOICES = ("full", "residual-only")


def checkpoint_steps(total_steps: int) -> tuple[int, ...]:
    if total_steps not in SUPPORTED_TRAINING_STEPS:
        raise ValueError(
            f"training steps must be one of {SUPPORTED_TRAINING_STEPS}"
        )
    return tuple(range(0, total_steps + 1, 128))
RESIDUAL_ONLY_MAPPER_POLICY = {
    "mode": "residual-only",
    "trainable_parameters": ["down", "up"],
    "frozen_parameters": ["weight", "bias"],
    "immutable_buffers_after_ridge": [
        "selected",
        "x_mean",
        "x_scale",
        "y_mean",
        "y_scale",
    ],
}
PAIRED_TRAINING_POLICY = {
    "contexts": ["original", "counterfactual"],
    "objective_reduction": "mean",
    "questions_per_update": 16,
    "supervised_tokens_per_update": 32,
    "ridge_contexts": "both",
}
FP64_RIDGE_POLICY = {
    "normalization": "fp32",
    "accumulation": "fp64",
    "statistics": "normalized_by_rows",
    "solve": "fp64_cholesky",
    "chunk_rows": 8192,
    "state_dtype": "fp32",
    "regularization_objective_unchanged": True,
}
SOURCE_FILES = (
    "cross_family_scale72.py",
    "cross_family_prefill.py",
    "cross_family_multigpu.py",
    "cross_family_scale.py",
    "cross_family_scale_data.py",
    "cross_family_scale_eval.py",
    "cross_family_sparse_experiment.py",
    "cross_family_optimized.py",
    "cross_family_alignment_fast.py",
    "cross_family_preprocessing.py",
)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n")
    os.replace(temporary, path)


def _event(root: Path, stage: str, **values: Any) -> None:
    record = {"time": time.time(), "stage": stage, **values}
    print(json.dumps(record, sort_keys=True, default=str), flush=True)
    with (root / "events.jsonl").open("a") as stream:
        stream.write(json.dumps(record, sort_keys=True, default=str) + "\n")
    _write_json(root / "progress.json", record)


def _mapper_training_mode(args: argparse.Namespace) -> str:
    mode = str(getattr(args, "mapper_training", "full"))
    if mode not in MAPPER_TRAINING_CHOICES:
        raise ValueError(f"mapper-training must be one of {MAPPER_TRAINING_CHOICES}")
    return mode


def _apply_mapper_training_policy(mapper: torch.nn.Module, mode: str) -> None:
    if mode not in MAPPER_TRAINING_CHOICES:
        raise ValueError(f"mapper-training must be one of {MAPPER_TRAINING_CHOICES}")
    if mode == "full":
        return
    expected = {"weight", "bias", "down", "up"}
    named = dict(mapper.named_parameters())
    if set(named) != expected:
        raise ValueError(f"unexpected mapper parameters: {sorted(named)}")
    named["weight"].requires_grad_(False)
    named["bias"].requires_grad_(False)
    named["down"].requires_grad_(True)
    named["up"].requires_grad_(True)


def _mapper_optimizer_parameters(mapper: torch.nn.Module, mode: str) -> list[torch.nn.Parameter]:
    _apply_mapper_training_policy(mapper, mode)
    if mode == "full":
        parameters = list(mapper.parameters())
    else:
        named = dict(mapper.named_parameters())
        parameters = [named["down"], named["up"]]
    if not parameters or any(not parameter.requires_grad for parameter in parameters):
        raise ValueError("mapper optimizer parameters are invalid")
    return parameters


def _assert_mapper_training_gradients(mapper: torch.nn.Module, mode: str) -> None:
    if mode != "residual-only":
        return
    named = dict(mapper.named_parameters())
    if named["weight"].grad is not None or named["bias"].grad is not None:
        raise AssertionError("frozen affine mapper parameters accumulated gradients")


def _mapper_training_policy_record(
    mapper: torch.nn.Module, mode: str, *, stage: str, config_sha256: str
) -> dict[str, Any]:
    named = dict(mapper.named_parameters())
    trainable = [name for name, parameter in named.items() if parameter.requires_grad]
    frozen = [name for name, parameter in named.items() if not parameter.requires_grad]
    if mode == "residual-only":
        if trainable != RESIDUAL_ONLY_MAPPER_POLICY["trainable_parameters"] or frozen != RESIDUAL_ONLY_MAPPER_POLICY["frozen_parameters"]:
            raise ValueError("mapper trainability differs from residual-only policy")
    counts = {name: parameter.numel() for name, parameter in named.items()}
    return {
        "schema_version": "scale72-mapper-training-policy/v1",
        "stage": stage,
        "config_sha256": config_sha256,
        "mode": mode,
        "trainable_parameters": trainable,
        "frozen_parameters": frozen,
        "immutable_buffers_after_ridge": (
            RESIDUAL_ONLY_MAPPER_POLICY["immutable_buffers_after_ridge"]
            if mode == "residual-only" else []
        ),
        "parameter_counts": counts,
        "total_parameters": sum(counts.values()),
        "trainable_parameter_count": sum(counts[name] for name in trainable),
        "frozen_parameter_count": sum(counts[name] for name in frozen),
        "optimizer_parameter_count": sum(counts[name] for name in trainable),
    }


def target_device_map(
    target_layers: int,
    *,
    devices: tuple[int, int, int] = (1, 2, 3),
    layer_counts: tuple[int, int, int] = TARGET_LAYER_COUNTS,
) -> dict[str, Any]:
    """Place an 80-layer receiver as 27/27/26 layers on three GPUs."""

    if target_layers != 80 or sum(layer_counts) != target_layers:
        raise ValueError("Qwen2.5-72B placement requires exactly 80 layers")
    if len(set(devices)) != 3 or any(device < 0 for device in devices):
        raise ValueError("receiver placement requires three distinct CUDA devices")
    mapping: dict[str, Any] = {
        "model.embed_tokens": devices[0],
        "model.rotary_emb": devices[0],
        "model.norm": devices[-1],
        "lm_head": devices[-1],
    }
    start = 0
    for device, count in zip(devices, layer_counts, strict=True):
        mapping.update(
            {f"model.layers.{index}": device for index in range(start, start + count)}
        )
        start += count
    return mapping


def _validate_model_pair(source_config: Any, target_config: Any) -> None:
    if getattr(source_config, "model_type", None) != "llama":
        raise ValueError("source config must be Llama")
    if int(getattr(source_config, "num_hidden_layers", 0)) != 32:
        raise ValueError("source must be the 32-layer Llama-3.1-8B architecture")
    if getattr(target_config, "model_type", None) != "qwen2":
        raise ValueError("target config must be Qwen2/Qwen2.5")
    if int(getattr(target_config, "num_hidden_layers", 0)) != 80:
        raise ValueError("target must be the 80-layer Qwen2.5-72B architecture")
    if bool(getattr(target_config, "use_sliding_window", False)):
        raise ValueError("Qwen2.5-72B sliding-window attention is unsupported")
    layer_types = getattr(target_config, "layer_types", None)
    if layer_types is not None and any(value != "full_attention" for value in layer_types):
        raise ValueError("Qwen2.5-72B must use full attention in every layer")


def _runtime_placement(runtime: CrossFamilyMultiGpuRuntime) -> dict[str, Any]:
    expected_layers = [torch.device("cuda:1")] * 27
    expected_layers += [torch.device("cuda:2")] * 27
    expected_layers += [torch.device("cuda:3")] * 26
    declared_layers = [
        _target_layer_device(runtime.target, index) for index in range(80)
    ]
    actual_layers = [
        next(runtime.target.model.layers[index].parameters()).device
        for index in range(80)
    ]
    source_parameter_devices = {
        parameter.device for parameter in runtime.source.parameters()
    }
    mapper_devices = {parameter.device for parameter in runtime.mapper.parameters()}
    mapper_devices.update(buffer.device for buffer in runtime.mapper.buffers())
    if (
        _model_input_device(runtime.source) != torch.device("cuda:0")
        or source_parameter_devices != {torch.device("cuda:0")}
    ):
        raise ValueError("all source parameters and inputs must be on cuda:0")
    if runtime.source_device != torch.device("cuda:0") or mapper_devices != {torch.device("cuda:0")}:
        raise ValueError("source and mapper must be entirely on cuda:0")
    embedding_device = next(runtime.target.model.embed_tokens.parameters()).device
    norm_device = next(runtime.target.model.norm.parameters()).device
    head_device = next(runtime.target.lm_head.parameters()).device
    rotary_devices = {
        tensor.device
        for tensor in (
            *runtime.target.model.rotary_emb.parameters(),
            *runtime.target.model.rotary_emb.buffers(),
        )
    }
    if (
        _model_input_device(runtime.target) != torch.device("cuda:1")
        or embedding_device != torch.device("cuda:1")
    ):
        raise ValueError("receiver embeddings must be on cuda:1")
    if declared_layers != expected_layers or actual_layers != expected_layers:
        raise ValueError("receiver layers do not match the frozen 27/27/26 placement")
    if norm_device != torch.device("cuda:3") or head_device != torch.device("cuda:3"):
        raise ValueError("receiver norm and LM head must be on cuda:3")
    if rotary_devices and rotary_devices != {torch.device("cuda:1")}:
        raise ValueError("receiver rotary buffers must be on cuda:1")
    participating = runtime.participating_cuda_devices()
    if participating != tuple(torch.device(f"cuda:{index}") for index in range(4)):
        raise ValueError("runtime must participate on exactly CUDA devices 0,1,2,3")
    devices = []
    for index in range(4):
        properties = torch.cuda.get_device_properties(index)
        free, total = torch.cuda.mem_get_info(index)
        devices.append(
            {
                "index": index,
                "name": properties.name,
                "uuid": str(getattr(properties, "uuid", "unavailable")),
                "free_bytes": int(free),
                "total_bytes": int(total),
            }
        )
    return {
        "source_input_device": str(_model_input_device(runtime.source)),
        "mapper_devices": sorted(str(device) for device in mapper_devices),
        "target_input_device": str(_model_input_device(runtime.target)),
        "target_embedding_device": str(embedding_device),
        "target_layer_devices": [str(device) for device in actual_layers],
        "target_norm_device": str(norm_device),
        "target_lm_head_device": str(head_device),
        "target_rotary_devices": sorted(str(device) for device in rotary_devices),
        "participating_cuda_devices": [str(device) for device in participating],
        "cuda_devices": devices,
        "hf_device_map": runtime.target.hf_device_map,
    }


def _load_runtime(args: argparse.Namespace, checkpoint_state: dict[str, Any] | None = None) -> CrossFamilyMultiGpuRuntime:
    source_config = AutoConfig.from_pretrained(args.source, local_files_only=True)
    target_config = AutoConfig.from_pretrained(args.target, local_files_only=True)
    _validate_model_pair(source_config, target_config)
    runtime = CrossFamilyMultiGpuRuntime.from_pretrained(
        str(args.source),
        str(args.target),
        source_device="cuda:0",
        mapper_device="cuda:0",
        target_device_map=target_device_map(int(target_config.num_hidden_layers)),
        attention="sdpa",
        target_dtype=torch.bfloat16,
        rank=args.rank,
        normalize_target_keys=False,
    )
    if checkpoint_state is not None:
        runtime.mapper.load_state_dict(checkpoint_state["state_dict"], strict=True)
    _runtime_placement(runtime)
    return runtime


def _config(args: argparse.Namespace) -> dict[str, Any]:
    train_count = int(getattr(args, "train_count", 64))
    mapper_training = _mapper_training_mode(args)
    if train_count not in TRAIN_COUNT_CHOICES:
        raise ValueError(f"train-count must be one of {TRAIN_COUNT_CHOICES}")
    config = {
        "schema_version": SCHEMA_VERSION,
        "torch_version": str(torch.__version__),
        "transformers_version": str(__import__("transformers").__version__),
        "fp32_matmul_tf32": False,
        "source": str(args.source.resolve()),
        "target": str(args.target.resolve()),
        "seed": args.seed,
        "rank": args.rank,
        "steps": args.steps,
        "ridge": args.ridge,
        "lr": args.lr,
        "mse_weight": args.mse_weight,
        "train_count": train_count,
        "dev_count": 16,
        "development_bases_per_length": DEVELOPMENT_BASES_PER_LENGTH,
        "final_count_per_length": 64,
        "train_buckets": list(TRAIN_BUCKETS),
        "final_lengths": list(LENGTHS),
        "target_device_map": target_device_map(80),
        "precision": "BF16 source/receiver; FP32 trainable mapper; folded BF16 evaluation mapper",
        "alignment": "exact tokenizer span overlap; dense and sparse evaluation",
        "target_layer_chunk_size": 8,
        "development_acceptance": {
            "minimum_sparse_accuracy_per_length": MIN_DEVELOPMENT_ACCURACY,
            "maximum_native_sparse_gap_per_length": 0.05,
            "all_six_controls": True,
            "positive_sparse_8k_savings": True,
        },
        "development_control_policy": {
            "unchanged_answer_controls": "explicit development-only opt-in; all six controls retained",
            "changed_questions_per_length": 16,
            "unchanged_questions_per_length": 48,
            "pooled_gates_retained": True,
            "stratified_wrong_source_minimum": 0.90,
            "stratified_wrong_native_minimum": 0.95,
            "final_unchanged_answer_opt_in": False,
        },
        "excluded_identities": {
            "path": str(args.excluded_identities.resolve()),
            "sha256": sha(args.excluded_identities),
        },
        "source_code_sha256": _source_hashes(),
        "model_config_sha256": {
            "source": sha(args.source / "config.json"),
            "target": sha(args.target / "config.json"),
        },
    }
    if getattr(args, "paired_counterfactual_training", False):
        config["training_context_policy"] = dict(PAIRED_TRAINING_POLICY)
    if getattr(args, "ridge_accumulation", "fp32") == "fp64":
        config["ridge_fit_policy"] = dict(FP64_RIDGE_POLICY)
    if mapper_training == "residual-only":
        config["mapper_training_policy"] = dict(RESIDUAL_ONLY_MAPPER_POLICY)
    return config


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text())


def _load_cases(path: Path) -> list[dict[str, Any]]:
    value = _load_json(path)
    if not isinstance(value, list) or any(not isinstance(row, dict) for row in value):
        raise ValueError(f"{path} must contain a JSON list of cases")
    return value


def _source_hashes() -> dict[str, str]:
    directory = Path(__file__).parent
    return {name: sha(directory / name) for name in SOURCE_FILES}


def _excluded_identities(path: Path) -> set[str]:
    value = _load_json(path)
    if not isinstance(value, list) or any(
        not isinstance(item, str) or not item for item in value
    ):
        raise ValueError("excluded-identities must be a JSON list of non-empty strings")
    if len(value) != len(set(value)):
        raise ValueError("excluded-identities must not contain duplicates")
    return set(value)


def _split_identities(splits: dict[str, list[dict[str, Any]]]) -> set[str]:
    return {
        identity(case[field])
        for cases in splits.values()
        for case in cases
        for field in ("prefix", "wrong_prefix")
    }


def _generate_excluded_splits(
    source_tokenizer: Any,
    target_tokenizer: Any,
    *,
    seed: int,
    excluded: set[str],
    train_count: int = 64,
) -> tuple[dict[str, list[dict[str, Any]]], int]:
    """Generate frozen splits while rejecting historical identities in-place."""

    splits = generate_splits(
        source_tokenizer,
        target_tokenizer,
        seed=seed,
        train_count=train_count,
        dev_count=16,
        test_count=64,
        warmup_count=4,
        buckets=TRAIN_BUCKETS,
        excluded_identities=excluded,
    )
    if _split_identities(splits) & excluded:
        raise AssertionError("generated splits overlap excluded identities")
    return splits, seed


def _validate_frozen_train_cases(
    cases: list[dict[str, Any]], train_count: int
) -> None:
    if train_count not in TRAIN_COUNT_CHOICES:
        raise ValueError(f"frozen train-count must be one of {TRAIN_COUNT_CHOICES}")
    expected_rows = train_count * len(TRAIN_BUCKETS)
    if len(cases) != expected_rows:
        raise ValueError(
            f"frozen train data must contain {expected_rows} rows for {train_count} bases"
        )
    buckets_by_base: dict[str, list[int]] = {}
    for case in cases:
        base_id = case.get("base_id")
        bucket = case.get("bucket")
        if not isinstance(base_id, str) or not base_id or not isinstance(bucket, int):
            raise ValueError("frozen train rows require string base_id and integer bucket")
        buckets_by_base.setdefault(base_id, []).append(bucket)
    if len(buckets_by_base) != train_count:
        raise ValueError(f"frozen train data must contain {train_count} distinct base ids")
    for base_id, buckets in buckets_by_base.items():
        if sorted(buckets) != list(TRAIN_BUCKETS):
            raise ValueError(
                f"frozen train base {base_id!r} must contain each training bucket exactly once"
            )


def _refresh_length_case_metadata(
    cases: list[dict[str, Any]], source_tokenizer: Any, target_tokenizer: Any
) -> None:
    """Bind diagnostics to their actual source and target token geometry."""

    for case in cases:
        source_ids = source_tokenizer.encode(case["prefix"], add_special_tokens=False)
        wrong_source_ids = source_tokenizer.encode(
            case["wrong_prefix"], add_special_tokens=False
        )
        target_ids = target_tokenizer.encode(case["prefix"], add_special_tokens=False)
        wrong_target_ids = target_tokenizer.encode(
            case["wrong_prefix"], add_special_tokens=False
        )
        if len(source_ids) != len(wrong_source_ids):
            raise ValueError("length case changed source counterfactual geometry")
        if len(target_ids) != len(wrong_target_ids):
            raise ValueError("length case changed target counterfactual geometry")
        case.update(
            source_tokens=len(source_ids),
            target_prefix_tokens=len(target_ids),
            source_token_hash=token_hash(source_ids),
            target_token_hash=token_hash(target_ids),
            wrong_source_token_hash=token_hash(wrong_source_ids),
            wrong_target_token_hash=token_hash(wrong_target_ids),
        )
        for question in expand_questions([case]):
            suffix_ids = target_tokenizer.encode(
                question["suffix"], add_special_tokens=False
            )
            answer_ids = target_tokenizer.encode(
                question["answer"], add_special_tokens=False
            )
            if target_ids + suffix_ids != target_tokenizer.encode(
                case["prefix"] + question["suffix"], add_special_tokens=False
            ):
                raise ValueError("length case tokenization crosses prefix/suffix boundary")
            if wrong_target_ids + suffix_ids != target_tokenizer.encode(
                case["wrong_prefix"] + question["suffix"], add_special_tokens=False
            ):
                raise ValueError(
                    "length case tokenization crosses counterfactual prefix/suffix boundary"
                )
            if suffix_ids + answer_ids != target_tokenizer.encode(
                question["suffix"] + question["answer"], add_special_tokens=False
            ):
                raise ValueError("length case tokenization crosses suffix/answer boundary")


def _validate_existing_campaign(args: argparse.Namespace) -> dict[str, Any]:
    config_path = args.output / "config.json"
    if not config_path.is_file():
        raise ValueError("campaign config is missing")
    config = _load_json(config_path)
    expected = {
        "source": str(args.source.resolve()),
        "target": str(args.target.resolve()),
        "seed": args.seed,
        "rank": args.rank,
        "steps": args.steps,
        "ridge": args.ridge,
        "lr": args.lr,
        "mse_weight": args.mse_weight,
        "train_count": int(getattr(args, "train_count", 64)),
        "training_context_policy": (
            PAIRED_TRAINING_POLICY
            if getattr(args, "paired_counterfactual_training", False) else None
        ),
        "ridge_fit_policy": (
            FP64_RIDGE_POLICY
            if getattr(args, "ridge_accumulation", "fp32") == "fp64" else None
        ),
        "mapper_training_policy": (
            RESIDUAL_ONLY_MAPPER_POLICY
            if _mapper_training_mode(args) == "residual-only" else None
        ),
    }
    mismatched = {
        key: (config.get(key), value)
        for key, value in expected.items()
        if config.get(key) != value
    }
    current_hashes = {
        "source": sha(args.source / "config.json"),
        "target": sha(args.target / "config.json"),
    }
    if config.get("model_config_sha256") != current_hashes:
        mismatched["model_config_sha256"] = (
            config.get("model_config_sha256"),
            current_hashes,
        )
    excluded_binding = config.get("excluded_identities", {})
    current_excluded = {
        "path": str(args.excluded_identities.resolve()),
        "sha256": sha(args.excluded_identities),
    }
    if excluded_binding != current_excluded:
        mismatched["excluded_identities"] = (excluded_binding, current_excluded)
    current_sources = _source_hashes()
    if config.get("source_code_sha256") != current_sources:
        mismatched["source_code_sha256"] = (
            config.get("source_code_sha256"),
            current_sources,
        )
    if mismatched:
        raise ValueError(f"requested stage differs from frozen campaign: {mismatched}")
    hashes_path = args.output / "data" / "hashes.json"
    if not hashes_path.is_file():
        raise ValueError("frozen data hash manifest is missing")
    recorded_hashes = _load_json(hashes_path)
    expected_names = {"train.json", "dev.json", "test.json", "warmup.json", "final.json"}
    if not isinstance(recorded_hashes, dict) or set(recorded_hashes) != expected_names:
        raise ValueError("frozen data hash manifest has the wrong file set")
    actual_hashes = {
        name: sha(args.output / "data" / name) for name in sorted(expected_names)
    }
    if recorded_hashes != actual_hashes:
        raise ValueError("frozen data hashes do not match campaign data")
    _validate_frozen_train_cases(
        _load_cases(args.output / "data" / "train.json"),
        int(config["train_count"]),
    )
    if _split_identities(
        {
            name.removesuffix(".json"): _load_cases(args.output / "data" / name)
            for name in expected_names
            if name != "final.json"
        }
    ) & _excluded_identities(args.excluded_identities):
        raise ValueError("frozen data overlaps excluded historical identities")
    prepared_path = args.output / "prepare" / "DONE.json"
    if not prepared_path.is_file():
        raise ValueError("prepare completion record is missing")
    prepared = _load_json(prepared_path)
    if (
        prepared.get("config_sha256") != sha(config_path)
        or prepared.get("data_hash_manifest_sha256") != sha(hashes_path)
        or prepared.get("excluded_identities_sha256") != sha(args.excluded_identities)
    ):
        raise ValueError("prepare completion hashes do not match frozen inputs")
    if config.get("training_context_policy") and getattr(args, "stage", "prepare") != "prepare":
        _load_counterfactual_training_cases(args.output)
    return config


def _counterfactual_training_case(
    case: dict[str, Any], source_tokenizer: Any, target_tokenizer: Any
) -> dict[str, Any]:
    """Derive both changed and unchanged labels from a training-only intervention."""
    swapped = {
        **case,
        "id": f"{case['id']}-counterfactual",
        "prefix": case["wrong_prefix"],
        "wrong_prefix": case["prefix"],
        "answer": case["wrong_answer"],
        "wrong_answer": case["answer"],
        "original_identity": identity(case["wrong_prefix"]),
        "wrong_identity": identity(case["prefix"]),
    }
    _refresh_length_case_metadata([swapped], source_tokenizer, target_tokenizer)
    return swapped


def _capture_training_case(
    runtime: CrossFamilyMultiGpuRuntime, case: dict[str, Any]
) -> dict[str, Any]:
    source = runtime.capture_source(case["prefix"])
    target = runtime.capture_target(case["prefix"])
    item = {
        "source": source.features.cpu().to(torch.bfloat16),
        "target": target.cpu().to(torch.bfloat16),
        "case_id": case["id"],
        "source_tokens": source.source_tokens,
        "target_tokens": source.target_tokens,
    }
    if item["source"].shape[1] != item["target"].shape[1]:
        raise AssertionError("capture source/target lengths differ")
    return item


def _load_counterfactual_training_cases(root: Path) -> list[dict[str, Any]]:
    path = root / "prepare/derived-counterfactual-cases.json"
    audit = _load_json(root / "prepare/independent-tokenizer-audit.json")
    if (
        not audit.get("validation_passed")
        or audit.get("gpu_used") is not False
        or audit.get("config_sha256") != sha(root / "config.json")
        or audit.get("iteration_sha256") != sha(root / "iteration.json")
        or audit.get("derived_counterfactual_sha256") != sha(path)
        or audit.get("total_training_contexts") != 1024
        or audit.get("derived_counterfactual_cases") != 512
        or audit.get("questions_per_update") != 16
        or audit.get("supervised_tokens_per_update") != 32
    ):
        raise ValueError("paired training cases lack a matching independent CPU audit")
    cases = _load_cases(path)
    originals = _load_cases(root / "data/train.json")
    if len(cases) != 512 or len(originals) != 512:
        raise ValueError("paired training requires 512 frozen context pairs")
    for original, derived in zip(originals, cases, strict=True):
        if (
            derived["id"] != f"{original['id']}-counterfactual"
            or derived["prefix"] != original["wrong_prefix"]
            or derived["wrong_prefix"] != original["prefix"]
            or derived["answer"] != original["wrong_answer"]
            or derived["wrong_answer"] != original["answer"]
            or derived["original_identity"] != original["wrong_identity"]
            or derived["wrong_identity"] != original["original_identity"]
        ):
            raise ValueError("paired training case differs from the frozen intervention")
    return cases


def _checkpoint_paths(root: Path) -> list[Path]:
    total_steps = int(_load_json(root / "config.json")["steps"])
    paths = [
        root / "train" / "checkpoints" / f"step-{step:05d}.pt"
        for step in checkpoint_steps(total_steps)
    ]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise ValueError(f"training checkpoints are incomplete: {missing}")
    return paths


def _validate_checkpoint_hashes(root: Path) -> list[Path]:
    paths = _checkpoint_paths(root)
    done_path = root / "train" / "DONE.json"
    if not done_path.is_file():
        raise ValueError("training completion record is missing")
    recorded = _load_json(done_path).get("checkpoint_sha256")
    done = _load_json(done_path)
    actual = {path.name: sha(path) for path in paths}
    if recorded != actual:
        raise ValueError("training checkpoint hashes do not match completion record")
    smoke_done = root / "smoke" / "DONE.json"
    if done.get("smoke_done_sha256") != sha(smoke_done):
        raise ValueError("smoke completion hash does not match training record")
    return paths


def _validate_smoke(root: Path) -> str:
    done_path = root / "smoke" / "DONE.json"
    if not done_path.is_file():
        raise ValueError("smoke completion record is missing")
    done = _load_json(done_path)
    if done.get("backward_buckets") != [128, 1024] or not done.get(
        "optimized_8k_finite"
    ):
        raise ValueError("smoke completion gates are invalid")
    artifacts = done.get("artifact_sha256")
    artifact_names = [
        "placement.json",
        "rope-roundtrip.json",
        "native-preflight-summary.json",
        "backward.json",
        "optimized-8k.json",
    ]
    residual_only = _load_json(root / "config.json").get(
        "mapper_training_policy"
    ) == RESIDUAL_ONLY_MAPPER_POLICY
    if residual_only:
        artifact_names.append("training-policy.json")
    expected = {
        name: sha(root / "smoke" / name)
        for name in artifact_names
    }
    if artifacts != expected:
        raise ValueError("smoke artifact hashes do not match completion record")
    if residual_only and done.get("training_policy_sha256") != expected["training-policy.json"]:
        raise ValueError("smoke training policy hash differs")
    if not residual_only and "training_policy_sha256" in done:
        raise ValueError("legacy smoke unexpectedly binds a mapper training policy")
    return sha(done_path)


def _native_preflight(
    runtime: CrossFamilyMultiGpuRuntime,
    cases: list[dict[str, Any]],
    output_dir: Path,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / "rope-roundtrip.json", rope_preflight(runtime, cases))
    rows_path = output_dir / "native-preflight.jsonl"
    summary = evaluate(
        runtime,
        cases,
        rows_path,
        arms=("native", "split_native", "wrong_native", "no_context"),
    )
    _write_json(output_dir / "native-preflight-summary.json", summary)
    if summary.get("validation_errors"):
        raise RuntimeError(f"invalid native preflight: {summary['validation_errors'][:3]}")
    rows = [json.loads(line) for line in rows_path.read_text().splitlines()]
    native = {
        row.get("case", row.get("case_id")): row
        for row in rows
        if row["arm"] == "native"
    }
    split_native = {
        row.get("case", row.get("case_id")): row
        for row in rows
        if row["arm"] == "split_native"
    }
    if not native or sum(bool(row["correct"]) for row in native.values()) / len(native) < 0.95:
        raise RuntimeError("receiver native preflight is below 95%")
    for case_id, row in native.items():
        other = split_native[case_id]
        if (
            row["generated_tokens"] != other["generated_tokens"]
            or row["terminated"] != other["terminated"]
        ):
            raise RuntimeError("native/split-native preflight mismatch")
    return summary


def _smoke(args: argparse.Namespace) -> int:
    root = args.output
    if not (root / "prepare" / "DONE.json").is_file():
        raise ValueError("smoke requires a completed prepare stage")
    _validate_existing_campaign(args)
    smoke_dir = root / "smoke"
    smoke_dir.mkdir(parents=False, exist_ok=False)
    runtime = _load_runtime(args)
    _write_json(smoke_dir / "placement.json", _runtime_placement(runtime))
    warmup = _load_cases(root / "data" / "warmup.json")
    native = _native_preflight(runtime, warmup, smoke_dir)
    train_cases = _load_cases(root / "data" / "train.json")
    paired_cases = (
        {case["id"]: case for case in _load_counterfactual_training_cases(root)}
        if getattr(args, "paired_counterfactual_training", False) else {}
    )
    mapper_training = _mapper_training_mode(args)
    optimizer = torch.optim.AdamW(
        _mapper_optimizer_parameters(runtime.mapper, mapper_training),
        lr=args.lr,
        eps=1e-6,
        weight_decay=0.001,
        foreach=False,
    )
    if mapper_training == "residual-only":
        _write_json(
            smoke_dir / "training-policy.json",
            _mapper_training_policy_record(
                runtime.mapper,
                mapper_training,
                stage="smoke",
                config_sha256=sha(root / "config.json"),
            ),
        )
    backward: list[dict[str, Any]] = []
    for bucket in (128, 1024):
        case = next(case for case in train_cases if int(case["bucket"]) == bucket)
        capture = _capture_training_case(runtime, case)
        counterfactual = None
        if getattr(args, "paired_counterfactual_training", False):
            swapped = paired_cases[f"{case['id']}-counterfactual"]
            counterfactual = (swapped, _capture_training_case(runtime, swapped))
        metrics = train_update(
            runtime, case, capture, optimizer, args.mse_weight,
            **({"counterfactual": counterfactual} if counterfactual is not None else {}),
        )
        _assert_mapper_training_gradients(runtime.mapper, mapper_training)
        backward.append({"bucket": bucket, "case_id": case["id"], **metrics})
        del capture, counterfactual
    long_case = build_length_diagnostics(
        warmup,
        runtime.target_tokenizer,
        lengths=(8192,),
        count_per_length=1,
    )[0]
    _, sparse, dense_runtime, sparse_runtime = _optimized_pair(runtime, args)
    try:
        long_row = evaluate_one(
            sparse, long_case, "mapped", max_new_tokens=8, instrument=True
        )
    finally:
        dense_runtime.close()
        sparse_runtime.close()
    if not bool(long_row["finite_logits"]):
        raise RuntimeError("8K optimized smoke produced nonfinite logits")
    _write_json(smoke_dir / "backward.json", backward)
    _write_json(smoke_dir / "optimized-8k.json", long_row)
    artifact_names = [
        "placement.json",
        "rope-roundtrip.json",
        "native-preflight-summary.json",
        "backward.json",
        "optimized-8k.json",
    ]
    if mapper_training == "residual-only":
        artifact_names.append("training-policy.json")
    _write_json(
        smoke_dir / "DONE.json",
        {
            "time": time.time(),
            "native_preflight_validation_errors": native.get("validation_errors", []),
            "backward_buckets": [row["bucket"] for row in backward],
            "optimized_8k_finite": True,
            "artifact_sha256": {
                name: sha(smoke_dir / name)
                for name in artifact_names
            },
            **(
                {"training_policy_sha256": sha(smoke_dir / "training-policy.json")}
                if mapper_training == "residual-only" else {}
            ),
        },
    )
    return 0


def _prepare(args: argparse.Namespace) -> int:
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    config = _config(args)
    _write_json(root / "config.json", config)
    source_tokenizer = AutoTokenizer.from_pretrained(args.source, use_fast=True, local_files_only=True)
    target_tokenizer = AutoTokenizer.from_pretrained(args.target, use_fast=True, local_files_only=True)
    excluded = _excluded_identities(args.excluded_identities)
    splits, actual_seed = _generate_excluded_splits(
        source_tokenizer,
        target_tokenizer,
        seed=args.seed,
        excluded=excluded,
        train_count=int(getattr(args, "train_count", 64)),
    )
    if actual_seed != args.seed:
        raise AssertionError("split generator changed the frozen campaign seed")
    data_dir = root / "data"
    for name, cases in splits.items():
        _write_json(data_dir / f"{name}.json", cases)
    final_cases = build_length_diagnostics(
        splits["test"], target_tokenizer, lengths=LENGTHS, count_per_length=64
    )
    _refresh_length_case_metadata(final_cases, source_tokenizer, target_tokenizer)
    if len(final_cases) != 256:
        raise AssertionError("final split must contain 64 fresh facts at each length")
    _write_json(data_dir / "final.json", final_cases)
    _write_json(
        data_dir / "hashes.json",
        {path.name: sha(path) for path in sorted(data_dir.glob("*.json"))},
    )
    _write_json(
        root / "prepare" / "DONE.json",
        {
            "time": time.time(),
            "config_sha256": sha(root / "config.json"),
            "data_hash_manifest_sha256": sha(data_dir / "hashes.json"),
            "excluded_identities_sha256": sha(args.excluded_identities),
            "excluded_identity_count": len(excluded),
            "frozen_identity_count": len(_split_identities(splits)),
            "gpu_used": False,
        },
    )
    return 0


def _training(args: argparse.Namespace) -> int:
    root = args.output
    if not (root / "prepare" / "DONE.json").is_file():
        raise ValueError("training requires a completed prepare stage")
    smoke_done_sha = _validate_smoke(root)
    config = _validate_existing_campaign(args)
    mapper_training = _mapper_training_mode(args)
    train_dir = root / "train"
    train_dir.mkdir(parents=False, exist_ok=False)
    splits = {
        name: _load_cases(root / "data" / f"{name}.json")
        for name in ("train", "dev", "test", "warmup")
    }
    _event(root, "load_models")
    runtime = _load_runtime(args)
    _write_json(
        train_dir / "models.json",
        {
            "source": runtime.source.config.to_dict(),
            "target": runtime.target.config.to_dict(),
            "source_frozen": all(not p.requires_grad for p in runtime.source.parameters()),
            "target_frozen": all(not p.requires_grad for p in runtime.target.parameters()),
            "target_device_map": runtime.target.hf_device_map,
            "mapper_parameters": sum(p.numel() for p in runtime.mapper.parameters()),
        },
    )
    captures: list[dict[str, Any]] = []
    counterfactual_captures: list[dict[str, Any]] = []
    capture_contexts: list[dict[str, Any]] = []
    paired_training = bool(getattr(args, "paired_counterfactual_training", False))
    counterfactual_cases = _load_counterfactual_training_cases(root) if paired_training else []
    capture_dir = train_dir / "captures"
    capture_dir.mkdir()
    for index, case in enumerate(splits["train"]):
        item = _capture_training_case(runtime, case)
        path = capture_dir / f"{index:04d}.pt"
        torch.save(item, path)
        captures.append(item)
        _event(root, "capture", completed=(index * 2 + 1 if paired_training else index + 1),
               total=len(splits["train"]) * (2 if paired_training else 1),
               case_id=case["id"], context="original", file=path.name)
        if paired_training:
            swapped = counterfactual_cases[index]
            swapped_capture = _capture_training_case(runtime, swapped)
            counterfactual_captures.append(swapped_capture)
            swapped_path = capture_dir / f"{index:04d}-counterfactual.pt"
            torch.save(swapped_capture, swapped_path)
            _event(root, "capture", completed=index * 2 + 2,
                   total=len(splits["train"]) * 2, case_id=swapped["id"],
                   context="counterfactual", file=swapped_path.name)
            for context, captured_case, captured_path in (
                ("original", case, path),
                ("counterfactual", swapped, swapped_path),
            ):
                capture_contexts.append({
                    "training_case_id": case["id"], "case_id": captured_case["id"],
                    "context": context, "file": captured_path.name,
                    "identity": identity(captured_case["prefix"]),
                    "source_token_hash": captured_case["source_token_hash"],
                    "target_token_hash": captured_case["target_token_hash"],
                })
    if paired_training:
        _write_json(train_dir / "paired-capture-contexts.json", capture_contexts)
    _write_json(
        train_dir / "capture-manifest.json",
        [
            {"file": path.name, "sha256": sha(path), "bytes": path.stat().st_size}
            for path in sorted(capture_dir.glob("*.pt"))
        ],
    )
    ridge_captures = (
        [item for pair in zip(captures, counterfactual_captures, strict=True) for item in pair]
        if paired_training else captures
    )
    if getattr(args, "ridge_accumulation", "fp32") == "fp64":
        ridge_diagnostics = runtime.mapper.fit(
            ridge_captures, args.ridge, runtime.mapper_device,
            accumulation="fp64", chunk_rows=FP64_RIDGE_POLICY["chunk_rows"],
        )
        if not isinstance(ridge_diagnostics, list) or len(ridge_diagnostics) != 80:
            raise RuntimeError("FP64 ridge must report all 80 fitted layers")
        _write_json(train_dir / "ridge-fit.json", {
            "policy": FP64_RIDGE_POLICY,
            "config_sha256": sha(root / "config.json"),
            "capture_manifest_sha256": sha(train_dir / "capture-manifest.json"),
            "paired_capture_contexts_sha256": (
                sha(train_dir / "paired-capture-contexts.json") if paired_training else None
            ),
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "layers": ridge_diagnostics,
        })
    else:
        runtime.mapper.fit(ridge_captures, args.ridge, runtime.mapper_device)
    optimizer_parameters = _mapper_optimizer_parameters(runtime.mapper, mapper_training)
    if mapper_training == "residual-only":
        _write_json(
            train_dir / "training-policy.json",
            _mapper_training_policy_record(
                runtime.mapper,
                mapper_training,
                stage="train",
                config_sha256=sha(root / "config.json"),
            ),
        )
    checkpoint_dir = train_dir / "checkpoints"
    checkpoint_dir.mkdir()
    checkpoint(checkpoint_dir / "step-00000.pt", runtime, 0, config)
    optimizer = torch.optim.AdamW(
        optimizer_parameters,
        lr=args.lr,
        eps=1e-6,
        weight_decay=0.001,
        foreach=False,
    )
    rng = random.Random(args.seed + 100)
    order: list[int] = []
    coverage = [0] * len(captures)
    for step in range(1, args.steps + 1):
        if not order:
            order = list(range(len(captures)))
            rng.shuffle(order)
        index = order.pop()
        metrics = train_update(
            runtime, splits["train"][index], captures[index], optimizer, args.mse_weight,
            **({"counterfactual": (counterfactual_cases[index], counterfactual_captures[index])}
               if paired_training else {}),
        )
        _assert_mapper_training_gradients(runtime.mapper, mapper_training)
        coverage[index] += 16 if paired_training else 8
        _event(root, "training", step=step, total=args.steps, case_id=splits["train"][index]["id"], **metrics)
        if step in checkpoint_steps(args.steps):
            checkpoint(checkpoint_dir / f"step-{step:05d}.pt", runtime, step, config)
    _write_json(
        train_dir / "coverage.json",
        [
            {"case_id": case["id"], "questions": count,
             **({"original_questions": count // 2, "counterfactual_questions": count // 2}
                if paired_training else {})}
            for case, count in zip(splits["train"], coverage, strict=True)
        ],
    )
    _write_json(
        train_dir / "DONE.json",
        {
            "time": time.time(),
            "checkpoint_sha256": {
                path.name: sha(path) for path in _checkpoint_paths(root)
            },
            "development_or_final_evaluated": False,
            "smoke_done_sha256": smoke_done_sha,
            **({"ridge_fit_sha256": sha(train_dir / "ridge-fit.json")}
               if getattr(args, "ridge_accumulation", "fp32") == "fp64" else {}),
            **(
                {"training_policy_sha256": sha(train_dir / "training-policy.json")}
                if mapper_training == "residual-only" else {}
            ),
        },
    )
    return 0


def _optimized_pair(runtime: CrossFamilyMultiGpuRuntime, args: argparse.Namespace) -> tuple[Any, Any, OptimizedSerialRuntime, OptimizedSerialRuntime]:
    source_fp, target_fp, renderer_fp = _fingerprints(args.source, args.target)
    dense_runtime = OptimizedSerialRuntime(
        runtime,
        SERIAL_VARIANTS["optimized_bf16_chunk8"],
        source_fingerprint=source_fp,
        target_fingerprint=target_fp,
        renderer_version=renderer_fp,
    )
    sparse_runtime = OptimizedSerialRuntime(
        runtime,
        SERIAL_VARIANTS["optimized_sparse_bf16_chunk8"],
        source_fingerprint=source_fp,
        target_fingerprint=target_fp,
        renderer_version=renderer_fp,
    )
    return (
        _EvaluationAdapter(dense_runtime),
        _EvaluationAdapter(sparse_runtime),
        dense_runtime,
        sparse_runtime,
    )


def _run_unrecorded_8k_warmup(
    runtime: CrossFamilyMultiGpuRuntime,
    args: argparse.Namespace,
    output_path: Path,
) -> None:
    warmup_base = build_length_diagnostics(
        _load_cases(args.output / "data" / "warmup.json"),
        runtime.target_tokenizer,
        lengths=(8192,),
        count_per_length=1,
    )[0]
    case = expand_questions([warmup_base])[0]
    dense, sparse, dense_runtime, sparse_runtime = _optimized_pair(runtime, args)
    rows = []
    try:
        for name, adapter, arm in (
            ("native", dense, "native"),
            ("dense", dense, "mapped"),
            ("sparse", sparse, "mapped"),
        ):
            row = evaluate_one(
                adapter, case, arm, max_new_tokens=8, instrument=False
            )
            if not bool(row["finite_logits"]):
                raise RuntimeError(f"8K {name} warmup produced nonfinite logits")
            rows.append(
                {
                    "arm": name,
                    "case": row.get("case", row.get("case_id")),
                    "generated_tokens": row["generated_tokens"],
                    "terminated": row["terminated"],
                    "finite_logits": row["finite_logits"],
                    "descriptive_total_first_logit_ms_excluded": row[
                        "total_first_logit_ms"
                    ],
                }
            )
    finally:
        dense_runtime.close()
        sparse_runtime.close()
    _write_json(
        output_path,
        {
            "measurement_included": False,
            "purpose": "unrecorded 8K native/dense/sparse warmup on a disjoint warmup identity",
            "rows": rows,
        },
    )


def _development_acceptance(
    summary: dict[str, Any], rows: list[dict[str, Any]]
) -> dict[str, bool]:
    """Apply the frozen per-length quality, control, and speed gates."""

    indexed = {
        (row["case"], int(row["repeat"]), row["arm"]): row for row in rows
    }
    gates: dict[str, bool] = {
        "dense_sparse_generated_token_eos_exact": bool(
            summary["gates"]["dense_sparse_generated_token_eos_exact"]
        ),
        "all_timing_logits_finite": bool(
            summary["gates"]["all_timing_logits_finite"]
        ),
        "sparse_8k_paired_savings_positive": float(
            summary["per_bucket"]["8192"]["paired"]["sparse_vs_native"][
                "median_percent_saved"
            ]
        )
        > 0.0,
    }
    geometry_fields = (
        "source_tokens",
        "target_prefix_tokens",
        "suffix_tokens",
        "prefix_cache_tokens",
        "target_input_tokens",
    )
    for bucket in LENGTHS:
        bucket_summary = summary["per_bucket"][str(bucket)]
        arms = bucket_summary["arms"]
        prefix = f"length_{bucket}"
        gates[f"{prefix}_at_least_64_development_questions"] = (
            int(arms["sparse"]["unique_case_count"]) >= 64
        )
        gates[f"{prefix}_native_accuracy_at_least_95pct"] = (
            float(arms["native"]["accuracy"]) >= 0.95
        )
        gates[f"{prefix}_sparse_accuracy_at_least_95pct"] = (
            float(arms["sparse"]["accuracy"]) >= MIN_DEVELOPMENT_ACCURACY
        )
        gates[f"{prefix}_native_sparse_gap_at_most_5pp"] = (
            float(arms["native"]["accuracy"]) - float(arms["sparse"]["accuracy"])
            <= 0.05 + 1e-12
        )
        gates[f"{prefix}_wrong_source_counterfactual_at_least_90pct"] = (
            float(arms["wrong_source"]["counterfactual_accuracy"]) >= 0.90
        )
        gates[f"{prefix}_wrong_native_counterfactual_at_least_95pct"] = (
            float(arms["wrong_native"]["counterfactual_accuracy"]) >= 0.95
        )
        for arm in ("source_zero", "target_zero", "no_context"):
            gates[f"{prefix}_{arm}_accuracy_at_most_40pct"] = (
                float(arms[arm]["accuracy"]) <= 0.40
            )
        bucket_rows = [
            row
            for row in rows
            if int(row["bucket"]) == bucket and int(row["repeat"]) == 0
        ]
        case_ids = {row["case"] for row in bucket_rows}
        def answer_changed(row: dict[str, Any]) -> bool:
            return str(row["gold"]).casefold().strip().strip(". !\n") != str(
                row["counterfactual_gold"]
            ).casefold().strip().strip(". !\n")

        changed_ids = {
            case_id for case_id in case_ids
            if answer_changed(indexed[(case_id, 0, "sparse")])
        }
        unchanged_ids = case_ids - changed_ids
        gates[f"{prefix}_counterfactual_labels_consistent"] = all(
            row.get("counterfactual_answer_changed") is answer_changed(row)
            for row in bucket_rows
        )
        gates[f"{prefix}_changed_counterfactual_count_valid"] = (
            len(changed_ids) == (16 if unchanged_ids else 64)
        )
        gates[f"{prefix}_unchanged_counterfactual_count_valid"] = (
            len(unchanged_ids) in (0, 48)
        )
        for group, ids in (("changed", changed_ids), ("unchanged", unchanged_ids)):
            for arm, threshold in (("wrong_source", 0.90), ("wrong_native", 0.95)):
                # Final questions all change; their empty unchanged group is inapplicable.
                rate = (
                    sum(bool(indexed[(case_id, 0, arm)]["counterfactual_correct"])
                        for case_id in ids) / len(ids)
                    if ids else None
                )
                gates[f"{prefix}_{group}_{arm}_accuracy_at_least_{int(threshold * 100)}pct"] = (
                    rate >= threshold if rate is not None else group == "unchanged"
                )
        gates[f"{prefix}_native_split_exact"] = all(
            indexed[(case_id, 0, "native")]["generated_tokens"]
            == indexed[(case_id, 0, "split_native")]["generated_tokens"]
            and indexed[(case_id, 0, "native")]["terminated"]
            == indexed[(case_id, 0, "split_native")]["terminated"]
            for case_id in case_ids
        )
        gates[f"{prefix}_counterfactual_geometry_equal"] = all(
            indexed[(case_id, 0, "sparse")][field]
            == indexed[(case_id, 0, "wrong_source")][field]
            for case_id in case_ids
            for field in geometry_fields
        )
        gates[f"{prefix}_all_control_logits_finite"] = all(
            bool(row["finite_logits"])
            for row in bucket_rows
            if row["arm"]
            in {
                "split_native",
                "wrong_source",
                "wrong_native",
                "source_zero",
                "target_zero",
                "no_context",
            }
        )
    return gates


def _development(args: argparse.Namespace) -> int:
    root = args.output
    if not (root / "train" / "DONE.json").is_file():
        raise ValueError("development requires a completed training stage")
    _validate_existing_campaign(args)
    stage_dir = root / "development"
    stage_dir.mkdir(parents=False, exist_ok=False)
    checkpoints = _validate_checkpoint_hashes(root)
    runtime = _load_runtime(args)
    dev_cases = expand_questions(_load_cases(root / "data" / "dev.json"))
    scores: list[dict[str, Any]] = []
    best_score: tuple[float, float] | None = None
    best_path: Path | None = None
    for path in checkpoints:
        state = torch.load(path, map_location="cpu", weights_only=True)
        runtime.mapper.load_state_dict(state["state_dict"], strict=True)
        rows_path = stage_dir / f"selection-{path.stem}.jsonl"
        summary = evaluate(runtime, dev_cases, rows_path, arms=("mapped",), instrument=False)
        score = (metric(summary, "accuracy"), -metric(summary, "mean_gold_first_token_nll"))
        record = {
            "checkpoint": str(path),
            "checkpoint_sha256": sha(path),
            "step": int(state["step"]),
            "accuracy": score[0],
            "mean_gold_first_token_nll": -score[1],
            "validation_errors": summary.get("validation_errors", []),
        }
        scores.append(record)
        if not record["validation_errors"] and (best_score is None or score > best_score):
            best_score, best_path = score, path
        del state
    if best_path is None or best_score is None:
        raise RuntimeError("no valid development checkpoint")
    selected = torch.load(best_path, map_location="cpu", weights_only=True)
    runtime.mapper.load_state_dict(selected["state_dict"], strict=True)
    selection = {
        "rule": "highest development exact-answer accuracy, then lower first-token NLL, then earliest step",
        "checkpoint": str(best_path),
        "checkpoint_sha256": sha(best_path),
        "step": int(selected["step"]),
        "accuracy": best_score[0],
        "mean_gold_first_token_nll": -best_score[1],
        "candidates": scores,
    }
    _write_json(stage_dir / "selection.json", selection)
    recovery_path = root / "recovery.json"
    recovery = _load_json(recovery_path) if recovery_path.is_file() else None
    if recovery is not None and selection["checkpoint_sha256"] != recovery[
        "parent_selected_checkpoint_sha256"
    ]:
        raise ValueError("evaluation-only recovery changed the selected checkpoint")
    _run_unrecorded_8k_warmup(runtime, args, stage_dir / "warmup-8k.json")
    diagnostic_bases = build_length_diagnostics(
        _load_cases(root / "data" / "dev.json"),
        runtime.target_tokenizer,
        lengths=LENGTHS,
        count_per_length=DEVELOPMENT_BASES_PER_LENGTH,
    )
    paired_cases = expand_questions(diagnostic_bases)
    _write_json(stage_dir / "paired-cases.json", paired_cases)
    if recovery is not None and sha(stage_dir / "paired-cases.json") != recovery[
        "parent_paired_cases_sha256"
    ]:
        raise ValueError("evaluation-only recovery changed frozen development cases")
    dense, sparse, dense_runtime, sparse_runtime = _optimized_pair(runtime, args)
    try:
        paired = run_paired_rows(
            dense,
            sparse,
            paired_cases,
            stage_dir / "paired-rows.jsonl",
            stage="development",
            checkpoint_sha256=selection["checkpoint_sha256"],
            repeats=3,
            include_controls=True,
            allow_unchanged_counterfactual=True,
            progress=lambda completed, total: _event(
                root, "development_paired", completed=completed, total=total
            ),
        )
    finally:
        dense_runtime.close()
        sparse_runtime.close()
    _write_json(stage_dir / "paired-summary.json", paired)
    paired_rows = [
        json.loads(line)
        for line in (stage_dir / "paired-rows.jsonl").read_text().splitlines()
    ]
    acceptance_gates = _development_acceptance(paired, paired_rows)
    accepted = all(acceptance_gates.values())
    verdict = {
        "time": time.time(),
        "accepted": accepted,
        "selection": selection,
        "paired_gates": paired["gates"],
        "acceptance_gates": acceptance_gates,
        "failed_gates": sorted(
            name for name, passed in acceptance_gates.items() if not passed
        ),
        "final_has_not_run": True,
    }
    _write_json(stage_dir / ("ACCEPTED.json" if accepted else "REJECTED.json"), verdict)
    return 0 if accepted else 2


def _final(args: argparse.Namespace) -> int:
    root = args.output
    accepted_path = root / "development" / "ACCEPTED.json"
    if not accepted_path.is_file():
        raise ValueError("final evaluation requires an accepted development stage")
    _validate_existing_campaign(args)
    _validate_checkpoint_hashes(root)
    accepted = _load_json(accepted_path)
    selection = accepted["selection"]
    checkpoint_path = Path(selection["checkpoint"])
    if sha(checkpoint_path) != selection["checkpoint_sha256"]:
        raise ValueError("selected checkpoint changed after development acceptance")
    final_dir = root / "final"
    final_dir.mkdir(parents=False, exist_ok=False)
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    runtime = _load_runtime(args, state)
    cases = _load_cases(root / "data" / "final.json")
    _run_unrecorded_8k_warmup(runtime, args, final_dir / "warmup-8k.json")
    dense, sparse, dense_runtime, sparse_runtime = _optimized_pair(runtime, args)
    try:
        summary = run_paired_rows(
            dense,
            sparse,
            cases,
            final_dir / "rows.jsonl",
            stage="fresh_final",
            checkpoint_sha256=selection["checkpoint_sha256"],
            repeats=3,
            include_controls=True,
            progress=lambda completed, total: _event(
                root, "fresh_final", completed=completed, total=total
            ),
        )
    finally:
        dense_runtime.close()
        sparse_runtime.close()
    _write_json(final_dir / "summary.json", summary)
    final_rows = [
        json.loads(line) for line in (final_dir / "rows.jsonl").read_text().splitlines()
    ]
    quality_gates = _development_acceptance(summary, final_rows)
    quality_passed = all(quality_gates.values())
    done = {
        "time": time.time(),
        "evaluation_completed": True,
        "quality_passed": quality_passed,
        "quality_failed": not quality_passed,
        "selection": selection,
        "quality_scope": "synthetic eight-record recall; 2K-8K are length extrapolation",
        "checkpoint_sha256": selection["checkpoint_sha256"],
        "artifact_sha256": {
            "rows": sha(final_dir / "rows.jsonl"),
            "summary": sha(final_dir / "summary.json"),
            "cases": sha(root / "data" / "final.json"),
        },
        "runtime_gates": summary["gates"],
        "quality_gates": quality_gates,
        "failed_quality_gates": sorted(
            name for name, passed in quality_gates.items() if not passed
        ),
    }
    _write_json(final_dir / "DONE.json", done)
    _write_json(root / "DONE.json", done)
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--target", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--excluded-identities", required=True, type=Path)
    parser.add_argument(
        "--stage",
        required=True,
        choices=("prepare", "smoke", "train", "development", "final"),
    )
    parser.add_argument("--seed", type=int, default=202610030)
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--steps", type=int, default=512)
    parser.add_argument("--train-count", type=int, choices=TRAIN_COUNT_CHOICES, default=64)
    parser.add_argument("--paired-counterfactual-training", action="store_true")
    parser.add_argument("--ridge", type=float, default=0.01)
    parser.add_argument("--ridge-accumulation", choices=("fp32", "fp64"), default="fp32")
    parser.add_argument("--mapper-training", choices=MAPPER_TRAINING_CHOICES, default="full")
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--mse-weight", type=float, default=0.05)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    checkpoint_steps(args.steps)
    torch.set_num_threads(8)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        if args.stage == "prepare":
            return _prepare(args)
        if args.stage == "smoke":
            return _smoke(args)
        if args.stage == "train":
            return _training(args)
        if args.stage == "development":
            return _development(args)
        return _final(args)
    except BaseException as exc:
        failure_root = args.output if args.output.exists() else args.output.parent
        _write_json(
            failure_root / f"FAILED-{args.stage}.json",
            {"time": time.time(), "error": repr(exc), "traceback": traceback.format_exc()},
        )
        raise
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    raise SystemExit(main())
