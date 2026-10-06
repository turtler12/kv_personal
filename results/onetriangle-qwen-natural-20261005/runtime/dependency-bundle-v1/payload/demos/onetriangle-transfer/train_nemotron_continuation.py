# pyright: reportMissingImports=false
"""Warm-start V4 with frozen Nemotron full-continuation teacher KL."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
from typing import Any, Mapping, Sequence

import torch


_DEMO = Path(__file__).resolve().parent
_ROOT = _DEMO.parents[1]
for _path in (_DEMO, _ROOT / "research"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from learned_mapper import SCHEMA, checkpoint_metadata  # noqa: E402
from nemotron_continuation_data import (  # noqa: E402
    REVISION as DATASET_REVISION,
    TOKENIZER_VOCAB_SHA256,
    canonical_json,
    load_selection,
    token_sha256,
)
from reasoning_distillation import reasoning_distillation_losses  # noqa: E402
from train_mapper import (  # noqa: E402
    SOURCE_ID,
    SOURCE_REVISION,
    TARGET_ID,
    TARGET_REVISION,
    _content_width,
    _model_input,
    _runtime_imports,
    _target_device_map,
    _validate_models,
    _validate_snapshot,
)


PROMPT_FORMAT = "frozen Nemotron Qwen chat-template prefix/suffix/continuation token IDs"
V4_CHECKPOINT_SHA256 = "f57dc3d14946fa30189ff340c080fd22fc450d874479af4e6e04417a56f57e8c"
PRODUCTION_PROTOCOL = {
    "epochs": 2,
    "eval_every": 64,
    "lr": 3e-6,
    "weight_decay": 0.0,
    "max_grad_norm": 1.0,
    "kl_weight": 1.0,
    "ce_weight": 0.0,
    "token_chunk_size": 32,
    "seed": 20261005,
}


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def _atomic_checkpoint(
    path: str | Path, mapper: torch.nn.Module, metadata: Mapping[str, Any]
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(
        {
            "metadata": dict(metadata),
            "state_dict": {
                name: value.detach().cpu() for name, value in mapper.state_dict().items()
            },
        },
        temporary,
    )
    os.replace(temporary, path)


def _prepare_output_directory(path: str | Path) -> Path:
    output = Path(path)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"refusing to overwrite nonempty output path: {output}")
    output.mkdir(parents=True, exist_ok=True)
    return output


def _validate_hyperparameters(args: argparse.Namespace) -> None:
    scalar_values = (
        args.lr,
        args.weight_decay,
        args.max_grad_norm,
        args.kl_weight,
        args.ce_weight,
        args.max_capture_gib,
    )
    if (
        not all(math.isfinite(value) for value in scalar_values)
        or args.epochs <= 0
        or args.eval_every <= 0
        or args.lr <= 0
        or args.weight_decay < 0
        or args.max_grad_norm <= 0
        or args.kl_weight < 0
        or args.ce_weight < 0
        or args.kl_weight + args.ce_weight <= 0
        or args.token_chunk_size <= 0
        or args.max_capture_gib <= 0
    ):
        raise ValueError("invalid continuation-training hyperparameters")


def _validate_production_protocol(args: argparse.Namespace) -> None:
    if args.allow_nonstandard_models:
        return
    mismatches = {
        name: (getattr(args, name), expected)
        for name, expected in PRODUCTION_PROTOCOL.items()
        if getattr(args, name) != expected
    }
    if mismatches:
        raise ValueError(f"production continuation protocol mismatch: {mismatches}")


def _vocab_sha256(tokenizer: Any) -> str:
    return hashlib.sha256(
        canonical_json(sorted(tokenizer.get_vocab().items())).encode()
    ).hexdigest()


def _validate_tokenizers(source: Any, target: Any) -> None:
    source_hash = _vocab_sha256(source)
    target_hash = _vocab_sha256(target)
    if source_hash != TOKENIZER_VOCAB_SHA256 or target_hash != source_hash:
        raise ValueError("source/target tokenizer vocabulary does not match the frozen manifest")
    if source.eos_token_id != target.eos_token_id:
        raise ValueError("source/target EOS token IDs differ")


def _validate_model_token_ids(
    rows: Sequence[Mapping[str, Any]], tokenizer: Any
) -> None:
    eos = int(tokenizer.eos_token_id)
    vocabulary_size = len(tokenizer.get_vocab())
    for row in rows:
        forced_continuation_batch(row, eos)
        for field in ("prefix_token_ids", "suffix_token_ids", "continuation_token_ids"):
            ids = row[field]
            if any(
                isinstance(value, bool)
                or not isinstance(value, int)
                or not 0 <= value < vocabulary_size
                for value in ids
            ):
                raise ValueError(f"{field} contains an out-of-vocabulary token ID")


def _validate_cohort(
    selection: Mapping[str, Any],
    *,
    expected_train: int = 128,
    expected_dev: int = 32,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    policy = selection["policy"]
    train = list(selection["train"])
    dev = list(selection["dev"])
    if (len(train), len(dev)) != (expected_train, expected_dev):
        raise ValueError(
            f"frozen cohort must contain {expected_train} train and {expected_dev} dev records"
        )
    if policy.get("train_records") != expected_train or policy.get("dev_records") != expected_dev:
        raise ValueError("manifest policy split counts disagree with the trainer contract")
    all_rows = [*train, *dev]
    uuids = [row["uuid"] for row in all_rows]
    if len(set(uuids)) != len(uuids):
        raise ValueError("frozen UUIDs overlap across splits or reasoning modes")
    for split_name, rows in (("train", train), ("dev", dev)):
        modes = {mode: sum(row["mode"] == mode for row in rows) for mode in ("reasoning_off", "reasoning_on")}
        if modes != {"reasoning_off": len(rows) // 2, "reasoning_on": len(rows) // 2}:
            raise ValueError(f"{split_name} reasoning modes are not balanced")
    for row in all_rows:
        prefix = row["prefix_token_ids"]
        suffix = row["suffix_token_ids"]
        continuation = row["continuation_token_ids"]
        if not prefix or not suffix or not continuation:
            raise ValueError("prefix, private-query suffix, and continuation must be nonempty")
        for name, ids in (
            ("prefix", prefix),
            ("suffix", suffix),
            ("continuation", continuation),
        ):
            if row[f"{name}_tokens"] != len(ids) or row[f"{name}_token_sha256"] != token_sha256(ids):
                raise ValueError(f"{name} token IDs do not match their frozen evidence")
        if not policy["min_prefix_tokens"] <= len(prefix) <= policy["max_prefix_tokens"]:
            raise ValueError("prefix violates frozen token bounds")
        if not policy["min_continuation_tokens"] <= len(continuation) <= policy["max_continuation_tokens"]:
            raise ValueError("continuation violates frozen token bounds")
        if row["full_session_tokens"] > policy["max_session_tokens"]:
            raise ValueError("record exceeds the frozen session cap")
        if row["full_session_tokens"] != len(prefix) + len(suffix) + len(continuation):
            raise ValueError("full_session_tokens does not match the frozen token partition")
    return train, dev


def forced_continuation_batch(
    row: Mapping[str, Any], eos_token_id: int
) -> dict[str, torch.Tensor]:
    """Align each continuation token with the preceding suffix/continuation logit."""
    suffix = [int(value) for value in row["suffix_token_ids"]]
    continuation = [int(value) for value in row["continuation_token_ids"]]
    if not suffix or not continuation:
        raise ValueError("suffix and continuation must be nonempty")
    if continuation[-1] != eos_token_id or continuation.count(eos_token_id) != 1:
        raise ValueError("continuation must contain exactly one terminal EOS")
    input_ids = suffix + continuation[:-1]
    labels = [-100] * (len(suffix) - 1) + continuation
    if len(input_ids) != len(labels):
        raise AssertionError("teacher-forcing shift produced misaligned tensors")
    return {
        "input_ids": torch.tensor([input_ids], dtype=torch.long),
        "attention_mask": torch.ones((1, len(input_ids)), dtype=torch.long),
        "labels": torch.tensor([labels], dtype=torch.long),
    }


def training_schedule(
    rows: Sequence[dict[str, Any]], epochs: int, seed: int
) -> list[dict[str, Any]]:
    if epochs <= 0:
        raise ValueError("epochs must be positive")
    result: list[dict[str, Any]] = []
    original = list(rows)
    for epoch in range(epochs):
        current = list(original)
        random.Random(seed + epoch).shuffle(current)
        result.extend(current)
    if len(result) != len(rows) * epochs:
        raise AssertionError("training schedule dropped frozen records")
    return result


def estimate_capture_bytes(
    rows: Sequence[Mapping[str, Any]], source_config: Any, target_config: Any
) -> dict[str, int]:
    tokens = sum(int(row["prefix_tokens"]) for row in rows)
    elements_per_token = (
        int(source_config.num_hidden_layers) * _content_width(source_config)
        + int(target_config.num_hidden_layers) * _content_width(target_config)
    )
    tensor_bytes = tokens * elements_per_token * 2
    return {
        "records": len(rows),
        "prefix_tokens": tokens,
        "bf16_tensor_bytes": tensor_bytes,
        "guard_bytes_with_10pct_overhead": (tensor_bytes * 11 + 9) // 10,
    }


def _validate_production_layout(args: argparse.Namespace) -> set[torch.device]:
    layouts = {
        "three-gpu": (3, "cuda:0", "cuda:1,cuda:2"),
        "two-gpu": (2, "cuda:0", "cuda:0,cuda:1"),
    }
    required_devices, source_device, target_devices = layouts[args.layout]
    if torch.cuda.device_count() < required_devices:
        raise RuntimeError(
            f"{args.layout} continuation training requires {required_devices} visible GPUs"
        )
    if (args.source_device, args.target_devices, args.target_split_layer) != (
        source_device,
        target_devices,
        32,
    ):
        raise ValueError(
            f"{args.layout} layout requires source {source_device}, target {target_devices}, split layer 32"
        )
    if args.layout == "two-gpu" and not args.offload_source_after_capture:
        raise ValueError("two-gpu layout requires source offload after prefix captures")
    return {torch.device(value) for value in target_devices.split(",")}


def _capture_prefix(model: Any, ids: Sequence[int]) -> tuple[torch.Tensor, list[int]]:
    capture_content = _runtime_imports()[2]
    input_ids = torch.tensor([list(ids)], dtype=torch.long, device=_model_input(model))
    observed: list[int] = []

    def audit(_module: Any, _args: Any, kwargs: Mapping[str, Any]) -> None:
        observed.append(int(kwargs["input_ids"].shape[1]))

    handle = model.register_forward_pre_hook(audit, with_kwargs=True)
    try:
        with torch.no_grad():
            cache = model(
                input_ids=input_ids, use_cache=True, logits_to_keep=1
            ).past_key_values
            content = capture_content(cache, model, torch.device("cpu"))
    finally:
        handle.remove()
    # Clone outside inference mode so the tensor can later enter autograd graphs.
    return content.detach().to(dtype=torch.bfloat16).clone(), observed


def capture_records(
    source: Any,
    target: Any,
    rows: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    captures = []
    for index, row in enumerate(rows):
        source_content, source_forwards = _capture_prefix(source, row["prefix_token_ids"])
        target_content, target_forwards = _capture_prefix(target, row["prefix_token_ids"])
        expected = [int(row["prefix_tokens"])]
        if source_forwards != expected or target_forwards != expected:
            raise RuntimeError("prefix capture forward audit failed")
        captures.append(
            {
                "row": row,
                "source": source_content,
                "target": target_content,
                "capture_audit": {
                    "source_prefix_forward_lengths": source_forwards,
                    "native_target_prefix_forward_lengths": target_forwards,
                    "private_query_in_prefix": False,
                },
            }
        )
        print(
            json.dumps(
                {
                    "event": "capture",
                    "done": index + 1,
                    "total": len(rows),
                    "uuid": row["uuid"],
                    "prefix_tokens": row["prefix_tokens"],
                }
            ),
            flush=True,
        )
    return captures


def _load_warm_start(
    path: str | Path,
    *,
    source_layers: int,
    source_width: int,
    target_layers: int,
    target_width: int,
    source_revision: str,
    target_revision: str,
    device: torch.device,
    expected_sha256: str = V4_CHECKPOINT_SHA256,
) -> tuple[torch.nn.Module, dict[str, Any], str]:
    observed_sha256 = _sha256_file(path)
    if observed_sha256 != expected_sha256:
        raise ValueError(
            f"warm-start checkpoint SHA-256 mismatch: {observed_sha256} != {expected_sha256}"
        )
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or not isinstance(payload.get("metadata"), dict) or not isinstance(payload.get("state_dict"), dict):
        raise ValueError("warm-start checkpoint requires metadata and state_dict")
    metadata = dict(payload["metadata"])
    expected = {
        "schema": SCHEMA,
        "source_model_id": SOURCE_ID,
        "source_revision": source_revision,
        "target_model_id": TARGET_ID,
        "target_revision": target_revision,
        "source_layers": source_layers,
        "source_width": source_width,
        "target_layers": target_layers,
        "target_width": target_width,
    }
    mismatches = {
        key: (metadata.get(key), value)
        for key, value in expected.items()
        if metadata.get(key) != value
    }
    rank = metadata.get("rank")
    if isinstance(rank, bool) or not isinstance(rank, int) or rank <= 0:
        mismatches["rank"] = (rank, "positive integer")
    if mismatches:
        raise ValueError(f"warm-start checkpoint metadata mismatch: {mismatches}")
    CacheTranslator = _runtime_imports()[0]
    mapper = CacheTranslator(
        source_layers, source_width, target_layers, target_width, rank
    ).to(device)
    mapper.load_state_dict(payload["state_dict"], strict=True)
    return mapper, metadata, observed_sha256


def _distillation_losses(
    mapper: Any,
    target: Any,
    capture: Mapping[str, Any],
    *,
    token_chunk_size: int,
    eos_token_id: int,
    folded: bool,
) -> tuple[torch.Tensor, torch.Tensor, int, dict[str, Any]]:
    mapper_tensor = next(iter(mapper.parameters()), None)
    if mapper_tensor is None:
        mapper_tensor = next(iter(mapper.buffers()), None)
    if mapper_tensor is None:
        raise ValueError("mapper has no parameters or buffers")
    mapper_device = mapper_tensor.device
    source = capture["source"].to(mapper_device, non_blocking=True)
    teacher = capture["target"].to(mapper_device, non_blocking=True)
    batch = forced_continuation_batch(capture["row"], eos_token_id)
    observed: list[int] = []

    def audit(_module: Any, _args: Any, kwargs: Mapping[str, Any]) -> None:
        observed.append(int(kwargs["input_ids"].shape[1]))

    handle = target.model.register_forward_pre_hook(audit, with_kwargs=True)
    try:
        prediction = mapper(source.float() if not folded else source)
        ce, kl, tokens = reasoning_distillation_losses(
            target,
            prediction,
            teacher.float() if not folded else teacher,
            batch,
            token_chunk_size,
            folded=folded,
        )
    finally:
        handle.remove()
    suffix_length = int(batch["input_ids"].shape[1])
    if observed != [suffix_length, suffix_length]:
        raise RuntimeError(
            f"receiver forwarded unexpected token lengths: {observed}, expected suffix-only {suffix_length}"
        )
    return ce, kl, tokens, {
        "student_and_teacher_suffix_forward_lengths": observed,
        "target_prefix_forward_lengths_during_loss": [],
    }


def gradient_memory_smoke(
    mapper: Any,
    target: Any,
    capture: Mapping[str, Any],
    *,
    token_chunk_size: int,
    eos_token_id: int,
    ce_weight: float,
    kl_weight: float,
) -> dict[str, Any]:
    devices = sorted(
        {
            parameter.device
            for module in (target, mapper)
            for parameter in module.parameters()
            if parameter.device.type == "cuda"
        },
        key=str,
    )
    for device in devices:
        torch.cuda.reset_peak_memory_stats(device)
    mapper.zero_grad(set_to_none=True)
    ce, kl, tokens, audit = _distillation_losses(
        mapper,
        target,
        capture,
        token_chunk_size=token_chunk_size,
        eos_token_id=eos_token_id,
        folded=False,
    )
    loss = ce_weight * ce + kl_weight * kl
    loss.backward()
    squared = torch.zeros((), device=next(mapper.parameters()).device)
    parameter_gradients = 0
    for parameter in mapper.parameters():
        if parameter.grad is not None:
            parameter_gradients += 1
            squared = squared + parameter.grad.float().square().sum()
    gradient_norm = float(squared.sqrt().detach().cpu())
    if not torch.isfinite(loss) or not math.isfinite(gradient_norm) or gradient_norm <= 0:
        raise RuntimeError("production gradient smoke did not produce a finite nonzero mapper gradient")
    if any(parameter.grad is not None for parameter in target.parameters()):
        raise RuntimeError("frozen target received gradients during production smoke")
    mapper.zero_grad(set_to_none=True)
    return {
        "status": "passed",
        "record_uuid": capture["row"]["uuid"],
        "supervised_tokens": tokens,
        "ce": float(ce.detach().cpu()),
        "kl": float(kl.detach().cpu()),
        "loss": float(loss.detach().cpu()),
        "mapper_gradient_norm": gradient_norm,
        "mapper_parameters_with_gradients": parameter_gradients,
        "target_parameters_with_gradients": 0,
        "forward_audit": audit,
        "cuda_peak_allocated_bytes": {
            str(device): torch.cuda.max_memory_allocated(device) for device in devices
        },
        "cuda_peak_reserved_bytes": {
            str(device): torch.cuda.max_memory_reserved(device) for device in devices
        },
    }


def train_step(
    mapper: Any,
    target: Any,
    capture: Mapping[str, Any],
    optimizer: torch.optim.Optimizer,
    *,
    token_chunk_size: int,
    eos_token_id: int,
    ce_weight: float,
    kl_weight: float,
    max_grad_norm: float,
) -> dict[str, Any]:
    mapper.train()
    optimizer.zero_grad(set_to_none=True)
    ce, kl, tokens, audit = _distillation_losses(
        mapper,
        target,
        capture,
        token_chunk_size=token_chunk_size,
        eos_token_id=eos_token_id,
        folded=False,
    )
    loss = ce_weight * ce + kl_weight * kl
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(mapper.parameters(), max_grad_norm)
    if not torch.isfinite(loss) or not torch.isfinite(grad_norm):
        raise RuntimeError("non-finite continuation loss or mapper gradient")
    if any(parameter.grad is not None for parameter in target.parameters()):
        raise RuntimeError("frozen target received gradients")
    optimizer.step()
    return {
        "uuid": capture["row"]["uuid"],
        "mode": capture["row"]["mode"],
        "supervised_tokens": tokens,
        "ce": float(ce.detach().cpu()),
        "kl": float(kl.detach().cpu()),
        "loss": float(loss.detach().cpu()),
        "gradient_norm_before_clip": float(grad_norm.detach().cpu()),
        "forward_audit": audit,
    }


@torch.no_grad()
def evaluate_folded(
    mapper: Any,
    target: Any,
    captures: Sequence[Mapping[str, Any]],
    *,
    token_chunk_size: int,
    eos_token_id: int,
) -> dict[str, Any]:
    from router.research.real_kv_transfer.cross_family_optimized import fold_mapper

    mapper.eval()
    folded = fold_mapper(mapper, torch.bfloat16, layer_chunk_size=8).eval()
    totals = defaultdict(float)
    by_mode: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    rows = []
    try:
        for capture in captures:
            ce, kl, tokens, audit = _distillation_losses(
                folded,
                target,
                capture,
                token_chunk_size=token_chunk_size,
                eos_token_id=eos_token_id,
                folded=True,
            )
            mode = capture["row"]["mode"]
            ce_value = float(ce.cpu())
            kl_value = float(kl.cpu())
            totals["ce_sum"] += ce_value * tokens
            totals["kl_sum"] += kl_value * tokens
            totals["tokens"] += tokens
            totals["records"] += 1
            by_mode[mode]["ce_sum"] += ce_value * tokens
            by_mode[mode]["kl_sum"] += kl_value * tokens
            by_mode[mode]["tokens"] += tokens
            by_mode[mode]["records"] += 1
            rows.append(
                {
                    "uuid": capture["row"]["uuid"],
                    "mode": mode,
                    "supervised_tokens": tokens,
                    "ce": ce_value,
                    "kl": kl_value,
                    "forward_audit": audit,
                }
            )
    finally:
        del folded
    if not totals["tokens"]:
        raise ValueError("development cohort has no supervised continuation tokens")
    modes = {
        mode: {
            "records": int(values["records"]),
            "supervised_tokens": int(values["tokens"]),
            "token_weighted_ce": values["ce_sum"] / values["tokens"],
            "token_weighted_kl": values["kl_sum"] / values["tokens"],
        }
        for mode, values in sorted(by_mode.items())
    }
    return {
        "records": int(totals["records"]),
        "supervised_tokens": int(totals["tokens"]),
        "token_weighted_ce": totals["ce_sum"] / totals["tokens"],
        "token_weighted_kl": totals["kl_sum"] / totals["tokens"],
        "by_mode": modes,
        "rows": rows,
        "serving_mapper": "folded-bfloat16-layer-chunk-8",
    }


def _metadata(
    base: Mapping[str, Any],
    args: argparse.Namespace,
    selection: Mapping[str, Any],
    warm_start_sha256: str,
    step: int,
    dev: Mapping[str, Any],
    supervised_tokens_seen: int,
) -> dict[str, Any]:
    required = {
        key: base[key]
        for key in (
            "source_model_id",
            "source_revision",
            "target_model_id",
            "target_revision",
            "source_layers",
            "source_width",
            "target_layers",
            "target_width",
            "rank",
        )
    }
    return checkpoint_metadata(
        **required,
        normalize_keys=bool(base.get("normalize_keys", False)),
        prompt_format=PROMPT_FORMAT,
        step=step,
        dev_metrics={
            key: dev[key]
            for key in (
                "records",
                "supervised_tokens",
                "token_weighted_ce",
                "token_weighted_kl",
                "serving_mapper",
            )
        },
        dataset={
            "id": "nvidia/Nemotron-SFT-Instruction-Following-Chat-v2",
            "revision": DATASET_REVISION,
            "selection_file_sha256": args.selection_file_sha256,
            "selection_receipt_sha256": args.receipt_file_sha256,
            "selection_semantic_sha256": selection["selection_semantic_sha256"],
            "train_records": len(selection["train"]),
            "dev_records": len(selection["dev"]),
            "test_accessed": False,
            "sealed_eval_overlap_excluded": True,
        },
        objective={
            "native_to_mapped_full_vocabulary_kl": args.kl_weight,
            "forced_continuation_ce": args.ce_weight,
            "token_chunk_size": args.token_chunk_size,
            "optimizer": "AdamW",
            "learning_rate": args.lr,
            "weight_decay": args.weight_decay,
            "max_gradient_norm": args.max_grad_norm,
            "epochs": args.epochs,
            "updates": args.total_updates,
            "supervised_tokens_seen": supervised_tokens_seen,
        },
        parent_checkpoint_sha256=warm_start_sha256,
        parent_checkpoint_metadata_step=base.get("step"),
        continuation_step=step,
        inference_fold="bfloat16-layer-chunk-8",
        synthetic_model_generated_corpus=True,
        general_usefulness_claim=False,
    )


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    output = _prepare_output_directory(args.output)
    warm_start_sha256 = _sha256_file(args.initial_checkpoint)
    if warm_start_sha256 != V4_CHECKPOINT_SHA256:
        raise ValueError(
            f"warm-start checkpoint SHA-256 mismatch: {warm_start_sha256} != {V4_CHECKPOINT_SHA256}"
        )
    selection = load_selection(args.manifest, args.receipt)
    train_rows, dev_rows = _validate_cohort(selection)
    args.selection_file_sha256 = _sha256_file(args.manifest)
    args.receipt_file_sha256 = _sha256_file(args.receipt)
    args.total_updates = len(train_rows) * args.epochs
    if args.total_updates != 256 and not args.allow_nonstandard_models:
        raise ValueError("production protocol requires exactly two passes / 256 updates")
    source_config = AutoConfig.from_pretrained(args.source, local_files_only=True)
    target_config = AutoConfig.from_pretrained(args.target, local_files_only=True)
    memory = estimate_capture_bytes([*train_rows, *dev_rows], source_config, target_config)
    if memory["guard_bytes_with_10pct_overhead"] > int(args.max_capture_gib * 1024**3):
        raise MemoryError(
            f"frozen capture cohort requires {memory['guard_bytes_with_10pct_overhead'] / 1024**3:.1f} GiB including 10% overhead, above --max-capture-gib={args.max_capture_gib}; do not truncate or reduce frozen records"
        )
    production = args.source_device.startswith("cuda")
    expected_target_devices: set[torch.device] = set()
    if production:
        expected_target_devices = _validate_production_layout(args)
        _validate_snapshot(args.source, args.source_revision, "source")
        _validate_snapshot(args.target, args.target_revision, "target")
    source_tokenizer = AutoTokenizer.from_pretrained(args.source, local_files_only=True)
    target_tokenizer = AutoTokenizer.from_pretrained(args.target, local_files_only=True)
    _validate_tokenizers(source_tokenizer, target_tokenizer)
    _validate_model_token_ids([*train_rows, *dev_rows], target_tokenizer)
    dtype = torch.bfloat16 if production else torch.float32
    source_kwargs: dict[str, Any] = {
        "torch_dtype": dtype,
        "attn_implementation": "sdpa",
        "local_files_only": True,
        "trust_remote_code": False,
    }
    if production:
        source_kwargs.update(device_map={"": args.source_device}, low_cpu_mem_usage=True)
    source = AutoModelForCausalLM.from_pretrained(args.source, **source_kwargs)
    if not production:
        source.to(args.source_device)
    if production:
        target = AutoModelForCausalLM.from_pretrained(
            args.target,
            torch_dtype=dtype,
            attn_implementation="sdpa",
            local_files_only=True,
            trust_remote_code=False,
            low_cpu_mem_usage=True,
            device_map=_target_device_map(
                int(target_config.num_hidden_layers),
                tuple(args.target_devices.split(",")),
                args.target_split_layer,
            ),
        )
    else:
        target = AutoModelForCausalLM.from_pretrained(
            args.target,
            torch_dtype=dtype,
            attn_implementation="sdpa",
            local_files_only=True,
            trust_remote_code=False,
        ).to(args.source_device)
    source.eval().requires_grad_(False)
    target.eval().requires_grad_(False)
    _validate_models(source, target, production and not args.allow_nonstandard_models)
    all_rows = [*dev_rows, *train_rows]
    captures = capture_records(source, target, all_rows)
    dev_captures = captures[: len(dev_rows)]
    train_captures = captures[len(dev_rows) :]
    if args.offload_source_after_capture:
        source.to("cpu")
        if production:
            torch.cuda.empty_cache()
    mapper_device = torch.device(args.source_device)
    mapper, base_metadata, warm_start_sha256 = _load_warm_start(
        args.initial_checkpoint,
        source_layers=int(source_config.num_hidden_layers),
        source_width=_content_width(source_config),
        target_layers=int(target_config.num_hidden_layers),
        target_width=_content_width(target_config),
        source_revision=args.source_revision,
        target_revision=args.target_revision,
        device=mapper_device,
        expected_sha256=V4_CHECKPOINT_SHA256,
    )
    _atomic_json(output / "capture-memory.json", memory)
    _atomic_json(
        output / "capture-audits.json",
        {
            "records": [
                {
                    "uuid": capture["row"]["uuid"],
                    "split": "dev" if index < len(dev_captures) else "train",
                    **capture["capture_audit"],
                }
                for index, capture in enumerate(captures)
            ],
            "private_query_prefix_forwards": 0,
        },
    )
    smoke = gradient_memory_smoke(
        mapper,
        target,
        train_captures[0],
        token_chunk_size=args.token_chunk_size,
        eos_token_id=int(target_tokenizer.eos_token_id),
        ce_weight=args.ce_weight,
        kl_weight=args.kl_weight,
    )
    smoke["prefix_capture_audit"] = train_captures[0]["capture_audit"]
    if production:
        observed_devices = {
            parameter.device
            for parameter in target.parameters()
            if parameter.device.type == "cuda"
        }
        if not expected_target_devices.issubset(observed_devices):
            raise RuntimeError("production gradient smoke did not use both target shards")
    _atomic_json(output / "production-smoke.json", smoke)
    if args.smoke_only:
        result = {
            "status": "smoke-only-complete",
            "training_started": False,
            "warm_start_sha256": warm_start_sha256,
            "selection_file_sha256": args.selection_file_sha256,
            "selection_receipt_sha256": args.receipt_file_sha256,
            "production_smoke": smoke,
        }
        _atomic_json(output / "SMOKE_ONLY.json", result)
        return result
    optimizer = torch.optim.AdamW(
        mapper.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    evaluations = []
    supervised_tokens_seen = 0

    def evaluate_and_save(step: int) -> dict[str, Any]:
        metrics = evaluate_folded(
            mapper,
            target,
            dev_captures,
            token_chunk_size=args.token_chunk_size,
            eos_token_id=int(target_tokenizer.eos_token_id),
        )
        record = {"step": step, **metrics}
        evaluations.append(record)
        metadata = _metadata(
            base_metadata,
            args,
            selection,
            warm_start_sha256,
            step,
            metrics,
            supervised_tokens_seen,
        )
        checkpoint = output / f"step-{step:05d}.pt"
        _atomic_checkpoint(checkpoint, mapper, metadata)
        best = min(evaluations, key=lambda item: (item["token_weighted_kl"], item["step"]))
        if best["step"] == step:
            _atomic_checkpoint(output / "best.pt", mapper, metadata)
        trace = {
            "selection_rule": "lowest folded-serving token-weighted development KL; earliest step breaks exact ties",
            "evaluations": evaluations,
            "best_step": best["step"],
            "best_token_weighted_kl": best["token_weighted_kl"],
        }
        _atomic_json(output / "dev-evaluations.json", trace)
        print(json.dumps({"event": "dev", **record}, sort_keys=True), flush=True)
        return record

    evaluate_and_save(0)
    schedule = training_schedule(train_captures, args.epochs, args.seed)
    metrics_path = output / "training-metrics.jsonl"
    with metrics_path.open("w") as metrics_stream:
        for step, capture in enumerate(schedule, start=1):
            metrics = train_step(
                mapper,
                target,
                capture,
                optimizer,
                token_chunk_size=args.token_chunk_size,
                eos_token_id=int(target_tokenizer.eos_token_id),
                ce_weight=args.ce_weight,
                kl_weight=args.kl_weight,
                max_grad_norm=args.max_grad_norm,
            )
            supervised_tokens_seen += int(metrics["supervised_tokens"])
            row = {"step": step, "epoch": (step - 1) // len(train_rows) + 1, **metrics}
            metrics_stream.write(json.dumps(row, sort_keys=True) + "\n")
            metrics_stream.flush()
            print(json.dumps({"event": "train", **row}, sort_keys=True), flush=True)
            if step % args.eval_every == 0 or step == len(schedule):
                evaluate_and_save(step)
    best = min(evaluations, key=lambda item: (item["token_weighted_kl"], item["step"]))
    result = {
        "status": "complete",
        "updates": len(schedule),
        "epochs": args.epochs,
        "supervised_tokens_seen": supervised_tokens_seen,
        "best_step": best["step"],
        "best_token_weighted_kl": best["token_weighted_kl"],
        "checkpoint": str(output / "best.pt"),
        "warm_start_sha256": warm_start_sha256,
        "selection_file_sha256": args.selection_file_sha256,
        "selection_receipt_sha256": args.receipt_file_sha256,
    }
    _atomic_json(output / "DONE.json", result)
    return result


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--receipt", required=True)
    parser.add_argument("--initial-checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--source-revision", default=SOURCE_REVISION)
    parser.add_argument("--target-revision", default=TARGET_REVISION)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--eval-every", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-6)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--kl-weight", type=float, default=1.0)
    parser.add_argument("--ce-weight", type=float, default=0.0)
    parser.add_argument("--token-chunk-size", type=int, default=32)
    parser.add_argument("--max-capture-gib", type=float, default=320.0)
    parser.add_argument("--seed", type=int, default=20261005)
    parser.add_argument(
        "--smoke-only",
        action="store_true",
        help="capture the frozen cohort and run the non-updating sharded smoke, then stop",
    )
    parser.add_argument(
        "--layout", choices=("three-gpu", "two-gpu"), default="three-gpu"
    )
    parser.add_argument("--source-device", default="cuda:0")
    parser.add_argument("--target-devices", default="cuda:1,cuda:2")
    parser.add_argument("--target-split-layer", type=int, default=32)
    parser.add_argument(
        "--offload-source-after-capture",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--allow-nonstandard-models", action="store_true", help=argparse.SUPPRESS)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    _validate_hyperparameters(args)
    _validate_production_protocol(args)
    result = run_training(args)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
