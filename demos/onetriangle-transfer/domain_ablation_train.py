# pyright: reportMissingImports=false
"""Bounded Qwen3 8B->32B training-domain ablation runner.

The runner deliberately separates immutable token manifests, disk-backed cache
capture, optimization smoke, training, and sealed evaluation.  It never
creates data, selects an arm, or warm-starts from the task-specialized V4 map.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import sys
from typing import Any, Iterable, Mapping, Sequence

import torch
import torch.nn.functional as F


_DEMO = Path(__file__).resolve().parent
_ROOT = _DEMO.parents[1]
for _path in (_DEMO, _ROOT / "research"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from learned_mapper import SCHEMA as MAPPER_SCHEMA  # noqa: E402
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


MANIFEST_SCHEMA = "onetriangle.domain-ablation-manifest.v1"
CAPTURE_SCHEMA = "onetriangle.domain-ablation-captures.v1"
RUN_SCHEMA = "onetriangle.domain-ablation-run.v1"
PROMPT_FORMAT = "raw-token-continuation; cache prefix[:-1]; suffix prefix[-1]"
APPROVED_SEEDS = (20261006, 20261007, 20261008)
CONTINUATION_TOKENS = 128
RANK = 64
KL_WEIGHT = 1.0
MSE_WEIGHT = 0.02
DEFAULT_MAX_CAPTURE_GIB = 64.0
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_ROW_FIELDS = {
    "id",
    "domain",
    "split",
    "group_id",
    "prefix_token_ids",
    "continuation_token_ids",
    "source_sha256",
}


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_value(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def _atomic_json(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def _atomic_torch(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def _fresh_directory(path: str | Path) -> Path:
    output = Path(path)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"refusing to overwrite nonempty output path: {output}")
    output.mkdir(parents=True, exist_ok=True)
    return output


def _read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text())


def _manifest_metadata_path(path: Path) -> Path:
    candidates = (path.parent / "metadata.json", path.parent.parent / "metadata.json")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"no metadata.json found beside or above manifest: {path}")


def load_manifest(paths: str | Path | Sequence[str | Path]) -> dict[str, Any]:
    """Load and strictly validate one or more immutable JSONL token manifests."""
    manifest_paths = [Path(paths)] if isinstance(paths, (str, Path)) else [Path(path) for path in paths]
    if not manifest_paths:
        raise ValueError("at least one manifest path is required")
    rows: list[Any] = []
    files = []
    metadata_files: dict[str, str] = {}
    for path in manifest_paths:
        if path.suffix != ".jsonl":
            raise ValueError("domain-ablation manifests must be JSONL files")
        lines = [line for line in path.read_text().splitlines() if line.strip()]
        if not lines:
            raise ValueError(f"manifest is empty: {path}")
        rows.extend(json.loads(line) for line in lines)
        files.append({"path": str(path), "sha256": sha256_file(path), "rows": len(lines)})
        metadata_path = _manifest_metadata_path(path)
        metadata = _read_json(metadata_path)
        if not isinstance(metadata, dict) or not metadata:
            raise ValueError(f"metadata must be a nonempty object: {metadata_path}")
        metadata_files[str(metadata_path)] = sha256_file(metadata_path)
    seen_ids: set[str] = set()
    group_splits: dict[str, str] = {}
    normalized: list[dict[str, Any]] = []
    for index, candidate in enumerate(rows):
        if not isinstance(candidate, dict) or set(candidate) != _ROW_FIELDS:
            missing = sorted(_ROW_FIELDS - set(candidate if isinstance(candidate, dict) else ()))
            extra = sorted(set(candidate if isinstance(candidate, dict) else ()) - _ROW_FIELDS)
            raise ValueError(f"manifest row {index} fields mismatch; missing={missing}, extra={extra}")
        row = dict(candidate)
        for key in ("id", "domain", "group_id"):
            if not isinstance(row[key], str) or not row[key].strip():
                raise ValueError(f"manifest row {index} has invalid {key}")
        if row["split"] not in {"train", "dev", "test"}:
            raise ValueError(f"manifest row {index} has invalid split")
        if row["id"] in seen_ids:
            raise ValueError(f"duplicate manifest id: {row['id']}")
        seen_ids.add(row["id"])
        previous = group_splits.setdefault(row["group_id"], row["split"])
        if previous != row["split"]:
            raise ValueError(f"group_id crosses train/dev/test splits: {row['group_id']}")
        for field in ("prefix_token_ids", "continuation_token_ids"):
            values = row[field]
            if (
                not isinstance(values, list)
                or not values
                or any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in values)
            ):
                raise ValueError(f"manifest row {index} has invalid {field}")
        if len(row["prefix_token_ids"]) < 2:
            raise ValueError("prefix_token_ids must have at least two tokens")
        if len(row["continuation_token_ids"]) != CONTINUATION_TOKENS:
            raise ValueError(f"continuation_token_ids must contain exactly {CONTINUATION_TOKENS} tokens")
        if not isinstance(row["source_sha256"], str) or not _HEX64.fullmatch(row["source_sha256"]):
            raise ValueError(f"manifest row {index} has invalid source_sha256")
        normalized.append(row)
    result = {
        "schema": MANIFEST_SCHEMA,
        "metadata_files": metadata_files,
        "files": files,
        "rows": normalized,
    }
    result["semantic_sha256"] = _sha256_value(
        {
            "schema": MANIFEST_SCHEMA,
            "manifest_sha256": sorted(item["sha256"] for item in files),
            "metadata_sha256": sorted(metadata_files.values()),
            "rows": normalized,
        }
    )
    return result


def select_rows(
    manifest: Mapping[str, Any], splits: Iterable[str], *, allow_sealed_test: bool = False
) -> list[dict[str, Any]]:
    selected_splits = set(splits)
    if not selected_splits or not selected_splits <= {"train", "dev", "test"}:
        raise ValueError("splits must be a nonempty subset of train,dev,test")
    if "test" in selected_splits and not allow_sealed_test:
        raise PermissionError("sealed test access requires --allow-sealed-test")
    rows = [dict(row) for row in manifest["rows"] if row["split"] in selected_splits]
    if not rows:
        raise ValueError(f"manifest has no rows for splits {sorted(selected_splits)}")
    return rows


def forced_continuation_batch(row: Mapping[str, Any]) -> dict[str, torch.Tensor]:
    """Score all 128 continuation tokens with exact causal shifting.

    Captures end immediately before the final prefix token.  That token is fed
    as the one-token suffix, so its logit predicts continuation token zero.
    """
    prefix = [int(value) for value in row["prefix_token_ids"]]
    continuation = [int(value) for value in row["continuation_token_ids"]]
    if len(prefix) < 2 or len(continuation) != CONTINUATION_TOKENS:
        raise ValueError("invalid raw-continuation token boundary")
    input_ids = [prefix[-1], *continuation[:-1]]
    labels = continuation
    if len(input_ids) != len(labels) or len(labels) != CONTINUATION_TOKENS:
        raise AssertionError("continuation shift is not exactly aligned")
    return {
        "input_ids": torch.tensor([input_ids], dtype=torch.long),
        "attention_mask": torch.ones((1, CONTINUATION_TOKENS), dtype=torch.long),
        "labels": torch.tensor([labels], dtype=torch.long),
    }


def cache_boundaries(row: Mapping[str, Any]) -> dict[str, Any]:
    prefix = row["prefix_token_ids"]
    return {
        "manifest_prefix_tokens": len(prefix),
        "captured_prefix_tokens": len(prefix) - 1,
        "receiver_suffix_tokens": 1,
        "receiver_suffix_token_id": int(prefix[-1]),
        "continuation_tokens": len(row["continuation_token_ids"]),
        "supervised_positions": len(row["continuation_token_ids"]),
    }


def estimate_record_bytes(row: Mapping[str, Any], source_config: Any, target_config: Any) -> int:
    tokens = len(row["prefix_token_ids"]) - 1
    elements = tokens * (
        int(source_config.num_hidden_layers) * _content_width(source_config)
        + int(target_config.num_hidden_layers) * _content_width(target_config)
    )
    return elements * torch.tensor([], dtype=torch.bfloat16).element_size()


def enforce_capture_budget(
    rows: Sequence[Mapping[str, Any]],
    source_config: Any,
    target_config: Any,
    max_capture_gib: float,
) -> dict[str, Any]:
    if not math.isfinite(max_capture_gib) or not 0 < max_capture_gib <= DEFAULT_MAX_CAPTURE_GIB:
        raise ValueError(f"max capture residency must be in (0,{DEFAULT_MAX_CAPTURE_GIB}] GiB")
    sizes = [estimate_record_bytes(row, source_config, target_config) for row in rows]
    limit = int(max_capture_gib * 1024**3)
    guarded_max = (max(sizes) * 11 + 9) // 10
    if guarded_max > limit:
        raise MemoryError(
            f"largest record requires {guarded_max / 1024**3:.2f} GiB with guard, above {max_capture_gib} GiB"
        )
    return {
        "records": len(rows),
        "total_disk_tensor_bytes": sum(sizes),
        "max_record_tensor_bytes": max(sizes),
        "max_record_guard_bytes": guarded_max,
        "max_resident_gib": max_capture_gib,
        "streaming": "one-record CPU/disk capture",
    }


def enforce_disk_reserve(output: str | Path, projected_bytes: int) -> dict[str, int]:
    """Require projected captures to leave 20% of the filesystem unused."""
    usage = shutil.disk_usage(output)
    required_reserve = math.ceil(usage.total * 0.20)
    available_for_captures = max(0, usage.free - required_reserve)
    if projected_bytes > available_for_captures:
        raise OSError(
            f"projected captures require {projected_bytes / 1024**3:.1f} GiB but only "
            f"{available_for_captures / 1024**3:.1f} GiB is available while preserving 20% disk reserve"
        )
    return {
        "filesystem_total_bytes": usage.total,
        "filesystem_free_bytes_before": usage.free,
        "required_free_reserve_bytes": required_reserve,
        "projected_capture_bytes": projected_bytes,
        "available_capture_bytes": available_for_captures,
    }


def _capture_prefix(model: Any, row: Mapping[str, Any]) -> tuple[torch.Tensor, list[int]]:
    capture_content = _runtime_imports()[2]
    ids = row["prefix_token_ids"][:-1]
    input_ids = torch.tensor([ids], dtype=torch.long, device=_model_input(model))
    observed: list[int] = []

    def audit(_module: Any, _args: Any, kwargs: Mapping[str, Any]) -> None:
        observed.append(int(kwargs["input_ids"].shape[1]))

    handle = model.register_forward_pre_hook(audit, with_kwargs=True)
    try:
        with torch.no_grad():
            cache = model(input_ids=input_ids, use_cache=True, logits_to_keep=1).past_key_values
            content = capture_content(cache, model, torch.device("cpu"))
    finally:
        handle.remove()
    if observed != [len(ids)]:
        raise RuntimeError(f"prefix capture boundary audit failed for {row['id']}: {observed}")
    return content.detach().to(dtype=torch.bfloat16).clone(), observed


def _capture_filename(index: int, row_id: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", row_id).strip("._")[:48] or "row"
    return f"{index:06d}-{safe}-{hashlib.sha256(row_id.encode()).hexdigest()[:12]}.pt"


def _capture_index(path: str | Path) -> dict[str, Any]:
    raw = _read_json(Path(path) / "index.json")
    if not isinstance(raw, dict) or raw.get("schema") != CAPTURE_SCHEMA:
        raise ValueError("capture index schema mismatch")
    if not isinstance(raw.get("records"), list) or not raw["records"]:
        raise ValueError("capture index has no records")
    observed = raw.get("semantic_sha256")
    if not isinstance(observed, str) or not _HEX64.fullmatch(observed):
        raise ValueError("capture index semantic SHA-256 is missing or invalid")
    unsigned = {key: value for key, value in raw.items() if key != "semantic_sha256"}
    expected = _sha256_value(unsigned)
    if observed != expected:
        raise ValueError("capture index semantic SHA-256 mismatch")
    ids = [entry.get("id") for entry in raw["records"] if isinstance(entry, dict)]
    files = [entry.get("file") for entry in raw["records"] if isinstance(entry, dict)]
    if len(ids) != len(raw["records"]) or len(set(ids)) != len(ids):
        raise ValueError("capture index record IDs must be unique objects")
    if len(set(files)) != len(files) or any(not isinstance(path, str) or not path for path in files):
        raise ValueError("capture index record files must be unique nonempty strings")
    return raw


def run_capture(args: argparse.Namespace) -> dict[str, Any]:
    from transformers import AutoConfig, AutoModelForCausalLM

    output = _fresh_directory(args.output)
    manifest = load_manifest(args.manifest)
    rows = select_rows(manifest, args.splits.split(","), allow_sealed_test=args.allow_sealed_test)
    source_config = AutoConfig.from_pretrained(args.source, local_files_only=True)
    target_config = AutoConfig.from_pretrained(args.target, local_files_only=True)
    for row in rows:
        token_ids = [*row["prefix_token_ids"], *row["continuation_token_ids"]]
        if max(token_ids) >= int(source_config.vocab_size) or max(token_ids) >= int(target_config.vocab_size):
            raise ValueError(f"manifest row contains out-of-vocabulary token ID: {row['id']}")
        if not args.allow_nonstandard_models and len(row["prefix_token_ids"]) not in {1024, 2048}:
            raise ValueError("production prefixes must contain exactly 1024 or 2048 tokens")
    budget = enforce_capture_budget(rows, source_config, target_config, args.max_capture_gib)
    budget["disk"] = enforce_disk_reserve(output, int(budget["total_disk_tensor_bytes"]))
    if torch.cuda.device_count() < 2:
        raise RuntimeError("capture requires two visible CUDA devices")
    if not args.allow_nonstandard_models:
        _validate_snapshot(args.source, args.source_revision, "source")
        _validate_snapshot(args.target, args.target_revision, "target")
    records_dir = output / "records"
    records_dir.mkdir()
    source_dir = output / ".source"
    source_dir.mkdir()
    source = AutoModelForCausalLM.from_pretrained(
        args.source,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
        trust_remote_code=False,
        low_cpu_mem_usage=True,
        device_map={"": "cuda:0"},
    ).eval().requires_grad_(False)
    source_entries: list[tuple[dict[str, Any], str, Path]] = []
    for index, row in enumerate(rows):
        content, forwards = _capture_prefix(source, row)
        filename = _capture_filename(index, row["id"])
        path = source_dir / filename
        _atomic_torch(path, {"source": content})
        source_entries.append((row, filename, path))
        print(json.dumps({"event": "source-capture", "id": row["id"], "forwards": forwards}), flush=True)
        del content
    source.to("cpu")
    del source
    torch.cuda.empty_cache()
    target = AutoModelForCausalLM.from_pretrained(
        args.target,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
        trust_remote_code=False,
        low_cpu_mem_usage=True,
        device_map=_target_device_map(
            int(target_config.num_hidden_layers), ("cuda:0", "cuda:1"), args.target_split_layer
        ),
    ).eval().requires_grad_(False)
    # Production geometry is enforced by the existing validator; tests may opt out.
    stub_source = type("ConfigOnly", (), {"config": source_config})()
    if not args.allow_nonstandard_models:
        _validate_models(stub_source, target, True)
    index_rows = []
    for row, filename, source_path in source_entries:
        source_payload = torch.load(source_path, map_location="cpu", weights_only=True)
        target_content, forwards = _capture_prefix(target, row)
        boundaries = cache_boundaries(row)
        payload = {
            "schema": CAPTURE_SCHEMA,
            "row": row,
            "source": source_payload["source"],
            "target": target_content,
            "boundaries": boundaries,
        }
        record_path = records_dir / filename
        _atomic_torch(record_path, payload)
        entry = {
            "id": row["id"],
            "domain": row["domain"],
            "split": row["split"],
            "group_id": row["group_id"],
            "file": f"records/{filename}",
            "sha256": sha256_file(record_path),
            "boundaries": boundaries,
            "source_shape": list(payload["source"].shape),
            "target_shape": list(target_content.shape),
            "dtype": str(target_content.dtype),
            "target_prefix_forward_lengths": forwards,
        }
        index_rows.append(entry)
        source_path.unlink()
        print(json.dumps({"event": "target-capture", "id": row["id"], "file": entry["file"]}), flush=True)
        del source_payload, target_content, payload
    source_dir.rmdir()
    index = {
        "schema": CAPTURE_SCHEMA,
        "manifest_files": manifest["files"],
        "manifest_metadata_files": manifest["metadata_files"],
        "manifest_semantic_sha256": manifest["semantic_sha256"],
        "source_model_id": SOURCE_ID,
        "source_revision": args.source_revision,
        "target_model_id": TARGET_ID,
        "target_revision": args.target_revision,
        "source_layers": int(source_config.num_hidden_layers),
        "source_width": _content_width(source_config),
        "target_layers": int(target_config.num_hidden_layers),
        "target_width": _content_width(target_config),
        "prompt_format": PROMPT_FORMAT,
        "budget": budget,
        "test_accessed": "test" in set(args.splits.split(",")),
        "records": index_rows,
    }
    index["semantic_sha256"] = _sha256_value(index)
    _atomic_json(output / "index.json", index)
    result = {"status": "complete", "records": len(index_rows), "capture_index": str(output / "index.json")}
    _atomic_json(output / "DONE.json", result)
    return result


def state_dict_sha256(module: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode() + b"\0")
        digest.update(str(tensor.dtype).encode() + b"\0")
        digest.update(canonical_json(list(tensor.shape)).encode() + b"\0")
        digest.update(tensor.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def neutral_mapper(
    *,
    source_layers: int,
    source_width: int,
    target_layers: int,
    target_width: int,
    seed: int,
    rank: int = RANK,
    device: str | torch.device = "cpu",
) -> tuple[torch.nn.Module, str]:
    if seed not in APPROVED_SEEDS:
        raise ValueError(f"seed must be one of {APPROVED_SEEDS}")
    if rank != RANK:
        raise ValueError(f"domain ablation mapper rank is fixed at {RANK}")
    CacheTranslator = _runtime_imports()[0]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        mapper = CacheTranslator(source_layers, source_width, target_layers, target_width, rank)
    for name in ("weight", "bias", "up"):
        if torch.count_nonzero(getattr(mapper, name)).item():
            raise AssertionError(f"neutral {name} must initialize to zero")
    for name, expected in (("x_mean", 0), ("y_mean", 0), ("x_scale", 1), ("y_scale", 1)):
        if not torch.all(getattr(mapper, name).eq(expected)):
            raise AssertionError(f"neutral {name} invariant failed")
    digest = state_dict_sha256(mapper)
    return mapper.to(device), digest


def _load_capture(captures: Path, entry: Mapping[str, Any]) -> dict[str, Any]:
    root = captures.resolve()
    path = (captures / entry["file"]).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"capture path escapes capture directory for {entry['id']}")
    if sha256_file(path) != entry["sha256"]:
        raise ValueError(f"capture SHA-256 mismatch for {entry['id']}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    row = payload.get("row", {})
    expected_identity = {
        key: entry[key] for key in ("id", "domain", "split", "group_id")
    }
    observed_identity = {key: row.get(key) for key in expected_identity}
    if payload.get("schema") != CAPTURE_SCHEMA or observed_identity != expected_identity:
        raise ValueError(f"capture identity mismatch for {entry['id']}")
    if payload.get("boundaries") != entry["boundaries"] or payload["boundaries"] != cache_boundaries(payload["row"]):
        raise ValueError(f"capture boundary mismatch for {entry['id']}")
    source = payload.get("source")
    target = payload.get("target")
    if not isinstance(source, torch.Tensor) or not isinstance(target, torch.Tensor):
        raise ValueError(f"capture tensors are missing for {entry['id']}")
    if list(source.shape) != entry.get("source_shape") or list(target.shape) != entry.get("target_shape"):
        raise ValueError(f"capture tensor shape mismatch for {entry['id']}")
    if str(source.dtype) != entry.get("dtype") or str(target.dtype) != entry.get("dtype"):
        raise ValueError(f"capture tensor dtype mismatch for {entry['id']}")
    return payload


def _mapper_device(mapper: torch.nn.Module) -> torch.device:
    return next(mapper.parameters()).device


def objective_losses(
    mapper: torch.nn.Module,
    target: Any,
    capture: Mapping[str, Any],
    *,
    token_chunk_size: int,
    include_tensor_stats: bool = False,
) -> tuple[torch.Tensor, dict[str, Any]]:
    device = _mapper_device(mapper)
    source = capture["source"].to(device, dtype=torch.float32)
    native = capture["target"].to(device, dtype=torch.float32)
    prediction = mapper(source)
    batch = forced_continuation_batch(capture["row"])
    observed: list[int] = []

    def audit(_module: Any, _args: Any, kwargs: Mapping[str, Any]) -> None:
        observed.append(int(kwargs["input_ids"].shape[1]))

    handle = target.model.register_forward_pre_hook(audit, with_kwargs=True)
    try:
        ce, kl, tokens = reasoning_distillation_losses(
            target, prediction, native, batch, token_chunk_size, folded=False
        )
    finally:
        handle.remove()
    if observed != [CONTINUATION_TOKENS, CONTINUATION_TOKENS]:
        raise RuntimeError(f"receiver continuation boundary audit failed: {observed}")
    # Per-layer/content-channel RMS avoids allowing high-amplitude channels to
    # dominate the reconstruction term.  It is computed from the frozen native
    # target and therefore has no trainable or arm-specific state.
    native_scale = native.square().mean(dim=1, keepdim=True).sqrt().clamp_min(1e-4)
    mse = ((prediction - native) / native_scale).square().mean()
    loss = KL_WEIGHT * kl.to(device) + MSE_WEIGHT * mse
    if not bool(torch.isfinite(loss).item()):
        raise FloatingPointError("non-finite domain-ablation objective")
    metrics: dict[str, Any] = {
        "teacher_kl": float(kl.detach().cpu()),
        "continuation_nll": float(ce.detach().cpu()),
        "normalized_cache_mse": float(mse.detach().cpu()),
        "loss": float(loss.detach().cpu()),
        "supervised_tokens": tokens,
        "target_forward_lengths": observed,
    }
    if include_tensor_stats:
        metrics["cache_tensor_stats"] = {
            "source_rms": float(source.square().mean().sqrt().detach().cpu()),
            "source_abs_max": float(source.abs().max().detach().cpu()),
            "native_rms": float(native.square().mean().sqrt().detach().cpu()),
            "native_abs_max": float(native.abs().max().detach().cpu()),
            "prediction_rms": float(prediction.square().mean().sqrt().detach().cpu()),
            "prediction_abs_max": float(prediction.abs().max().detach().cpu()),
            "native_channel_scale_min": float(native_scale.min().detach().cpu()),
            "native_channel_scale_max": float(native_scale.max().detach().cpu()),
        }
    return loss, metrics


@torch.no_grad()
def continuation_diagnostics(
    mapper: torch.nn.Module,
    target: Any,
    capture: Mapping[str, Any],
    *,
    token_chunk_size: int,
) -> dict[str, Any]:
    """Measure shifted continuation NLL/top-1 in early and late windows."""
    from reasoning_distillation import _hidden_with_content

    device = _mapper_device(mapper)
    source = capture["source"].to(device, dtype=torch.float32)
    native = capture["target"].to(device, dtype=torch.float32)
    prediction = mapper(source)
    batch = forced_continuation_batch(capture["row"])
    student_hidden = _hidden_with_content(target, prediction, batch, folded=False)
    teacher_hidden = _hidden_with_content(target, native, batch, folded=False)
    labels = batch["labels"].reshape(-1)
    counters = {
        "all": defaultdict(float),
        "early_0_32": defaultdict(float),
        "late_32_128": defaultdict(float),
    }
    head = target.lm_head
    head_device = head.weight.device
    head_dtype = head.weight.dtype
    for start in range(0, CONTINUATION_TOKENS, token_chunk_size):
        stop = min(start + token_chunk_size, CONTINUATION_TOKENS)
        student_logits = head(student_hidden[:, start:stop].to(head_device, dtype=head_dtype)).float().reshape(-1, head.weight.shape[0])
        teacher_logits = head(teacher_hidden[:, start:stop].to(head_device, dtype=head_dtype)).float().reshape(-1, head.weight.shape[0])
        token_labels = labels[start:stop].to(head_device)
        student_nll = F.cross_entropy(student_logits, token_labels, reduction="none")
        teacher_nll = F.cross_entropy(teacher_logits, token_labels, reduction="none")
        student_top1 = student_logits.argmax(-1)
        teacher_top1 = teacher_logits.argmax(-1)
        for local_index in range(stop - start):
            absolute = start + local_index
            windows = ("all", "early_0_32" if absolute < 32 else "late_32_128")
            for window in windows:
                values = counters[window]
                values["tokens"] += 1
                values["mapped_nll_sum"] += float(student_nll[local_index])
                values["native_nll_sum"] += float(teacher_nll[local_index])
                values["mapped_top1_correct"] += int(student_top1[local_index] == token_labels[local_index])
                values["native_top1_correct"] += int(teacher_top1[local_index] == token_labels[local_index])
                values["mapped_native_top1_agreement"] += int(student_top1[local_index] == teacher_top1[local_index])
    return {
        window: {
            "tokens": int(values["tokens"]),
            "mapped_nll": values["mapped_nll_sum"] / values["tokens"],
            "native_nll": values["native_nll_sum"] / values["tokens"],
            "mapped_top1_accuracy": values["mapped_top1_correct"] / values["tokens"],
            "native_top1_accuracy": values["native_top1_correct"] / values["tokens"],
            "mapped_native_top1_agreement": values["mapped_native_top1_agreement"] / values["tokens"],
        }
        for window, values in counters.items()
    }


def _target_from_index(index: Mapping[str, Any], args: argparse.Namespace) -> Any:
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(args.target, local_files_only=True)
    if not args.allow_nonstandard_models:
        _validate_snapshot(args.target, str(index["target_revision"]), "target")
    if int(config.num_hidden_layers) != int(index["target_layers"]) or _content_width(config) != int(index["target_width"]):
        raise ValueError("target geometry differs from capture index")
    if torch.cuda.device_count() < 2 and not args.allow_nonstandard_models:
        raise RuntimeError("training/evaluation requires two visible CUDA devices")
    if args.allow_nonstandard_models and args.device == "cpu":
        target = AutoModelForCausalLM.from_pretrained(
            args.target, torch_dtype=torch.float32, local_files_only=True, trust_remote_code=False
        ).to("cpu")
    else:
        target = AutoModelForCausalLM.from_pretrained(
            args.target,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            local_files_only=True,
            trust_remote_code=False,
            low_cpu_mem_usage=True,
            device_map=_target_device_map(int(config.num_hidden_layers), ("cuda:0", "cuda:1"), args.target_split_layer),
        )
    return target.eval().requires_grad_(False)


def _new_mapper(index: Mapping[str, Any], seed: int, device: str) -> tuple[torch.nn.Module, str]:
    return neutral_mapper(
        source_layers=int(index["source_layers"]),
        source_width=int(index["source_width"]),
        target_layers=int(index["target_layers"]),
        target_width=int(index["target_width"]),
        seed=seed,
        device=device,
    )


def _gradient_norm(mapper: torch.nn.Module) -> float:
    total = torch.zeros((), device=_mapper_device(mapper))
    count = 0
    for parameter in mapper.parameters():
        if parameter.grad is not None:
            count += 1
            total = total + parameter.grad.float().square().sum()
    value = float(total.sqrt().detach().cpu())
    if count == 0 or not math.isfinite(value) or value <= 0:
        raise RuntimeError("mapper gradient must be finite and nonzero")
    return value


def _finite_smoke_losses(*records: Mapping[str, Any]) -> bool:
    return all(
        isinstance(record.get("loss"), (int, float))
        and not isinstance(record.get("loss"), bool)
        and math.isfinite(float(record["loss"]))
        for record in records
    )


def run_smoke(args: argparse.Namespace) -> dict[str, Any]:
    output = _fresh_directory(args.output)
    captures = Path(args.captures)
    index = _capture_index(captures)
    if index.get("test_accessed"):
        raise ValueError("smoke capture index must not contain sealed test records")
    entries = [entry for entry in index["records"] if entry["split"] == "train"]
    if getattr(args, "record_id", None):
        entries = [entry for entry in entries if entry["id"] == args.record_id]
    if not entries:
        raise ValueError("smoke requires a train capture")
    target = _target_from_index(index, args)
    mapper, init_hash = _new_mapper(index, args.seed, args.device)
    capture = _load_capture(captures, entries[0])
    optimizer = torch.optim.AdamW(mapper.parameters(), lr=args.lr, weight_decay=0.0)
    mapper.train()
    cuda_devices = sorted(
        {
            parameter.device
            for module in (target, mapper)
            for parameter in module.parameters()
            if parameter.device.type == "cuda"
        },
        key=str,
    )
    for device in cuda_devices:
        torch.cuda.reset_peak_memory_stats(device)
    initial: dict[str, Any] | None = None
    history = []
    for step in range(1, args.smoke_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        loss, metrics = objective_losses(
            mapper,
            target,
            capture,
            token_chunk_size=args.token_chunk_size,
            include_tensor_stats=True,
        )
        if initial is None:
            initial = dict(metrics)
        loss.backward()
        gradient_norm = _gradient_norm(mapper)
        clipped_norm = torch.nn.utils.clip_grad_norm_(
            mapper.parameters(), args.max_grad_norm
        )
        if not bool(torch.isfinite(clipped_norm).item()):
            raise RuntimeError("smoke produced a non-finite clipped gradient norm")
        gradient_norm_after_clip = _gradient_norm(mapper)
        if any(parameter.grad is not None for parameter in target.parameters()):
            raise RuntimeError("frozen target received gradients during smoke")
        optimizer.step()
        history.append(
            {
                "step": step,
                **metrics,
                "gradient_norm_before_clip": gradient_norm,
                "gradient_norm_after_clip": gradient_norm_after_clip,
                "max_gradient_norm": args.max_grad_norm,
            }
        )
    final_loss, final = objective_losses(
        mapper,
        target,
        capture,
        token_chunk_size=args.token_chunk_size,
        include_tensor_stats=True,
    )
    del final_loss
    assert initial is not None
    finite_losses = _finite_smoke_losses(initial, *history, final)
    improved = finite_losses and final["loss"] < initial["loss"]
    result = {
        "status": "passed" if improved else "failed-no-finite-improvement",
        "training_started": False,
        "record_id": entries[0]["id"],
        "seed": args.seed,
        "rank": RANK,
        "init_state_sha256": init_hash,
        "capture_index_sha256": sha256_file(captures / "index.json"),
        "objective": {"teacher_kl": KL_WEIGHT, "normalized_cache_mse": MSE_WEIGHT, "gold_ce": 0.0},
        "learning_rate": args.lr,
        "initial": initial,
        "updates": history,
        "final": final,
        "training_loss_improved": improved,
        "all_step_losses_finite": finite_losses,
        "trained_state_sha256": state_dict_sha256(mapper),
        "initial_gradient_norm": history[0]["gradient_norm_before_clip"],
        "max_gradient_norm": args.max_grad_norm,
        "cuda_peak_allocated_bytes": {
            str(device): torch.cuda.max_memory_allocated(device)
            for device in cuda_devices
        },
        "cuda_peak_reserved_bytes": {
            str(device): torch.cuda.max_memory_reserved(device)
            for device in cuda_devices
        },
    }
    _atomic_json(output / "SMOKE.json", result)
    if not improved:
        raise RuntimeError(
            "smoke gate failed: training loss must remain finite and improve"
        )
    return result


@torch.no_grad()
def evaluate_entries(
    mapper: torch.nn.Module,
    target: Any,
    captures: Path,
    entries: Sequence[Mapping[str, Any]],
    token_chunk_size: int,
) -> dict[str, Any]:
    mapper.eval()
    totals = defaultdict(float)
    domain_totals: dict[str, defaultdict[str, float]] = defaultdict(lambda: defaultdict(float))
    window_totals: dict[str, defaultdict[str, float]] = defaultdict(lambda: defaultdict(float))
    rows = []
    for entry in entries:
        capture = _load_capture(captures, entry)
        loss, metrics = objective_losses(mapper, target, capture, token_chunk_size=token_chunk_size)
        diagnostics = continuation_diagnostics(
            mapper, target, capture, token_chunk_size=token_chunk_size
        )
        del loss, capture
        tokens = int(metrics["supervised_tokens"])
        for key in ("teacher_kl", "normalized_cache_mse", "loss"):
            totals[key] += float(metrics[key]) * tokens
            domain_totals[str(entry["domain"])][key] += float(metrics[key]) * tokens
        totals["tokens"] += tokens
        domain_totals[str(entry["domain"])]["tokens"] += tokens
        domain_totals[str(entry["domain"])]["records"] += 1
        for window, values in diagnostics.items():
            window_tokens = int(values["tokens"])
            window_totals[window]["tokens"] += window_tokens
            for key in (
                "mapped_nll", "native_nll", "mapped_top1_accuracy",
                "native_top1_accuracy", "mapped_native_top1_agreement",
            ):
                window_totals[window][key] += float(values[key]) * window_tokens
        rows.append({"id": entry["id"], "domain": entry["domain"], **metrics, "continuation_windows": diagnostics})
    if not totals["tokens"]:
        raise ValueError("evaluation has no supervised tokens")
    windows = {
        window: {
            "tokens": int(values["tokens"]),
            **{
                key: values[key] / values["tokens"]
                for key in (
                    "mapped_nll", "native_nll", "mapped_top1_accuracy",
                    "native_top1_accuracy", "mapped_native_top1_agreement",
                )
            },
        }
        for window, values in window_totals.items()
    }
    by_domain = {
        domain: {
            "records": int(values["records"]),
            "supervised_tokens": int(values["tokens"]),
            "token_weighted_teacher_kl": values["teacher_kl"] / values["tokens"],
            "token_weighted_normalized_cache_mse": values["normalized_cache_mse"] / values["tokens"],
            "token_weighted_loss": values["loss"] / values["tokens"],
        }
        for domain, values in sorted(domain_totals.items())
    }
    return {
        "records": len(rows),
        "supervised_tokens": int(totals["tokens"]),
        "token_weighted_teacher_kl": totals["teacher_kl"] / totals["tokens"],
        "token_weighted_normalized_cache_mse": totals["normalized_cache_mse"] / totals["tokens"],
        "token_weighted_loss": totals["loss"] / totals["tokens"],
        "continuation_windows": windows,
        "by_domain": by_domain,
        "rows": rows,
    }


def _schedule(entries: Sequence[Mapping[str, Any]], steps: int, seed: int) -> list[dict[str, Any]]:
    if steps <= 0 or not entries:
        raise ValueError("positive steps and nonempty training entries are required")
    result: list[dict[str, Any]] = []
    epoch = 0
    while len(result) < steps:
        current = [dict(entry) for entry in entries]
        random.Random(seed + epoch).shuffle(current)
        result.extend(current)
        epoch += 1
    return result[:steps]


def _training_recipe(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "optimizer": "AdamW",
        "learning_rate": args.lr,
        "weight_decay": 0.0,
        "max_gradient_norm": args.max_grad_norm,
        "total_steps": args.steps,
        "eval_every": args.eval_every,
        "checkpoint_every": args.checkpoint_every,
        "token_chunk_size": args.token_chunk_size,
    }


def _checkpoint_metadata(index: Mapping[str, Any], args: argparse.Namespace, init_hash: str, step: int) -> dict[str, Any]:
    return {
        "schema": MAPPER_SCHEMA,
        "source_model_id": index["source_model_id"],
        "source_revision": index["source_revision"],
        "target_model_id": index["target_model_id"],
        "target_revision": index["target_revision"],
        "source_layers": index["source_layers"],
        "source_width": index["source_width"],
        "target_layers": index["target_layers"],
        "target_width": index["target_width"],
        "rank": RANK,
        "prompt_format": PROMPT_FORMAT,
        "step": step,
        "seed": args.seed,
        "init_state_sha256": init_hash,
        "capture_index_sha256": sha256_file(Path(args.captures) / "index.json"),
        "capture_semantic_sha256": index["semantic_sha256"],
        "objective": {"teacher_kl": KL_WEIGHT, "normalized_cache_mse": MSE_WEIGHT, "gold_ce": 0.0},
        "training_recipe": _training_recipe(args),
        "test_accessed": False,
    }


def _save_training_checkpoint(
    path: Path,
    mapper: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    metadata: Mapping[str, Any],
    *,
    next_step: int,
    schedule_sha256: str,
) -> None:
    _atomic_torch(
        path,
        {
            "metadata": dict(metadata),
            "state_dict": {name: value.detach().cpu() for name, value in mapper.state_dict().items()},
            "optimizer_state_dict": optimizer.state_dict(),
            "training_state": {
                "next_step": next_step,
                "schedule_sha256": schedule_sha256,
                "torch_rng_state": torch.get_rng_state(),
            },
        },
    )


def _prepare_train_output(path: str | Path, resume: str | None) -> Path:
    output = Path(path)
    if resume:
        if not output.is_dir():
            raise FileNotFoundError("resume output directory does not exist")
        return output
    return _fresh_directory(output)


def _validate_resume_evidence(
    output: Path, checkpoint: str | Path, *, completed_steps: int
) -> None:
    """Accept only the exact latest durable checkpoint/log boundary."""
    checkpoint_path = Path(checkpoint).resolve()
    latest_path = output / "latest.json"
    if not latest_path.is_file():
        raise ValueError("resume requires latest.json from the exact latest checkpoint")
    latest = _read_json(latest_path)
    expected_path = (output / str(latest.get("checkpoint", ""))).resolve()
    if expected_path != checkpoint_path or int(latest.get("step", -1)) != completed_steps:
        raise ValueError("resume checkpoint is not the exact latest checkpoint boundary")
    if latest.get("sha256") != sha256_file(checkpoint_path):
        raise ValueError("latest checkpoint SHA-256 evidence does not match")
    metrics_path = output / "training-metrics.jsonl"
    if completed_steps and not metrics_path.is_file():
        raise ValueError("resume checkpoint has steps but training metrics are missing")
    metric_steps: list[int] = []
    if metrics_path.is_file():
        for line_number, line in enumerate(metrics_path.read_text().splitlines(), 1):
            if not line.strip():
                continue
            row = json.loads(line)
            step = row.get("step") if isinstance(row, dict) else None
            if isinstance(step, bool) or not isinstance(step, int):
                raise ValueError(f"invalid training metric step at line {line_number}")
            metric_steps.append(step)
    if metric_steps != list(range(1, completed_steps + 1)):
        raise ValueError(
            "training metric evidence does not end exactly at the resume checkpoint"
        )
    evaluations_path = output / "dev-evaluations.json"
    if evaluations_path.is_file():
        evaluations = _read_json(evaluations_path)
        if not isinstance(evaluations, list) or any(
            not isinstance(item, dict)
            or isinstance(item.get("step"), bool)
            or not isinstance(item.get("step"), int)
            or int(item["step"]) > completed_steps
            for item in evaluations
        ):
            raise ValueError("development evidence extends beyond resume checkpoint")
    if (output / "DONE.json").exists():
        raise ValueError("completed training output cannot be resumed")


def run_train(args: argparse.Namespace) -> dict[str, Any]:
    captures = Path(args.captures)
    index = _capture_index(captures)
    if index.get("test_accessed"):
        raise ValueError("training capture index must not contain sealed test records")
    train_entries = [entry for entry in index["records"] if entry["split"] == "train"]
    dev_entries = [entry for entry in index["records"] if entry["split"] == "dev"]
    if not train_entries or not dev_entries:
        raise ValueError("training requires disjoint train and dev captures")
    output = _prepare_train_output(args.output, args.resume)
    target = _target_from_index(index, args)
    mapper, init_hash = _new_mapper(index, args.seed, args.device)
    schedule = _schedule(train_entries, args.steps, args.seed)
    schedule_hash = _sha256_value([entry["id"] for entry in schedule])
    optimizer = torch.optim.AdamW(mapper.parameters(), lr=args.lr, weight_decay=0.0)
    start_step = 0
    if args.resume:
        payload = torch.load(args.resume, map_location="cpu", weights_only=True)
        metadata = payload.get("metadata", {})
        expected = {
            "seed": args.seed,
            "init_state_sha256": init_hash,
            "capture_index_sha256": sha256_file(captures / "index.json"),
            "training_recipe": _training_recipe(args),
        }
        mismatches = {key: (metadata.get(key), value) for key, value in expected.items() if metadata.get(key) != value}
        state = payload.get("training_state", {})
        if state.get("schedule_sha256") != schedule_hash:
            mismatches["schedule_sha256"] = (state.get("schedule_sha256"), schedule_hash)
        if mismatches:
            raise ValueError(f"resume checkpoint mismatch: {mismatches}")
        mapper.load_state_dict(payload["state_dict"], strict=True)
        optimizer.load_state_dict(payload["optimizer_state_dict"])
        start_step = int(state["next_step"])
        if not 0 <= start_step <= args.steps:
            raise ValueError("resume next_step lies outside requested schedule")
        if int(metadata.get("step", -1)) != start_step:
            raise ValueError("resume checkpoint metadata step disagrees with training state")
        _validate_resume_evidence(
            output, args.resume, completed_steps=start_step
        )
        torch.set_rng_state(state["torch_rng_state"])
    metrics_path = output / "training-metrics.jsonl"
    mode = "a" if args.resume else "x"
    evaluations_path = output / "dev-evaluations.json"
    evaluations: list[dict[str, Any]] = (
        list(_read_json(evaluations_path))
        if args.resume and evaluations_path.is_file()
        else []
    )
    best_loss = min(
        (float(item["token_weighted_loss"]) for item in evaluations),
        default=math.inf,
    )
    best_step = min(
        (
            (float(item["token_weighted_loss"]), int(item["step"]))
            for item in evaluations
        ),
        default=(math.inf, -1),
    )[1]
    if not args.resume:
        initial_dev = evaluate_entries(
            mapper, target, captures, dev_entries, args.token_chunk_size
        )
        initial_evaluation = {"step": 0, **initial_dev}
        evaluations.append(initial_evaluation)
        best_loss = float(initial_dev["token_weighted_loss"])
        best_step = 0
        _atomic_json(evaluations_path, evaluations)
        initial_metadata = _checkpoint_metadata(index, args, init_hash, 0)
        initial_checkpoint = output / "step-000000.pt"
        _save_training_checkpoint(
            initial_checkpoint,
            mapper,
            optimizer,
            initial_metadata,
            next_step=0,
            schedule_sha256=schedule_hash,
        )
        _save_training_checkpoint(
            output / "best.pt",
            mapper,
            optimizer,
            {
                **initial_metadata,
                "selected_dev_step": 0,
                "selected_dev_loss": best_loss,
            },
            next_step=0,
            schedule_sha256=schedule_hash,
        )
        _atomic_json(
            output / "latest.json",
            {
                "step": 0,
                "checkpoint": initial_checkpoint.name,
                "sha256": sha256_file(initial_checkpoint),
            },
        )
    with metrics_path.open(mode) as stream:
        for zero_step in range(start_step, args.steps):
            entry = schedule[zero_step]
            capture = _load_capture(captures, entry)
            mapper.train()
            optimizer.zero_grad(set_to_none=True)
            loss, metrics = objective_losses(mapper, target, capture, token_chunk_size=args.token_chunk_size)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(mapper.parameters(), args.max_grad_norm)
            if not bool(torch.isfinite(grad_norm).item()):
                raise FloatingPointError("non-finite mapper gradient norm")
            if any(parameter.grad is not None for parameter in target.parameters()):
                raise RuntimeError("frozen target received gradients")
            optimizer.step()
            step = zero_step + 1
            row = {"step": step, "id": entry["id"], "domain": entry["domain"], "gradient_norm_before_clip": float(grad_norm), **metrics}
            stream.write(json.dumps(row, sort_keys=True) + "\n")
            stream.flush()
            print(json.dumps({"event": "train", **row}, sort_keys=True), flush=True)
            metadata = _checkpoint_metadata(index, args, init_hash, step)
            if step % args.checkpoint_every == 0 or step == args.steps:
                checkpoint = output / f"step-{step:06d}.pt"
                _save_training_checkpoint(checkpoint, mapper, optimizer, metadata, next_step=step, schedule_sha256=schedule_hash)
                _atomic_json(output / "latest.json", {"step": step, "checkpoint": checkpoint.name, "sha256": sha256_file(checkpoint)})
            if step % args.eval_every == 0 or step == args.steps:
                dev = evaluate_entries(mapper, target, captures, dev_entries, args.token_chunk_size)
                evaluation = {"step": step, **dev}
                evaluations.append(evaluation)
                _atomic_json(evaluations_path, evaluations)
                if dev["token_weighted_loss"] < best_loss:
                    best_loss = float(dev["token_weighted_loss"])
                    best_step = step
                    _save_training_checkpoint(
                        output / "best.pt",
                        mapper,
                        optimizer,
                        {
                            **metadata,
                            "selected_dev_step": step,
                            "selected_dev_loss": best_loss,
                        },
                        next_step=step,
                        schedule_sha256=schedule_hash,
                    )
    result = {
        "status": "complete",
        "steps": args.steps,
        "resumed_from_step": start_step,
        "seed": args.seed,
        "rank": RANK,
        "init_state_sha256": init_hash,
        "schedule_sha256": schedule_hash,
        "best_dev_loss": best_loss,
        "best_step": best_step,
        "best_is_untrained": best_step == 0,
        "checkpoint": str(output / "best.pt"),
    }
    _atomic_json(output / "DONE.json", result)
    return result


def _load_mapper_checkpoint(path: str | Path, index: Mapping[str, Any], device: str) -> tuple[torch.nn.Module, Mapping[str, Any]]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    metadata = payload.get("metadata", {})
    expected = {
        "schema": MAPPER_SCHEMA,
        "source_model_id": index["source_model_id"],
        "source_revision": index["source_revision"],
        "target_model_id": index["target_model_id"],
        "target_revision": index["target_revision"],
        "source_layers": index["source_layers"],
        "source_width": index["source_width"],
        "target_layers": index["target_layers"],
        "target_width": index["target_width"],
        "rank": RANK,
    }
    mismatches = {key: (metadata.get(key), value) for key, value in expected.items() if metadata.get(key) != value}
    if mismatches:
        raise ValueError(f"checkpoint/capture mismatch: {mismatches}")
    mapper, _ = neutral_mapper(
        source_layers=int(index["source_layers"]), source_width=int(index["source_width"]),
        target_layers=int(index["target_layers"]), target_width=int(index["target_width"]),
        seed=int(metadata["seed"]), device=device,
    )
    mapper.load_state_dict(payload["state_dict"], strict=True)
    return mapper, metadata


def run_eval(args: argparse.Namespace) -> dict[str, Any]:
    if args.split == "test" and not args.allow_sealed_test:
        raise PermissionError("sealed test evaluation requires --allow-sealed-test")
    output = _fresh_directory(args.output)
    captures = Path(args.captures)
    index = _capture_index(captures)
    entries = [entry for entry in index["records"] if entry["split"] == args.split]
    if not entries:
        raise ValueError(f"capture index has no {args.split} records")
    target = _target_from_index(index, args)
    mapper, metadata = _load_mapper_checkpoint(args.checkpoint, index, args.device)
    metrics = evaluate_entries(mapper, target, captures, entries, args.token_chunk_size)
    result = {
        "schema": RUN_SCHEMA,
        "status": "complete",
        "split": args.split,
        "sealed_test_explicitly_authorized": args.split == "test" and args.allow_sealed_test,
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "checkpoint_step": metadata["step"],
        **metrics,
    }
    _atomic_json(output / "evaluation.json", result)
    return result


def _add_target_runtime(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--target", required=True)
    parser.add_argument("--target-split-layer", type=int, default=32)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--token-chunk-size", type=int, default=32)
    parser.add_argument("--allow-nonstandard-models", action="store_true", help=argparse.SUPPRESS)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    capture = commands.add_parser("capture", help="write immutable per-record source/target captures")
    capture.add_argument("--source", required=True)
    capture.add_argument("--target", required=True)
    capture.add_argument(
        "--manifest", action="append", required=True,
        help="immutable JSONL manifest; repeat for train/dev files",
    )
    capture.add_argument("--output", required=True)
    capture.add_argument("--source-revision", default=SOURCE_REVISION)
    capture.add_argument("--target-revision", default=TARGET_REVISION)
    capture.add_argument("--target-split-layer", type=int, default=32)
    capture.add_argument("--splits", default="train,dev")
    capture.add_argument("--max-capture-gib", type=float, default=DEFAULT_MAX_CAPTURE_GIB)
    capture.add_argument("--allow-sealed-test", action="store_true")
    capture.add_argument("--allow-nonstandard-models", action="store_true", help=argparse.SUPPRESS)
    capture.set_defaults(func=run_capture)

    smoke = commands.add_parser("smoke", help="prove gradients and tiny optimization improvement")
    smoke.add_argument("--captures", required=True)
    smoke.add_argument("--output", required=True)
    smoke.add_argument("--seed", type=int, choices=APPROVED_SEEDS, default=APPROVED_SEEDS[0])
    smoke.add_argument("--lr", type=float, default=1e-5)
    smoke.add_argument("--max-grad-norm", type=float, default=1.0)
    smoke.add_argument("--smoke-steps", type=int, default=2)
    smoke.add_argument("--record-id", help="train record for the length-specific memory smoke")
    _add_target_runtime(smoke)
    smoke.set_defaults(func=run_smoke)

    train = commands.add_parser("train", help="stream train captures and checkpoint resumable state")
    train.add_argument("--captures", required=True)
    train.add_argument("--output", required=True)
    train.add_argument("--seed", type=int, choices=APPROVED_SEEDS, required=True)
    train.add_argument("--steps", type=int, required=True)
    train.add_argument("--lr", type=float, default=1e-5)
    train.add_argument("--max-grad-norm", type=float, default=1.0)
    train.add_argument("--eval-every", type=int, default=64)
    train.add_argument("--checkpoint-every", type=int, default=64)
    train.add_argument("--resume")
    _add_target_runtime(train)
    train.set_defaults(func=run_train)

    evaluate = commands.add_parser("eval", help="stream dev or explicitly authorized sealed-test captures")
    evaluate.add_argument("--captures", required=True)
    evaluate.add_argument("--checkpoint", required=True)
    evaluate.add_argument("--output", required=True)
    evaluate.add_argument("--split", choices=("dev", "test"), default="dev")
    evaluate.add_argument("--allow-sealed-test", action="store_true")
    _add_target_runtime(evaluate)
    evaluate.set_defaults(func=run_eval)
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    for name in ("lr", "max_grad_norm"):
        if hasattr(args, name) and (not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0):
            raise ValueError(f"--{name.replace('_', '-')} must be finite and positive")
    for name in ("steps", "eval_every", "checkpoint_every", "token_chunk_size", "smoke_steps"):
        if hasattr(args, name) and getattr(args, name) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")


def main() -> None:
    args = build_arg_parser().parse_args()
    _validate_args(args)
    result = args.func(args)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
