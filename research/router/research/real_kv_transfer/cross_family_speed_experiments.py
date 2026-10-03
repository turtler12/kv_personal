"""Bounded speed experiments for a frozen Llama-8B to Qwen mapper.

This runner never trains or selects on the historical heldout split.  Serial
implementations are screened on the original development prompts, then one
predeclared winner may be evaluated on a separately frozen, identity-disjoint
final manifest.  Instrumented profiles, suffix-only diagnostics, and outer-
boundary latency measurements are deliberately separate artifacts.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import platform
import socket
import statistics
import subprocess
import time
import traceback
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from .cross_family_multigpu import CrossFamilyMultiGpuRuntime
from .cross_family_scale_data import add_filler, expand_questions, identity
from .cross_family_scale_eval import ARMS, evaluate, evaluate_one


SCHEMA_VERSION = "cross-family-speed-experiments/v1"
SOURCE_REVISION = "d10aef7999a2b5ba950ab3974312feeedbfe0b77"
QWEN14_REVISION = "40c069824f4251a91eefaf281ebe4c544efd3e18"
QWEN32_REVISION = "9216db5781bf21249d130ec9da846c4624c16137"
DEFAULT_VARIANTS = (
    "reference_fp32",
    "tf32_mapper",
    "bf16_folded_mapper",
    "overlap_fp32",
    "batched_cache_fp32",
    "sparse_alignment_fp32",
    "optimized_tf32",
    "optimized_bf16",
    "optimized_sparse_tf32",
    "compile_optimized_tf32",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json_exclusive(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, default=str)
        stream.write("\n")


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a") as stream:
        stream.write(json.dumps(row, sort_keys=True, default=str) + "\n")
        stream.flush()


def _load_json(path: Path, expected: type | tuple[type, ...] = dict) -> Any:
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot load JSON artifact {path}: {exc}") from exc
    if not isinstance(value, expected):
        raise ValueError(f"{path} has unexpected JSON type")
    return value


def _event(root: Path, stage: str, **values: Any) -> None:
    row = {"time": time.time(), "stage": stage, **values}
    print(json.dumps(row, sort_keys=True, default=str), flush=True)
    _append_jsonl(root / "events.jsonl", row)


def _nvidia_observation() -> str | None:
    try:
        return subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,uuid,memory.total,memory.used,memory.free,utilization.gpu",
                "--format=csv,noheader",
            ],
            text=True,
            timeout=15,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def host_metadata() -> dict[str, Any]:
    cuda_version = getattr(__import__("torch.version", fromlist=["cuda"]), "cuda", None)
    return {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "pid": os.getpid(),
        "torch": str(torch.__version__),
        "cuda": cuda_version,
        "gpu_observation": _nvidia_observation(),
        "shared_host": True,
        "comparison_limitation": (
            "Absolute latency is comparable only within this host/device placement. "
            "Do not compare GH200 milliseconds directly with the historical H100 run."
        ),
    }


def load_original_protocol(manifest_dir: str | Path) -> dict[str, Any]:
    """Load and cross-check immutable artifacts from the selected frozen run."""

    root = Path(manifest_dir)
    required = (
        "config.json",
        "selection.json",
        "frozen-heldout.json",
        "train-cases.json",
        "dev-cases.json",
        "test-cases.json",
        "warmup-cases.json",
    )
    missing = [name for name in required if not (root / name).is_file()]
    if missing:
        raise ValueError(f"original manifest is missing: {', '.join(missing)}")
    protocol = {
        "root": str(root),
        "config": _load_json(root / "config.json"),
        "selection": _load_json(root / "selection.json"),
        "frozen": _load_json(root / "frozen-heldout.json"),
        "splits": {
            name: _load_json(root / f"{name}-cases.json", list)
            for name in ("train", "dev", "test", "warmup")
        },
        "artifact_sha256": {name: _sha256(root / name) for name in required},
    }
    selected_step = protocol["selection"].get("step")
    frozen_step = protocol["frozen"].get("selection", {}).get("step")
    if selected_step != frozen_step:
        raise ValueError("selection and frozen-heldout checkpoint steps differ")
    return protocol


def validate_checkpoint(
    checkpoint_path: str | Path,
    protocol: dict[str, Any],
    *,
    expected_step: int = 256,
) -> tuple[dict[str, Any], str]:
    path = Path(checkpoint_path)
    checkpoint_sha = _sha256(path)
    frozen_sha = protocol["frozen"].get("checkpoint_sha256")
    if frozen_sha and checkpoint_sha != frozen_sha:
        raise ValueError("checkpoint hash differs from frozen-heldout identity")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or not isinstance(
        checkpoint.get("state_dict"), dict
    ):
        raise ValueError("checkpoint must contain a mapper state_dict")
    step = checkpoint.get("step")
    if step != expected_step or protocol["selection"].get("step") != expected_step:
        raise ValueError(
            f"expected frozen step {expected_step}, found checkpoint={step}, "
            f"selection={protocol['selection'].get('step')}"
        )
    for field in ("source", "target"):
        configured = protocol["config"].get(field)
        if configured is not None and checkpoint.get(field) != configured:
            raise ValueError(f"checkpoint {field} differs from original run config")
    return checkpoint, checkpoint_sha


def validate_requested_runtime(
    args: argparse.Namespace,
    protocol: dict[str, Any],
    checkpoint: dict[str, Any],
) -> None:
    """Reject a model pair or placement that differs from the frozen run."""

    for field in ("source", "target"):
        requested = str(Path(getattr(args, field)).resolve())
        identities = {
            str(Path(value).resolve())
            for value in (protocol["config"].get(field), checkpoint.get(field))
            if value is not None
        }
        if identities and requested not in identities:
            raise ValueError(
                f"requested {field} differs from original protocol/checkpoint"
            )
    requested_first_layers = int(getattr(args, "target_first_gpu_layers", 0))
    configured_first_layers = int(
        protocol["config"].get("target_first_gpu_layers", 0)
    )
    if requested_first_layers != configured_first_layers:
        raise ValueError(
            "target-first-gpu-layers differs from original run config: "
            f"requested={requested_first_layers}, configured={configured_first_layers}"
        )
    if requested_first_layers:
        placement = (
            str(args.source_device),
            str(args.mapper_device),
            str(args.target_device),
        )
        if placement != ("cuda:0", "cuda:0", "cuda:1"):
            raise ValueError(
                "split receiver placement requires source/mapper cuda:0 and target cuda:1"
            )


def _target_device_map(
    args: argparse.Namespace, *, target_layers: int
) -> dict[str, Any]:
    first_layers = int(getattr(args, "target_first_gpu_layers", 0))
    if not 0 <= first_layers <= target_layers:
        raise ValueError(
            f"target-first-gpu-layers must be between 0 and {target_layers}"
        )
    if first_layers == 0:
        return {"": args.target_device}
    device_map: dict[str, Any] = {
        "model.embed_tokens": args.mapper_device,
        "model.rotary_emb": args.mapper_device,
        "model.norm": args.target_device,
        "lm_head": args.target_device,
    }
    device_map.update(
        {
            f"model.layers.{index}": (
                args.mapper_device if index < first_layers else args.target_device
            )
            for index in range(target_layers)
        }
    )
    return device_map


def validate_mapper_state_dimensions(
    mapper: torch.nn.Module, state_dict: Mapping[str, Any]
) -> None:
    expected = mapper.state_dict()
    missing = sorted(set(expected) - set(state_dict))
    unexpected = sorted(set(state_dict) - set(expected))
    mismatched: dict[str, Any] = {}
    for name in expected.keys() & state_dict.keys():
        value = state_dict[name]
        actual_shape = tuple(value.shape) if isinstance(value, torch.Tensor) else None
        expected_shape = tuple(expected[name].shape)
        if actual_shape != expected_shape:
            mismatched[name] = (actual_shape, expected_shape)
    if missing or unexpected or mismatched:
        raise ValueError(
            "checkpoint mapper dimensions do not match requested model pair: "
            f"missing={missing}, unexpected={unexpected}, mismatched={mismatched}"
        )


def select_cases_per_bucket(
    cases: Sequence[dict[str, Any]], count_per_bucket: int
) -> list[dict[str, Any]]:
    if count_per_bucket <= 0:
        raise ValueError("count_per_bucket must be positive")
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for case in cases:
        grouped[str(case.get("bucket", "unbucketed"))].append(case)
    return [
        case
        for bucket in sorted(grouped)
        for case in grouped[bucket][:count_per_bucket]
    ]


def validate_disjoint_final_cases(
    final_cases: Sequence[dict[str, Any]], protocol: dict[str, Any]
) -> None:
    reserved = {
        identity(case[field])
        for cases in protocol["splits"].values()
        for case in cases
        for field in ("prefix", "wrong_prefix")
    }
    # One frozen base fact set intentionally appears at several context-length
    # buckets.  Within a bucket each original/counterfactual identity remains
    # unique, and across buckets either identity must retain the exact same
    # directional original->swapped pairing.
    seen_by_bucket: set[tuple[str, str]] = set()
    pair_by_identity: dict[str, tuple[str, str]] = {}
    ids: set[str] = set()
    for case in final_cases:
        case_id = case.get("id")
        if not isinstance(case_id, str) or not case_id or case_id in ids:
            raise ValueError("final cases require unique non-empty ids")
        ids.add(case_id)
        original = identity(case["prefix"])
        swapped = identity(case["wrong_prefix"])
        if original == swapped:
            raise ValueError("final original and swapped identities must differ")
        pair = (original, swapped)
        bucket = str(case.get("bucket", "unbucketed"))
        for fingerprint in pair:
            if fingerprint in reserved:
                raise ValueError("final cases overlap an original split identity")
            bucket_key = (bucket, fingerprint)
            if bucket_key in seen_by_bucket:
                raise ValueError(
                    "final cases contain repeated fact identities within a bucket"
                )
            seen_by_bucket.add(bucket_key)
            previous_pair = pair_by_identity.get(fingerprint)
            if previous_pair is not None and previous_pair != pair:
                raise ValueError(
                    "final identity has inconsistent original/swapped pairing"
                )
            pair_by_identity[fingerprint] = pair


def build_length_diagnostics(
    dev_cases: Sequence[dict[str, Any]],
    tokenizer: Any,
    *,
    lengths: Sequence[int] = (2048, 4096, 8192),
    count_per_length: int = 2,
) -> list[dict[str, Any]]:
    """Extend shortest dev identities; outputs are extrapolation diagnostics."""

    if count_per_length <= 0 or any(length <= 0 for length in lengths):
        raise ValueError("diagnostic lengths and counts must be positive")
    shortest: dict[str, dict[str, Any]] = {}
    for case in dev_cases:
        base = str(case.get("base_id", case["id"]))
        if base not in shortest or len(
            tokenizer.encode(case["prefix"], add_special_tokens=False)
        ) < len(tokenizer.encode(shortest[base]["prefix"], add_special_tokens=False)):
            shortest[base] = case
    bases = [shortest[name] for name in sorted(shortest)[:count_per_length]]
    diagnostics: list[dict[str, Any]] = []
    for length in lengths:
        for case_index, case in enumerate(bases):
            low, high = 0, max(length, 1)
            while low < high:
                middle = (low + high) // 2
                candidate = add_filler(case["prefix"], middle, case_index % 3)
                tokens = len(tokenizer.encode(candidate, add_special_tokens=False))
                if tokens < length:
                    low = middle + 1
                else:
                    high = middle
            prefix = add_filler(case["prefix"], low, case_index % 3)
            wrong_prefix = add_filler(case["wrong_prefix"], low, case_index % 3)
            source_length = len(tokenizer.encode(prefix, add_special_tokens=False))
            wrong_length = len(tokenizer.encode(wrong_prefix, add_special_tokens=False))
            if source_length != wrong_length:
                raise ValueError(
                    "length diagnostic changed counterfactual target geometry"
                )
            diagnostics.append(
                {
                    **case,
                    "id": f"{case['id']}-extrapolation-t{length}",
                    "base_id": str(case.get("base_id", case["id"])),
                    "bucket": length,
                    "prefix": prefix,
                    "wrong_prefix": wrong_prefix,
                    "target_prefix_tokens": source_length,
                    "extrapolation": True,
                    "nominal_length": length,
                    "added_filler_count": low,
                }
            )
    return diagnostics


def _fingerprints(source: Path, target: Path) -> tuple[str, str, str]:
    source_config = source / "config.json"
    target_config = target / "config.json"
    renderer_candidates = (target / "tokenizer_config.json", target / "tokenizer.json")
    renderer = next((path for path in renderer_candidates if path.is_file()), None)
    if not source_config.is_file() or not target_config.is_file() or renderer is None:
        raise ValueError("model config/tokenizer fingerprint files are missing")
    return _sha256(source_config), _sha256(target_config), _sha256(renderer)


def serial_variant_specs() -> dict[str, Any]:
    from . import cross_family_optimized as optimized

    specs = dict(optimized.SERIAL_VARIANTS)
    specs["compile_optimized_tf32"] = optimized.SerialOptimizationConfig(
        precision="tf32",
        metadata_overlap=True,
        cache_builder="batched",
        compile_mapper=True,
    )
    return specs


class _EvaluationAdapter:
    """Expose optimized cache construction through evaluate_one's protocol."""

    def __init__(self, runtime: Any) -> None:
        self.runtime = runtime

    def __getattr__(self, name: str) -> Any:
        if name == "runtime":
            raise AttributeError(name)
        return getattr(self.runtime, name)

    def build_cache_from_content(
        self, prediction: torch.Tensor, *, batch_size: int = 1
    ) -> Any:
        return self.runtime.build_cache_from_prediction(
            prediction, source_zero=False, batch_size=batch_size
        )

    def capture_source(self, prefix: str, *, instrument: bool = False) -> Any:
        preprocessor = getattr(self.runtime, "preprocessor", None)
        if preprocessor is not None:
            # Every measured request is a cold-metadata request. Clearing is
            # outside evaluate_one's first-logit timer.
            preprocessor.clear()
        return self.runtime.capture_source(prefix, instrument=instrument)


@contextlib.contextmanager
def serial_runtime(
    base: Any,
    variant: str,
    *,
    source_fingerprint: str,
    target_fingerprint: str,
    renderer_version: str,
) -> Iterator[Any]:
    if variant == "original":
        yield base
        return
    specs = serial_variant_specs()
    if variant not in specs:
        raise ValueError(f"unknown serial variant {variant!r}")
    from .cross_family_optimized import OptimizedSerialRuntime

    runtime = OptimizedSerialRuntime(
        base,
        specs[variant],
        source_fingerprint=source_fingerprint,
        target_fingerprint=target_fingerprint,
        renderer_version=renderer_version,
    )
    try:
        yield _EvaluationAdapter(runtime)
    finally:
        runtime.close()


def _quality_signature(rows_path: Path) -> dict[str, tuple[tuple[int, ...], bool]]:
    rows = [json.loads(line) for line in rows_path.read_text().splitlines() if line]
    return {
        row["case"]: (tuple(row["generated_tokens"]), bool(row["terminated"]))
        for row in rows
        if row["arm"] == "mapped"
    }


def paired_timing(
    runtime: Any,
    cases: Sequence[dict[str, Any]],
    output_path: str | Path,
    *,
    variant: str,
    checkpoint_sha256: str,
    repeats: int = 3,
    warmup_pairs: int = 1,
) -> dict[str, Any]:
    """Raw quality-bearing native/mapped rows with only outer timing syncs."""

    if repeats <= 0 or warmup_pairs < 0 or not cases:
        raise ValueError(
            "paired timing requires cases, positive repeats, and nonnegative warmup"
        )
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    for warmup_index in range(warmup_pairs):
        case = cases[warmup_index % len(cases)]
        order = ("native", "mapped") if warmup_index % 2 == 0 else ("mapped", "native")
        for arm in order:
            evaluate_one(runtime, case, arm, max_new_tokens=8, instrument=False)

    rows: list[dict[str, Any]] = []
    with path.open("x") as stream:
        for repeat in range(repeats):
            for case_index, case in enumerate(cases):
                order = (
                    ("native", "mapped")
                    if (repeat + case_index) % 2 == 0
                    else ("mapped", "native")
                )
                for order_index, arm in enumerate(order):
                    row = evaluate_one(
                        runtime, case, arm, max_new_tokens=8, instrument=False
                    )
                    row.update(
                        variant=variant,
                        repeat=repeat,
                        order_index=order_index,
                        checkpoint_sha256=checkpoint_sha256,
                        measurement="outer_boundary_cold_source_first_logit",
                    )
                    rows.append(row)
                    stream.write(json.dumps(row, sort_keys=True) + "\n")
                    stream.flush()
    indexed = {(row["case"], row["repeat"], row["arm"]): row for row in rows}
    pairs = []
    for repeat in range(repeats):
        for case in cases:
            native = indexed[(case["id"], repeat, "native")]
            mapped = indexed[(case["id"], repeat, "mapped")]
            pairs.append(
                {
                    "case": case["id"],
                    "bucket": case.get("bucket"),
                    "repeat": repeat,
                    "native_ms": native["total_first_logit_ms"],
                    "mapped_ms": mapped["total_first_logit_ms"],
                    "percent_saved": 100.0
                    * (
                        1.0
                        - mapped["total_first_logit_ms"]
                        / native["total_first_logit_ms"]
                    ),
                }
            )
    return {
        "variant": variant,
        "checkpoint_sha256": checkpoint_sha256,
        "case_count": len(cases),
        "repeats": repeats,
        "warmup_pairs_excluded": warmup_pairs,
        "median_native_ms": statistics.median(pair["native_ms"] for pair in pairs),
        "median_mapped_ms": statistics.median(pair["mapped_ms"] for pair in pairs),
        "median_percent_saved": statistics.median(
            pair["percent_saved"] for pair in pairs
        ),
        "rows_path": str(path),
    }


def choose_variant(
    quality: Mapping[str, dict[str, Any]],
    timing: Mapping[str, dict[str, Any]],
    signatures: Mapping[str, dict[str, tuple[tuple[int, ...], bool]]],
) -> dict[str, Any]:
    """Choose fastest variant with exact dev behavior parity to original."""

    if "original" not in quality or "original" not in signatures:
        raise ValueError("selection requires original quality and signatures")
    reference = signatures["original"]
    candidates = []
    for name in sorted(quality):
        parity = signatures.get(name) == reference
        measured = timing.get(name)
        candidates.append(
            {
                "variant": name,
                "behavior_exact": parity,
                "accuracy": quality[name]["arms"]["mapped"]["accuracy"],
                "median_mapped_ms": None
                if measured is None
                else measured["median_mapped_ms"],
                "eligible": parity and measured is not None,
            }
        )
    eligible = [row for row in candidates if row["eligible"]]
    if not eligible:
        raise RuntimeError(
            "no serial optimization preserved exact development behavior"
        )
    selected = min(eligible, key=lambda row: (row["median_mapped_ms"], row["variant"]))
    return {
        "rule": "lowest median mapped first-logit time among exact generated-token+EOS dev matches",
        "selected": selected["variant"],
        "candidates": candidates,
    }


def profile_variant(
    runtime: Any,
    case: dict[str, Any],
    output_dir: Path,
    *,
    variant: str,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=False)
    activities = [torch.profiler.ProfilerActivity.CPU]
    if torch.cuda.is_available():
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    with torch.profiler.profile(
        activities=activities,
        record_shapes=True,
        profile_memory=True,
        with_stack=False,
    ) as profiler:
        row = evaluate_one(runtime, case, "mapped", max_new_tokens=1, instrument=False)
    trace = output_dir / "trace.json"
    profiler.export_chrome_trace(str(trace))
    sort_key = (
        "self_cuda_time_total" if torch.cuda.is_available() else "self_cpu_time_total"
    )
    top = []
    for event in (
        profiler.key_averages().table(sort_by=sort_key, row_limit=30).splitlines()
    ):
        top.append(event)
    result = {
        "variant": variant,
        "case": case["id"],
        "trace": str(trace),
        "top_operations_table": top,
        "quality": {
            "generated_tokens": row["generated_tokens"],
            "terminated": row["terminated"],
            "correct": row["correct"],
        },
        "profiling_warning": "Profiler timing is diagnostic and is not used as benchmark latency.",
    }
    _write_json_exclusive(output_dir / "summary.json", result)
    return result


def suffix_microbenchmark(
    runtime: Any,
    cases: Sequence[dict[str, Any]],
    output_path: Path,
    *,
    variant: str,
    repeats: int,
) -> dict[str, Any]:
    """Isolate Qwen suffix cost; only the complete question is semantic."""

    rows: list[dict[str, Any]] = []
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x") as stream:
        for case in cases:
            capture = runtime.capture_source(case["prefix"], instrument=False)
            full_ids = runtime.target_ids(case["suffix"])
            counts = sorted(
                {1, min(4, int(full_ids.shape[-1])), int(full_ids.shape[-1])}
            )
            for suffix_count in counts:
                ids = full_ids[:, -suffix_count:]
                for repeat in range(repeats):
                    cache = runtime.build_cache(capture.features, source_zero=False)
                    runtime.sync()
                    started = time.perf_counter()
                    output = runtime.target(
                        input_ids=ids,
                        past_key_values=cache,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                    runtime.sync()
                    elapsed = (time.perf_counter() - started) * 1000.0
                    row = {
                        "case": case["id"],
                        "variant": variant,
                        "repeat": repeat,
                        "suffix_tokens": suffix_count,
                        "full_question_tokens": int(full_ids.shape[-1]),
                        "semantic": suffix_count == int(full_ids.shape[-1]),
                        "qwen_suffix_ms": elapsed,
                        "finite_logits": bool(torch.isfinite(output.logits).all()),
                        "top1": int(output.logits[:, -1].argmax(-1)),
                    }
                    rows.append(row)
                    stream.write(json.dumps(row, sort_keys=True) + "\n")
                    stream.flush()
    return {
        "variant": variant,
        "rows_path": str(output_path),
        "semantic_contract": "Only rows with semantic=true represent the original full question.",
        "median_ms_by_suffix_tokens": {
            str(count): statistics.median(
                row["qwen_suffix_ms"] for row in rows if row["suffix_tokens"] == count
            )
            for count in sorted({row["suffix_tokens"] for row in rows})
        },
    }


def _load_runtime(args: argparse.Namespace, checkpoint: dict[str, Any]) -> Any:
    target_config = _load_json(args.target / "config.json")
    target_layers = target_config.get("num_hidden_layers")
    if not isinstance(target_layers, int) or target_layers <= 0:
        raise ValueError("target config must contain a positive num_hidden_layers")
    target_map = _target_device_map(args, target_layers=target_layers)
    runtime = CrossFamilyMultiGpuRuntime.from_pretrained(
        args.source,
        args.target,
        source_device=args.source_device,
        mapper_device=args.mapper_device,
        target_device_map=target_map,
        attention=args.attention,
        target_dtype=getattr(torch, args.target_dtype),
        rank=int(checkpoint.get("rank", 64)),
        normalize_target_keys=False,
    )
    validate_mapper_state_dimensions(runtime.mapper, checkpoint["state_dict"])
    runtime.mapper.load_state_dict(checkpoint["state_dict"], strict=True)
    return runtime


def _check_revision_path(path: Path, revision: str, name: str) -> None:
    if revision not in str(path.resolve()):
        raise ValueError(
            f"{name} path does not resolve through pinned revision {revision}"
        )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--target", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--original-manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--stage",
        choices=("dev", "profile", "suffix", "lengths", "final", "all"),
        default="all",
    )
    parser.add_argument("--variants", nargs="+", default=list(DEFAULT_VARIANTS))
    parser.add_argument("--selected-variant")
    parser.add_argument("--final-cases", type=Path)
    parser.add_argument("--expected-step", type=int, default=256)
    parser.add_argument("--source-revision", default=SOURCE_REVISION)
    parser.add_argument("--target-revision", default=QWEN14_REVISION)
    parser.add_argument("--skip-revision-path-check", action="store_true")
    parser.add_argument("--source-device", default="cuda:0")
    parser.add_argument("--mapper-device", default="cuda:0")
    parser.add_argument("--target-device", default="cuda:1")
    parser.add_argument("--target-first-gpu-layers", type=int, default=0)
    parser.add_argument("--attention", choices=("sdpa", "eager"), default="sdpa")
    parser.add_argument(
        "--target-dtype", choices=("bfloat16", "float32"), default="bfloat16"
    )
    parser.add_argument(
        "--dev-count", type=int, default=2, help="base cases per bucket"
    )
    parser.add_argument("--final-count", type=int, default=16, help="cases per bucket")
    parser.add_argument("--profile-count", type=int, default=1)
    parser.add_argument("--suffix-count", type=int, default=2)
    parser.add_argument("--length-count", type=int, default=2)
    parser.add_argument("--lengths", type=int, nargs="+", default=[2048, 4096, 8192])
    parser.add_argument("--timing-repeats", type=int, default=3)
    parser.add_argument("--warmup-pairs", type=int, default=1)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        if not args.skip_revision_path_check:
            _check_revision_path(args.source, args.source_revision, "source")
            _check_revision_path(args.target, args.target_revision, "target")
        protocol = load_original_protocol(args.original_manifest)
        checkpoint, checkpoint_sha = validate_checkpoint(
            args.checkpoint, protocol, expected_step=args.expected_step
        )
        validate_requested_runtime(args, protocol, checkpoint)
        source_fp, target_fp, renderer_fp = _fingerprints(args.source, args.target)
        selected_variants = ("original", *tuple(args.variants))
        available = serial_variant_specs()
        unknown = sorted(set(args.variants) - set(available))
        if unknown:
            raise ValueError(f"unknown requested variants: {unknown}")
        config = {
            "schema_version": SCHEMA_VERSION,
            "arguments": {
                key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()
            },
            "checkpoint_sha256": checkpoint_sha,
            "original_protocol": {
                "root": protocol["root"],
                "selection": protocol["selection"],
                "artifact_sha256": protocol["artifact_sha256"],
            },
            "variants": list(selected_variants),
            "host": host_metadata(),
            "fingerprints": {
                "source_config": source_fp,
                "target_config": target_fp,
                "renderer": renderer_fp,
            },
            "scope": (
                "Optimization of one frozen cross-family checkpoint. Development chooses implementation; "
                "long contexts are extrapolation; final cases must be fresh and identity-disjoint."
            ),
        }
        _write_json_exclusive(args.output / "config.json", config)
        runtime = _load_runtime(args, checkpoint)
        del checkpoint
        dev_base = select_cases_per_bucket(protocol["splits"]["dev"], args.dev_count)
        dev_cases = expand_questions(dev_base)
        run_dev = args.stage in {"dev", "all"}
        quality: dict[str, dict[str, Any]] = {}
        timing: dict[str, dict[str, Any]] = {}
        signatures: dict[str, dict[str, tuple[tuple[int, ...], bool]]] = {}
        failures: dict[str, str] = {}
        if run_dev:
            for variant in selected_variants:
                _event(args.output, "development_variant", variant=variant)
                try:
                    with serial_runtime(
                        runtime,
                        variant,
                        source_fingerprint=source_fp,
                        target_fingerprint=target_fp,
                        renderer_version=renderer_fp,
                    ) as current:
                        rows_path = (
                            args.output / "development" / "quality" / f"{variant}.jsonl"
                        )
                        quality[variant] = evaluate(
                            current,
                            dev_cases,
                            rows_path,
                            arms=("mapped",),
                            instrument=False,
                        )
                        signatures[variant] = _quality_signature(rows_path)
                        timing[variant] = paired_timing(
                            current,
                            dev_cases,
                            args.output / "development" / "timing" / f"{variant}.jsonl",
                            variant=variant,
                            checkpoint_sha256=checkpoint_sha,
                            repeats=args.timing_repeats,
                            warmup_pairs=args.warmup_pairs,
                        )
                except (
                    Exception
                ) as exc:  # Each variant is an independent bounded attempt.
                    failures[variant] = repr(exc)
                    _event(
                        args.output, "variant_failed", variant=variant, error=repr(exc)
                    )
            selection = choose_variant(quality, timing, signatures)
            selection["failed_variants"] = failures
            _write_json_exclusive(
                args.output / "development" / "quality-summary.json", quality
            )
            _write_json_exclusive(
                args.output / "development" / "timing-summary.json", timing
            )
            _write_json_exclusive(args.output / "selection.json", selection)
            selected_variant = selection["selected"]
        else:
            if not args.selected_variant:
                raise ValueError("non-development stage requires --selected-variant")
            selected_variant = args.selected_variant

        stages = (
            {args.stage}
            if args.stage != "all"
            else {"profile", "suffix", "lengths", "final"}
        )
        if "profile" in stages:
            for variant in dict.fromkeys(("original", selected_variant)):
                with serial_runtime(
                    runtime,
                    variant,
                    source_fingerprint=source_fp,
                    target_fingerprint=target_fp,
                    renderer_version=renderer_fp,
                ) as current:
                    profile_cases = sorted(
                        dev_cases, key=lambda row: -int(row.get("bucket", 0))
                    )[: args.profile_count]
                    for index, case in enumerate(profile_cases):
                        profile_variant(
                            current,
                            case,
                            args.output / "profiles" / variant / f"case-{index:02d}",
                            variant=variant,
                        )
        if "suffix" in stages:
            suffix_summaries = {}
            for variant in dict.fromkeys(("original", selected_variant)):
                with serial_runtime(
                    runtime,
                    variant,
                    source_fingerprint=source_fp,
                    target_fingerprint=target_fp,
                    renderer_version=renderer_fp,
                ) as current:
                    suffix_summaries[variant] = suffix_microbenchmark(
                        current,
                        dev_cases[: args.suffix_count],
                        args.output / "suffix" / f"{variant}.jsonl",
                        variant=variant,
                        repeats=args.timing_repeats,
                    )
            _write_json_exclusive(
                args.output / "suffix" / "summary.json", suffix_summaries
            )
        if "lengths" in stages:
            length_cases = build_length_diagnostics(
                dev_base,
                runtime.target_tokenizer,
                lengths=args.lengths,
                count_per_length=args.length_count,
            )
            _write_json_exclusive(args.output / "lengths" / "cases.json", length_cases)
            length_results = {}
            for variant in dict.fromkeys(("original", selected_variant)):
                with serial_runtime(
                    runtime,
                    variant,
                    source_fingerprint=source_fp,
                    target_fingerprint=target_fp,
                    renderer_version=renderer_fp,
                ) as current:
                    length_results[variant] = evaluate(
                        current,
                        length_cases,
                        args.output / "lengths" / f"{variant}.jsonl",
                        arms=("mapped",),
                        instrument=False,
                    )
                    length_results[variant]["interpretation"] = (
                        "development-identity extrapolation diagnostic"
                    )
                    length_results[variant]["timing"] = paired_timing(
                        current,
                        length_cases,
                        args.output / "lengths" / "timing" / f"{variant}.jsonl",
                        variant=variant,
                        checkpoint_sha256=checkpoint_sha,
                        repeats=args.timing_repeats,
                        warmup_pairs=args.warmup_pairs,
                    )
            _write_json_exclusive(
                args.output / "lengths" / "summary.json", length_results
            )
        if "final" in stages:
            if args.final_cases is None:
                raise ValueError(
                    "final stage requires --final-cases frozen before development results"
                )
            final_all = _load_json(args.final_cases, list)
            validate_disjoint_final_cases(final_all, protocol)
            final_cases = select_cases_per_bucket(final_all, args.final_count)
            _write_json_exclusive(
                args.output / "final" / "manifest.json",
                {
                    "input": str(args.final_cases),
                    "input_sha256": _sha256(args.final_cases),
                    "selected_ids": [case["id"] for case in final_cases],
                    "checkpoint_sha256": checkpoint_sha,
                    "variant": selected_variant,
                },
            )
            final_summary = {}
            for variant in dict.fromkeys(("original", selected_variant)):
                with serial_runtime(
                    runtime,
                    variant,
                    source_fingerprint=source_fp,
                    target_fingerprint=target_fp,
                    renderer_version=renderer_fp,
                ) as current:
                    arms = ARMS if variant == selected_variant else ("mapped",)
                    final_summary[variant] = {
                        "quality": evaluate(
                            current,
                            final_cases,
                            args.output / "final" / "quality" / f"{variant}.jsonl",
                            arms=arms,
                            instrument=True,
                        ),
                        "timing": paired_timing(
                            current,
                            final_cases,
                            args.output / "final" / "timing" / f"{variant}.jsonl",
                            variant=variant,
                            checkpoint_sha256=checkpoint_sha,
                            repeats=args.timing_repeats,
                            warmup_pairs=args.warmup_pairs,
                        ),
                    }
            _write_json_exclusive(args.output / "final" / "summary.json", final_summary)
        _write_json_exclusive(
            args.output / "DONE.json",
            {
                "time": time.time(),
                "selected_variant": selected_variant,
                "checkpoint_sha256": checkpoint_sha,
                "stage": args.stage,
            },
        )
        return 0
    except BaseException as exc:
        _write_json_exclusive(
            args.output / "FAILED.json",
            {
                "time": time.time(),
                "error": repr(exc),
                "traceback": traceback.format_exc(),
            },
        )
        raise


if __name__ == "__main__":
    raise SystemExit(main())
