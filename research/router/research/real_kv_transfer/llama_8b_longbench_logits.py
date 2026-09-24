# pyright: reportMissingImports=false, reportUnknownMemberType=false
"""Source-only Llama-3.1-8B constrained-logit LongBench v2 runner.

This runner is an A/B/C/D source-model control for paired 8B->70B
experiments. It never loads the target model.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from .artifacts import sha256_bytes, sha256_file, stable_json_bytes, write_json_atomic
from .llama_8b_to_70b_attention_longbench_v2 import parse_case
from .llama_8b_to_70b_probe import (
    SOURCE_MODEL_ID,
    SOURCE_REVISION,
    _load_model,
    _model_input_device,
    _parse_max_memory,
    _synchronize,
)
from .llama_8b_to_70b_ruler import _state_with_first_token
from .llama_8b_to_70b_saliency_longbench_v2 import _prefill_cache_chunked
from .longbench_v2 import CATEGORIES, validate_cases
from .longbench_v2_runner import _argmax_choice, _choice_token_ids, _encode_boundary
from .ruler_recall import read_jsonl
from .ruler_recall_runner import token_ids_sha256

SCHEMA_VERSION = "llama-8b-longbench-logits/v1"
VARIANT = "source_8b"


def parse_case_ids(value: str) -> tuple[str, ...]:
    """Parse a strict, non-empty, duplicate-free CSV case filter."""

    case_ids = tuple(part.strip() for part in value.split(","))
    if not case_ids or any(not case_id for case_id in case_ids):
        raise argparse.ArgumentTypeError(
            "case IDs must be a comma-separated list of non-empty IDs"
        )
    if len(set(case_ids)) != len(case_ids):
        raise argparse.ArgumentTypeError("case IDs must not contain duplicates")
    return case_ids


def select_cases(
    cases: Sequence[Mapping[str, Any]], case_ids: Sequence[str] | None
) -> list[Mapping[str, Any]]:
    """Validate the full freeze, then filter in frozen benchmark order."""

    validate_cases(cases)
    if case_ids is None:
        return list(cases)
    requested = tuple(str(case_id) for case_id in case_ids)
    if not requested or len(set(requested)) != len(requested):
        raise ValueError("case_ids must be non-empty and duplicate-free")
    available = {str(case["id"]) for case in cases}
    unknown = sorted(set(requested) - available)
    if unknown:
        raise ValueError(f"unknown case_ids: {unknown}")
    requested_set = set(requested)
    return [case for case in cases if str(case["id"]) in requested_set]


def score_rows(
    cases: Sequence[Mapping[str, Any]], rows: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Score one complete source-only constrained-choice arm."""

    if not cases:
        raise ValueError("at least one selected case is required")
    expected = {str(case["id"]): str(case["expected_answer"]) for case in cases}
    if len(expected) != len(cases):
        raise ValueError("duplicate selected case id")
    indexed: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        case_id = str(row.get("case_id"))
        if case_id not in expected or row.get("variant") != VARIANT:
            raise ValueError(f"unexpected result row {case_id}/{row.get('variant')}")
        if case_id in indexed:
            raise ValueError(f"duplicate result row {case_id}/{VARIANT}")
        indexed[case_id] = row
    missing = [case_id for case_id in expected if case_id not in indexed]
    if missing:
        raise ValueError(f"missing source rows: {missing[:5]}")

    correct = sum(
        str(indexed[case_id].get("prediction")) == answer
        for case_id, answer in expected.items()
    )
    ttft = [float(indexed[case_id]["ttft_ms"]) for case_id in expected]
    if any(not math.isfinite(value) or value < 0.0 for value in ttft):
        raise ValueError("ttft_ms must be finite and non-negative")
    category_rows: dict[str, list[str]] = {category: [] for category in CATEGORIES}
    for case in cases:
        category_rows[str(case["category"])].append(str(case["id"]))
    categories: dict[str, dict[str, int | float]] = {
        category: {
            "total": len(ids),
            "correct": sum(
                str(indexed[case_id].get("prediction")) == expected[case_id]
                for case_id in ids
            ),
        }
        for category, ids in category_rows.items()
        if ids
    }
    for result in categories.values():
        result["accuracy"] = result["correct"] / result["total"]
    return {
        "variant": VARIANT,
        "total": len(cases),
        "correct": correct,
        "accuracy": correct / len(cases),
        "mean_ttft_ms": sum(ttft) / len(ttft),
        "category_counts": dict(
            sorted(Counter(str(case["category"]) for case in cases).items())
        ),
        "categories": categories,
    }


def _package_version(package: str) -> str:
    try:
        return version(package)
    except PackageNotFoundError:
        return "unknown"


def _source_config(
    *,
    source_nf4: bool,
    source_max_memory: Mapping[Any, Any] | None,
    prefill_chunk_size: int,
) -> dict[str, Any]:
    if prefill_chunk_size <= 0:
        raise ValueError("prefill_chunk_size must be positive")
    return {
        "model_id": SOURCE_MODEL_ID,
        "revision": SOURCE_REVISION,
        "quantization": "bitsandbytes-nf4-double-quant" if source_nf4 else None,
        "dtype": "bfloat16",
        "prefill_chunk_size": prefill_chunk_size,
        "max_memory": (
            {str(key): value for key, value in source_max_memory.items()}
            if source_max_memory is not None
            else None
        ),
        "local_files_only": True,
    }


def _resume_rows(
    *,
    output_path: Path,
    resume: bool,
    config: Mapping[str, Any],
    cases_file_sha256: str,
    case_ids: Sequence[str],
) -> list[Mapping[str, Any]]:
    if not resume or not output_path.exists():
        return []
    loaded = json.loads(output_path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError("cannot resume: output artifact is not a JSON object")
    if loaded.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("cannot resume an incompatible output artifact")
    if loaded.get("source_config") != dict(config):
        raise ValueError("cannot resume: source configuration changed")
    benchmark = loaded.get("benchmark")
    if not isinstance(benchmark, dict):
        raise ValueError("cannot resume: benchmark metadata is missing")
    if benchmark.get("cases_file_sha256") != cases_file_sha256:
        raise ValueError("cannot resume: frozen LongBench cases changed")
    if benchmark.get("selected_case_ids") != list(case_ids):
        raise ValueError("cannot resume: selected case IDs changed")
    rows = loaded.get("rows")
    if not isinstance(rows, list):
        raise ValueError("cannot resume: rows are missing")
    return rows


def _make_row(
    *,
    case: Mapping[str, Any],
    prefix_ids: Sequence[int],
    probe_ids: Sequence[int],
    prediction: str,
    choice_logits: Mapping[str, float],
    ttft_ms: float,
) -> dict[str, Any]:
    return {
        "case_id": str(case["id"]),
        "category": str(case["category"]),
        "length_bucket": str(case["length_bucket"]),
        "variant": VARIANT,
        "prediction": prediction,
        "expected_answer": str(case["expected_answer"]),
        "correct": prediction == str(case["expected_answer"]),
        "choice_logits": {
            choice: float(choice_logits[choice]) for choice in "ABCD"
        },
        "decoding": "constrained_choice_token_logits",
        "ttft_ms": float(ttft_ms),
        "prefix_token_count": len(prefix_ids),
        "probe_token_count": len(probe_ids),
        "full_token_count": len(prefix_ids) + len(probe_ids),
        "prompt_sha256": str(case["prompt_sha256"]),
        "prefix_token_sha256": token_ids_sha256(prefix_ids),
        "probe_token_sha256": token_ids_sha256(probe_ids),
        "full_token_sha256": token_ids_sha256([*prefix_ids, *probe_ids]),
    }


def run_cases(
    *,
    cases: Sequence[Mapping[str, Any]],
    source_model: Any,
    source_tokenizer: Any,
    prefill_chunk_size: int,
    completed_rows: Sequence[Mapping[str, Any]] = (),
    checkpoint: Any | None = None,
) -> list[dict[str, Any]]:
    """Run source-only exact prefill and checkpoint after every case."""

    import torch

    if prefill_chunk_size <= 0:
        raise ValueError("prefill_chunk_size must be positive")
    source_model.eval()
    device = _model_input_device(source_model)
    choice_ids = _choice_token_ids(source_tokenizer)
    selected_ids = {str(case["id"]) for case in cases}
    indexed: dict[str, dict[str, Any]] = {}
    for row in completed_rows:
        case_id = str(row.get("case_id"))
        if case_id not in selected_ids or row.get("variant") != VARIANT:
            raise ValueError(f"unexpected resumed row {case_id}/{row.get('variant')}")
        if case_id in indexed:
            raise ValueError(f"duplicate resumed row {case_id}/{VARIANT}")
        indexed[case_id] = dict(row)

    for case in cases:
        case_id = str(case["id"])
        if case_id in indexed:
            continue
        parse_case(case)
        prefix_ids, probe_ids = _encode_boundary(
            source_tokenizer, str(case["prefix"]), str(case["probe"])
        )
        if len(prefix_ids) + len(probe_ids) != int(case["source_token_count"]):
            raise ValueError(f"{case_id}: source token count changed from frozen case")
        prompt_digest = sha256_bytes(
            (str(case["prefix"]) + str(case["probe"])).encode("utf-8")
        )
        if prompt_digest != str(case["prompt_sha256"]):
            raise ValueError(f"{case_id}: prompt SHA-256 changed from frozen case")
        prefix = torch.tensor([prefix_ids], dtype=torch.long, device=device)
        probe = torch.tensor([probe_ids], dtype=torch.long, device=device)
        _synchronize(torch)
        started = time.perf_counter()
        prefix_output = _prefill_cache_chunked(
            source_model, prefix, prefill_chunk_size
        )
        logits, probe_cache, _ = _state_with_first_token(
            source_model,
            probe,
            prefix_output.past_key_values,
            position=len(prefix_ids),
        )
        _synchronize(torch)
        ttft_ms = (time.perf_counter() - started) * 1000.0
        prediction, choice_logits = _argmax_choice(logits, choice_ids)
        indexed[case_id] = _make_row(
            case=case,
            prefix_ids=prefix_ids,
            probe_ids=probe_ids,
            prediction=prediction,
            choice_logits=choice_logits,
            ttft_ms=ttft_ms,
        )
        del prefix, probe, prefix_output, logits, probe_cache
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if checkpoint is not None:
            checkpoint(
                [indexed[str(item["id"])] for item in cases if str(item["id"]) in indexed]
            )
    return [indexed[str(case["id"])] for case in cases]


def run_benchmark(
    *,
    cases_path: Path,
    output_path: Path,
    case_ids: Sequence[str] | None,
    prefill_chunk_size: int,
    source_max_memory: Mapping[Any, Any] | None,
    source_nf4: bool,
    resume: bool,
) -> dict[str, Any]:
    """Load only the pinned 8B source and run selected frozen cases."""

    import torch
    from transformers import AutoTokenizer

    all_cases = read_jsonl(cases_path)
    cases = select_cases(all_cases, case_ids)
    config = _source_config(
        source_nf4=source_nf4,
        source_max_memory=source_max_memory,
        prefill_chunk_size=prefill_chunk_size,
    )
    cases_digest = sha256_file(cases_path)
    selected_ids = [str(case["id"]) for case in cases]
    completed = _resume_rows(
        output_path=output_path,
        resume=resume,
        config=config,
        cases_file_sha256=cases_digest,
        case_ids=selected_ids,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        SOURCE_MODEL_ID, revision=SOURCE_REVISION, local_files_only=True
    )
    device_map: Any = "auto" if source_max_memory is not None else {"": "cuda:0"}
    source = _load_model(
        SOURCE_MODEL_ID,
        SOURCE_REVISION,
        device_map=device_map,
        load_in_4bit=source_nf4,
        max_memory=source_max_memory,
    )
    runtime = {
        "torch_version": str(torch.__version__),
        "transformers_version": _package_version("transformers"),
        "bitsandbytes_version": (
            _package_version("bitsandbytes") if source_nf4 else None
        ),
        "cuda_version": str(getattr(getattr(torch, "version", None), "cuda", None)),
        "cuda_device_count": int(torch.cuda.device_count()),
        "hf_device_map": {
            str(key): str(value)
            for key, value in getattr(source, "hf_device_map", {}).items()
        },
    }

    def payload(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        complete = len(rows) == len(cases)
        return {
            "schema_version": SCHEMA_VERSION,
            "complete": complete,
            "source_config": config,
            "runtime": runtime,
            "benchmark": {
                "cases_path": str(cases_path),
                "cases_file_sha256": cases_digest,
                "all_case_count": len(all_cases),
                "selected_case_count": len(cases),
                "selected_case_ids": selected_ids,
                "selected_case_ids_sha256": sha256_bytes(
                    stable_json_bytes(selected_ids)
                ),
                "selected_prompt_sha256": {
                    str(case["id"]): str(case["prompt_sha256"]) for case in cases
                },
            },
            "rows": list(rows),
            "report": score_rows(cases, rows) if complete else None,
        }

    def checkpoint(rows: Sequence[Mapping[str, Any]]) -> None:
        write_json_atomic(output_path, payload(rows))

    rows = run_cases(
        cases=cases,
        source_model=source,
        source_tokenizer=tokenizer,
        prefill_chunk_size=prefill_chunk_size,
        completed_rows=completed,
        checkpoint=checkpoint,
    )
    result = payload(rows)
    write_json_atomic(output_path, result)
    del source
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--case-ids", type=parse_case_ids)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prefill-chunk-size", type=int, default=2048)
    parser.add_argument(
        "--source-max-memory",
        type=_parse_max_memory,
        help='JSON device limits, e.g. {"0":"70GiB","cpu":"0GiB"}',
    )
    parser.add_argument(
        "--source-nf4", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = run_benchmark(
        cases_path=args.cases,
        output_path=args.output,
        case_ids=args.case_ids,
        prefill_chunk_size=args.prefill_chunk_size,
        source_max_memory=args.source_max_memory,
        source_nf4=args.source_nf4,
        resume=args.resume,
    )
    print(
        json.dumps(
            {
                "complete": result["complete"],
                "case_count": result["benchmark"]["selected_case_count"],
                "accuracy": result["report"]["accuracy"],
                "output": str(args.output),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
