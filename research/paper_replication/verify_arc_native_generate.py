#!/usr/bin/env python3
"""Compare frozen manual ARC native decoding with stock Transformers generate.

This is a diagnostic for the native-baseline gap. It does not alter prompts,
parsing, predictions, or training artifacts, and it loads no source model or
KV-cache translator.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import statistics
import tempfile
from typing import Any, Mapping, Sequence


EXPECTED_ROWS = 1_172
EXPECTED_CASES_SHA256 = "93aeb4002ab739c518c084f6cfe339bc2dd0d0a16706cc6ba7df32e08278041a"
EXPECTED_PREDICTIONS_SHA256 = "6ac844b4318351aaa68a733ea7fb7dea9303a2f054a3ef70091d3aaa16ff9743"
EXPECTED_BENCHMARK_SHA256 = "33fd877792162df82e3c359289cae320b9cd034dd438bae94559ffa8791f79be"
EXPECTED_TARGET_TREE_SHA256 = "7234322057d3d007cd8876d714e836e4849c56b00b5d9763f322603b05e7e8ec"
EXPECTED_TARGET_REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
MAX_NEW_TOKENS = 1_024
PROMPT_BUDGET = 3_072


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_metadata(path: Path) -> dict[str, Any]:
    return {"path": str(path.resolve()), "bytes": path.stat().st_size,
            "sha256": sha256_file(path)}


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def directory_identity(path: Path) -> dict[str, Any]:
    require(path.is_dir(), "target model must be a directory")
    files = []
    for candidate in sorted(item for item in path.rglob("*") if item.is_file()):
        relative = candidate.relative_to(path).as_posix()
        item = file_metadata(candidate)
        files.append({"path": relative, "bytes": item["bytes"], "sha256": item["sha256"]})
    require(bool(files), "target model snapshot is empty")
    tree = hashlib.sha256(canonical_json(files).encode()).hexdigest()
    return {"resolved_path": str(path.resolve()), "files": files, "tree_sha256": tree}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            require(isinstance(value, dict), f"{path}:{line_number} must be an object")
            rows.append(value)
    return rows


def load_benchmark(path: Path) -> Any:
    require(sha256_file(path) == EXPECTED_BENCHMARK_SHA256,
            "frozen benchmark_arc.py identity mismatch")
    spec = importlib.util.spec_from_file_location("frozen_arc_native_generate", path)
    require(spec is not None and spec.loader is not None, "cannot load frozen benchmark")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate_inputs(
    cases: list[dict[str, Any]], predictions: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    require(len(cases) == EXPECTED_ROWS, "frozen ARC case count is not 1,172")
    require(len(predictions) == EXPECTED_ROWS, "seed42 prediction count is not 1,172")
    case_by_id = {str(case.get("id")): case for case in cases}
    prediction_by_id = {str(row.get("id")): row for row in predictions}
    require(len(case_by_id) == EXPECTED_ROWS and "None" not in case_by_id,
            "frozen ARC case IDs are incomplete or duplicate")
    require(len(prediction_by_id) == EXPECTED_ROWS and "None" not in prediction_by_id,
            "seed42 prediction IDs are incomplete or duplicate")
    require(set(case_by_id) == set(prediction_by_id),
            "seed42 prediction IDs differ from frozen ARC cases")
    for case_id, case in case_by_id.items():
        row = prediction_by_id[case_id]
        require(row.get("case_sha256") == case.get("case_sha256"),
                f"seed42 case hash mismatch for {case_id}")
        require(row.get("answer_label") == case.get("answer_label"),
                f"seed42 gold label mismatch for {case_id}")
        native_ids = row.get("generated_token_ids", {}).get("native")
        native_output = row.get("outputs", {}).get("native")
        require(isinstance(native_ids, list) and all(isinstance(token, int) for token in native_ids),
                f"seed42 native token IDs malformed for {case_id}")
        require(isinstance(native_output, str), f"seed42 native output missing for {case_id}")
    return prediction_by_id


def compare_generation(
    case: Mapping[str, Any], expected: Mapping[str, Any], observed_ids: list[int],
    observed_output: str, parser: Any,
) -> dict[str, Any]:
    expected_ids = list(expected["generated_token_ids"]["native"])
    expected_output = str(expected["outputs"]["native"])
    token_match = observed_ids == expected_ids
    output_match = observed_output == expected_output
    observed_parse = parser.parse_answer_label(observed_output, case["choice_labels"])
    return {
        "id": case["id"],
        "case_sha256": case["case_sha256"],
        "answer_label": case["answer_label"],
        "token_ids_exact": token_match,
        "decoded_output_exact": output_match,
        "expected_generated_length": len(expected_ids),
        "observed_generated_length": len(observed_ids),
        "expected_token_ids": expected_ids,
        "observed_token_ids": observed_ids,
        "expected_output": expected_output,
        "observed_output": observed_output,
        "expected_parse": expected["parsed"]["native"],
        "observed_parse": observed_parse,
        "expected_correct": int(expected["parsed"]["native"]["label"] == case["answer_label"]),
        "observed_correct": int(observed_parse["label"] == case["answer_label"]),
    }


def atomic_write_new(path: Path, value: Mapping[str, Any]) -> None:
    require(not path.exists() and not path.is_symlink(), f"refusing existing output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path)
        os.unlink(temporary)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def length_summary(lengths: Sequence[int]) -> dict[str, Any]:
    require(bool(lengths), "generated-length summary needs values")
    return {
        "min": min(lengths), "max": max(lengths),
        "mean": statistics.mean(lengths), "median": statistics.median(lengths),
        "distribution": {str(length): count for length, count in sorted(Counter(lengths).items())},
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    require(not args.output.exists() and not args.output.is_symlink(),
            f"refusing existing output: {args.output}")
    require(args.device.startswith("cuda"), "diagnostic requires a CUDA BF16 target")
    require(torch.cuda.is_available(), "CUDA is unavailable")
    require(torch.__version__ == "2.9.1+cu128", "diagnostic requires frozen torch 2.9.1+cu128")
    require(transformers.__version__ == "4.57.3", "diagnostic requires frozen transformers 4.57.3")
    require(importlib.metadata.version("tokenizers") == "0.22.2",
            "diagnostic requires frozen tokenizers 0.22.2")
    require(sha256_file(args.cases) == EXPECTED_CASES_SHA256, "frozen ARC cases SHA mismatch")
    require(sha256_file(args.predictions) == EXPECTED_PREDICTIONS_SHA256,
            "verified seed42 native predictions SHA mismatch")
    benchmark = load_benchmark(args.benchmark)
    cases = read_jsonl(args.cases)
    predictions = read_jsonl(args.predictions)
    prediction_by_id = validate_inputs(cases, predictions)
    model_identity = directory_identity(args.target_model)
    require(model_identity["tree_sha256"] == EXPECTED_TARGET_TREE_SHA256,
            "target Qwen3-1.7B snapshot tree identity mismatch")
    require(args.target_model.resolve().name == EXPECTED_TARGET_REVISION,
            "target Qwen3-1.7B revision path mismatch")

    device = torch.device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.target_model, local_files_only=True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            args.target_model, local_files_only=True, dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        .to(device)
        .eval()
        .requires_grad_(False)
    )
    require(next(model.parameters()).dtype == torch.bfloat16,
            "target model parameters are not BF16")
    require("H100" in torch.cuda.get_device_name(device),
            "diagnostic requires the campaign H100 hardware")
    configured_eos = model.generation_config.eos_token_id
    eos_ids = ([configured_eos] if isinstance(configured_eos, int)
               else list(configured_eos or []))
    comparisons = []
    with torch.inference_mode():
        for index, case in enumerate(cases, 1):
            prompt_ids = benchmark.render_prompt_ids(tokenizer, case)
            require(1 < len(prompt_ids) <= PROMPT_BUDGET,
                    f"frozen prompt budget violated for {case['id']}")
            expected = prediction_by_id[str(case["id"])]
            require(expected.get("prompt_tokens") == len(prompt_ids),
                    f"seed42 prompt length differs from frozen renderer for {case['id']}")
            expected_ids = expected["generated_token_ids"]["native"]
            require(str(tokenizer.decode(expected_ids, skip_special_tokens=True))
                    == expected["outputs"]["native"],
                    f"seed42 native IDs/output decode mismatch for {case['id']}")
            require(benchmark.parse_answer_label(
                expected["outputs"]["native"], case["choice_labels"]
            ) == expected["parsed"]["native"],
                    f"seed42 native parse differs from frozen parser for {case['id']}")
            inputs = torch.tensor([prompt_ids], dtype=torch.long, device=device)
            generated = model.generate(
                input_ids=inputs,
                do_sample=False,
                max_new_tokens=MAX_NEW_TOKENS,
            )
            observed_ids = [int(token) for token in generated[0, len(prompt_ids):].tolist()]
            observed_output = str(tokenizer.decode(observed_ids, skip_special_tokens=True))
            comparisons.append(compare_generation(
                case, expected, observed_ids, observed_output, benchmark
            ))
            print(f"[native-generate] {index}/{EXPECTED_ROWS} {case['id'][:12]}", flush=True)

    mismatches = [item for item in comparisons
                  if not item["token_ids_exact"] or not item["decoded_output_exact"]]
    expected_lengths = [item["expected_generated_length"] for item in comparisons]
    observed_lengths = [item["observed_generated_length"] for item in comparisons]
    result = {
        "schema": "kvlingo-arc-native-generate-conformance.v1",
        "classification": "native decoding conformance diagnostic; no prompt or parser tuning",
        "complete": True,
        "inputs": {
            "cases": file_metadata(args.cases),
            "seed42_predictions": file_metadata(args.predictions),
            "benchmark_arc": file_metadata(args.benchmark),
            "diagnostic_code": file_metadata(Path(__file__)),
            "target_model": model_identity,
        },
        "protocol": {
            "model": "Qwen/Qwen3-1.7B",
            "model_revision": EXPECTED_TARGET_REVISION,
            "dtype": "bfloat16",
            "attention_backend": "sdpa",
            "prompt_renderer": "frozen benchmark_arc.render_prompt_ids; enable_thinking=False",
            "decoding": "Transformers model.generate(do_sample=False)",
            "max_new_tokens": MAX_NEW_TOKENS,
            "eos_token_ids": [int(token) for token in eos_ids],
            "eos_included_in_generated_token_ids": True,
            "decoded_with_skip_special_tokens": True,
        },
        "runtime": {
            "python": os.sys.version,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "tokenizers": importlib.metadata.version("tokenizers"),
            "cuda": torch.version.cuda,
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(device),
        },
        "summary": {
            "case_count": EXPECTED_ROWS,
            "token_id_exact_matches": sum(item["token_ids_exact"] for item in comparisons),
            "decoded_output_exact_matches": sum(item["decoded_output_exact"] for item in comparisons),
            "fully_exact_matches": EXPECTED_ROWS - len(mismatches),
            "mismatch_count": len(mismatches),
            "expected_native_correct": sum(item["expected_correct"] for item in comparisons),
            "stock_generate_correct": sum(item["observed_correct"] for item in comparisons),
            "expected_generated_lengths": length_summary(expected_lengths),
            "stock_generate_lengths": length_summary(observed_lengths),
        },
        "mismatches": mismatches,
    }
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--target-model", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, default=Path(__file__).with_name("benchmark_arc.py"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    result = run(args)
    atomic_write_new(args.output, result)
    print(json.dumps({"output": str(args.output), "summary": result["summary"]},
                     indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
