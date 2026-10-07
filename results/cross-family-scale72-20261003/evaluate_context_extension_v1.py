"""Frozen-checkpoint synthetic recall evaluation at 8K, 16K, and 32K budgets."""
from __future__ import annotations

import argparse
import fcntl
import gc
import hashlib
import importlib.util
import inspect
import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Sequence

sys.dont_write_bytecode = True

ROOT = Path("/home/ubuntu/cross-family-scale72-20261003")
OUTPUT_NAME = "context-extension-v1"
PREPARE = "prepare"
LENGTHS = (8192, 16384, 32768)
MAX_NEW_TOKENS = 8
SMOKE_CASES = 3
MEASURED_CASES = 192
ROWS_PER_CASE = 15
SELECTED_CHECKPOINT = "step-00512.pt"
SELECTED_CHECKPOINT_SHA256 = (
    "6862f4c1a5b83dfe325a73ba066155d4b8ba02c0af4d4667dcfe47124f03cad2"
)
FINAL_SOURCE = "expanded-facts-fresh-final-src-v1"
FINAL_MANIFEST_SHA256 = (
    "3c8daec236fba00a8ee661e6a5e9f62519698650d600307348e8a5e009f4075d"
)
FINAL_EVALUATOR_SHA256 = (
    "a7c397c4c8cb6b104e527a3bedeb89147c47f8ad8627d01f2fffbd5e58579cf2"
)
FINAL_SUPERVISOR_SHA256 = (
    "c20d8261ff82d4db58ab64ad5bd108c3070c56dd09929f1d04a05881945e9d66"
)
FINAL_FILES = {
    "evaluate_expanded_facts_fresh_final_v1.py": FINAL_EVALUATOR_SHA256,
    "supervise_expanded_facts_fresh_final_v1.py": FINAL_SUPERVISOR_SHA256,
}
LOCK_ENV = "EXPANDED_FACTS_LOCK_FD"

def sha(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def write_new(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False, default=str)
        stream.write("\n")


def inherited_lock_fd(root: Path) -> int:
    raw = os.environ.get(LOCK_ENV)
    if raw is None or not raw.isdecimal():
        raise RuntimeError("context-extension evaluator requires inherited campaign lock")
    fd = int(raw)
    lock_stat = os.fstat(fd)
    path_stat = (root / "h100-campaign.lock").stat()
    if (lock_stat.st_dev, lock_stat.st_ino) != (path_stat.st_dev, path_stat.st_ino):
        raise RuntimeError("context-extension inherited lock descriptor differs")
    with (root / "h100-campaign.lock").open("a+") as probe:
        try:
            fcntl.flock(probe.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        else:
            fcntl.flock(probe.fileno(), fcntl.LOCK_UN)
            raise RuntimeError("context-extension inherited campaign lock is not held")
    return fd


def load_final_core(root: Path) -> Any:
    source = root / FINAL_SOURCE
    manifest_path = source / "deployment-manifest.json"
    manifest = read(manifest_path)
    if (
        sha(manifest_path) != FINAL_MANIFEST_SHA256
        or manifest.get("version") != FINAL_SOURCE
        or manifest.get("files") != FINAL_FILES
        or set(path.name for path in source.iterdir())
        != set(FINAL_FILES) | {"deployment-manifest.json"}
        or any(sha(source / name) != expected for name, expected in FINAL_FILES.items())
    ):
        raise RuntimeError("frozen fresh-final source differs")
    path = source / "evaluate_expanded_facts_fresh_final_v1.py"
    spec = importlib.util.spec_from_file_location("context_extension_final_core", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot import frozen fresh-final evaluator")
    module = importlib.util.module_from_spec(spec)
    prior = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = prior
    if Path(module.__file__ or "").resolve() != path.resolve():
        raise RuntimeError("fresh-final evaluator import origin differs")
    return module


def metadata_admission(root: Path) -> tuple[Any, Any, dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Bind accepted development and step 512 without opening old final cases."""
    core = load_final_core(root)
    base, config, selection, lineage = core.verify_final_inputs(root)
    if (
        selection.get("step") != 512
        or selection.get("checkpoint_sha256") != SELECTED_CHECKPOINT_SHA256
        or Path(selection.get("checkpoint", "")).name != SELECTED_CHECKPOINT
        or lineage.get("final_data_read_during_admission") is not False
    ):
        raise RuntimeError("context-extension selected checkpoint admission differs")
    return core, base, config, selection, lineage


def verify_prepared(root: Path, stage: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    prepared = root / OUTPUT_NAME / PREPARE
    done_path = prepared / "DONE.json"
    done = read(done_path)
    expected_files = {"smoke-cases.json", "measured-cases.json", "generation-audit.json"}
    files = done.get("files")
    if not isinstance(files, dict) or set(files) != expected_files:
        raise RuntimeError("context-extension preparation file inventory differs")
    actual = {name: sha(prepared / name) for name in expected_files}
    audit = read(prepared / "generation-audit.json")
    if (
        done.get("schema_version") != "scale72-context-extension-preparation/v1"
        or done.get("status") != "complete"
        or done.get("cpu_only") is not True
        or done.get("cuda_initialized") is not False
        or done.get("seed") != 202610067
        or done.get("buckets") != list(LENGTHS)
        or done.get("max_new_tokens") != MAX_NEW_TOKENS
        or done.get("smoke_cases") != SMOKE_CASES
        or done.get("measured_cases") != MEASURED_CASES
        or done.get("smoke_bases") != 1
        or done.get("measured_bases") != 64
        or done.get("files") != actual
        or done.get("smoke_cases_sha256") != actual["smoke-cases.json"]
        or done.get("measured_cases_sha256") != actual["measured-cases.json"]
        or done.get("generation_audit_sha256") != actual["generation-audit.json"]
        or done.get("no_outcome_based_retries") is not True
        or done.get("fresh_generation") is not True
        or done.get("exclusion_nonoverlap") is not True
        or done.get("smoke_measurement_disjoint") is not True
        or done.get("counterfactual_answers_changed") != SMOKE_CASES + MEASURED_CASES
        or done.get("total_budget_policy")
        != "target_prefix_tokens + suffix_tokens + max_new_tokens <= bucket"
        or audit.get("validation_passed") is not True
        or audit.get("files") != {
            "smoke-cases.json": actual["smoke-cases.json"],
            "measured-cases.json": actual["measured-cases.json"],
        }
        or audit.get("no_outcome_based_retries") is not True
        or audit.get("fresh_generation") is not True
        or audit.get("exclusion_nonoverlap") is not True
        or audit.get("smoke_measurement_disjoint") is not True
        or audit.get("counterfactual_answers_changed") != SMOKE_CASES + MEASURED_CASES
    ):
        raise RuntimeError("context-extension preparation contract differs")
    filename = "smoke-cases.json" if stage == "smoke" else "measured-cases.json"
    cases = read(prepared / filename)
    if not isinstance(cases, list):
        raise RuntimeError("context-extension prepared cases are not lists")
    return cases, {
        "prepare_done_sha256": sha(done_path),
        "generation_audit_sha256": actual["generation-audit.json"],
        "prepared_case_sha256": actual[filename],
        "preparation_source_manifest_sha256": done.get("source_manifest_sha256"),
    }


def _encoded(tokenizer: Any, text: str) -> list[int]:
    return list(tokenizer.encode(text, add_special_tokens=False))


def validate_cases(
    cases: list[dict[str, Any]], runtime: Any, *, measured: bool
) -> dict[str, Any]:
    expected = MEASURED_CASES if measured else SMOKE_CASES
    if len(cases) != expected:
        raise RuntimeError("context-extension case count differs")
    ids: set[str] = set()
    groups: dict[str, list[dict[str, Any]]] = {}
    length_counts = {length: 0 for length in LENGTHS}
    actual_prefix_lengths: dict[int, list[int]] = {length: [] for length in LENGTHS}
    unused_budgets: dict[int, list[int]] = {length: [] for length in LENGTHS}
    required = {
        "id", "base_id", "bucket", "prefix", "wrong_prefix", "empty", "suffix",
        "answer", "wrong_answer", "target_prefix_tokens", "source_tokens", "suffix_tokens",
        "max_new_tokens", "total_token_budget", "unused_budget_tokens",
        "next_padding_unit_tokens", "question_index",
    }
    for case in cases:
        if not required <= set(case) or not all(isinstance(case[key], str) for key in (
            "id", "base_id", "prefix", "wrong_prefix", "empty", "suffix",
            "answer", "wrong_answer",
        )) or any(type(case[key]) is not int for key in (
            "bucket", "target_prefix_tokens", "source_tokens", "suffix_tokens",
            "max_new_tokens", "total_token_budget", "unused_budget_tokens",
            "next_padding_unit_tokens", "question_index",
        )):
            raise RuntimeError("context-extension case schema differs")
        case_id, base_id, bucket = case["id"], case["base_id"], case["bucket"]
        if case_id in ids or type(bucket) is not int or bucket not in LENGTHS:
            raise RuntimeError("context-extension case identity or budget differs")
        if not 0 <= case["question_index"] < 8 or (
            case["answer"].casefold().strip().strip(". !\n")
            == case["wrong_answer"].casefold().strip().strip(". !\n")
        ):
            raise RuntimeError("context-extension question/counterfactual policy differs")
        ids.add(case_id)
        source = _encoded(runtime.source_tokenizer, case["prefix"])
        wrong_source = _encoded(runtime.source_tokenizer, case["wrong_prefix"])
        target = _encoded(runtime.target_tokenizer, case["prefix"])
        wrong_target = _encoded(runtime.target_tokenizer, case["wrong_prefix"])
        suffix = _encoded(runtime.target_tokenizer, case["suffix"])
        if (
            len(source) != len(wrong_source)
            or len(target) != len(wrong_target)
            or case["source_tokens"] != len(source)
            or case["target_prefix_tokens"] != len(target)
            or case["suffix_tokens"] != len(suffix)
            or case["max_new_tokens"] != MAX_NEW_TOKENS
            or case["total_token_budget"] != bucket
            or target + suffix != _encoded(
                runtime.target_tokenizer, case["prefix"] + case["suffix"])
            or wrong_target + suffix != _encoded(
                runtime.target_tokenizer, case["wrong_prefix"] + case["suffix"])
        ):
            raise RuntimeError("context-extension token geometry differs")
        used = len(target) + len(suffix) + MAX_NEW_TOKENS
        unused = bucket - used
        if (
            used > bucket
            or case["unused_budget_tokens"] != unused
            or type(case["next_padding_unit_tokens"]) is not int
            or case["next_padding_unit_tokens"] <= 0
            or not 0 <= unused < case["next_padding_unit_tokens"]
            or len(source) > 131072
            or len(wrong_source) > 131072
        ):
            raise RuntimeError("context-extension total target token budget exceeded")
        length_counts[bucket] += 1
        actual_prefix_lengths[bucket].append(len(target))
        unused_budgets[bucket].append(unused)
        groups.setdefault(base_id, []).append(case)
    expected_per_length = 64 if measured else 1
    if length_counts != {length: expected_per_length for length in LENGTHS}:
        raise RuntimeError("context-extension per-budget counts differ")
    if measured:
        if len(groups) != 64 or any(
            len(group) != 3
            or {case["bucket"] for case in group} != set(LENGTHS)
            or len({case["question_index"] for case in group}) != 1
            for group in groups.values()
        ):
            raise RuntimeError("context-extension measured shared-base geometry differs")
        question_counts = {
            index: sum(group[0]["question_index"] == index for group in groups.values())
            for index in range(8)
        }
        if question_counts != {index: 8 for index in range(8)}:
            raise RuntimeError("context-extension measured question balance differs")
    elif len(groups) != 1 or {case["bucket"] for case in cases} != set(LENGTHS):
        raise RuntimeError("context-extension smoke shared-base geometry differs")
    elif any(case["question_index"] != 0 for case in cases):
        raise RuntimeError("context-extension smoke question index differs")
    return {
        "cases": len(cases),
        "unique_bases": len(groups),
        "length_counts": {str(key): value for key, value in length_counts.items()},
        "actual_target_prefix_tokens": {
            str(key): {"min": min(value), "max": max(value)}
            for key, value in actual_prefix_lengths.items()
        },
        "unused_total_budget_tokens": {
            str(key): {"min": min(value), "max": max(value)}
            for key, value in unused_budgets.items()
        },
        "total_budget_includes_max_new_tokens": True,
    }


def verify_context_runtime(runtime: Any) -> dict[str, Any]:
    source_limit = getattr(runtime.source.config, "max_position_embeddings", None)
    target_limit = getattr(runtime.target.config, "max_position_embeddings", None)
    target_rope = getattr(runtime.target.config, "rope_scaling", None)
    source_attention = getattr(runtime.source.config, "_attn_implementation", None)
    target_attention = getattr(runtime.target.config, "_attn_implementation", None)
    if (
        type(source_limit) is not int
        or source_limit < 131072
        or target_limit != 32768
        or target_rope is not None
        or source_attention != "sdpa"
        or target_attention != "sdpa"
    ):
        raise RuntimeError("context-extension frozen model context runtime differs")
    return {
        "source_max_position_embeddings": source_limit,
        "target_max_position_embeddings": target_limit,
        "target_rope_scaling": None,
        "source_attention_implementation": "sdpa",
        "target_attention_implementation": "sdpa",
    }


def verify_optimized_pair(dense_runtime: Any, sparse_runtime: Any) -> dict[str, Any]:
    records = {}
    for name, runtime in (("dense", dense_runtime), ("sparse", sparse_runtime)):
        config = runtime.config
        record = {
            "precision": getattr(config, "precision", None),
            "cache_builder": getattr(config, "cache_builder", None),
            "layer_chunk_size": getattr(config, "layer_chunk_size", None),
            "alignment_mode": getattr(config, "alignment_mode", None),
        }
        if (
            record["precision"] != "bf16_folded"
            or record["cache_builder"] != "batched"
            or record["layer_chunk_size"] != 8
        ):
            raise RuntimeError("context-extension optimized runtime policy differs")
        records[name] = record
    if records["dense"]["alignment_mode"] == records["sparse"]["alignment_mode"]:
        raise RuntimeError("context-extension dense/sparse alignment policy differs")
    return records


def annotate_terminal_trace(
    row: dict[str, Any], logits: Sequence[Any], eos_ids: set[int]
) -> dict[str, Any]:
    forwards = row.get("target_forward_lengths")
    if not isinstance(forwards, list) or len(forwards) != len(logits):
        raise RuntimeError("context-extension hooked target forward trace differs")
    if row.get("arm") == "split_native":
        if len(forwards) < 2 or forwards[0] != row.get("target_prefix_tokens"):
            raise RuntimeError("context-extension split-native prefix hook differs")
        generation_logits = logits[1:]
    else:
        generation_logits = logits
    argmax_ids = [int(item.argmax(-1).item()) for item in generation_logits]
    generated = row.get("generated_ids")
    terminated = row.get("terminated")
    if not isinstance(generated, list) or any(type(token) is not int for token in generated):
        raise RuntimeError("context-extension generated token trace differs")
    if terminated is True:
        if not argmax_ids or argmax_ids[-1] not in eos_ids or argmax_ids[:-1] != generated:
            raise RuntimeError("context-extension terminal EOS trace differs")
        terminal: int | None = argmax_ids[-1]
    elif terminated is False:
        if argmax_ids != generated:
            raise RuntimeError("context-extension unterminated token trace differs")
        terminal = None
    else:
        raise RuntimeError("context-extension termination flag differs")
    row["terminal_token_id"] = terminal
    row["eos_token_ids"] = sorted(eos_ids)
    row["generated_ids_with_terminal"] = generated + ([] if terminal is None else [terminal])
    row["terminal_token_hook_bookkeeping_included_in_timing"] = True
    row["terminal_token_argmax_outside_timing"] = True
    return row


@contextmanager
def capture_terminal_tokens(sparse_module: Any) -> Iterator[None]:
    original = sparse_module.evaluate_one
    unwrapped = inspect.unwrap(original)
    eos_helper = unwrapped.__globals__.get("_eos_ids")
    if not callable(eos_helper):
        raise RuntimeError("frozen evaluator EOS helper is unavailable")

    def evaluate(runtime: Any, *args: Any, **kwargs: Any) -> dict[str, Any]:
        logits: list[Any] = []

        def hook(_module: Any, _inputs: Any, output: Any) -> None:
            logits.append(output.logits[:, -1].detach())

        handle = runtime.target.register_forward_hook(hook)
        try:
            row = original(runtime, *args, **kwargs)
        finally:
            handle.remove()
        eos_values: Any = eos_helper(runtime.target)
        return annotate_terminal_trace(row, logits, set(eos_values))

    sparse_module.evaluate_one = evaluate
    try:
        yield
    finally:
        sparse_module.evaluate_one = original


def protocol_gates(summary: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, bool]:
    gates = summary.get("gates", {})
    expected_rows = len({row.get("case") for row in rows}) * ROWS_PER_CASE
    indexed = {
        (row.get("case"), row.get("repeat"), row.get("arm")): row
        for row in rows
    }
    case_ids = {row.get("case") for row in rows if isinstance(row.get("case"), str)}

    def output(row: dict[str, Any] | None) -> tuple[Any, Any, Any] | None:
        if row is None:
            return None
        return row.get("generated_ids"), row.get("terminated"), row.get("terminal_token_id")

    dense_sparse = [
        output(indexed.get((case_id, repeat, "dense")))
        == output(indexed.get((case_id, repeat, "sparse")))
        and output(indexed.get((case_id, repeat, "dense"))) is not None
        for case_id in case_ids for repeat in range(3)
    ]
    native_split = [
        output(indexed.get((case_id, 0, "native")))
        == output(indexed.get((case_id, 0, "split_native")))
        and output(indexed.get((case_id, 0, "native"))) is not None
        for case_id in case_ids
    ]
    return {
        "row_count_exact": len(rows) == expected_rows,
        "row_product_unique": len(indexed) == len(rows),
        "all_logits_finite": bool(rows) and all(row.get("finite_logits") is True for row in rows),
        "dense_sparse_generated_token_eos_exact": (
            gates.get("dense_sparse_generated_token_eos_exact") is True
            and bool(dense_sparse)
            and all(dense_sparse)
        ),
        "native_split_native_output_exact": bool(native_split) and all(native_split),
        "all_timing_logits_finite": gates.get("all_timing_logits_finite") is True,
        "all_terminal_tokens_captured": bool(rows) and all(
            (row.get("terminated") is False and row.get("terminal_token_id") is None)
            or (
                row.get("terminated") is True
                and row.get("terminal_token_id") in row.get("eos_token_ids", [])
            )
            for row in rows
        ),
        "token_budget_geometry_present": bool(rows) and all(
            type(row.get("target_prefix_tokens")) is int
            and type(row.get("suffix_tokens")) is int
            for row in rows
        ),
    }


def required_protocol_gates(stage: str, gates: dict[str, bool]) -> dict[str, bool]:
    descriptive_measured = {
        "dense_sparse_generated_token_eos_exact",
        "native_split_native_output_exact",
    }
    required = {
        name: passed for name, passed in gates.items()
        if stage == "smoke" or name not in descriptive_measured
    }
    if set(required) != set(gates) - (
        set() if stage == "smoke" else descriptive_measured
    ):
        raise RuntimeError("context-extension required protocol gate inventory differs")
    return required


def evaluate_stage(
    sparse_module: Any,
    dense: Any,
    sparse: Any,
    cases: list[dict[str, Any]],
    directory: Path,
    stage: str,
) -> tuple[dict[str, Any], dict[str, bool]]:
    rows_path = directory / "rows.jsonl"
    with capture_terminal_tokens(sparse_module):
        summary = sparse_module.run_paired_rows(
            dense,
            sparse,
            cases,
            rows_path,
            stage=stage,
            checkpoint_sha256=SELECTED_CHECKPOINT_SHA256,
            repeats=3,
            include_controls=True,
        )
    write_new(directory / "summary.json", summary)
    raw = jsonl(rows_path)
    gates = protocol_gates(summary, raw)
    write_new(directory / "protocol-gates.json", gates)
    return summary, gates


def peak_memory(torch: Any) -> dict[str, dict[str, int]]:
    for index in range(4):
        torch.cuda.synchronize(index)
    return {
        str(index): {
            "max_memory_allocated_bytes": int(torch.cuda.max_memory_allocated(index)),
            "max_memory_reserved_bytes": int(torch.cuda.max_memory_reserved(index)),
        }
        for index in range(4)
    }


def run(root: Path, output: Path, stage: str) -> int:
    if output != root / OUTPUT_NAME or not output.is_dir():
        raise RuntimeError("context-extension output/prepare directory must already be reserved")
    directory = output / ("smoke" if stage == "smoke" else "measured")
    if directory.exists():
        raise FileExistsError("context-extension GPU stage already exists")
    if stage == "measured":
        smoke_done = read(output / "smoke/DONE.json")
        if (
            smoke_done.get("status") != "complete"
            or smoke_done.get("stage") != "context_extension_smoke"
            or smoke_done.get("protocol_passed") is not True
        ):
            raise RuntimeError("context-extension measured stage requires successful smoke protocol")
    inherited_lock_fd(root)
    core, base, config, selection, lineage = metadata_admission(root)
    cases, preparation = verify_prepared(root, stage)
    directory.mkdir()
    scale72, _, sparse_module = base.production(root)
    import torch

    numerical = base._configure(torch, int(config["seed"]))
    state = base._load_checkpoint(torch, Path(selection["checkpoint"]), 512, config)
    args = base._args(config, root / base.PARENT)
    runtime = scale72._load_runtime(args, state)
    placement = scale72._runtime_placement(runtime)
    runtime_binding = core.verify_runtime_binding(
        runtime,
        placement,
        numerical,
        read(root / core.BASE_OUTPUT_NAME / "provenance.json"),
    )
    context_runtime = verify_context_runtime(runtime)
    geometry = validate_cases(cases, runtime, measured=stage == "measured")
    scale72._run_unrecorded_8k_warmup(runtime, args, directory / "warmup-8k.json")
    dense, sparse, dense_runtime, sparse_runtime = scale72._optimized_pair(runtime, args)
    optimized_policy = verify_optimized_pair(dense_runtime, sparse_runtime)
    for index in range(4):
        torch.cuda.reset_peak_memory_stats(index)
    try:
        _summary, gates = evaluate_stage(
            sparse_module,
            dense,
            sparse,
            cases,
            directory,
            "context_extension_smoke" if stage == "smoke" else "context_extension_measured",
        )
        memory = peak_memory(torch)
        hard_gates = required_protocol_gates(stage, gates)
        if not all(hard_gates.values()):
            raise RuntimeError(f"context-extension {stage} protocol failed")
    finally:
        dense_runtime.close()
        sparse_runtime.close()
    rechecked = core.recheck_pinned_admission(root, lineage["pinned_admission_sha256"])
    write_new(directory / "provenance.json", {
        "schema_version": "scale72-context-extension-provenance/v1",
        "stage": stage,
        "candidate": config.get("candidate"),
        "selected_step": 512,
        "selected_checkpoint_sha256": SELECTED_CHECKPOINT_SHA256,
        "preparation": preparation,
        "case_geometry": geometry,
        **runtime_binding,
        "context_runtime": context_runtime,
        "optimized_runtime_policy": optimized_policy,
        "peak_memory_outside_timing": memory,
        "pinned_admission_sha256": rechecked,
        "fresh_source_prefill": True,
        "cold_metadata": True,
        "native_receiver_h100s": 3,
        "transfer_total_h100s": 4,
        "latency_endpoint": "first-logit",
        "trained_max_context_budget": 8192,
        "evaluated_total_context_budgets": list(LENGTHS),
        "context_extension_is_extrapolation": True,
        "no_training_tuning_or_retry": True,
        "old_final_cases_read": False,
    })
    write_new(directory / "DONE.json", {
        "schema_version": "scale72-context-extension-stage/v1",
        "status": "complete",
        "stage": "context_extension_smoke" if stage == "smoke"
        else "context_extension_measured",
        "protocol_passed": True,
        "protocol_gates": gates,
        "required_protocol_gates": hard_gates,
        "quality_is_descriptive_only": True,
        "dense_sparse_generated_token_eos_exact": gates[
            "dense_sparse_generated_token_eos_exact"
        ],
        "cases": len(cases),
        "raw_rows": len(cases) * ROWS_PER_CASE,
        "checkpoint_sha256": SELECTED_CHECKPOINT_SHA256,
        "peak_memory_outside_timing": memory,
        "artifact_sha256": {
            "rows": sha(directory / "rows.jsonl"),
            "summary": sha(directory / "summary.json"),
            "protocol_gates": sha(directory / "protocol-gates.json"),
            "provenance": sha(directory / "provenance.json"),
            "warmup": sha(directory / "warmup-8k.json"),
        },
    })
    del runtime, state
    gc.collect()
    torch.cuda.empty_cache()
    return 0


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--root", required=True, type=Path)
    value.add_argument("--output", required=True, type=Path)
    value.add_argument("--stage", required=True, choices=("smoke", "measured"))
    return value


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    root, output = args.root.resolve(), args.output.resolve()
    if root != ROOT or output != root / OUTPUT_NAME:
        raise ValueError("unexpected context-extension root or output")
    return run(root, output, args.stage)


if __name__ == "__main__":
    raise SystemExit(main())
