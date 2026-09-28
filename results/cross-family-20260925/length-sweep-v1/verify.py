#!/usr/bin/env python3
"""Independently verify the frozen TinyLlama→Qwen length-sweep evidence."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import statistics
from types import ModuleType
from typing import Any


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DEFAULT_RUN = ROOT / "results/cross-family-20260925/mps-length-sweep-v1"
DEFAULT_DESTINATION = HERE / "verification.json"
RUN_SOURCE = HERE / "run.py"
PROTOCOL_SOURCE = HERE / "protocol.json"
EXPECTED_RUN_SHA256 = "21bc76dd7299fb21d759c3f902c0adeb9459ff192bc971adf5b1b261d7c5a89b"
EXPECTED_PROTOCOL_SHA256 = (
    "989aa5cc7f45990b31fb851e477b690eab3904d9bfa43560f02901075391cf4f"
)
EXPECTED_LAUNCHER_SHA256 = (
    "3b34f1b1054e3d45287ed01077205332633a31ba5a3fd70580660b2410df7f40"
)
ARMS = ("native", "mapped", "no_context", "targetzero", "sourcezero", "wrongsource")
CACHE_ARMS = {"mapped", "targetzero", "sourcezero", "wrongsource"}


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def read_rows(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if not all(isinstance(row, dict) for row in rows):
        raise TypeError(f"{path} contains a non-object row")
    return rows


def load_frozen_runner() -> ModuleType:
    if file_sha(RUN_SOURCE) != EXPECTED_RUN_SHA256:
        raise ValueError("length-sweep runner changed after review")
    spec = importlib.util.spec_from_file_location(
        "verified_length_sweep_run", RUN_SOURCE
    )
    if spec is None or spec.loader is None:
        raise ImportError("cannot load frozen length-sweep runner")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def normalize_answer(value: str) -> str:
    return value.lower().strip(". !\n")


def expected_stage_presence(arm: str) -> dict[str, bool]:
    names = {
        "tokenize_alignment_ms": True,
        "source_prefill_ms": arm in CACHE_ARMS,
        "inverse_rope_pool_ms": arm in CACHE_ARMS,
        "mapping_target_cache_ms": arm in CACHE_ARMS,
        "native_full_first_forward_ms": arm == "native",
        "recipient_first_forward_ms": arm != "native",
    }
    return names


def verify_row(
    row: dict[str, Any],
    case: dict[str, Any],
    arm: str,
    empty_tokens: int,
) -> None:
    if row["case_id"] != case["id"] or row["pair_id"] != case["pair_id"]:
        raise AssertionError("row case identity differs from frozen schedule")
    if row["bucket_target_tokens"] != case["bucket_target_tokens"] or row["arm"] != arm:
        raise AssertionError("row bucket or arm differs from frozen schedule")
    if row["arm_order"] != case["arm_order"]:
        raise AssertionError("row arm order differs from frozen protocol")
    if row["finite_first_logits"] is not True or row["autograd_enabled"] is not False:
        raise AssertionError("row lacks finite inference-only first logits")

    audit = case["token_audit"]
    prefix = audit["target_prefix_tokens"]
    suffix = audit["target_suffix_tokens"]
    first_input = (
        prefix + suffix
        if arm == "native"
        else empty_tokens
        if arm == "no_context"
        else suffix
    )
    trace = row["target_forward_lengths"]
    if not isinstance(trace, list) or not trace or trace[0] != first_input:
        raise AssertionError(
            "first receiver forward length differs from frozen arm contract"
        )
    if row["target_input_tokens"] != first_input:
        raise AssertionError("recorded target input length differs from receiver trace")
    if any(length != 1 for length in trace[1:]):
        raise AssertionError("decode forwards must contain one token each")
    generated = row["generated_tokens"]
    if not isinstance(generated, list) or len(generated) > 8:
        raise AssertionError("generated token record is malformed")
    if row["terminated_with_eos"]:
        if len(trace) != len(generated) + 1:
            raise AssertionError("EOS-terminated decode trace has the wrong extent")
    elif len(generated) != 8 or len(trace) != 8:
        raise AssertionError("nonterminated decode must exhaust eight tokens")

    has_cache = arm in CACHE_ARMS
    if row["cache_seq_length_before_first_forward"] != (prefix if has_cache else None):
        raise AssertionError("receiver cache length differs from arm contract")
    if row["target_prefix_forwarded"] is not (arm == "native"):
        raise AssertionError("native-prefix forwarding flag differs from arm contract")
    if arm in CACHE_ARMS and trace[0] != suffix:
        raise AssertionError("translated receiver replayed target prefix")
    if row["target_prefix_tokens"] != prefix:
        raise AssertionError("recorded target prefix differs from frozen token audit")
    if arm in CACHE_ARMS:
        if row["source_tokens"] != audit["source_prefix_tokens"]:
            raise AssertionError("sender prefix length differs from frozen token audit")
    elif row["source_tokens"] != 0:
        raise AssertionError("non-sender arm records source work")

    terminated = row["terminated_with_eos"]
    answer = normalize_answer(row["answer"])
    original = terminated and answer == case["answer"]
    counterfactual = terminated and answer == case["wrong_answer"]
    if (
        row["correct_original"] is not original
        or row["correct_counterfactual"] is not counterfactual
    ):
        raise AssertionError("row correctness fields do not match answer and EOS")
    expected_gold = case["wrong_answer"] if arm == "wrongsource" else case["answer"]
    expected_correct = counterfactual if arm == "wrongsource" else original
    if row["gold"] != expected_gold or row["original_gold"] != case["answer"]:
        raise AssertionError("row gold labels differ from frozen case")
    if row["correct"] is not expected_correct:
        raise AssertionError("primary arm correctness was not recomputed exactly")

    stages = row["stage_ms"]
    presence = expected_stage_presence(arm)
    if set(stages) != set(presence):
        raise AssertionError("stage names differ from frozen instrumentation")
    for name, required in presence.items():
        value = stages[name]
        if required:
            if (
                not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
            ):
                raise AssertionError(
                    f"required stage is not finite and positive: {name}"
                )
        elif value is not None:
            raise AssertionError(f"inapplicable stage has a duration: {name}")
    stage_sum = sum(value for value in stages.values() if value is not None)
    if not math.isclose(row["instrumented_stage_sum_ms"], stage_sum, abs_tol=1e-9):
        raise AssertionError(
            "instrumented stage sum was not recomputed from row stages"
        )
    wall = row["pipeline_to_first_token_ms"]
    if not isinstance(wall, (int, float)) or not math.isfinite(wall) or wall <= 0:
        raise AssertionError(
            "pipeline first-token wall time is not finite and positive"
        )
    if wall + 1e-6 < stage_sum:
        raise AssertionError(
            "outer pipeline time is smaller than contained synchronized stages"
        )
    if row["pipeline_latency_comparable"] is not (arm in {"native", "mapped"}):
        raise AssertionError("pipeline comparability flag differs from protocol")
    decode = row["decode_after_first_forward_ms"]
    if not isinstance(decode, (int, float)) or not math.isfinite(decode) or decode <= 0:
        raise AssertionError("decode time is not finite and positive")


def recompute_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    buckets: dict[str, Any] = {}
    paired: dict[str, Any] = {}
    for bucket in (90, 256, 512, 1024):
        buckets[str(bucket)] = {}
        bucket_rows = [row for row in rows if row["bucket_target_tokens"] == bucket]
        for arm in ARMS:
            subset = [row for row in bucket_rows if row["arm"] == arm]
            stage_names = subset[0]["stage_ms"]
            buckets[str(bucket)][arm] = {
                "count": len(subset),
                "correct": sum(row["correct"] for row in subset),
                "accuracy": statistics.mean(row["correct"] for row in subset),
                "eos_termination_rate": statistics.mean(
                    row["terminated_with_eos"] for row in subset
                ),
                "median_stage_ms": {
                    name: statistics.median(values) if values else None
                    for name in stage_names
                    for values in [
                        [
                            row["stage_ms"][name]
                            for row in subset
                            if row["stage_ms"][name] is not None
                        ]
                    ]
                },
                "median_pipeline_to_first_token_ms": statistics.median(
                    row["pipeline_to_first_token_ms"] for row in subset
                ),
                "pipeline_latency_comparable": arm in {"native", "mapped"},
            }
        by_case = {
            case_id: {
                row["arm"]: row for row in bucket_rows if row["case_id"] == case_id
            }
            for case_id in {row["case_id"] for row in bucket_rows}
        }
        deltas = [
            arm_rows["mapped"]["pipeline_to_first_token_ms"]
            - arm_rows["native"]["pipeline_to_first_token_ms"]
            for arm_rows in by_case.values()
        ]
        ratios = [
            arm_rows["mapped"]["pipeline_to_first_token_ms"]
            / arm_rows["native"]["pipeline_to_first_token_ms"]
            for arm_rows in by_case.values()
        ]
        paired[str(bucket)] = {
            "count": len(deltas),
            "median_mapped_minus_native_ms": statistics.median(deltas),
            "median_mapped_over_native_ratio": statistics.median(ratios),
            "computed_from_per_case_synchronized_pipeline_values": True,
        }
    return {
        "schema": "cross-family-length-sweep-summary/v1",
        "quality_certified": False,
        "scope": "benign filler length generalization for the frozen v8 translator",
        "historic_ttft_comparable": False,
        "buckets": buckets,
        "paired_mapped_vs_native": paired,
    }


def verify(run_directory: Path) -> dict[str, Any]:
    if file_sha(PROTOCOL_SOURCE) != EXPECTED_PROTOCOL_SHA256:
        raise ValueError("length-sweep protocol changed after review")
    runner = load_frozen_runner()
    protocol = read_json(PROTOCOL_SOURCE)
    runner.validate_protocol(protocol)

    required = {
        "config.json",
        "execution-run.py",
        "frozen-protocol.json",
        "token-audit.json",
        "warmup-status.json",
        "length-sweep-rows.jsonl",
        "summary.json",
        "DONE.json",
    }
    missing = sorted(name for name in required if not (run_directory / name).is_file())
    if missing or (run_directory / "FAILED.json").exists():
        raise FileNotFoundError(f"run is incomplete or failed; missing={missing}")

    config = read_json(run_directory / "config.json")
    if config != {
        "schema": "cross-family-length-sweep-run/v1",
        "quality_certified": False,
        "training_performed": False,
        "protocol_sha256": EXPECTED_PROTOCOL_SHA256,
        "checkpoint_sha256": protocol["checkpoint"]["sha256"],
        "run_source_sha256": EXPECTED_RUN_SHA256,
        "device": "mps",
        "model_load_seconds_excluded_from_latency": config.get(
            "model_load_seconds_excluded_from_latency"
        ),
        "network_time_excluded": True,
        "disk_load_time_excluded": True,
    }:
        raise AssertionError("run config differs from frozen execution contract")
    load_seconds = config["model_load_seconds_excluded_from_latency"]
    if (
        not isinstance(load_seconds, (int, float))
        or not math.isfinite(load_seconds)
        or load_seconds <= 0
    ):
        raise AssertionError("model load duration is invalid")
    if file_sha(run_directory / "execution-run.py") != EXPECTED_RUN_SHA256:
        raise AssertionError("copied execution source differs from reviewed runner")
    if file_sha(run_directory / "frozen-protocol.json") != EXPECTED_PROTOCOL_SHA256:
        raise AssertionError("copied protocol differs from frozen protocol")

    source_tokenizer, target_tokenizer = runner.load_tokenizers(protocol)
    expected_audit = runner.audit_protocol_cases(
        protocol, source_tokenizer, target_tokenizer
    )
    if read_json(run_directory / "token-audit.json") != expected_audit:
        raise AssertionError("saved token audit differs from fresh tokenizer audit")
    empty_lengths = {
        case["id"]: len(
            target_tokenizer.encode(case["empty"], add_special_tokens=False)
        )
        for case in protocol["cases"]
    }

    rows = read_rows(run_directory / "length-sweep-rows.jsonl")
    if len(rows) != 384:
        raise AssertionError("length sweep must contain exactly 384 rows")
    expected_order = [
        (case, arm) for case in protocol["cases"] for arm in case["arm_order"]
    ]
    seen: set[tuple[str, str]] = set()
    for row, (case, arm) in zip(rows, expected_order, strict=True):
        case_id, row_arm = row.get("case_id"), row.get("arm")
        if not isinstance(case_id, str) or not isinstance(row_arm, str):
            raise TypeError("row case_id and arm must be strings")
        key = (case_id, row_arm)
        if key in seen:
            raise AssertionError("duplicate case/arm row")
        seen.add(key)
        verify_row(row, case, arm, empty_lengths[case["id"]])
    if len(seen) != 384:
        raise AssertionError("case/arm coverage is incomplete")

    summary = recompute_summary(rows)
    if read_json(run_directory / "summary.json") != summary:
        raise AssertionError("saved summary differs from independent row recomputation")
    warmup = read_json(run_directory / "warmup-status.json")
    if warmup != {
        "schema": "cross-family-length-sweep-warmup/v1",
        "excluded_from_rows_and_metrics": True,
        "cases": [case["id"] for case in protocol["warmups"]],
    }:
        raise AssertionError("warmup exclusion record differs from frozen protocol")
    done = read_json(run_directory / "DONE.json")
    if (
        done.get("quality_certified") is not False
        or done.get("training_performed") is not False
        or done.get("rows") != 384
        or not isinstance(done.get("finished_unix"), (int, float))
    ):
        raise AssertionError("DONE record differs from descriptive-only contract")

    parent = run_directory.parent
    launch_path = parent / "length-sweep-v1-launch.json"
    exit_path = parent / "length-sweep-v1-exit.json"
    log_path = parent / "mps-length-sweep-v1.log"
    launcher_path = HERE / "launch.py"
    launch = read_json(launch_path)
    exit_record = read_json(exit_path)
    if (
        launch.get("schema") != "cross-family-length-sweep-launch/v1"
        or Path(launch.get("output", "")).resolve() != run_directory
        or Path(launch.get("log", "")).resolve() != log_path.resolve()
        or launch.get("mps_memory_fraction") != 0.75
        or launch.get("quality_certified") is not False
        or launch.get("launcher_sha256") != EXPECTED_LAUNCHER_SHA256
        or file_sha(launcher_path) != EXPECTED_LAUNCHER_SHA256
    ):
        raise AssertionError(
            "launch record or launcher source differs from frozen contract"
        )
    expected_frozen = {
        "run.py": EXPECTED_RUN_SHA256,
        "protocol.json": EXPECTED_PROTOCOL_SHA256,
        "test_run.py": "4af9fcacb0d93751468ab3bc21c6f6b61a08baef27004b084d27ff745c538b5a",
        "design-review.md": "c3a70b0185423250e41af6a61b1d251c69f0bc6f01a4f5c7f1e362f4e4d5285f",
    }
    if launch.get("frozen_file_sha256") != expected_frozen:
        raise AssertionError("launcher did not bind the reviewed frozen inputs")
    for name, expected_hash in expected_frozen.items():
        if file_sha(HERE / name) != expected_hash:
            raise AssertionError(f"launch-bound source changed: {name}")
    pid = launch.get("pid")
    assertion_pid = launch.get("power_assertion_pid")
    if (
        not isinstance(pid, int)
        or not isinstance(assertion_pid, int)
        or exit_record.get("pid") != pid
        or exit_record.get("exit_code") != 0
        or exit_record.get("quality_certified") is not False
        or exit_record.get("finished_unix", 0) < launch.get("started_unix", math.inf)
        or done["finished_unix"] > exit_record["finished_unix"]
    ):
        raise AssertionError(
            "exit record does not prove a successful bound child process"
        )
    for process_id in (pid, assertion_pid):
        try:
            os.kill(process_id, 0)
        except ProcessLookupError:
            continue
        raise RuntimeError(f"bound launch process still exists: {process_id}")
    log_text = log_path.read_text(errors="replace")
    if '"event": "checkpoint_loaded"' not in log_text or '"step": 512' not in log_text:
        raise AssertionError("run log lacks the frozen step-512 checkpoint event")
    if "Traceback (most recent call last)" in log_text:
        raise AssertionError("run log contains a traceback despite exit zero")

    sourcezero = [row for row in rows if row["arm"] == "sourcezero"]
    wrongsource = [row for row in rows if row["arm"] == "wrongsource"]
    evidence_files = sorted(required)
    return {
        "schema": "cross-family-length-sweep-verification/v1",
        "verification_passed": True,
        "quality_certified": False,
        "checkpoint_promotion_allowed": False,
        "scope": "descriptive paired eight-record benign-length stress only",
        "run_directory": str(run_directory),
        "rows_verified": len(rows),
        "cases_verified": len(protocol["cases"]),
        "arms_per_case": len(ARMS),
        "unique_case_arm_rows": len(seen),
        "native_fused_first_forwards_verified": 64,
        "mapped_suffix_only_first_forwards_verified": 64,
        "all_cache_arm_suffix_only_first_forwards_verified": 64 * len(CACHE_ARMS),
        "sourcezero": {
            "rows": len(sourcezero),
            "correct": sum(row["correct"] for row in sourcezero),
            "accuracy": statistics.mean(row["correct"] for row in sourcezero),
        },
        "wrongsource": {
            "rows": len(wrongsource),
            "counterfactual_correct": sum(
                row["correct_counterfactual"] for row in wrongsource
            ),
            "counterfactual_accuracy": statistics.mean(
                row["correct_counterfactual"] for row in wrongsource
            ),
            "original_correct": sum(row["correct_original"] for row in wrongsource),
            "original_accuracy": statistics.mean(
                row["correct_original"] for row in wrongsource
            ),
        },
        "recomputed_summary": summary,
        "provenance": {
            "run_source_sha256": EXPECTED_RUN_SHA256,
            "protocol_sha256": EXPECTED_PROTOCOL_SHA256,
            "checkpoint_sha256": protocol["checkpoint"]["sha256"],
            "launcher_sha256": EXPECTED_LAUNCHER_SHA256,
            "launch_pid": pid,
            "power_assertion_pid": assertion_pid,
            "exit_code": 0,
            "processes_verified_exited": True,
        },
        "file_sha256": {
            name: file_sha(run_directory / name) for name in evidence_files
        },
        "launch_evidence_sha256": {
            "length-sweep-v1-launch.json": file_sha(launch_path),
            "length-sweep-v1-exit.json": file_sha(exit_path),
            "mps-length-sweep-v1.log": file_sha(log_path),
            "length-sweep-v1/launch.py": file_sha(launcher_path),
        },
        "interpretation_limit": (
            "Passing verifies evidence integrity and the frozen descriptive measurement only; "
            "it does not certify quality, promote a checkpoint, or generalize beyond this pair and task."
        ),
    }


def self_test() -> None:
    stages = expected_stage_presence("mapped")
    assert stages == {
        "tokenize_alignment_ms": True,
        "source_prefill_ms": True,
        "inverse_rope_pool_ms": True,
        "mapping_target_cache_ms": True,
        "native_full_first_forward_ms": False,
        "recipient_first_forward_ms": True,
    }
    assert normalize_answer(" Red!\n") == "red"
    assert canonical_sha({"b": 2, "a": 1}) == canonical_sha({"a": 1, "b": 2})
    print(
        json.dumps(
            {"self_test": "passed", "gpu_used": False, "model_weights_loaded": False}
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--destination", type=Path, default=DEFAULT_DESTINATION)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    result = verify(args.run.resolve())
    with args.destination.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
