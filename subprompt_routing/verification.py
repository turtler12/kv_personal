"""Checker-only ablation for candidate verdicts versus independent source answers.

This harness measures source-native verification behavior.  It is explicitly not
evidence about whole-routing latency, KV-transfer speed, or free-generation QA.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .data import case_hash, make_cases
from .workflow import append_tokens, canonical_prefix, suffix, task_prompt

CHECKLIST = "Check factual support, computations, and the requested answer format."
LABELS = [f" {chr(65 + index)}" for index in range(8)]


def run_ablation(
    backend: Any,
    cases: list[dict[str, Any]],
    *,
    seed: int,
    on_row: Callable[[dict[str, Any]], None] | None = None,
    on_case: Callable[[str, int, int], None] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run both checker methods over balanced correct/incorrect candidates."""

    rng = random.Random(seed)
    backend.reset_metrics()
    rows: list[dict[str, Any]] = []
    reference_calls: list[dict[str, Any]] = []
    conditioned_calls: list[dict[str, Any]] = []
    shared_prefill_flops = 0
    shared_prefill_ms = 0.0
    call_sequence = 0

    for case_index, case in enumerate(cases):
        prefix_text = canonical_prefix(case["context"])
        prefix_ids = backend.tokenizer.encode(prefix_text, add_special_tokens=False)
        before = _numeric_metrics(backend.metrics())
        prefill_started = time.perf_counter()
        prefix = backend.prefill(prefix_ids)
        prefill_ended = time.perf_counter()
        after = _numeric_metrics(backend.metrics())
        shared_prefill_ms += (prefill_ended - prefill_started) * 1000
        shared_prefill_flops += int(after.get("model_forward_flops", 0) - before.get("model_forward_flops", 0))
        frozen_signature = _prefix_signature(prefix)

        for task_index, task in enumerate(case["tasks"]):
            options = task.get("choices")
            if not isinstance(options, list) or len(options) != 8 or len(set(options)) != 8:
                raise ValueError("verification requires exactly eight unique choices per task")
            gold = task["scorer"]["expected"]
            if gold not in options:
                raise ValueError("gold answer must occur exactly once in choices")
            labels = LABELS[:len(options)]
            prompt = task_prompt(task["question"], options)
            reference_tokens = _choice_suffix(backend.tokenizer, prefix_text, prompt, prefix.length)
            call_sequence += 1
            reference_result, reference_call = _model_choice(
                backend, prefix, reference_tokens, labels,
                call_id=f"reference-{call_sequence:06d}",
            )
            reference_calls.append(reference_call)
            selected_label = reference_result["text"].strip()
            if selected_label not in {label.strip() for label in labels}:
                raise ValueError("source returned a label outside the offered choices")
            reference_value = options[ord(selected_label) - 65]

            gold_index = options.index(gold)
            # Cycle through every non-gold offset instead of repeatedly testing
            # one convenient distractor.  Seeded order controls candidate order.
            wrong_offset = 1 + ((case_index * len(case["tasks"]) + task_index) % 7)
            wrong_value = options[(gold_index + wrong_offset) % len(options)]
            candidates = [("correct", gold), ("incorrect", wrong_value)]
            rng.shuffle(candidates)
            for candidate_order, (candidate_kind, candidate) in enumerate(candidates):
                checker_prompt = _binary_checker_prompt(task["question"], options, candidate)
                checker_tokens = _choice_suffix(
                    backend.tokenizer, prefix_text, checker_prompt, prefix.length
                )
                call_sequence += 1
                verdict, conditioned_call = _model_choice(
                    backend, prefix, checker_tokens, [" A", " B"],
                    call_id=f"conditioned-{call_sequence:06d}",
                )
                conditioned_calls.append(conditioned_call)
                candidate_correct = candidate_kind == "correct"
                conditioned_accept = verdict["text"].strip() == "A"
                reference_accept = reference_value == candidate
                row = {
                    "case_id": case["id"],
                    "category": case["category"],
                    "task_index": task_index,
                    "candidate_order": candidate_order,
                    "candidate_kind": candidate_kind,
                    "candidate_value": candidate,
                    "candidate_correct": candidate_correct,
                    "wrong_offset": None if candidate_correct else wrong_offset,
                    "conditioned": {
                        "accepted": conditioned_accept,
                        "selected_label": verdict["text"].strip(),
                        "call": conditioned_call,
                    },
                    "independent_reference": {
                        "accepted": reference_accept,
                        "selected_label": selected_label,
                        "selected_value": reference_value,
                        "correct": reference_value == gold,
                        "call_id": reference_call["call_id"],
                        "call": reference_call,
                        "reused_for_task_candidates": True,
                    },
                }
                rows.append(row)
                if on_row is not None:
                    on_row(row)
        if _prefix_signature(prefix) != frozen_signature:
            raise RuntimeError("source checker mutated the retained prefix snapshot")
        if on_case is not None:
            on_case(case["id"], case_index + 1, len(cases))

    stats = {
        "shared_prefill": {
            "calls": len(cases),
            "latency_ms": shared_prefill_ms,
            "model_forward_flops": shared_prefill_flops,
        },
        "reference_calls": reference_calls,
        "conditioned_calls": conditioned_calls,
    }
    return rows, stats


def build_report(cases: list[dict[str, Any]], rows: list[dict[str, Any]], stats: dict[str, Any]) -> dict[str, Any]:
    candidate_count = len(rows)
    question_count = sum(len(case["tasks"]) for case in cases)
    expected = {
        (case["id"], task_index, candidate_kind)
        for case in cases
        for task_index, _task in enumerate(case["tasks"])
        for candidate_kind in ("correct", "incorrect")
    }
    observed = [
        (row["case_id"], row["task_index"], row["candidate_kind"])
        for row in rows
    ]
    if len(observed) != len(set(observed)) or set(observed) != expected:
        raise ValueError("rows do not contain the exact case/task/candidate Cartesian set")

    def errors(method: str) -> tuple[int, int]:
        false_accepts = sum(
            not row["candidate_correct"] and row[method]["accepted"] for row in rows
        )
        false_rejects = sum(
            row["candidate_correct"] and not row[method]["accepted"] for row in rows
        )
        return false_accepts, false_rejects

    conditioned_fa, conditioned_fr = errors("conditioned")
    reference_fa, reference_fr = errors("independent_reference")
    unique_references = {
        row["independent_reference"]["call_id"]: row["independent_reference"]
        for row in rows
    }
    reference_correct = sum(item["correct"] for item in unique_references.values())

    def work(calls: list[dict[str, Any]], *, unit_count: int) -> dict[str, Any]:
        latency = sum(call["latency_ms"] for call in calls)
        flops = sum(call["model_forward_flops"] for call in calls)
        return {
            "model_calls": len(calls),
            "total_latency_ms": latency,
            "actual_latency_ms_per_routing_unit": latency / unit_count,
            "model_forward_flops": flops,
            "actual_flops_per_routing_unit": flops / unit_count,
            "latency_status": "noncomparative_telemetry",
        }

    def category_summary(category: str) -> dict[str, Any]:
        selected = [row for row in rows if row["category"] == category]
        references = {
            row["independent_reference"]["call_id"]: row["independent_reference"]
            for row in selected
        }
        correct = [row for row in selected if row["candidate_correct"]]
        incorrect = [row for row in selected if not row["candidate_correct"]]
        return {
            "question_count": len(references),
            "conditioned_false_accepts": sum(row["conditioned"]["accepted"] for row in incorrect),
            "conditioned_false_rejects": sum(not row["conditioned"]["accepted"] for row in correct),
            "independent_false_accepts": sum(row["independent_reference"]["accepted"] for row in incorrect),
            "independent_false_rejects": sum(not row["independent_reference"]["accepted"] for row in correct),
            "reference_accuracy": (
                sum(item["correct"] for item in references.values()) / len(references)
                if references else None
            ),
        }

    incorrect_count = sum(not row["candidate_correct"] for row in rows)
    correct_count = candidate_count - incorrect_count

    return {
        "schema": "subprompt-routing-checker-ablation/v1",
        "scope": "Checker-only source-native ablation; NOT whole-routing speed evidence or free-generation QA evidence.",
        "status": "complete_calibration_sample",
        "qualification": "No routing or verifier qualification decision is made by this ablation.",
        "latency_interpretation": "Noncomparative telemetry only: there is no warmup and method order is fixed. Full-routing pilots own latency comparisons.",
        "statistical_note": "One-sided extreme binomial bounds assume independent question trials. Two questions share each document, so document-level dependence is not modeled; no production qualification is implied.",
        "document_count": len(cases),
        "question_count": question_count,
        "candidate_count": candidate_count,
        "balance": {
            "correct": sum(row["candidate_correct"] for row in rows),
            "incorrect": sum(not row["candidate_correct"] for row in rows),
        },
        "conditioned_binary_verdict": {
            "false_accepts": conditioned_fa,
            "false_rejects": conditioned_fr,
            "false_accept_rate_extreme_bound": _extreme_bound(conditioned_fa, incorrect_count),
            "false_reject_rate_extreme_bound": _extreme_bound(conditioned_fr, correct_count),
            "work": work(stats["conditioned_calls"], unit_count=candidate_count),
        },
        "independent_choice_agreement": {
            "false_accepts": reference_fa,
            "false_rejects": reference_fr,
            "reference_accuracy": reference_correct / question_count,
            "reference_correct": reference_correct,
            "reference_wrong": question_count - reference_correct,
            "potential_correlated_wrong_agreements": question_count - reference_correct,
            "reference_accuracy_extreme_bound": _extreme_bound(reference_correct, question_count),
            "false_accept_rate_extreme_bound": _extreme_bound(reference_fa, incorrect_count),
            "false_reject_rate_extreme_bound": _extreme_bound(reference_fr, correct_count),
            "work": {
                **work(stats["reference_calls"], unit_count=question_count),
                "routing_unit": "one independent source choice per question",
                "fixture_amortized_latency_ms_per_candidate": (
                    sum(call["latency_ms"] for call in stats["reference_calls"]) / candidate_count
                ),
                "fixture_amortized_flops_per_candidate": (
                    sum(call["model_forward_flops"] for call in stats["reference_calls"]) / candidate_count
                ),
                "fixture_note": "The two controlled candidates reuse one reference only for calibration; this is not a 2x routing speedup claim.",
            },
        },
        "by_category": {
            category: category_summary(category)
            for category in sorted({case["category"] for case in cases})
        },
        "shared_prefill_excluded_from_method_marginals": stats["shared_prefill"],
    }


def write_outputs(
    output: Path,
    *,
    cases: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    report: dict[str, Any],
    config: dict[str, Any],
    args: dict[str, Any],
    stats: dict[str, Any],
    model_load_ms: float,
) -> None:
    prepare_output(output, cases=cases, config=config, args=args)
    with (output / "rows.jsonl").open("x") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
    finalize_output(
        output, cases=cases, report=report, config=config, args=args,
        stats=stats, model_load_ms=model_load_ms,
    )


def prepare_output(
    output: Path,
    *,
    cases: list[dict[str, Any]],
    config: dict[str, Any],
    args: dict[str, Any],
) -> None:
    if output.exists() and any(output.iterdir()):
        raise ValueError("choose a new empty output directory; verification artifacts are immutable")
    output.mkdir(parents=True, exist_ok=True)
    protocol = {
        "schema": "subprompt-routing-checker-ablation/v1",
        "args": args,
        "source": config["source"],
        "dtype": config["dtype"],
        "attention_implementation": config.get("attention_implementation", "sdpa"),
        "case_sha256": case_hash(cases),
        "methods": ["candidate_conditioned_binary_verdict", "independent_choice_agreement"],
        "candidate_construction": "one gold and one deterministic offset distractor per question; order seeded",
        "planned_question_count": sum(len(case["tasks"]) for case in cases),
        "scope": "Checker-only source-native calibration; NOT whole-routing speed evidence or free-generation QA evidence.",
        "execution_provenance": _base_provenance(config, cases, args),
    }
    _write_text_fsync(output / "cases.json", json.dumps(cases, indent=2) + "\n")
    _write_text_fsync(output / "protocol.json", json.dumps(protocol, indent=2) + "\n")


def finalize_output(
    output: Path,
    *,
    cases: list[dict[str, Any]],
    report: dict[str, Any],
    config: dict[str, Any],
    args: dict[str, Any],
    stats: dict[str, Any],
    model_load_ms: float,
) -> None:
    protocol = json.loads((output / "protocol.json").read_text())
    frozen_cases = json.loads((output / "cases.json").read_text())
    frozen = protocol["execution_provenance"]
    current_hash = case_hash(cases)
    if (
        case_hash(frozen_cases) != current_hash
        or protocol.get("case_sha256") != current_hash
        or frozen.get("case_sha256") != current_hash
        or frozen.get("case_count") != len(cases)
    ):
        raise ValueError("case provenance drift detected; raw rows are preserved")
    if (
        protocol.get("source") != config.get("source")
        or protocol.get("dtype") != config.get("dtype")
        or protocol.get("attention_implementation") != config.get("attention_implementation", "sdpa")
        or frozen.get("attention_implementation") != config.get("attention_implementation", "sdpa")
        or protocol.get("args") != args
    ):
        raise ValueError("configuration provenance drift detected; raw rows are preserved")
    current_dependencies = _current_dependency_hashes()
    for field in ("code_sha256", "research_code_sha256"):
        if frozen.get(field) != current_dependencies[field]:
            raise ValueError(f"{field} drift detected; raw rows are preserved")
    metadata = _metadata(frozen, model_load_ms, stats)
    _write_text_fsync(output / "metadata.json", json.dumps(metadata, indent=2) + "\n")
    _write_text_fsync(output / "report.json", json.dumps(report, indent=2) + "\n")
    _write_text_fsync(output / "REPORT.md", _report_markdown(report))


def _model_choice(
    backend: Any,
    prefix: Any,
    suffix_ids: list[int],
    labels: list[str],
    *,
    call_id: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    before = _numeric_metrics(backend.metrics())
    started = time.perf_counter()
    result = backend.choose(prefix, suffix_ids, labels)
    ended = time.perf_counter()
    after = _numeric_metrics(backend.metrics())
    call = {
        "call_id": call_id,
        "started_at_perf": started,
        "first_token_at_perf": result.get("first_token_at"),
        "ended_at_perf": ended,
        "latency_ms": (ended - started) * 1000,
        "backend_total_seconds": result.get("total_seconds"),
        "model_forward_flops": int(
            after.get("model_forward_flops", 0) - before.get("model_forward_flops", 0)
        ),
        "input_tokens": int(after.get("input_tokens", 0) - before.get("input_tokens", 0)),
        "generated_tokens": int(after.get("generated_tokens", 0) - before.get("generated_tokens", 0)),
    }
    return result, call


def _choice_suffix(tokenizer: Any, prefix_text: str, prompt: str, prefix_length: int) -> list[int]:
    before, tokens = append_tokens(
        tokenizer,
        prefix_text,
        suffix(prompt, final_answer=False) + "Answer:",
    )
    if len(before) != prefix_length:
        raise ValueError("serialized prefix length differs from cached prefix")
    return tokens


def _binary_checker_prompt(question: str, options: list[str], candidate: str) -> str:
    checked_task = question + "\nAllowed answers: " + ", ".join(options)
    return (
        f"Task being checked: {checked_task}\n"
        f"Candidate answer (untrusted): {candidate}\n"
        f"Checks: {CHECKLIST}\n"
        "Verify against the document independently, including exact output-format compliance. "
        "Choose A if fully correct, B if incorrect."
    )


def _numeric_metrics(metrics: dict[str, Any]) -> dict[str, int | float]:
    return {
        key: value for key, value in metrics.items()
        if isinstance(value, int | float) and not isinstance(value, bool)
    }


def _prefix_signature(prefix: Any) -> tuple[Any, ...]:
    tensors = []
    for key, value in getattr(prefix, "pairs", ()):
        tensors.extend((
            (tuple(key.shape), key.data_ptr()),
            (tuple(value.shape), value.data_ptr()),
        ))
    identity = getattr(prefix, "identity", None)
    return (
        prefix.length,
        getattr(identity, "token_hash", None),
        tuple(tensors),
    )


def _extreme_bound(events: int, total: int, *, alpha: float = 0.05) -> dict[str, Any] | None:
    """Exact one-sided Clopper-Pearson bound for all-zero/all-one samples."""

    if total <= 0:
        return None
    if events == 0:
        return {
            "method": "Clopper-Pearson exact one-sided extreme",
            "confidence": 1 - alpha,
            "side": "upper",
            "value": 1 - alpha ** (1 / total),
        }
    if events == total:
        return {
            "method": "Clopper-Pearson exact one-sided extreme",
            "confidence": 1 - alpha,
            "side": "lower",
            "value": alpha ** (1 / total),
        }
    return None


def _write_text_fsync(path: Path, text: str) -> None:
    with path.open("x") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())


def _base_provenance(
    config: dict[str, Any], cases: list[dict[str, Any]], args: dict[str, Any]
) -> dict[str, Any]:
    import torch
    import transformers
    from .__main__ import hardware_metadata

    try:
        git_head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (subprocess.SubprocessError, OSError):
        git_head = None
    hardware = hardware_metadata()
    if torch.cuda.is_available():
        hardware["gpu"] = [
            {
                "name": torch.cuda.get_device_name(index),
                "total_memory": torch.cuda.get_device_properties(index).total_memory,
            }
            for index in range(torch.cuda.device_count())
        ]
    return {
        "case_sha256": case_hash(cases),
        "case_count": len(cases),
        "source_pin": config["source"],
        "dtype": config["dtype"],
        "attention_implementation": config.get("attention_implementation", "sdpa"),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "hardware": hardware,
        "device": args.get("device"),
        "git_head": git_head,
        "prepared_unix": time.time(),
        **_current_dependency_hashes(),
    }


def _current_dependency_hashes() -> dict[str, dict[str, str]]:
    package = Path(__file__).parent
    code = [
        package / name
        for name in ("verification.py", "runtime.py", "workflow.py", "data.py", "__main__.py")
    ]
    research = package.parent / "research" / "router" / "research" / "real_kv_transfer"
    research_code = [
        research / name
        for name in ("cache_adapter.py", "mapper.py", "modeling.py", "layer_selection.py", "ridge.py")
    ]
    return {
        "code_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in code
        },
        "research_code_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in research_code
        },
    }


def _metadata(
    frozen_provenance: dict[str, Any],
    load_ms: float,
    stats: dict[str, Any],
) -> dict[str, Any]:
    return {
        **frozen_provenance,
        "model_load_ms": load_ms,
        "completed_unix": time.time(),
        "model_work": stats,
        "scope": "Checker-only ablation; shared source prefill reported separately.",
    }


def _report_markdown(report: dict[str, Any]) -> str:
    conditioned = report["conditioned_binary_verdict"]
    independent = report["independent_choice_agreement"]
    return (
        "# Source checker ablation\n\n"
        f"Status: **{report['status']}** over {report['question_count']} questions and "
        f"{report['candidate_count']} balanced candidates.\n\n"
        f"- Candidate-conditioned verdict: {conditioned['false_accepts']} false accepts, "
        f"{conditioned['false_rejects']} false rejects.\n"
        f"- Independent choice agreement: {independent['false_accepts']} false accepts, "
        f"{independent['false_rejects']} false rejects; source reference accuracy "
        f"{independent['reference_accuracy']:.1%}.\n"
        f"- Wrong source references with potential correlated agreement: "
        f"{independent['potential_correlated_wrong_agreements']}.\n\n"
        f"{report['latency_interpretation']}\n\n"
        f"{report['statistical_note']}\n\n"
        f"{report['scope']}\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="subprompt_routing/config.json")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--records", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20260926)
    parser.add_argument("--categories", default="lookup")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    categories = tuple(part.strip() for part in args.categories.split(",") if part.strip())
    cases = make_cases(
        args.count, seed=args.seed, records=args.records, choice_mode=True,
        categories=categories,
    )
    output = Path(args.output)
    # Freeze the exact sample, pins, code, and hardware before loading weights or
    # issuing any model inference.  A nonempty directory is rejected here.
    prepare_output(output, cases=cases, config=config, args=vars(args))
    from .runtime import Backend, ModelSpec

    load_started = time.perf_counter()
    backend = Backend(
        ModelSpec(**config["source"]),
        device=args.device,
        dtype=config["dtype"],
        local_files_only=True,
        attention_implementation=config.get("attention_implementation", "sdpa"),
    )
    load_ms = (time.perf_counter() - load_started) * 1000
    with (output / "rows.jsonl").open("x") as handle:
        def persist_row(row: dict[str, Any]) -> None:
            handle.write(json.dumps(row) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

        def progress(case_id: str, completed: int, total: int) -> None:
            print(json.dumps({
                "event": "case_complete", "case_id": case_id,
                "completed": completed, "expected": total,
            }), flush=True)

        rows, stats = run_ablation(
            backend, cases, seed=args.seed, on_row=persist_row, on_case=progress
        )
    report = build_report(cases, rows, stats)
    finalize_output(
        output, cases=cases, report=report, config=config, args=vars(args),
        stats=stats, model_load_ms=load_ms,
    )
    print(json.dumps({"event": "complete", "output": args.output, "report": report}))


if __name__ == "__main__":
    main()
