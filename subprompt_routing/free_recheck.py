# pyright: reportMissingImports=false
"""Recheck saved free-response candidates with an independent source answer.

This is checker-only quality and cost telemetry.  It never changes or augments
the original benchmark's end-to-end latency and does not rerun target workers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .data import case_hash
from .workflow import append_tokens, canonical_prefix, final_text, suffix, task_prompt

INPUT_FILES = ("cases.json", "rows.jsonl", "protocol.json", "metadata.json", "report.json")


def load_completed_input(path: Path) -> dict[str, Any]:
    missing = [name for name in INPUT_FILES if not (path / name).is_file()]
    if missing:
        raise ValueError(f"input benchmark is incomplete; missing {missing}")
    cases = json.loads((path / "cases.json").read_text())
    rows = [json.loads(line) for line in (path / "rows.jsonl").read_text().splitlines() if line]
    protocol = json.loads((path / "protocol.json").read_text())
    metadata = json.loads((path / "metadata.json").read_text())
    report = json.loads((path / "report.json").read_text())
    completeness = report.get("completeness", {})
    if not completeness.get("complete") or completeness.get("observed_rows") != len(rows):
        raise ValueError("input report does not certify a complete benchmark")
    if metadata.get("task_modes") != ["free_generation"]:
        raise ValueError("input benchmark must contain only free_generation tasks")
    if any(set(row.get("task_modes", ["free_generation"])) != {"free_generation"} for row in rows):
        raise ValueError("input rows contain a non-free-generation task mode")
    frozen_hash = case_hash(cases)
    if protocol.get("case_sha256") != frozen_hash or metadata.get("case_sha256") != frozen_hash:
        raise ValueError("input case manifest hash is inconsistent")
    if metadata.get("case_count") != len(cases):
        raise ValueError("input case count is inconsistent")
    identifiers = [case.get("id") for case in cases]
    if any(not isinstance(identifier, str) or not identifier for identifier in identifiers):
        raise ValueError("input cases require nonempty string IDs")
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("input case IDs must be unique")
    for case in cases:
        if not case.get("tasks"):
            raise ValueError("input cases require free-response tasks")
        for task in case["tasks"]:
            if task.get("choices") is not None or task.get("scorer", {}).get("type") != "exact":
                raise ValueError("input tasks must be free-response with exact scorers")
    config = protocol.get("config")
    if not isinstance(config, dict) or metadata.get("config") != config:
        raise ValueError("input protocol and metadata configs differ")
    if (config.get("reader"), config.get("worker"), config.get("checker")) != (
        "source", "target", "source"
    ):
        raise ValueError("input model-role bindings are unsupported")
    if config.get("reader_briefing", False):
        raise ValueError("reader_briefing input cannot be reproduced offline")
    checker_mode = config.get("checker_mode", "binary_verdict")
    if checker_mode not in {
        "binary_verdict", "source_answer_agreement", "ledger_evidence"
    }:
        raise ValueError("input checker mode is unsupported for free-response recheck")
    if checker_mode in {"source_answer_agreement", "ledger_evidence"} and not config.get(
        "canonical_answers", False
    ):
        raise ValueError("agreement checker modes require canonical_answers")
    if protocol.get("args", {}).get("choice_mode") is not False:
        raise ValueError("input protocol is not a free-generation benchmark")
    arms = protocol.get("arms")
    repeats = protocol.get("args", {}).get("repeats")
    if (
        not isinstance(arms, list)
        or not arms
        or len(set(arms)) != len(arms)
        or protocol.get("args", {}).get("arms", "").split(",") != arms
        or not isinstance(repeats, int)
        or repeats < 1
    ):
        raise ValueError("input arm/repeat protocol is invalid")
    case_ids = set(identifiers)
    if {row.get("case_id") for row in rows} != case_ids:
        raise ValueError("input rows do not cover the frozen case set")
    expected = {
        (case_id, arm, repeat)
        for case_id in case_ids
        for arm in arms
        for repeat in range(repeats)
    }
    observed = [(row.get("case_id"), row.get("arm"), row.get("repeat")) for row in rows]
    if len(observed) != len(set(observed)) or set(observed) != expected:
        raise ValueError("input rows do not match the exact case/arm/repeat protocol")
    for row in rows:
        case = next(case for case in cases if case["id"] == row["case_id"])
        if len(row.get("answers", ())) != len(case["tasks"]):
            raise ValueError("input row answer count does not match its case")
        if row.get("checker_mode") != checker_mode:
            raise ValueError("input row checker_mode differs from frozen config")
    manifest = report.get("case_manifest", {})
    if (
        not manifest.get("verified")
        or manifest.get("computed_sha256") != frozen_hash
        or manifest.get("protocol_sha256") != frozen_hash
        or manifest.get("metadata_sha256") != frozen_hash
    ):
        raise ValueError("input report case manifest is not verified")
    return {
        "path": path,
        "cases": cases,
        "rows": rows,
        "protocol": protocol,
        "metadata": metadata,
        "report": report,
        "input_sha256": _input_hashes(path),
    }


def validate_recheck_mode(bundle: dict[str, Any], mode: str) -> None:
    if mode not in {"source_answer_agreement", "ledger_evidence"}:
        raise ValueError("unsupported recheck mode")
    if mode == "ledger_evidence":
        from .data import validate_ledger_cases

        validate_ledger_cases(bundle["cases"])
    bundle["recheck_mode"] = mode


def run_recheck(
    backend: Any,
    bundle: dict[str, Any],
    *,
    cap: int = 32,
    mode: str = "source_answer_agreement",
    on_row: Callable[[dict[str, Any]], None] | None = None,
    on_case: Callable[[str, int, int], None] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if cap <= 0:
        raise ValueError("cap must be positive")
    validate_recheck_mode(bundle, mode)
    cases = bundle["cases"]
    saved_by_case: dict[str, list[dict[str, Any]]] = {}
    for saved in bundle["rows"]:
        saved_by_case.setdefault(saved["case_id"], []).append(saved)
    backend.reset_metrics()
    raw: list[dict[str, Any]] = []
    reference_calls: list[dict[str, Any]] = []
    reference_audits: list[dict[str, Any]] = []
    prefill_calls: list[dict[str, Any]] = []
    call_index = 0

    for case_index, case in enumerate(cases):
        prefix_text = canonical_prefix(case["context"])
        prefix_ids = backend.tokenizer.encode(prefix_text, add_special_tokens=False)
        before = _numeric_metrics(backend.metrics())
        started = time.perf_counter()
        prefix = backend.prefill(prefix_ids)
        ended = time.perf_counter()
        after = _numeric_metrics(backend.metrics())
        prefill_calls.append(_call_record(
            f"prefill-{case_index:06d}", started, ended, None, before, after
        ))
        frozen_signature = _prefix_signature(prefix)

        for task_index, task in enumerate(case["tasks"]):
            def infer(question: str) -> dict[str, Any]:
                nonlocal call_index
                prompt = task_prompt(question)
                before_ids, reference_suffix = append_tokens(
                    backend.tokenizer,
                    prefix_text,
                    suffix(prompt, final_answer=False),
                )
                if len(before_ids) != prefix.length:
                    raise ValueError("serialized prefix length differs from cached prefix")
                call_index += 1
                before_metrics = _numeric_metrics(backend.metrics())
                call_started = time.perf_counter()
                generated = backend.generate(prefix, reference_suffix, max_new_tokens=cap)
                call_ended = time.perf_counter()
                after_metrics = _numeric_metrics(backend.metrics())
                call = _call_record(
                    f"reference-{call_index:06d}", call_started, call_ended,
                    generated.get("first_token_at"), before_metrics, after_metrics,
                )
                reference_calls.append(call)
                raw = str(generated.get("text", ""))
                processed = final_text(raw)
                return {
                    **generated,
                    "call_id": call["call_id"],
                    "raw_text": raw,
                    "text": processed,
                    "format_complete": bool(processed),
                }

            if mode == "ledger_evidence":
                from .ledger_verification import build_ledger_reference

                reference_result = build_ledger_reference(task["question"], infer)
            else:
                reference_result = {
                    **infer(task["question"]),
                    "reference_kind": "source_answer_agreement",
                }
            reference_text = str(reference_result.get("text", ""))
            format_complete = reference_result.get("format_complete") is True
            reference_valid = (
                format_complete
                and not reference_result.get("truncated", False)
            )
            reference_audit = {
                **reference_result,
                "case_id": case["id"],
                "task_index": task_index,
                "logical_reference_id": f"logical-{case_index:06d}-{task_index:02d}",
            }
            reference_audits.append(reference_audit)
            # Gold is consulted only after source inference has completed.
            reference_correct = reference_valid and _score_text(task, reference_text)

            for saved in saved_by_case[case["id"]]:
                answer = saved["answers"][task_index]
                candidate_text = str(answer.get("text", "")).strip()
                candidate_valid = (
                    bool(candidate_text)
                    and not answer.get("truncated", False)
                    and answer.get("format_complete", True)
                )
                candidate_correct = candidate_valid and _score_text(task, candidate_text)
                accepted = (
                    reference_valid and candidate_valid and reference_text == candidate_text
                )
                original_checked = bool(answer.get("verified", False)) and saved["arm"] != "singleB"
                result = {
                    "case_id": case["id"],
                    "category": case["category"],
                    "task_index": task_index,
                    "arm": saved["arm"],
                    "repeat": saved.get("repeat", 0),
                    "recheck_mode": mode,
                    "reference_kind": reference_result["reference_kind"],
                    "candidate_text": candidate_text,
                    "candidate_valid": candidate_valid,
                    "candidate_correct": candidate_correct,
                    "original_checker": {
                        "checked": original_checked,
                        "passed": bool(answer.get("checker_pass", False)) if original_checked else None,
                        "text": answer.get("checker_text") if original_checked else None,
                    },
                    "source_reference": {
                        "reference_kind": reference_result["reference_kind"],
                        "text": reference_text,
                        "valid": reference_valid,
                        "correct": reference_correct,
                        "truncated": bool(reference_result.get("truncated", False)),
                        "logical_reference_id": reference_audit["logical_reference_id"],
                    },
                    "recheck_accepted": accepted,
                    "good_candidate_rejected": candidate_correct and not accepted,
                    "bad_candidate_approved": not candidate_correct and accepted,
                }
                raw.append(result)
                if on_row is not None:
                    on_row(result)
        if _prefix_signature(prefix) != frozen_signature:
            raise RuntimeError("source recheck mutated the retained prefix snapshot")
        if on_case is not None:
            on_case(case["id"], case_index + 1, len(cases))

    return raw, {
        "cap": cap,
        "recheck_mode": mode,
        "prefill_calls": prefill_calls,
        "reference_calls": reference_calls,
        "references": reference_audits,
        "backend_metrics": backend.metrics(),
    }


def build_report(bundle: dict[str, Any], rows: list[dict[str, Any]], work: dict[str, Any]) -> dict[str, Any]:
    expected = {
        (saved["case_id"], task_index, saved["arm"], saved.get("repeat", 0))
        for saved in bundle["rows"]
        for task_index, _answer in enumerate(saved["answers"])
    }
    observed = [
        (row["case_id"], row["task_index"], row["arm"], row["repeat"])
        for row in rows
    ]
    if len(observed) != len(set(observed)) or set(observed) != expected:
        raise ValueError("recheck rows do not match the saved candidate Cartesian set")
    references = {
        (row["case_id"], row["task_index"]): row["source_reference"] for row in rows
    }

    def candidate_summary(selected: list[dict[str, Any]]) -> dict[str, Any]:
        checked = [row for row in selected if row["original_checker"]["checked"]]
        unchecked = [row for row in selected if not row["original_checker"]["checked"]]
        good_count = sum(row["candidate_correct"] for row in selected)
        bad_count = len(selected) - good_count
        good_rejections = sum(row["good_candidate_rejected"] for row in selected)
        bad_approvals = sum(row["bad_candidate_approved"] for row in selected)
        original_good_count = sum(row["candidate_correct"] for row in checked)
        original_bad_count = len(checked) - original_good_count
        original_good_rejections = sum(
            row["candidate_correct"] and not row["original_checker"]["passed"] for row in checked
        )
        original_bad_approvals = sum(
            not row["candidate_correct"] and row["original_checker"]["passed"] for row in checked
        )
        return {
            "candidate_count": len(selected),
            "good_candidate_count": good_count,
            "bad_candidate_count": bad_count,
            "good_candidate_rejections": good_rejections,
            "good_candidate_rejection_rate": good_rejections / good_count if good_count else None,
            "bad_candidate_approvals": bad_approvals,
            "bad_candidate_approval_rate": bad_approvals / bad_count if bad_count else None,
            "original_checker_good_candidate_count": original_good_count,
            "original_checker_bad_candidate_count": original_bad_count,
            "original_checker_good_rejections": original_good_rejections,
            "original_checker_good_rejection_rate": (
                original_good_rejections / original_good_count if original_good_count else None
            ),
            "original_checker_bad_approvals": original_bad_approvals,
            "original_checker_bad_approval_rate": (
                original_bad_approvals / original_bad_count if original_bad_count else None
            ),
            "original_checker_checked": len(checked),
            "unchecked_candidates": len(unchecked),
            "unchecked_singleB": sum(row["arm"] == "singleB" for row in unchecked),
        }

    by_category = {}
    for category in sorted({row["category"] for row in rows}):
        selected = [row for row in rows if row["category"] == category]
        category_refs = {
            (row["case_id"], row["task_index"]): row["source_reference"] for row in selected
        }
        by_category[category] = {
            **candidate_summary(selected),
            "reference_count": len(category_refs),
            "reference_accuracy": sum(ref["correct"] for ref in category_refs.values()) / len(category_refs),
            "reference_truncations": sum(ref["truncated"] for ref in category_refs.values()),
            "reference_invalid": sum(not ref["valid"] for ref in category_refs.values()),
        }

    return {
        "schema": "subprompt-routing-free-recheck/v1",
        "status": "complete_checker_recheck",
        "scope": "Source-only checker quality/cost telemetry. It is NOT a complete-route speed result and recheck time is never added to original end-to-end latency.",
        "candidate_summary": candidate_summary(rows),
        "reference_summary": {
            "count": len(references),
            "accuracy": sum(ref["correct"] for ref in references.values()) / len(references),
            "truncations": sum(ref["truncated"] for ref in references.values()),
            "invalid": sum(not ref["valid"] for ref in references.values()),
        },
        "by_category": by_category,
        "cost_telemetry": _work_summary(work),
        "latency_interpretation": "Standalone recheck telemetry only; no target worker was rerun and no original route latency was modified.",
        "fixture_amortization": "One logical source reference is reused across saved arms and repeats only for this offline fixture. Live checking still pays the actual source-generation calls for each task (one for direct/lookup references and two for ledger arithmetic/comparison); these amortized fixture values are not live checker latency or cost.",
        "recheck_mode": bundle.get("recheck_mode", "source_answer_agreement"),
    }


def prepare_output(output: Path, bundle: dict[str, Any], *, args: dict[str, Any]) -> None:
    if output.exists() and any(output.iterdir()):
        raise ValueError("choose a new empty output directory")
    output.mkdir(parents=True, exist_ok=True)
    config = bundle["protocol"]["config"]
    protocol = {
        "schema": "subprompt-routing-free-recheck/v1",
        "args": args,
        "source": config["source"],
        "dtype": config["dtype"],
        "attention_implementation": config.get("attention_implementation", "sdpa"),
        "cap": args["cap"],
        "input_path": str(bundle["path"]),
        "input_sha256": bundle["input_sha256"],
        "case_sha256": case_hash(bundle["cases"]),
        "case_count": len(bundle["cases"]),
        "execution_provenance": _provenance(),
        "scope": "Checker-only re-evaluation; original end-to-end timing remains immutable.",
        "recheck_profile": {
            "checker_mode": args.get("mode", "source_answer_agreement"),
            "canonical_answers": True,
            "reader_briefing": False,
            "max_new_tokens": args["cap"],
        },
    }
    _write_fsync(output / "cases.json", json.dumps(bundle["cases"], indent=2) + "\n")
    _write_fsync(output / "protocol.json", json.dumps(protocol, indent=2) + "\n")


def finalize_output(
    output: Path,
    bundle: dict[str, Any],
    *,
    rows: list[dict[str, Any]],
    report: dict[str, Any],
    work: dict[str, Any],
    model_load_ms: float,
) -> None:
    protocol = json.loads((output / "protocol.json").read_text())
    frozen_cases = json.loads((output / "cases.json").read_text())
    if case_hash(frozen_cases) != protocol["case_sha256"] or len(frozen_cases) != protocol["case_count"]:
        raise ValueError("frozen case drift detected; raw rows are preserved")
    if _input_hashes(bundle["path"]) != protocol["input_sha256"]:
        raise ValueError("input benchmark drift detected; raw rows are preserved")
    if protocol.get("attention_implementation") != bundle["protocol"]["config"].get("attention_implementation", "sdpa"):
        raise ValueError("attention implementation drift detected; raw rows are preserved")
    persisted_rows = [
        json.loads(line) for line in (output / "rows.jsonl").read_text().splitlines() if line
    ]
    if persisted_rows != rows:
        raise ValueError("persisted recheck row drift detected; raw rows are preserved")
    profile = protocol.get("recheck_profile", {})
    frozen_mode = profile.get("checker_mode")
    expected_kind = {
        "source_answer_agreement": "source_answer_agreement",
        "ledger_evidence": "computed_from_model_evidence",
    }.get(frozen_mode)
    mode_values = {
        frozen_mode,
        bundle.get("recheck_mode"),
        report.get("recheck_mode"),
        work.get("recheck_mode"),
    }
    if len(mode_values) != 1 or expected_kind is None:
        raise ValueError("recheck mode binding drift detected; raw rows are preserved")
    if profile.get("max_new_tokens") != work.get("cap"):
        raise ValueError("recheck cap binding drift detected; raw rows are preserved")
    if any(
        row.get("recheck_mode") != frozen_mode
        or row.get("reference_kind") != expected_kind
        or row.get("source_reference", {}).get("reference_kind") != expected_kind
        for row in rows
    ):
        raise ValueError("streamed row mode binding drift detected; raw rows are preserved")
    if any(reference.get("reference_kind") != expected_kind for reference in work.get("references", ())):
        raise ValueError("logical reference mode binding drift detected; raw rows are preserved")
    current = _provenance()
    frozen = protocol["execution_provenance"]
    if current["code_sha256"] != frozen["code_sha256"] or current["research_code_sha256"] != frozen["research_code_sha256"]:
        raise ValueError("recheck code drift detected; raw rows are preserved")
    metadata = {
        **frozen,
        "completed_unix": time.time(),
        "model_load_ms": model_load_ms,
        "model_work": work,
        "input_sha256": protocol["input_sha256"],
        "attention_implementation": protocol["attention_implementation"],
    }
    _write_fsync(output / "metadata.json", json.dumps(metadata, indent=2) + "\n")
    _write_fsync(output / "report.json", json.dumps(report, indent=2) + "\n")
    _write_fsync(output / "REPORT.md", _report_markdown(report))


def _score_text(task: dict[str, Any], text: str) -> bool:
    from router.research.real_kv_transfer.functional_benchmark import score_response

    _quality, passed = score_response(task, text)
    return bool(passed)


def _call_record(
    call_id: str,
    started: float,
    ended: float,
    first_token_at: float | None,
    before: dict[str, int | float],
    after: dict[str, int | float],
) -> dict[str, Any]:
    return {
        "call_id": call_id,
        "started_at_perf": started,
        "first_token_at_perf": first_token_at,
        "ended_at_perf": ended,
        "latency_ms": (ended - started) * 1000,
        "model_forward_flops": int(after.get("model_forward_flops", 0) - before.get("model_forward_flops", 0)),
        "input_tokens": int(after.get("input_tokens", 0) - before.get("input_tokens", 0)),
        "generated_tokens": int(after.get("generated_tokens", 0) - before.get("generated_tokens", 0)),
    }


def _work_summary(work: dict[str, Any]) -> dict[str, Any]:
    prefills = work["prefill_calls"]
    references = work["reference_calls"]
    return {
        "latency_status": "noncomparative_telemetry",
        "prefill_calls": len(prefills),
        "logical_reference_count": len(work["references"]),
        "source_generation_calls": len(references),
        "prefill_latency_ms": sum(call["latency_ms"] for call in prefills),
        "reference_latency_ms": sum(call["latency_ms"] for call in references),
        "model_forward_flops": sum(call["model_forward_flops"] for call in (*prefills, *references)),
        "generated_tokens": sum(call["generated_tokens"] for call in references),
    }


def _numeric_metrics(metrics: dict[str, Any]) -> dict[str, int | float]:
    return {key: value for key, value in metrics.items()
            if isinstance(value, int | float) and not isinstance(value, bool)}


def _prefix_signature(prefix: Any) -> tuple[Any, ...]:
    tensors = []
    for key, value in getattr(prefix, "pairs", ()):
        tensors.extend(((tuple(key.shape), key.data_ptr()), (tuple(value.shape), value.data_ptr())))
    identity = getattr(prefix, "identity", None)
    return prefix.length, getattr(identity, "token_hash", None), tuple(tensors)


def _input_hashes(path: Path) -> dict[str, str]:
    return {name: hashlib.sha256((path / name).read_bytes()).hexdigest() for name in INPUT_FILES}


def _provenance() -> dict[str, Any]:
    import torch
    import transformers
    from .__main__ import hardware_metadata

    package = Path(__file__).parent
    code_names = ("free_recheck.py", "ledger_verification.py", "runtime.py", "workflow.py",
                  "data.py", "__main__.py")
    research = package.parent / "research" / "router" / "research" / "real_kv_transfer"
    research_names = ("cache_adapter.py", "mapper.py", "modeling.py", "layer_selection.py", "ridge.py",
                      "functional_benchmark.py")
    try:
        git_head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (subprocess.SubprocessError, OSError):
        git_head = None
    return {
        "prepared_unix": time.time(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "hardware": hardware_metadata(),
        "git_head": git_head,
        "code_sha256": {name: hashlib.sha256((package / name).read_bytes()).hexdigest()
                        for name in code_names},
        "research_code_sha256": {name: hashlib.sha256((research / name).read_bytes()).hexdigest()
                                 for name in research_names},
    }


def _write_fsync(path: Path, text: str) -> None:
    with path.open("x") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())


def _report_markdown(report: dict[str, Any]) -> str:
    candidates = report["candidate_summary"]
    references = report["reference_summary"]
    return (
        "# Free-response source recheck\n\n"
        f"Source references: {references['accuracy']:.1%} exact accuracy, "
        f"{references['truncations']} truncations, {references['invalid']} invalid.\n\n"
        f"Recheck outcomes: {candidates['good_candidate_rejections']} good-candidate rejections and "
        f"{candidates['bad_candidate_approvals']} bad-candidate approvals. "
        f"SingleB remains unchecked for {candidates['unchecked_singleB']} candidates.\n\n"
        f"{report['scope']}\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--output", required=True)
    parser.add_argument("--cap", type=int, default=32)
    parser.add_argument("--mode", choices=["source_answer_agreement", "ledger_evidence"],
                        default="source_answer_agreement")
    args = parser.parse_args()
    bundle = load_completed_input(Path(args.input))
    validate_recheck_mode(bundle, args.mode)
    output = Path(args.output)
    prepare_output(output, bundle, args=vars(args))
    from .runtime import Backend, ModelSpec

    config = bundle["protocol"]["config"]
    load_started = time.perf_counter()
    backend = Backend(
        ModelSpec(**config["source"]), device=args.device,
        dtype=config["dtype"], local_files_only=True,
        attention_implementation=config.get("attention_implementation", "sdpa"),
    )
    load_ms = (time.perf_counter() - load_started) * 1000
    with (output / "rows.jsonl").open("x") as handle:
        def persist(row: dict[str, Any]) -> None:
            handle.write(json.dumps(row) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

        def progress(case_id: str, completed: int, expected: int) -> None:
            print(json.dumps({"event": "case_complete", "case_id": case_id,
                              "completed": completed, "expected": expected}), flush=True)

        rows, work = run_recheck(
            backend, bundle, cap=args.cap, mode=args.mode,
            on_row=persist, on_case=progress
        )
    report = build_report(bundle, rows, work)
    finalize_output(
        output, bundle, rows=rows, report=report, work=work, model_load_ms=load_ms
    )
    print(json.dumps({"event": "complete", "output": str(output), "report": report}))


if __name__ == "__main__":
    main()
