"""Frozen, bounded public QA pilot for the existing Llama 8B -> Qwen 72B mapper.

Run ``python research/public_cross_family_benchmark.py --help``. Preparation uses
local tokenizers only. Inference uses the scale72 sparse adapter unchanged. These
are deterministic length-admitted public subsets, not full leaderboard scores.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import statistics
import sys
import time
import traceback
from typing import Any
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
ROUTER = ROOT / "research/router"
sys.path.insert(0, str(ROUTER))
from research.real_kv_transfer.longbench_v2 import _answer  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "public_benchmark_qa_helpers", ROOT / "research/paper_replication/benchmark_qa.py"
)
assert _spec and _spec.loader
qa = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(qa)

SCHEMA = "public-cross-family-qa/v1"
CHECKPOINT_SHA = "6862f4c1a5b83dfe325a73ba066155d4b8ba02c0af4d4667dcfe47124f03cad2"
MODELS = {
    "source": {
        "repo": "NousResearch/Meta-Llama-3.1-8B-Instruct",
        "revision": "d10aef7999a2b5ba950ab3974312feeedbfe0b77",
    },
    "target": {
        "repo": "Qwen/Qwen2.5-72B-Instruct",
        "revision": "1793d8dc84ca3da170f80213bdb82b082f9a65c0",
    },
}
DATA = {
    "v1": {
        "repo": "THUDM/LongBench",
        "revision": "5e628be450b7e67fb7ae6e201bd6d8f7056f7672",
        "sha256": "cb45b11a4133c6bc1d6a44b0f8e701335ff1e543195db1103472e575857f7f64",
    },
    "v2": {
        "repo": "THUDM/LongBench-v2",
        "revision": "2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9",
        "sha256": "15d61c22d92c96900b3c4948b6aeea218d3214b676a65df48e7b8555604c7fe2",
    },
}
TASKS = ("qasper", "hotpotqa", "longbench_v2")
CAPS = {"qasper": 128, "hotpotqa": 32, "longbench_v2": 32}
ARMS = ("native", "mapped", "no_context")
CONTROL_KL_THRESHOLD = (
    0.01  # same-model distribution bound in real_kv_transfer/pipeline.py
)
SYSTEM = "Answer the user's question using the provided document. Follow the requested answer format."


def digest(value: Any) -> str:
    return hashlib.sha256(qa.canonical_json(value).encode()).hexdigest()


def file_sha(path: Path) -> str:
    return qa.file_metadata(path)["sha256"]


def write_new_json(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, sort_keys=True, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def source_hashes() -> dict[str, str]:
    paths = list((ROUTER / "research/real_kv_transfer").glob("cross_family*.py"))
    paths += [
        Path(__file__),
        ROOT / "research/paper_replication/benchmark_qa.py",
        ROUTER / "research/real_kv_transfer/longbench_v2.py",
        ROUTER / "research/real_kv_transfer/ruler_recall.py",
    ]
    return {str(path.relative_to(ROOT)): file_sha(path) for path in sorted(paths)}


def tokenizer_hashes(path: Path) -> dict[str, str]:
    names = (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "added_tokens.json",
        "vocab.json",
        "merges.txt",
        "chat_template.jinja",
    )
    result = {name: file_sha(path / name) for name in names if (path / name).exists()}
    if "tokenizer_config.json" not in result or "config.json" not in result:
        raise ValueError(f"missing local model/tokenizer configuration in {path}")
    return result


def validate_snapshot_path(path: Path, role: str) -> None:
    resolved = path.resolve()
    expected = MODELS[role]
    if (
        resolved.name != expected["revision"]
        or resolved.parent.name != "snapshots"
        or resolved.parent.parent.name
        != "models--" + expected["repo"].replace("/", "--")
    ):
        raise ValueError(
            f"{role} path is not the pinned Hugging Face repository/revision snapshot"
        )


def control_passes(
    kl: float, *, finite_logits: bool, cache_lengths_equal: bool
) -> bool:
    return (
        finite_logits
        and cache_lengths_equal
        and math.isfinite(kl)
        and kl <= CONTROL_KL_THRESHOLD
    )


def render_case(task: str, row: dict[str, Any], tokenizer: Any) -> dict[str, Any]:
    """Keep the query and reference answers outside the transferable prefix."""
    context = row["context"]
    if not isinstance(context, str) or not context.strip():
        raise ValueError("empty or invalid document")
    if task == "longbench_v2":
        question = row["question"]
        choices = [row[f"choice_{letter}"] for letter in "ABCD"]
        if not all(
            isinstance(value, str) and value.strip() for value in [question, *choices]
        ):
            raise ValueError("invalid multiple-choice question/options")
        document = context
        query = (
            "Choose exactly one option. Return only A, B, C, or D.\n\n"
            f"Question: {question}\n\n"
            + "\n".join(
                f"{letter}. {choice}" for letter, choice in zip("ABCD", choices)
            )
            + "\n\nAnswer:"
        )
        answers = [_answer(row)]
    else:
        question = row["input"]
        if not isinstance(question, str) or not question.strip():
            raise ValueError("empty question")
        document, query = qa.split_prompt(task, context, question)
        answers = row["answers"]
        if (
            not isinstance(answers, list)
            or not answers
            or not all(isinstance(a, str) and a.strip() for a in answers)
        ):
            raise ValueError("invalid references")
    history = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": document},
        {"role": "assistant", "content": "I will use this document."},
    ]
    prefix = tokenizer.apply_chat_template(
        history, tokenize=False, add_generation_prompt=False
    )
    full = tokenizer.apply_chat_template(
        history + [{"role": "user", "content": query}],
        tokenize=False,
        add_generation_prompt=True,
    )
    if not full.startswith(prefix):
        raise ValueError("target chat template does not preserve the history prefix")
    empty = tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": query}],
        tokenize=False,
        add_generation_prompt=True,
    )
    public_id = str(
        row.get("_id") or row.get("id") or digest([task, context, question])
    )
    return {
        "id": f"{task}:{public_id}",
        "dataset": task,
        "source_id": public_id,
        "selection_hash": digest(["public-cross-family-qa-seed-17", task, public_id]),
        "source_row_sha256": digest(row),
        "prefix": prefix,
        "suffix": full[len(prefix) :],
        "empty": empty,
        "answer": answers[0],
        "answers": answers,
        "wrong_prefix": prefix,
        "wrong_answer": answers[0],
        "max_new_tokens": CAPS[task],
        "bucket": task,
        "context_policy": "context-length-extrapolation"
        if task == "longbench_v2"
        else "within-8k-full-prompt-budget",
    }


def token_counts(case: dict[str, Any], source: Any, target: Any) -> dict[str, int]:
    def count(tokenizer: Any, text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=False))

    full = case["prefix"] + case["suffix"]
    return {
        "source_prefix": count(source, case["prefix"]),
        "target_prefix": count(target, case["prefix"]),
        "source_full": count(source, full),
        "target_full": count(target, full),
    }


def validate_boundary(case: dict[str, Any], tokenizer: Any) -> None:
    def encode(text: str) -> list[int]:
        return tokenizer.encode(text, add_special_tokens=False)

    if encode(case["prefix"]) + encode(case["suffix"]) != encode(
        case["prefix"] + case["suffix"]
    ):
        raise ValueError("split/native target token-ID boundary differs")


def select_cases(
    streams: dict[str, list[dict[str, Any]]],
    source: Any,
    target: Any,
    limit: int = 32,
    workers: int = 1,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not 1 <= limit <= 32:
        raise ValueError("pilot limit must be between 1 and 32 per task")
    if not 1 <= workers <= 32:
        raise ValueError("workers must be between 1 and 32")
    selected, admissions = [], []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for task in TASKS:
            eligible, seen, candidates = [], set(), []
            # Resolve duplicate IDs in input order before any parallel tokenization.
            # This preserves which row owns an ID even when its admission fails.
            for index, raw in enumerate(streams[task]):
                audit = {
                    "dataset": task,
                    "source_index": index,
                    "source_row_sha256": digest(raw),
                }
                case = None
                try:
                    rendered = render_case(task, raw, target)
                    if rendered["id"] in seen:
                        raise ValueError("duplicate public ID")
                    seen.add(rendered["id"])
                    audit.update(
                        {
                            "id": rendered["id"],
                            "selection_hash": rendered["selection_hash"],
                        }
                    )
                    case = rendered
                except (ValueError, KeyError, TypeError) as error:
                    audit.update(eligible=False, reason=f"invalid-row: {error}")
                candidates.append((case, audit))

            def admit(
                candidate: tuple[Any, dict[str, Any]],
            ) -> tuple[Any, dict[str, Any]]:
                case, audit = candidate
                if case is None:
                    return case, audit
                try:
                    counts = token_counts(case, source, target)
                    audit["tokens"] = counts
                    cap = case["max_new_tokens"]
                    source_limit, target_limit = (
                        (131072, 32768) if task == "longbench_v2" else (8192, 8192)
                    )
                    if (
                        counts["source_full"] + cap > source_limit
                        or counts["target_full"] + cap > target_limit
                    ):
                        audit.update(
                            eligible=False, reason="full-prompt-plus-generation-budget"
                        )
                    else:
                        validate_boundary(case, target)
                        case["tokens"] = counts
                        case["case_sha256"] = digest(case)
                        audit.update(eligible=True, reason=None)
                except (ValueError, KeyError, TypeError) as error:
                    audit.update(eligible=False, reason=f"invalid-row: {error}")
                return case, audit

            # Executor.map returns input order regardless of worker completion order.
            for case, audit in executor.map(admit, candidates):
                if audit["eligible"]:
                    eligible.append(case)
                admissions.append(audit)
            chosen = sorted(eligible, key=lambda c: (c["selection_hash"], c["id"]))[
                :limit
            ]
            selected.extend(chosen)
            if not chosen:
                raise ValueError(f"no eligible cases for {task}")
    selected_ids = {case["id"] for case in selected}
    for audit in admissions:
        audit["selected"] = bool(audit["eligible"] and audit.get("id") in selected_ids)
    return selected, admissions


def prepare(args: argparse.Namespace) -> None:
    for role in ("source", "target"):
        validate_snapshot_path(getattr(args, role), role)
    for key, path in (("v1", args.longbench_v1), ("v2", args.longbench_v2)):
        if file_sha(path) != DATA[key]["sha256"]:
            raise ValueError(f"{key} input differs from pinned public artifact")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    from transformers import AutoTokenizer

    source = AutoTokenizer.from_pretrained(args.source, local_files_only=True)
    target = AutoTokenizer.from_pretrained(args.target, local_files_only=True)
    with ZipFile(args.longbench_v1) as archive:
        streams = {}
        for task in TASKS[:2]:
            names = [
                name
                for name in archive.namelist()
                if name == f"{task}.jsonl" or name.endswith(f"/{task}.jsonl")
            ]
            if len(names) != 1:
                raise ValueError(f"expected exactly one {task}.jsonl in pinned archive")
            streams[task] = [
                json.loads(line)
                for line in archive.read(names[0]).decode().splitlines()
                if line.strip()
            ]
    streams["longbench_v2"] = json.loads(args.longbench_v2.read_text())
    cases, admissions = select_cases(
        streams, source, target, args.limit, workers=args.workers
    )
    args.output.mkdir(parents=True)
    qa.write_jsonl(args.output / "cases.jsonl", cases)
    qa.write_jsonl(args.output / "admissions.jsonl", admissions)
    manifest = {
        "schema": SCHEMA,
        "scope": "deterministic-length-admitted-public-pilot",
        "models": MODELS,
        "data": DATA,
        "checkpoint_sha256": CHECKPOINT_SHA,
        "limit_per_task": args.limit,
        "counts": dict(Counter(c["dataset"] for c in cases)),
        "eligible_counts": dict(
            Counter(a["dataset"] for a in admissions if a["eligible"])
        ),
        "selection": "lowest stable ID hash, independent of reference answers; no truncation",
        "v1_budget": "source AND target full formatted prompt + generation <=8192",
        "v2_budget": "target full prompt +32 <=32768; source full +32 <=131072; extrapolation",
        "generation": {"do_sample": False, "caps": CAPS},
        "arms": list(ARMS),
        "control_cases_per_task": 2,
        "control_kl_threshold_nats": CONTROL_KL_THRESHOLD,
        "cases_sha256": file_sha(args.output / "cases.jsonl"),
        "admissions_sha256": file_sha(args.output / "admissions.jsonl"),
        "source_code_sha256": source_hashes(),
        "tokenizer_sha256": {
            "source": tokenizer_hashes(args.source),
            "target": tokenizer_hashes(args.target),
        },
    }
    write_new_json(args.output / "manifest.json", manifest)
    print(
        json.dumps(
            {
                "manifest": str(args.output / "manifest.json"),
                "counts": manifest["counts"],
                "eligible": manifest["eligible_counts"],
            }
        )
    )


def load_frozen(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    manifest = json.loads(path.read_text())
    if (
        manifest["schema"] != SCHEMA
        or manifest["models"] != MODELS
        or manifest["data"] != DATA
        or manifest["checkpoint_sha256"] != CHECKPOINT_SHA
        or manifest["control_kl_threshold_nats"] != CONTROL_KL_THRESHOLD
    ):
        raise ValueError("manifest identity differs from the pinned benchmark")
    for filename, key in (
        ("cases.jsonl", "cases_sha256"),
        ("admissions.jsonl", "admissions_sha256"),
    ):
        if file_sha(path.parent / filename) != manifest[key]:
            raise ValueError(f"frozen {filename} hash mismatch")
    cases = qa.read_jsonl(path.parent / "cases.jsonl")
    if not cases or len({c["id"] for c in cases}) != len(cases):
        raise ValueError("empty or duplicate frozen cases")
    for case in cases:
        if case["case_sha256"] != digest(
            {k: v for k, v in case.items() if k != "case_sha256"}
        ):
            raise ValueError("frozen case hash mismatch")
    if dict(Counter(c["dataset"] for c in cases)) != manifest["counts"]:
        raise ValueError("frozen case counts mismatch")
    return manifest, cases


def arm_order(index: int) -> tuple[str, ...]:
    return ARMS if index % 2 == 0 else tuple(reversed(ARMS))


def parse_mcq_answer(text: str) -> str | None:
    """Accept one complete answer label/phrase; never infer labels from prose."""
    match = re.fullmatch(
        r"(?:(?:the\s+)?(?:correct\s+)?answer\s*(?::|\bis\b)\s*)?"
        r"(?:([ABCD])|\(([ABCD])\)|\[([ABCD])\])\s*[.!,:;]?",
        text.strip(),
        flags=re.IGNORECASE,
    )
    return next(group.upper() for group in match.groups() if group) if match else None


def score(case: dict[str, Any], answer: str) -> float:
    if case["dataset"] == "longbench_v2":
        return float(parse_mcq_answer(answer) == case["answers"][0])
    return qa.max_reference_f1(answer, case["answers"])


def run(args: argparse.Namespace) -> None:
    manifest, cases = load_frozen(args.manifest)
    if args.output.exists():
        raise FileExistsError(f"refusing to resume or overwrite {args.output}")
    if source_hashes() != manifest["source_code_sha256"]:
        raise ValueError("source code changed after preparation")
    if file_sha(args.checkpoint) != CHECKPOINT_SHA:
        raise ValueError("mapper checkpoint SHA256 differs from pinned mapper")
    for role in ("source", "target"):
        validate_snapshot_path(getattr(args, role), role)
        if tokenizer_hashes(getattr(args, role)) != manifest["tokenizer_sha256"][role]:
            raise ValueError(f"{role} model/tokenizer changed since preparation")
    import torch
    from research.real_kv_transfer.cross_family_scale72 import (
        _load_runtime,
        _optimized_pair,
    )
    from research.real_kv_transfer.cross_family_scale_eval import evaluate_one

    torch.manual_seed(17)
    torch.backends.cuda.matmul.allow_tf32 = False
    args.output.mkdir(parents=True)
    write_new_json(
        args.output / "run.json",
        {
            "schema": SCHEMA,
            "manifest_sha256": file_sha(args.manifest),
            "checkpoint_sha256": CHECKPOINT_SHA,
            "models": MODELS,
            "rank": args.rank,
            "source_path": str(args.source.resolve()),
            "target_path": str(args.target.resolve()),
            "source_code_sha256": source_hashes(),
            "torch": torch.__version__,
            "transformers": __import__("transformers").__version__,
            "timing": "instrumented synchronized stage timings; total_first_logit_ms includes source capture and transfer; not serving SLA",
        },
    )
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    runtime = _load_runtime(args, checkpoint_state=state)  # existing strict=True load
    runtime.source.eval()
    runtime.target.eval()
    runtime.mapper.eval()
    del state
    _, adapter, dense_runtime, sparse_runtime = _optimized_pair(runtime, args)
    scored_started = False
    try:
        # Controls precede every scored row; comparison is diagnostic, not bit-exact.
        controls = [
            case
            for task in TASKS
            for case in [c for c in cases if c["dataset"] == task][:2]
        ]
        with (
            (args.output / "controls.jsonl").open("x") as handle,
            (args.output / "control-arms.jsonl").open("x") as arm_handle,
        ):
            for case in controls:
                validate_boundary(case, adapter.target_tokenizer)
                first_logits, rows = {}, {}
                for arm in ("native", "split_native"):
                    captured = []

                    def capture(_module: Any, _inputs: Any, output: Any) -> None:
                        # split_native's second forward completes the question.
                        index = 1 if arm == "split_native" else 0
                        if len(captured) <= index:
                            captured.append(output.logits[:, -1].detach().float().cpu())

                    hook = adapter.target.register_forward_hook(capture)
                    try:
                        rows[arm] = evaluate_one(
                            adapter,
                            case,
                            arm,
                            max_new_tokens=case["max_new_tokens"],
                            instrument=True,
                        )
                        first_logits[arm] = captured[1 if arm == "split_native" else 0]
                        qa.append_jsonl_durable(
                            arm_handle, dict(rows[arm], status="ok")
                        )
                    except Exception as error:
                        qa.append_jsonl_durable(
                            arm_handle,
                            {
                                "case": case["id"],
                                "dataset": case["dataset"],
                                "arm": arm,
                                "status": "error",
                                "error": repr(error),
                                "traceback": traceback.format_exc(),
                            },
                        )
                        raise
                    finally:
                        hook.remove()
                delta = first_logits["native"] - first_logits["split_native"]
                native_logp = first_logits["native"].log_softmax(-1)
                split_logp = first_logits["split_native"].log_softmax(-1)
                cache_lengths_equal = (
                    rows["native"]["first_result_cache_tokens"]
                    == rows["split_native"]["first_result_cache_tokens"]
                )
                kl = float((native_logp.exp() * (native_logp - split_logp)).sum())
                finite_logits = all(
                    bool(torch.isfinite(value).all()) for value in first_logits.values()
                )
                passed = control_passes(
                    kl,
                    finite_logits=finite_logits,
                    cache_lengths_equal=cache_lengths_equal,
                )
                qa.append_jsonl_durable(
                    handle,
                    {
                        "case": case["id"],
                        "dataset": case["dataset"],
                        "token_boundary_equal": True,
                        "first_result_cache_lengths_equal": cache_lengths_equal,
                        "native_to_split_kl": kl,
                        "kl_threshold_nats": CONTROL_KL_THRESHOLD,
                        "finite_logits": finite_logits,
                        "passed": passed,
                        "logit_max_abs_difference": float(delta.abs().max()),
                        "logit_mean_abs_difference": float(delta.abs().mean()),
                        "first_token_equal": bool(
                            first_logits["native"]
                            .argmax(-1)
                            .eq(first_logits["split_native"].argmax(-1))
                            .all()
                        ),
                        "greedy_ids_equal": rows["native"]["generated_ids"]
                        == rows["split_native"]["generated_ids"],
                        "rows": rows,
                    },
                )
                if not passed:
                    raise RuntimeError(
                        "split-native control failed finite-logit/cache-mechanics/KL gate; no scored run"
                    )
        with (args.output / "predictions.jsonl").open("x") as handle:
            scored_started = True
            for index, case in enumerate(cases):
                for arm in arm_order(index):
                    started = time.perf_counter()
                    row = {
                        "case": case["id"],
                        "dataset": case["dataset"],
                        "arm": arm,
                        "case_sha256": case["case_sha256"],
                        "max_new_tokens": case["max_new_tokens"],
                    }
                    try:
                        result = evaluate_one(
                            adapter,
                            case,
                            arm,
                            max_new_tokens=case["max_new_tokens"],
                            instrument=True,
                        )
                        row.update(result)
                        row.update(
                            status="ok",
                            score=score(case, result["answer"]),
                            generation_cap_reached=not result["terminated"],
                        )
                    except Exception as error:
                        row.update(
                            status="error",
                            error=repr(error),
                            traceback=traceback.format_exc(),
                            score=0.0,
                        )
                        torch.cuda.empty_cache()
                    row["full_call_wall_ms"] = (time.perf_counter() - started) * 1000
                    qa.append_jsonl_durable(handle, row)
                    print(
                        json.dumps(
                            {
                                k: row.get(k)
                                for k in (
                                    "case",
                                    "arm",
                                    "status",
                                    "score",
                                    "total_first_logit_ms",
                                )
                            }
                        ),
                        flush=True,
                    )
    except Exception as error:
        write_new_json(
            args.output / "report.json",
            {
                "schema": SCHEMA,
                "complete": False,
                "status": "inference-failed" if scored_started else "preflight-failed",
                "scored_run_started": scored_started,
                "error": repr(error),
                "quality_scores": None,
                "reason": "No scored accuracy is established by a failed preflight. Partial inference rows, if any, remain in predictions.jsonl.",
            },
        )
        raise
    finally:
        dense_runtime.close()
        sparse_runtime.close()
    write_new_json(
        args.output / "report.json",
        summarize(cases, qa.read_jsonl(args.output / "predictions.jsonl")),
    )


def summarize(
    cases: list[dict[str, Any]], rows: list[dict[str, Any]]
) -> dict[str, Any]:
    expected = {(case["id"], arm): case for case in cases for arm in ARMS}
    indexed = {}
    for row in rows:
        key = (row["case"], row["arm"])
        if (
            key in indexed
            or key not in expected
            or row["case_sha256"] != expected[key]["case_sha256"]
        ):
            raise ValueError("duplicate, unexpected, or mismatched result row")
        indexed[key] = row
    result = {
        "schema": SCHEMA,
        "complete": len(indexed) == len(expected),
        "expected_arms": len(expected),
        "observed_arms": len(indexed),
        "quality_denominator": "all selected cases, missing/error arms score zero",
        "timing": "instrumented first-logit timing; mapped includes source prefill/transfer",
        "by_dataset": {},
    }
    for task in TASKS:
        selected = [case for case in cases if case["dataset"] == task]
        by_arm = {}
        for arm in ARMS:
            present = [
                indexed[(c["id"], arm)] for c in selected if (c["id"], arm) in indexed
            ]
            successful = [r for r in present if r["status"] == "ok"]
            ttft = [r["total_first_logit_ms"] for r in successful]
            by_arm[arm] = {
                "count": len(selected),
                "completed": len(successful),
                "errors": sum(r["status"] == "error" for r in present),
                "missing": len(selected) - len(present),
                "generation_caps": sum(
                    bool(r.get("generation_cap_reached")) for r in successful
                ),
                "score_percent": 100
                * sum(
                    score(expected[(r["case"], arm)], r["answer"]) for r in successful
                )
                / len(selected)
                if selected
                else None,
                "median_first_logit_ms": statistics.median(ttft) if ttft else None,
                "total_first_logit_ms": sum(ttft),
                "total_full_call_wall_ms": sum(
                    r.get("full_call_wall_ms", 0) for r in present
                ),
            }
            if task == "longbench_v2":
                by_arm[arm]["invalid_answers"] = sum(
                    parse_mcq_answer(row["answer"]) is None for row in successful
                )
        pairs = [
            (indexed.get((c["id"], "native")), indexed.get((c["id"], "mapped")))
            for c in selected
        ]
        ratios = [
            n["total_first_logit_ms"] / m["total_first_logit_ms"]
            for n, m in pairs
            if n
            and m
            and n["status"] == m["status"] == "ok"
            and m["total_first_logit_ms"] > 0
        ]
        result["by_dataset"][task] = {
            "metric": "accuracy"
            if task == "longbench_v2"
            else "max-reference-token-F1",
            "context_policy": "context-length-extrapolation"
            if task == "longbench_v2"
            else "within-8k-full-prompt-budget",
            "arms": by_arm,
            "paired_timing_cases": len(ratios),
            "median_paired_first_logit_speedup": statistics.median(ratios)
            if ratios
            else None,
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_parser = commands.add_parser("prepare")
    prepare_parser.add_argument("--longbench-v1", type=Path, required=True)
    prepare_parser.add_argument("--longbench-v2", type=Path, required=True)
    prepare_parser.add_argument("--limit", type=int, default=32)
    prepare_parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="CPU tokenization workers (1-32; deterministic admission order)",
    )
    run_parser = commands.add_parser("run")
    run_parser.add_argument("--checkpoint", type=Path, required=True)
    run_parser.add_argument("--rank", type=int, default=64)
    for subparser in (prepare_parser, run_parser):
        subparser.add_argument("--source", type=Path, required=True)
        subparser.add_argument("--target", type=Path, required=True)
    report_parser = commands.add_parser("report")
    report_parser.add_argument("--predictions", type=Path, required=True)
    for subparser in (run_parser, report_parser):
        subparser.add_argument("--manifest", type=Path, required=True)
    for subparser in (prepare_parser, run_parser, report_parser):
        subparser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args)
    elif args.command == "run":
        run(args)
    else:
        _, cases = load_frozen(args.manifest)
        write_new_json(args.output, summarize(cases, qa.read_jsonl(args.predictions)))


if __name__ == "__main__":
    main()
