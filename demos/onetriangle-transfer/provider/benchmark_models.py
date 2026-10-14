"""Freeze and run paired HTTP benchmarks for validated cross-family profiles."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from profiles import get_profile, validate_snapshot_path


SEED = 20261010
FACT_SETS = 4
RECORDS = 8
NOMINAL_LENGTHS = (512, 2048, 7500)
MAX_TOKENS = 16
USER_BOUNDARY = "<|im_start|>user\n"
FACT = re.compile(r"The (\w+) box is (\w+)\.")
QUESTION = re.compile(r"What color is the (\w+) box\?")
ARTIFACT_NAMES = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def _append_jsonl(path: Path, value: Any) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _render_prefix(tokenizer: Any, context: str, query: str, system_prompt: str) -> str:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": context},
        {"role": "assistant", "content": "I will use these records."},
        {"role": "user", "content": query},
    ]
    whole = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    if not isinstance(whole, str) or USER_BOUNDARY not in whole:
        raise ValueError("target tokenizer does not implement the frozen chat contract")
    return whole[: whole.rindex(USER_BOUNDARY)]


def _api_case(case: dict[str, Any]) -> tuple[str, str]:
    facts = FACT.findall(case["prefix"])
    question = QUESTION.search(case["suffix"])
    if len(facts) != RECORDS or question is None:
        raise ValueError("generated case cannot be converted to the endpoint contract")
    context = "Box records:\n" + "\n".join(
        f"The {name} box is {color}." for name, color in facts
    )
    return context, question.group(0)


def _pad_case(
    tokenizer: Any,
    context: str,
    query: str,
    nominal: int,
    placement: int,
    system_prompt: str,
    max_context_tokens: int,
    add_filler: Any,
) -> tuple[str, str, int, int]:
    def render(count: int) -> tuple[str, int]:
        candidate = add_filler(context, count, placement)
        prefix = _render_prefix(tokenizer, candidate, query, system_prompt)
        length = len(tokenizer.encode(prefix, add_special_tokens=False))
        return candidate, length

    low, high = 0, nominal
    while low < high:
        middle = (low + high) // 2
        _, length = render(middle)
        if length < nominal:
            low = middle + 1
        else:
            high = middle
    padded, actual = render(low)
    prefix = _render_prefix(tokenizer, padded, query, system_prompt)
    if actual < nominal or actual >= max_context_tokens:
        raise ValueError(
            f"cannot pad nominal length {nominal} below profile cap {max_context_tokens}"
        )
    return padded, prefix, actual, low


def _freeze_cases(tokenizer: Any, profile: Any) -> list[dict[str, Any]]:
    from research.router.research.real_kv_transfer.cross_family_prefill import (
        make_cases,
    )
    from research.router.research.real_kv_transfer.cross_family_scale_data import (
        SYSTEM_PROMPT,
        add_filler,
    )

    bases = make_cases(
        tokenizer,
        SEED,
        FACT_SETS,
        RECORDS,
        stable_history=True,
        system_prompt=SYSTEM_PROMPT,
    )
    frozen = []
    for fact_set, base in enumerate(bases):
        context, query = _api_case(base)
        if _render_prefix(tokenizer, context, query, SYSTEM_PROMPT) != base["prefix"]:
            raise ValueError("endpoint fields do not reproduce the research prompt")
        for nominal in NOMINAL_LENGTHS:
            placement = fact_set % 3
            padded, prefix, actual, filler_count = _pad_case(
                tokenizer,
                context,
                query,
                nominal,
                placement,
                SYSTEM_PROMPT,
                profile.max_context_tokens,
                add_filler,
            )
            if prefix != add_filler(base["prefix"], filler_count, placement):
                raise ValueError("endpoint padding does not reproduce research padding")
            frozen.append(
                {
                    "id": f"fresh-{SEED}-{fact_set:02d}-t{nominal}",
                    "seed": SEED,
                    "fact_set": fact_set,
                    "records": RECORDS,
                    "nominal_context_tokens": nominal,
                    "actual_context_tokens": actual,
                    "filler_count": filler_count,
                    "filler_placement": placement,
                    "context": padded,
                    "query": query,
                    "expected": base["answer"],
                    "rendered_prefix": prefix,
                }
            )
    if len(frozen) != FACT_SETS * len(NOMINAL_LENGTHS):
        raise AssertionError("fresh benchmark case count differs")
    return frozen


def _artifact_hashes(target_path: Path) -> dict[str, str]:
    return {
        name: _sha256(target_path / name)
        for name in ARTIFACT_NAMES
        if (target_path / name).is_file()
    }


def _decode_body(raw: bytes) -> Any:
    text = raw.decode("utf-8", errors="replace")
    try:
        return json.loads(text)
    except ValueError:
        return {"raw_text": text}


def _request(
    base_url: str, profile: Any, case: dict[str, Any], mode: str
) -> dict[str, Any]:
    payload = {
        "model": profile.served_model,
        "mode": mode,
        "context": case["context"],
        "messages": [{"role": "user", "content": case["query"]}],
        "temperature": 0,
        "max_tokens": MAX_TOKENS,
    }
    headers = {"Content-Type": "application/json"}
    key = os.getenv("ONETRIANGLE_PD_API_KEY")
    if key:
        headers["Authorization"] = "Bearer " + key
    wire = Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers=headers,
    )
    started = time.perf_counter()
    status: int | None = None
    body: Any = None
    error: dict[str, str] | None = None
    try:
        with urlopen(wire, timeout=300) as response:
            status = response.status
            body = _decode_body(response.read(8 * 1024 * 1024))
    except HTTPError as exc:
        status = exc.code
        body = _decode_body(exc.read(8 * 1024 * 1024))
        error = {"type": type(exc).__name__, "message": str(exc)}
    except (URLError, TimeoutError, OSError) as exc:
        error = {"type": type(exc).__name__, "message": str(exc)}
    except (
        Exception
    ) as exc:  # Preserve unexpected client-side failures in the evidence log.
        error = {"type": type(exc).__name__, "message": str(exc)}
    elapsed = (time.perf_counter() - started) * 1000

    text = None
    finish_reason = None
    phases = None
    if isinstance(body, dict):
        choices = body.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            message = choices[0].get("message")
            if isinstance(message, dict) and isinstance(message.get("content"), str):
                text = message["content"]
            finish_reason = choices[0].get("finish_reason")
        phases = body.get("onetriangle")
    normalized = text.strip().lower() if isinstance(text, str) else None
    expected = case["expected"].strip().lower()
    return {
        "mode": mode,
        "status": status,
        "http_ms": elapsed,
        "payload": payload,
        "response": body,
        "error": error,
        "text": text,
        "normalized_text": normalized,
        "expected": expected,
        "correct": status == 200 and normalized == expected,
        "finish_reason": finish_reason,
        "worker_phases": phases,
    }


def _median(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def _summarize(
    rows: list[dict[str, Any]], warmups: list[dict[str, Any]]
) -> dict[str, Any]:
    groups: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(row["nominal_context_tokens"], row["mode"])].append(row)
    grouped = []
    for (length, mode), items in sorted(groups.items()):
        phases = [
            row["worker_phases"]
            for row in items
            if isinstance(row.get("worker_phases"), dict)
        ]
        phase_names = sorted(
            {
                name
                for phase in phases
                for name, value in phase.items()
                if isinstance(value, (int, float)) and not isinstance(value, bool)
            }
        )
        grouped.append(
            {
                "nominal_context_tokens": length,
                "mode": mode,
                "requests": len(items),
                "http_200": sum(row["status"] == 200 for row in items),
                "correct": sum(bool(row["correct"]) for row in items),
                "accuracy": sum(bool(row["correct"]) for row in items) / len(items),
                "median_http_ms": _median([row["http_ms"] for row in items]),
                "median_worker_phases": {
                    name: _median(
                        [
                            float(phase[name])
                            for phase in phases
                            if isinstance(phase.get(name), (int, float))
                            and not isinstance(phase[name], bool)
                        ]
                    )
                    for name in phase_names
                },
            }
        )
    ratios = []
    for length in NOMINAL_LENGTHS:
        normal = next(
            item
            for item in grouped
            if item["nominal_context_tokens"] == length and item["mode"] == "normal"
        )
        mapped = next(
            item
            for item in grouped
            if item["nominal_context_tokens"] == length
            and item["mode"] == "onetriangle"
        )
        ratios.append(
            {
                "nominal_context_tokens": length,
                "normal_over_onetriangle_http_ratio": (
                    normal["median_http_ms"] / mapped["median_http_ms"]
                    if mapped["median_http_ms"]
                    else None
                ),
            }
        )
    failures = [
        row["request_id"]
        for row in [*warmups, *rows]
        if row["status"] != 200 or not row["correct"]
    ]
    return {
        "schema": "onetriangle.cross-family-benchmark.v1",
        "measurement": "complete sequential HTTP request latency; not streamed TTFT or throughput",
        "warmups_excluded": len(warmups),
        "measured_requests": len(rows),
        "all_http_200": all(row["status"] == 200 for row in [*warmups, *rows]),
        "all_exact_normalized_correct": all(
            row["correct"] for row in [*warmups, *rows]
        ),
        "failed_request_ids": failures,
        "groups": grouped,
        "latency_ratios": ratios,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile",
        choices=("llama8b-to-qwen14b", "llama8b-to-qwen72b"),
        required=True,
    )
    parser.add_argument("--target-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8781")
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.repetitions <= 0:
        parser.error("--repetitions must be positive")
    from transformers import AutoTokenizer

    profile = get_profile(args.profile)
    target_path = validate_snapshot_path(
        args.target_path, profile.target_model, profile.target_revision
    )
    args.output_dir.mkdir(parents=True, exist_ok=False)
    tokenizer = AutoTokenizer.from_pretrained(
        target_path,
        local_files_only=True,
        trust_remote_code=False,
        use_fast=True,
    )

    cases = _freeze_cases(tokenizer, profile)
    cases_path = args.output_dir / "cases.json"
    _write_json(cases_path, cases)
    metadata = {
        "schema": "onetriangle.cross-family-benchmark-preparation.v1",
        "created_at": time.time(),
        "profile": profile.name,
        "profile_identity": profile.identity,
        "served_model": profile.served_model,
        "source_model": profile.source_model,
        "source_revision": profile.source_revision,
        "target_model": profile.target_model,
        "target_revision": profile.target_revision,
        "target_snapshot": str(target_path),
        "mapper_sha256": profile.mapper_sha256,
        "seed": SEED,
        "fact_sets": FACT_SETS,
        "records_per_fact_set": RECORDS,
        "nominal_lengths": list(NOMINAL_LENGTHS),
        "max_tokens": MAX_TOKENS,
        "cases_sha256": _sha256(cases_path),
        "target_artifact_sha256": _artifact_hashes(target_path),
        "chat_template_sha256": hashlib.sha256(
            str(tokenizer.chat_template).encode("utf-8")
        ).hexdigest(),
        "tokenizer_class": type(tokenizer).__name__,
        "benchmark_script_sha256": _sha256(Path(__file__)),
    }
    _write_json(args.output_dir / "preparation.json", metadata)
    if args.prepare_only:
        print(
            json.dumps(
                {"prepared": len(cases), "cases_sha256": metadata["cases_sha256"]}
            )
        )
        return 0

    warmup_path = args.output_dir / "warmup.jsonl"
    rows_path = args.output_dir / "requests.jsonl"
    warmups = []
    rows = []
    for warmup_index, mode in enumerate(("normal", "onetriangle")):
        result = _request(args.base_url, profile, cases[0], mode)
        row = {
            "request_id": f"warmup-{warmup_index}-{mode}",
            "warmup": True,
            "case_id": cases[0]["id"],
            "nominal_context_tokens": cases[0]["nominal_context_tokens"],
            **result,
        }
        warmups.append(row)
        _append_jsonl(warmup_path, row)
        print(
            json.dumps(
                {
                    key: value
                    for key, value in row.items()
                    if key not in {"payload", "response"}
                }
            ),
            flush=True,
        )

    pair_index = 0
    for case in cases:
        for repetition in range(args.repetitions):
            modes = (
                ("normal", "onetriangle")
                if pair_index % 2 == 0
                else ("onetriangle", "normal")
            )
            pair_index += 1
            for order, mode in enumerate(modes):
                result = _request(args.base_url, profile, case, mode)
                row = {
                    "request_id": f"{case['id']}-r{repetition}-{mode}",
                    "warmup": False,
                    "case_id": case["id"],
                    "fact_set": case["fact_set"],
                    "nominal_context_tokens": case["nominal_context_tokens"],
                    "actual_context_tokens": case["actual_context_tokens"],
                    "repetition": repetition,
                    "pair_order": order,
                    **result,
                }
                rows.append(row)
                _append_jsonl(rows_path, row)
                print(
                    json.dumps(
                        {
                            key: value
                            for key, value in row.items()
                            if key not in {"payload", "response"}
                        }
                    ),
                    flush=True,
                )

    summary = _summarize(rows, warmups)
    summary["profile"] = profile.name
    summary["preparation_sha256"] = _sha256(args.output_dir / "preparation.json")
    summary["requests_sha256"] = _sha256(rows_path)
    summary["warmup_sha256"] = _sha256(warmup_path)
    _write_json(args.output_dir / "summary.json", summary)
    print(json.dumps(summary, sort_keys=True))
    return 0 if not summary["failed_request_ids"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
