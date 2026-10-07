#!/usr/bin/env python3
"""Benchmark the OpenAI-compatible endpoint and retain every API response."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import statistics
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


TARGET_MODEL = "qwen3-32b"
MODES = ("normal", "onetriangle")
DEFAULT_LENGTHS = (4096, 8192, 16000)


class EndpointError(RuntimeError):
    def __init__(
        self, status: int, body: Any, *, client_full_response_ms: float | None = None
    ) -> None:
        self.status = status
        self.body = body
        self.client_full_response_ms = client_full_response_ms
        message = body.get("error", body) if isinstance(body, dict) else body
        if isinstance(message, dict):
            message = message.get("message", message)
        super().__init__(f"endpoint returned HTTP {status}: {message}")


class EndpointClient:
    """Small stdlib JSON client which measures complete non-streaming requests."""

    def __init__(self, base_url: str, *, timeout: float = 900) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def request(self, method: str, path: str, payload: Any = None) -> dict[str, Any]:
        data = None if payload is None else json.dumps(payload).encode()
        headers = {} if data is None else {"Content-Type": "application/json"}
        request = Request(
            self.base_url + path, data=data, headers=headers, method=method
        )
        started = time.perf_counter()
        try:
            with urlopen(request, timeout=self.timeout) as response:
                body = json.load(response)
                status = response.status
        except HTTPError as error:
            try:
                body = json.loads(error.read())
            except (json.JSONDecodeError, UnicodeDecodeError):
                body = {"error": {"message": str(error)}}
            raise EndpointError(
                error.code,
                body,
                client_full_response_ms=(time.perf_counter() - started) * 1000.0,
            ) from error
        except (URLError, TimeoutError) as error:
            raise RuntimeError(f"endpoint unavailable: {error}") from error
        return {
            "status": status,
            "body": body,
            "client_full_response_ms": (time.perf_counter() - started) * 1000.0,
        }

    def get(self, path: str) -> dict[str, Any]:
        return self.request("GET", path)

    def chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self.request("POST", "/v1/chat/completions", payload)


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def load_test_documents(path: Path, limit: int) -> tuple[dict[str, Any], list[dict]]:
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise ValueError("documents must be a positive integer")
    document = json.loads(path.read_text())
    metadata = document.get("metadata") or {}
    splits = document.get("splits") or {}
    test = splits.get("test")
    if not isinstance(test, list) or not test:
        raise ValueError("dataset must contain a non-empty test split")
    if metadata.get("schema") != "onetriangle.synthetic-operational-qa.v4":
        raise ValueError("benchmark requires the frozen synthetic v4 dataset")
    if metadata.get("test_split_sealed_before_training") is not True:
        raise ValueError("benchmark requires a test split sealed before training")
    observed = hashlib.sha256(_canonical_json(test)).hexdigest()
    if observed != metadata.get("test_split_sha256"):
        raise ValueError("test split SHA-256 does not match dataset metadata")
    return document, test[:limit]


def chat_payload(
    context: str,
    query: str,
    *,
    mode: str,
    request_format: str,
    seed: int = 0,
    max_tokens: int = 32,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
) -> dict[str, Any]:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    payload = {
        "model": TARGET_MODEL,
        "mode": mode,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "seed": seed,
    }
    if request_format == "messages":
        payload["messages"] = [
            {"role": "user", "content": context + "\n\n" + query}
        ]
    elif request_format == "context":
        payload["context"] = context
        payload["messages"] = [{"role": "user", "content": query}]
    else:
        raise ValueError("request_format must be 'messages' or 'context'")
    return payload


def response_observation(call: dict[str, Any], answer: str) -> dict[str, Any]:
    response = call["body"]
    choices = response.get("choices") or []
    if len(choices) != 1:
        raise ValueError("chat response must contain exactly one choice")
    choice = choices[0]
    message = choice.get("message") or {}
    text = message.get("content")
    if not isinstance(text, str):
        raise ValueError("chat response is missing assistant text")
    finish_reason = choice.get("finish_reason")
    diagnostics = response.get("onetriangle") or {}
    timing = diagnostics.get("timing_ms") or {}
    server_first_token = timing.get("first_token")
    if (
        isinstance(server_first_token, bool)
        or not isinstance(server_first_token, (int, float))
        or server_first_token < 0
    ):
        raise ValueError("chat response is missing server first-token timing")
    return {
        "answer": answer,
        "text": text,
        "finish_reason": finish_reason,
        "correct": text.strip() == answer.strip() and finish_reason == "stop",
        "strict_correct": text == answer and finish_reason == "stop",
        "server_first_token_ms": server_first_token,
        "client_full_response_ms": call["client_full_response_ms"],
        "response": response,
    }


def summarize(rows: list[dict[str, Any]], latency: list[dict[str, Any]]) -> dict:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    categories: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["mode"]].append(row)
        categories[(row["mode"], row["category"])].append(row)
    quality = []
    for mode in MODES:
        items = grouped.get(mode, [])
        quality.append(
            {
                "mode": mode,
                "passed": sum(item["correct"] for item in items),
                "total": len(items),
                "accuracy": (
                    statistics.mean(item["correct"] for item in items)
                    if items
                    else None
                ),
                "strict_accuracy": (
                    statistics.mean(item["strict_correct"] for item in items)
                    if items
                    else None
                ),
                "stopped": sum(item["finish_reason"] == "stop" for item in items),
            }
        )
    latency_groups: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    for row in latency:
        latency_groups[(row["requested_tokens"], row["mode"])].append(row)
    latency_summary = []
    for (requested, mode), items in sorted(latency_groups.items()):
        successful = [item for item in items if item.get("error") is None]
        latency_summary.append(
            {
                "requested_tokens": requested,
                "mode": mode,
                "repetitions": len(items),
                "successful_repetitions": len(successful),
                "errors": len(items) - len(successful),
                "median_actual_prompt_tokens": (
                    statistics.median(
                        item["actual_prompt_tokens"] for item in successful
                    )
                    if successful
                    else None
                ),
                "median_server_first_token_ms": _median_present(
                    item["server_first_token_ms"] for item in successful
                ),
                "median_client_full_response_ms": _median_present(
                    item["client_full_response_ms"] for item in items
                ),
            }
        )
    return {
        "quality": quality,
        "categories": [
            {
                "mode": mode,
                "category": category,
                "passed": sum(item["correct"] for item in items),
                "total": len(items),
                "accuracy": statistics.mean(item["correct"] for item in items),
            }
            for (mode, category), items in sorted(categories.items())
        ],
        "latency": latency_summary,
    }


def _median_present(values) -> float | None:
    present = [float(value) for value in values if value is not None]
    return statistics.median(present) if present else None


def _filler_context(
    context: str,
    requested_tokens: int,
    *,
    base_prompt_tokens: int,
    tokens_per_repeat: float,
) -> str:
    # Target below the nominal length to preserve room for generation and small
    # tokenizer nonlinearities. Recorded API usage remains authoritative.
    target = max(base_prompt_tokens, requested_tokens - 192)
    repeats = max(0, int((target - base_prompt_tokens) / tokens_per_repeat))
    return context + (" note" * repeats)


class MappedResponseAudit:
    def __init__(self) -> None:
        self.mapper_sha256: str | None = None
        self.responses = 0

    def observe(self, response: dict[str, Any]) -> None:
        diagnostics = response.get("onetriangle") or {}
        if diagnostics.get("mode") != "onetriangle":
            raise AssertionError("mapped response does not report OneTriangle mode")
        forwards = diagnostics.get("target_forward_lengths")
        target_prompt = diagnostics.get("target_prompt_tokens")
        mapped_prefix = diagnostics.get("mapped_prefix_tokens")
        prompt_tokens = (response.get("usage") or {}).get("prompt_tokens")
        if (
            not isinstance(forwards, list)
            or not forwards
            or isinstance(target_prompt, bool)
            or not isinstance(target_prompt, int)
            or target_prompt <= 0
            or forwards[0] != target_prompt
            or any(length != 1 for length in forwards[1:])
        ):
            raise AssertionError(f"invalid mapped target forward trace: {forwards}")
        if (
            isinstance(mapped_prefix, bool)
            or not isinstance(mapped_prefix, int)
            or isinstance(prompt_tokens, bool)
            or not isinstance(prompt_tokens, int)
            or mapped_prefix + target_prompt != prompt_tokens
        ):
            raise AssertionError("mapped prefix and target prompt do not match usage")
        digest = (diagnostics.get("mapper") or {}).get("sha256")
        if not isinstance(digest, str) or not digest:
            raise AssertionError("mapped response is missing mapper SHA-256")
        if self.mapper_sha256 is None:
            self.mapper_sha256 = digest
        elif digest != self.mapper_sha256:
            raise AssertionError("mapper SHA-256 changed during benchmark")
        self.responses += 1


def _audited_chat(
    client: EndpointClient,
    payload: dict[str, Any],
    audit: MappedResponseAudit,
) -> dict[str, Any]:
    call = client.chat(payload)
    if payload.get("mode") == "onetriangle":
        audit.observe(call["body"])
    return call


def _prompt_tokens(call: dict[str, Any]) -> int:
    value = (call["body"].get("usage") or {}).get("prompt_tokens")
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError("chat response is missing positive prompt token usage")
    return value


def _calibrate_filler(
    client: EndpointClient,
    context: str,
    query: str,
    request_format: str,
) -> dict[str, Any]:
    base_payload = chat_payload(
        context,
        query,
        mode="normal",
        request_format=request_format,
        max_tokens=1,
    )
    probe_payload = chat_payload(
        context + (" note" * 512),
        query,
        mode="normal",
        request_format=request_format,
        max_tokens=1,
    )
    base = client.chat(base_payload)
    probe = client.chat(probe_payload)
    base_tokens = _prompt_tokens(base)
    probe_tokens = _prompt_tokens(probe)
    if probe_tokens <= base_tokens:
        raise AssertionError("filler calibration did not increase prompt tokens")
    return {
        "base_prompt_tokens": base_tokens,
        "probe_prompt_tokens": probe_tokens,
        "probe_repetitions": 512,
        "tokens_per_repeat": (probe_tokens - base_tokens) / 512,
        "responses": [base["body"], probe["body"]],
    }


def _check_service(client: EndpointClient) -> dict[str, Any]:
    health = client.get("/health")
    if health["status"] != 200 or health["body"].get("ready") is not True:
        raise RuntimeError(f"endpoint is not ready: {health['body']}")
    models = client.get("/v1/models")
    ids = [item.get("id") for item in models["body"].get("data", [])]
    if TARGET_MODEL not in ids:
        raise RuntimeError(f"{TARGET_MODEL} is missing from /v1/models")
    runtime_health = client.get("/api/health")
    if runtime_health["status"] != 200:
        raise RuntimeError(f"runtime health check failed: {runtime_health['body']}")
    if runtime_health["body"].get("sessions") != 0:
        raise AssertionError("endpoint had cache sessions before chat benchmark")
    return {
        "health": health,
        "runtime_health_before": runtime_health,
        "models": models,
    }


def _check_final_health(client: EndpointClient) -> dict[str, Any]:
    health = client.get("/api/health")
    body = health["body"]
    if health["status"] != 200 or body.get("ready") is not True:
        raise RuntimeError(f"endpoint is not ready after benchmark: {body}")
    if body.get("sessions") != 0:
        raise AssertionError(f"endpoint retained chat sessions: {body.get('sessions')}")
    if body.get("cache_bytes") != 0:
        raise AssertionError(f"endpoint retained chat cache bytes: {body.get('cache_bytes')}")
    return health


def _error_controls(client: EndpointClient) -> list[dict[str, Any]]:
    base = {
        "model": TARGET_MODEL,
        "messages": [{"role": "user", "content": "validation control"}],
    }
    controls = []
    for name, payload in (
        ("streaming_rejected", {**base, "stream": True}),
        ("tools_rejected", {**base, "tools": []}),
    ):
        try:
            client.chat(payload)
        except EndpointError as error:
            controls.append(
                {
                    "name": name,
                    "passed": error.status == 400,
                    "status": error.status,
                    "response": error.body,
                }
            )
        else:
            controls.append({"name": name, "passed": False, "status": 200})
    if not all(control["passed"] for control in controls):
        raise AssertionError("endpoint did not reject unsupported request options")
    return controls


def run_benchmark(args, *, client: EndpointClient | None = None) -> dict[str, Any]:
    output = Path(args.output)
    partial = output.with_suffix(output.suffix + ".partial")
    if output.exists() or partial.exists():
        raise FileExistsError("refusing to overwrite an existing benchmark artifact")
    if args.latency_repetitions != 3:
        raise ValueError("latency_repetitions is pinned to 3")
    if not args.latency_lengths or any(
        isinstance(length, bool) or not isinstance(length, int) or length <= 0
        for length in args.latency_lengths
    ):
        raise ValueError("latency_lengths must contain positive integers")
    dataset_path = Path(args.dataset)
    dataset, documents = load_test_documents(dataset_path, args.documents)
    client = client or EndpointClient(args.base_url)
    artifact: dict[str, Any] = {
        "schema": "onetriangle.endpoint-benchmark.v1",
        "status": "running",
        "provenance": {
            "started": time.time(),
            "base_url": args.base_url,
            "dataset": dataset_path.name,
            "dataset_sha256": hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
            "test_split_sha256": dataset["metadata"]["test_split_sha256"],
            "documents": len(documents),
            "request_format": args.request_format,
            "model": TARGET_MODEL,
            "temperature": 0.0,
            "max_tokens": 32,
            "latency_requested_tokens": list(args.latency_lengths),
            "latency_repetitions": 3,
            "scope_note": "Synthetic exact-answer assessment; this does not establish arbitrary native equivalence.",
        },
        "service": {},
        "controls": [],
        "rows": [],
        "latency_calibration": {},
        "latency_warmups": [],
        "latency": [],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    mapped_audit = MappedResponseAudit()

    def checkpoint() -> None:
        partial.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n")

    try:
        artifact["service"] = _check_service(client)
        artifact["controls"].extend(_error_controls(client))
        checkpoint()

        for document_index, document in enumerate(documents):
            for question_index, question in enumerate(document["questions"]):
                modes = MODES if (document_index + question_index) % 2 == 0 else MODES[::-1]
                for mode in modes:
                    payload = chat_payload(
                        document["context"],
                        question["query"],
                        mode=mode,
                        request_format=args.request_format,
                    )
                    observed = response_observation(
                        _audited_chat(client, payload, mapped_audit),
                        question["answer"],
                    )
                    artifact["rows"].append(
                        {
                            "document_id": document["id"],
                            "question_index": question_index,
                            "category": question["category"],
                            "query": question["query"],
                            "mode": mode,
                            **observed,
                        }
                    )
            checkpoint()

        first = documents[0]
        question = first["questions"][0]
        for mode in MODES:
            payload = chat_payload(
                first["context"],
                question["query"],
                mode=mode,
                request_format=args.request_format,
                seed=20261007,
                temperature=0.7,
                top_p=0.9,
                top_k=20,
            )
            repeated = [
                _audited_chat(client, payload, mapped_audit),
                _audited_chat(client, payload, mapped_audit),
            ]
            signatures = [
                {
                    "text": call["body"]["choices"][0]["message"]["content"],
                    "finish_reason": call["body"]["choices"][0]["finish_reason"],
                    "token_ids": (call["body"].get("onetriangle") or {}).get(
                        "token_ids"
                    ),
                }
                for call in repeated
            ]
            artifact["controls"].append(
                {
                    "name": "seed_repeat",
                    "mode": mode,
                    "seed": 20261007,
                    "sampling": {"temperature": 0.7, "top_p": 0.9, "top_k": 20},
                    "passed": signatures[0] == signatures[1],
                    "signatures": signatures,
                    "responses": [call["body"] for call in repeated],
                }
            )

        for document in documents[: min(4, len(documents))]:
            question = document["questions"][0]
            for mode in MODES:
                changed_call = _audited_chat(
                    client,
                    chat_payload(
                        document["control"]["wrong_context"],
                        question["query"],
                        mode=mode,
                        request_format=args.request_format,
                    ),
                    mapped_audit,
                )
                changed = response_observation(
                    changed_call,
                    document["control"]["wrong_context_question0_answer"],
                )
                artifact["controls"].append(
                    {
                        "name": "changed_fact",
                        "document_id": document["id"],
                        "mode": mode,
                        "passed": changed["correct"],
                        **changed,
                    }
                )
                absent_call = _audited_chat(
                    client,
                    chat_payload(
                        "No deployment document has been supplied.",
                        question["query"],
                        mode=mode,
                        request_format=args.request_format,
                    ),
                    mapped_audit,
                )
                absent = response_observation(absent_call, question["answer"])
                artifact["controls"].append(
                    {
                        "name": "no_context",
                        "document_id": document["id"],
                        "mode": mode,
                        "passed": not absent["correct"],
                        "answered_heldout_gold": absent["correct"],
                        **absent,
                    }
                )
        checkpoint()

        latency_question = first["questions"][0]
        calibration = _calibrate_filler(
            client,
            first["context"],
            latency_question["query"],
            args.request_format,
        )
        artifact["latency_calibration"] = calibration
        for requested in args.latency_lengths:
            context = _filler_context(
                first["context"],
                requested,
                base_prompt_tokens=calibration["base_prompt_tokens"],
                tokens_per_repeat=calibration["tokens_per_repeat"],
            )
            for mode in MODES:
                warm_payload = chat_payload(
                    context,
                    latency_question["query"],
                    mode=mode,
                    request_format=args.request_format,
                )
                try:
                    warm_call = _audited_chat(client, warm_payload, mapped_audit)
                    artifact["latency_warmups"].append(
                        {
                            "requested_tokens": requested,
                            "mode": mode,
                            "actual_prompt_tokens": _prompt_tokens(warm_call),
                            "response": warm_call["body"],
                        }
                    )
                except EndpointError as error:
                    artifact["latency_warmups"].append(
                        {
                            "requested_tokens": requested,
                            "mode": mode,
                            "actual_prompt_tokens": None,
                            "error": {
                                "status": error.status,
                                "response": error.body,
                            },
                        }
                    )
            for repetition in range(1, 4):
                modes = MODES if repetition % 2 else MODES[::-1]
                for mode in modes:
                    payload = chat_payload(
                        context,
                        latency_question["query"],
                        mode=mode,
                        request_format=args.request_format,
                    )
                    try:
                        call = _audited_chat(client, payload, mapped_audit)
                    except EndpointError as error:
                        artifact["latency"].append(
                            {
                                "requested_tokens": requested,
                                "actual_prompt_tokens": None,
                                "repetition": repetition,
                                "mode": mode,
                                "server_first_token_ms": None,
                                "client_full_response_ms": error.client_full_response_ms,
                                "error": {
                                    "status": error.status,
                                    "response": error.body,
                                },
                            }
                        )
                        continue
                    observed = response_observation(call, latency_question["answer"])
                    actual_prompt_tokens = _prompt_tokens(call)
                    artifact["latency"].append(
                        {
                            "requested_tokens": requested,
                            "actual_prompt_tokens": actual_prompt_tokens,
                            "repetition": repetition,
                            "mode": mode,
                            "error": None,
                            **observed,
                        }
                    )
            checkpoint()

        artifact["summary"] = summarize(artifact["rows"], artifact["latency"])
        artifact["summary"]["controls"] = {
            "passed": sum(bool(item.get("passed")) for item in artifact["controls"]),
            "total": len(artifact["controls"]),
            "all_passed": all(
                bool(item.get("passed")) for item in artifact["controls"]
            ),
        }
        artifact["provenance"]["mapper_sha256"] = mapped_audit.mapper_sha256
        artifact["provenance"]["audited_mapped_responses"] = mapped_audit.responses
        artifact["service"]["runtime_health_after"] = _check_final_health(client)
        artifact["status"] = "complete"
        artifact["provenance"]["completed"] = time.time()
        checkpoint()
        partial.replace(output)
        return artifact
    except Exception as error:
        artifact["status"] = "failed"
        artifact["failure"] = {
            "type": type(error).__name__,
            "message": str(error),
            "time": time.time(),
        }
        checkpoint()
        partial.replace(output)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8765")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--documents", type=int, default=128)
    parser.add_argument(
        "--request-format", choices=("messages", "context"), default="context"
    )
    parser.add_argument(
        "--latency-lengths", type=int, nargs="+", default=list(DEFAULT_LENGTHS)
    )
    parser.add_argument("--latency-repetitions", type=int, default=3)
    args = parser.parse_args()
    run_benchmark(args)


if __name__ == "__main__":
    main()
