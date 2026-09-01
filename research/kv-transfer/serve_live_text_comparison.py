#!/usr/bin/env python3
"""Loopback-only live Qwen3 4B / mapped 4B-to-32B speculative / 32B comparison.

This is a live demo, not a benchmark runner. It reuses the B2 campaign's
confirmed operating point (direct nearest-layer KV copy, repair suffix 32,
adaptive proposal schedule 4..24, known-next-token fast path, bonus token)
but serves interactive prompts, so responses explicitly mark themselves as
non-benchmark evidence. The native 32B arm uses the FP8 checkpoint so all
three arms fit next to the resident audio demo on two H100s; the confirmed
benchmark's native-32B arm was BF16.

POST /v1/compare        -> single JSON document with all three arms.
POST /v1/compare/stream -> NDJSON event stream (arm_start / delta / arm_done).
Both bind only to 127.0.0.1. Use an SSH local forward rather than changing
the bind address.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Sequence

MAX_BODY_BYTES = 256 * 1024
MAX_PROMPT_CHARS = 24_000

DRAFT_MODEL = "Qwen/Qwen3-4B"
DRAFT_REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
TARGET_MODEL = "Qwen/Qwen3-32B-FP8"
TARGET_REVISION = "aa55da1ecc13d006e8b8e4f54579b1ea8c3db2df"
DEFAULT_MAPPER = Path.home() / (
    "kv_cache/artifacts/qwen3-8b-to-32b-20260819T030800Z/fit/mapper-k1.safetensors"
)

# Confirmed B2 operating point (results/kv-transfer-speculative-20260830/high-tps-b2).
MAPPING_MODE = "direct"
REPAIR_SUFFIX_TOKENS = 32
PROPOSAL_LENGTH = 24
MINIMUM_PROPOSAL_LENGTH = 4

ARM_ORDER = ("native_4b", "mapped_4b_to_32b_speculative", "native_32b")


def validate_request(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("request body must be a JSON object")
    prompt = payload.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    if len(prompt) > MAX_PROMPT_CHARS:
        raise ValueError(f"prompt must be at most {MAX_PROMPT_CHARS} characters")
    max_new_tokens = payload.get("max_new_tokens", 128)
    if (
        isinstance(max_new_tokens, bool)
        or not isinstance(max_new_tokens, int)
        or not 1 <= max_new_tokens <= 512
    ):
        raise ValueError("max_new_tokens must be an integer from 1 to 512")
    return {"prompt": prompt.strip(), "max_new_tokens": max_new_tokens}


class _StreamDecoder:
    """Incrementally decode token IDs into text deltas."""

    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer
        self.ids: list[int] = []
        self.decoded = ""

    def push(self, tokens: Sequence[int]) -> str:
        self.ids.extend(int(token) for token in tokens)
        text = self.tokenizer.decode(self.ids, skip_special_tokens=True)
        # Hold back a trailing replacement character from an incomplete
        # multi-byte sequence until the next token completes it.
        stable = text[:-1] if text.endswith("\ufffd") else text
        delta = stable[len(self.decoded):]
        self.decoded = stable
        return delta


class LiveComparison:
    """Persistent two-GPU runtime. Requests are serialized by a lock."""

    def __init__(self, args: argparse.Namespace) -> None:
        import torch
        from router.research.real_kv_transfer.mapper import load_mapper_artifact
        from router.research.real_kv_transfer.modeling import (
            PinnedCheckpoint,
            QwenRotaryAdapter,
            load_pinned_checkpoint,
        )
        from router.research.real_kv_transfer.qwen3_speculative_greedy_benchmark import (
            HfGreedyBackend,
        )
        from router.research.real_kv_transfer.residual_rollout import (
            _source_cache_rope_for_device,
        )

        if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
            raise RuntimeError("two visible CUDA GPUs are required")
        self.torch = torch
        self.args = args
        draft_bundle = load_pinned_checkpoint(
            PinnedCheckpoint(DRAFT_MODEL, DRAFT_REVISION),
            torch_dtype="bfloat16",
            device_map={"": args.draft_device},
            local_files_only=True,
        )
        target_bundle = load_pinned_checkpoint(
            PinnedCheckpoint(TARGET_MODEL, TARGET_REVISION),
            torch_dtype="bfloat16",
            device_map={"": args.target_device},
            local_files_only=True,
        )
        draft_bundle.model.eval().requires_grad_(False)
        target_bundle.model.eval().requires_grad_(False)
        self.draft_bundle = draft_bundle
        self.target_bundle = target_bundle
        self.mapper = load_mapper_artifact(
            args.mapper, device=args.target_device, dtype=torch.bfloat16
        )
        self.draft_backend = HfGreedyBackend(
            draft_bundle.model, torch=torch, device=args.draft_device
        )
        self.target_backend = HfGreedyBackend(
            target_bundle.model, torch=torch, device=args.target_device
        )
        source_rope = QwenRotaryAdapter(draft_bundle.model)
        self.target_rope = QwenRotaryAdapter(target_bundle.model)
        self.mapping_source_rope = _source_cache_rope_for_device(
            source_model=draft_bundle.model,
            target_model=target_bundle.model,
            source_rope=source_rope,
            target_rope=self.target_rope,
            source_device=args.draft_device,
            target_device=args.target_device,
        )
        self.lock = threading.Lock()

    def _chat_prompt(self, prompt: str) -> str:
        return self.target_bundle.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

    # ------------------------------------------------------------------
    # Streaming generation primitives
    # ------------------------------------------------------------------

    def _stream_native(
        self,
        *,
        backend: Any,
        state: Any,
        tokenizer: Any,
        max_new_tokens: int,
        eos: int | None,
        prefill_ms: float,
        arm_started: float,
        emit_delta: Callable[[str], None],
    ) -> dict[str, Any]:
        decoder = _StreamDecoder(tokenizer)
        produced = 0
        first_token_at: float | None = None
        decode_started = time.perf_counter()
        while produced < max_new_tokens:
            token = state.next_token
            produced += 1
            if first_token_at is None:
                first_token_at = time.perf_counter()
            delta = decoder.push([token])
            if delta:
                emit_delta(delta)
            if (eos is not None and token == eos) or produced >= max_new_tokens:
                break
            state = backend.advance(state, token)
        decode_ms = (time.perf_counter() - decode_started) * 1000.0
        total_ms = (time.perf_counter() - arm_started) * 1000.0
        return {
            "output": decoder.decoded,
            "generated_tokens": produced,
            "ttft_ms": prefill_ms + ((first_token_at or decode_started) - decode_started) * 1000.0,
            "decode_ms": decode_ms,
            "total_ms": total_ms,
            "decode_tokens_per_second": produced / (decode_ms / 1000.0) if decode_ms > 0 else None,
        }

    def _stream_speculative(
        self,
        *,
        draft_state: Any,
        verifier_state: Any,
        max_new_tokens: int,
        eos: int | None,
        setup_ms: float,
        arm_started: float,
        emit_delta: Callable[[str], None],
    ) -> dict[str, Any]:
        from router.research.real_kv_transfer.qwen3_speculative_greedy_benchmark import (
            _synchronize_backend,
            greedy_accept,
        )

        draft = self.draft_backend
        verifier = self.target_backend
        decoder = _StreamDecoder(self.target_bundle.tokenizer)
        output: list[int] = []
        proposed = accepted = 0
        width = MINIMUM_PROPOSAL_LENGTH
        first_token_at: float | None = None
        decode_started = time.perf_counter()

        def commit(tokens: Sequence[int]) -> None:
            nonlocal first_token_at
            output.extend(int(token) for token in tokens)
            if first_token_at is None:
                first_token_at = time.perf_counter()
            delta = decoder.push(tokens)
            if delta:
                emit_delta(delta)

        while len(output) < max_new_tokens:
            authoritative = verifier_state.next_token
            if draft_state.next_token != authoritative:
                # Known-next-token fast path: the verifier already disagrees.
                commit([authoritative])
                if (eos is not None and authoritative == eos) or len(output) >= max_new_tokens:
                    break
                draft_state = draft.advance(draft_state, authoritative)
                verifier_state = verifier.advance(verifier_state, authoritative)
                continue
            block = min(width, max_new_tokens - len(output))
            draft_base = draft_state.length
            verifier_base = verifier_state.length
            proposals = draft.propose(draft_state, block)
            proposed += len(proposals.tokens)
            verified = verifier.verify(verifier_state, proposals.tokens)
            decision = greedy_accept(proposals.tokens, verified.predictions)
            block_commit = decision.committed[: max_new_tokens - len(output)]
            full_block = decision.all_accepted and len(decision.committed) == len(proposals.tokens)
            if full_block and len(block_commit) < max_new_tokens - len(output):
                block_commit = tuple(block_commit) + (verified.state.next_token,)
            accepted_original = 0
            for committed, proposal in zip(block_commit, proposals.tokens, strict=False):
                if committed != proposal:
                    break
                accepted_original += 1
            accepted += accepted_original
            commit(block_commit)
            if accepted_original == block:
                width = min(PROPOSAL_LENGTH, max(block + 1, block * 2))
            elif accepted_original == 0:
                width = max(MINIMUM_PROPOSAL_LENGTH, block // 2)
            else:
                width = max(MINIMUM_PROPOSAL_LENGTH, min(PROPOSAL_LENGTH, accepted_original + 1))
            if eos is not None and eos in block_commit:
                break
            if len(output) >= max_new_tokens:
                break
            verifier_state = _synchronize_backend(
                verifier, verified.state, verifier_base, proposals.tokens, block_commit
            )
            draft_state = _synchronize_backend(
                draft, proposals.state, draft_base, proposals.tokens, block_commit
            )
        decode_ms = (time.perf_counter() - decode_started) * 1000.0
        total_ms = (time.perf_counter() - arm_started) * 1000.0
        produced = len(output)
        return {
            "output": decoder.decoded,
            "generated_tokens": produced,
            "ttft_ms": setup_ms + ((first_token_at or decode_started) - decode_started) * 1000.0,
            "decode_ms": decode_ms,
            "total_ms": total_ms,
            "decode_tokens_per_second": produced / (decode_ms / 1000.0) if decode_ms > 0 else None,
            "acceptance": {
                "proposed": proposed,
                "accepted": accepted,
                "rate": accepted / proposed if proposed else None,
                "label": "approximate mapped-verifier agreement",
            },
        }

    # ------------------------------------------------------------------
    # Request entry points
    # ------------------------------------------------------------------

    def stream_compare(self, request: dict[str, Any], emit: Callable[[dict[str, Any]], None]) -> None:
        torch = self.torch
        from router.research.real_kv_transfer.qwen3_speculative_greedy_benchmark import (
            _mapped_states,
            _tokenize,
            _token_ids,
        )

        text = self._chat_prompt(request["prompt"])
        max_new_tokens = request["max_new_tokens"]
        with self.lock, torch.inference_mode():
            request_started = time.perf_counter()
            draft_ids = _tokenize(
                self.draft_bundle.tokenizer, text, torch=torch, device=self.args.draft_device
            )
            target_ids = _tokenize(
                self.target_bundle.tokenizer, text, torch=torch, device=self.args.target_device
            )
            if _token_ids(draft_ids) != _token_ids(target_ids):
                raise ValueError("draft and target token IDs differ")
            # The confirmed operating point repairs the newest 32 prompt tokens.
            # Short prompts cannot leave a mapped prefix, so clamp the repair
            # width instead of rejecting the request.
            prompt_prefix = int(draft_ids.shape[-1]) - 1
            repair_tokens = min(REPAIR_SUFFIX_TOKENS, max(0, prompt_prefix - 1))
            eos = self.target_bundle.tokenizer.eos_token_id
            prompt_tokens = int(draft_ids.shape[-1])
            emit({
                "event": "start",
                "arms": list(ARM_ORDER),
                "prompt_tokens": prompt_tokens,
                "evidence_scope": {"live_demo_only": True, "benchmark_evidence": False},
            })

            def delta_sender(arm: str) -> Callable[[str], None]:
                return lambda text_delta: emit({"event": "delta", "arm": arm, "text": text_delta})

            # Arm 1: native 4B.
            emit({"event": "arm_start", "arm": "native_4b"})
            arm_started = time.perf_counter()
            started = time.perf_counter()
            state = self.draft_backend.prefill(draft_ids)
            prefill_ms = (time.perf_counter() - started) * 1000.0
            stats = self._stream_native(
                backend=self.draft_backend,
                state=state,
                tokenizer=self.draft_bundle.tokenizer,
                max_new_tokens=max_new_tokens,
                eos=eos,
                prefill_ms=prefill_ms,
                arm_started=arm_started,
                emit_delta=delta_sender("native_4b"),
            )
            stats["precision"] = "bfloat16"
            emit({"event": "arm_done", "arm": "native_4b", "stats": stats})

            # Arm 2: mapped 4B -> 32B approximate speculative.
            emit({"event": "arm_start", "arm": "mapped_4b_to_32b_speculative"})
            arm_started = time.perf_counter()
            mapped_draft, mapped_target, mapped_timing = _mapped_states(
                draft_backend=self.draft_backend,
                target_backend=self.target_backend,
                draft_ids=draft_ids,
                cache_source_backend=None,
                cache_source_ids=None,
                mapper=self.mapper,
                source_rope=self.mapping_source_rope,
                target_rope=self.target_rope,
                target_device=self.args.target_device,
                torch=torch,
                mapping_mode=MAPPING_MODE,
                repair_suffix_tokens=repair_tokens,
            )
            setup_ms = (time.perf_counter() - arm_started) * 1000.0
            stats = self._stream_speculative(
                draft_state=mapped_draft,
                verifier_state=mapped_target,
                max_new_tokens=max_new_tokens,
                eos=eos,
                setup_ms=setup_ms,
                arm_started=arm_started,
                emit_delta=delta_sender("mapped_4b_to_32b_speculative"),
            )
            stats["precision"] = {"draft": "bfloat16", "target": "fp8-e4m3"}
            stats["phases_ms"] = {**mapped_timing, "mapped_setup_total": setup_ms}
            emit({"event": "arm_done", "arm": "mapped_4b_to_32b_speculative", "stats": stats})

            # Arm 3: native 32B FP8.
            emit({"event": "arm_start", "arm": "native_32b"})
            arm_started = time.perf_counter()
            started = time.perf_counter()
            state = self.target_backend.prefill(target_ids)
            prefill_ms = (time.perf_counter() - started) * 1000.0
            stats = self._stream_native(
                backend=self.target_backend,
                state=state,
                tokenizer=self.target_bundle.tokenizer,
                max_new_tokens=max_new_tokens,
                eos=eos,
                prefill_ms=prefill_ms,
                arm_started=arm_started,
                emit_delta=delta_sender("native_32b"),
            )
            stats["precision"] = "fp8-e4m3"
            emit({"event": "arm_done", "arm": "native_32b", "stats": stats})
            emit({
                "event": "done",
                "request_wall_ms": (time.perf_counter() - request_started) * 1000.0,
                "configuration": {
                    "mapping_mode": MAPPING_MODE,
                    "repair_suffix_tokens": repair_tokens,
                    "proposal_schedule": "adaptive",
                    "proposal_length": PROPOSAL_LENGTH,
                    "minimum_proposal_length": MINIMUM_PROPOSAL_LENGTH,
                },
            })

    def compare(self, request: dict[str, Any]) -> dict[str, Any]:
        arms: dict[str, dict[str, Any]] = {}
        meta: dict[str, Any] = {}

        def emit(event: dict[str, Any]) -> None:
            if event["event"] == "arm_done":
                arms[event["arm"]] = event["stats"]
            elif event["event"] == "done":
                meta.update(event)
            elif event["event"] == "start":
                meta["prompt_tokens"] = event["prompt_tokens"]

        self.stream_compare(request, emit)
        return {
            "schema_version": "qwen3-live-text-comparison/v2",
            "evidence_scope": {
                "live_demo_only": True,
                "benchmark_evidence": False,
                "reason": (
                    "Interactive prompts with EOS stopping are outside the frozen "
                    "benchmark protocol; native 32B here is FP8 rather than the "
                    "campaign's BF16 arm."
                ),
            },
            "request": {"max_new_tokens": request["max_new_tokens"], "serialized_execution": True},
            "prompt_tokens": meta.get("prompt_tokens"),
            "configuration": meta.get("configuration"),
            "arms": arms,
            "pins": {
                "draft": {"model": DRAFT_MODEL, "revision": DRAFT_REVISION},
                "target": {"model": TARGET_MODEL, "revision": TARGET_REVISION},
                "mapper_path": str(self.args.mapper),
            },
            "request_wall_ms": meta.get("request_wall_ms"),
        }


class Handler(BaseHTTPRequestHandler):
    server_version = "Qwen3LiveTextComparison/2.0"

    ALLOWED_ORIGINS = {
        "http://localhost:4321",
        "http://127.0.0.1:4321",
    }

    def _cors_headers(self) -> None:
        origin = self.headers.get("Origin")
        if origin in self.ALLOWED_ORIGINS:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")

    def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, separators=(",", ":")).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self._cors_headers()
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:
        origin = self.headers.get("Origin")
        if origin not in self.ALLOWED_ORIGINS:
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "origin not allowed"})
            return
        self.send_response(HTTPStatus.NO_CONTENT)
        self.send_header("Access-Control-Allow-Origin", origin)
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Max-Age", "600")
        self.send_header("Vary", "Origin")
        self.end_headers()

    def do_GET(self) -> None:
        if self.path != "/healthz":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            return
        self._send_json(
            HTTPStatus.OK,
            {
                "status": "ready",
                "loopback_only": True,
                "benchmark_evidence": False,
                "streaming": True,
                "arms": list(ARM_ORDER),
            },
        )

    def _read_request(self) -> dict[str, Any]:
        content_type = self.headers.get("Content-Type", "").split(";", 1)[0].strip()
        if content_type != "application/json":
            raise ValueError("Content-Type must be application/json")
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > MAX_BODY_BYTES:
            raise ValueError("request body must be non-empty and at most 256 KiB")
        return validate_request(json.loads(self.rfile.read(length)))

    def do_POST(self) -> None:
        if self.path == "/v1/compare":
            try:
                payload = self._read_request()
                result = self.server.runtime.compare(payload)  # type: ignore[attr-defined]
                self._send_json(HTTPStatus.OK, result)
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001 - surfaced to the caller
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
            return
        if self.path == "/v1/compare/stream":
            try:
                payload = self._read_request()
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self._cors_headers()
            self.end_headers()

            def emit(event: dict[str, Any]) -> None:
                self.wfile.write(json.dumps(event, separators=(",", ":")).encode() + b"\n")
                self.wfile.flush()

            try:
                self.server.runtime.stream_compare(payload, emit)  # type: ignore[attr-defined]
            except BrokenPipeError:
                pass
            except Exception as exc:  # noqa: BLE001 - surfaced to the caller
                try:
                    emit({"event": "error", "message": str(exc)})
                except BrokenPipeError:
                    pass
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

    def log_message(self, fmt: str, *args: Any) -> None:
        print(f"{self.client_address[0]} - {fmt % args}", flush=True)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8010)
    parser.add_argument("--mapper", type=Path, default=DEFAULT_MAPPER)
    parser.add_argument("--draft-device", default="cuda:0")
    parser.add_argument("--target-device", default="cuda:1")
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("--port must be from 1 to 65535")
    return args


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    runtime = LiveComparison(args)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    server.runtime = runtime  # type: ignore[attr-defined]
    print(f"Qwen3 live text comparison ready at http://127.0.0.1:{args.port}", flush=True)
    print("Live demo only. It does not create benchmark evidence.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
