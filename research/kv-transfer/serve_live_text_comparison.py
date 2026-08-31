#!/usr/bin/env python3
"""Loopback-only live Qwen3 4B / mapped 4B-to-32B speculative / 32B comparison.

This is a live demo, not a benchmark runner. It reuses the B2 campaign's
confirmed operating point (direct nearest-layer KV copy, repair suffix 32,
adaptive proposal schedule 4..24, known-next-token fast path, bonus token)
but serves interactive prompts, so responses explicitly mark themselves as
non-benchmark evidence. The native 32B arm uses the FP8 checkpoint so all
three arms fit next to the resident audio demo on two H100s; the confirmed
benchmark's native-32B arm was BF16.

POST /v1/compare accepts JSON:
  {"prompt": "...", "max_new_tokens": 128}
It binds only to 127.0.0.1. Use an SSH local forward rather than changing the
bind address.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Sequence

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
PROPOSAL_SCHEDULE = "adaptive"
PROPOSAL_GROWTH_FULL_STREAK = 1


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

    def _row(
        self,
        generation: Any,
        *,
        tokenizer: Any,
        prefill_ms: float,
        prompt_tokens: int,
        extras: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        ids = list(generation.token_ids)
        decode_seconds = generation.total_latency_ms / 1000.0
        row = {
            "output": tokenizer.decode(ids, skip_special_tokens=True),
            "generated_tokens": len(ids),
            "prompt_tokens": prompt_tokens,
            "ttft_ms": prefill_ms + generation.ttft_ms,
            "decode_ms": generation.total_latency_ms,
            "total_ms": prefill_ms + generation.total_latency_ms,
            "decode_tokens_per_second": (
                len(ids) / decode_seconds if decode_seconds > 0 else None
            ),
        }
        if extras:
            row.update(extras)
        return row

    def compare(self, request: dict[str, Any]) -> dict[str, Any]:
        torch = self.torch
        from router.research.real_kv_transfer.qwen3_speculative_greedy_benchmark import (
            _mapped_states,
            _tokenize,
            _token_ids,
            run_native_greedy,
            run_speculative_greedy,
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
            if int(draft_ids.shape[-1]) <= REPAIR_SUFFIX_TOKENS + 1:
                raise ValueError(
                    "prompt is too short for the repair-32 mapped arm; add more text"
                )
            eos = self.target_bundle.tokenizer.eos_token_id
            arms: dict[str, dict[str, Any]] = {}

            started = time.perf_counter()
            draft_state = self.draft_backend.prefill(draft_ids)
            draft_prefill_ms = (time.perf_counter() - started) * 1000.0
            generation = run_native_greedy(
                target=self.draft_backend,
                state=draft_state,
                max_new_tokens=max_new_tokens,
                eos_token_id=eos,
            )
            arms["native_4b"] = self._row(
                generation,
                tokenizer=self.draft_bundle.tokenizer,
                prefill_ms=draft_prefill_ms,
                prompt_tokens=int(draft_ids.shape[-1]),
                extras={"precision": "bfloat16", "phases_ms": {"prefill": draft_prefill_ms}},
            )

            started = time.perf_counter()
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
                repair_suffix_tokens=REPAIR_SUFFIX_TOKENS,
            )
            mapped_setup_ms = (time.perf_counter() - started) * 1000.0
            generation = run_speculative_greedy(
                draft=self.draft_backend,
                draft_state=mapped_draft,
                verifier=self.target_backend,
                verifier_state=mapped_target,
                max_new_tokens=max_new_tokens,
                proposal_length=PROPOSAL_LENGTH,
                proposal_schedule=PROPOSAL_SCHEDULE,
                minimum_proposal_length=MINIMUM_PROPOSAL_LENGTH,
                proposal_growth_full_streak=PROPOSAL_GROWTH_FULL_STREAK,
                known_next_token_fast_path=True,
                bonus_token=True,
                eos_token_id=eos,
            )
            arms["mapped_4b_to_32b_speculative"] = self._row(
                generation,
                tokenizer=self.target_bundle.tokenizer,
                prefill_ms=mapped_setup_ms,
                prompt_tokens=int(draft_ids.shape[-1]),
                extras={
                    "precision": {"draft": "bfloat16", "target": "fp8-e4m3"},
                    "acceptance": {
                        "proposed": generation.draft_proposed,
                        "accepted": generation.draft_accepted,
                        "rate": generation.draft_acceptance_rate,
                        "label": "approximate mapped-verifier agreement",
                    },
                    "phases_ms": {**mapped_timing, "mapped_setup_total": mapped_setup_ms},
                },
            )

            started = time.perf_counter()
            target_state = self.target_backend.prefill(target_ids)
            target_prefill_ms = (time.perf_counter() - started) * 1000.0
            generation = run_native_greedy(
                target=self.target_backend,
                state=target_state,
                max_new_tokens=max_new_tokens,
                eos_token_id=eos,
            )
            arms["native_32b"] = self._row(
                generation,
                tokenizer=self.target_bundle.tokenizer,
                prefill_ms=target_prefill_ms,
                prompt_tokens=int(target_ids.shape[-1]),
                extras={"precision": "fp8-e4m3", "phases_ms": {"prefill": target_prefill_ms}},
            )

            return {
                "schema_version": "qwen3-live-text-comparison/v1",
                "evidence_scope": {
                    "live_demo_only": True,
                    "benchmark_evidence": False,
                    "reason": (
                        "Interactive prompts with EOS stopping are outside the frozen "
                        "benchmark protocol; native 32B here is FP8 rather than the "
                        "campaign's BF16 arm."
                    ),
                },
                "request": {
                    "max_new_tokens": max_new_tokens,
                    "serialized_execution": True,
                },
                "configuration": {
                    "mapping_mode": MAPPING_MODE,
                    "repair_suffix_tokens": REPAIR_SUFFIX_TOKENS,
                    "proposal_schedule": PROPOSAL_SCHEDULE,
                    "proposal_length": PROPOSAL_LENGTH,
                    "minimum_proposal_length": MINIMUM_PROPOSAL_LENGTH,
                },
                "arms": arms,
                "pins": {
                    "draft": {"model": DRAFT_MODEL, "revision": DRAFT_REVISION},
                    "target": {"model": TARGET_MODEL, "revision": TARGET_REVISION},
                    "mapper_path": str(self.args.mapper),
                },
                "request_wall_ms": (time.perf_counter() - request_started) * 1000.0,
                "latency_note": (
                    "Warm-model timings exclude model loading and HTTP transport. "
                    "Arms run sequentially on a shared two-GPU runtime."
                ),
            }


class Handler(BaseHTTPRequestHandler):
    server_version = "Qwen3LiveTextComparison/1.0"

    ALLOWED_ORIGINS = {
        "http://localhost:4321",
        "http://127.0.0.1:4321",
    }

    def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, separators=(",", ":")).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        origin = self.headers.get("Origin")
        if origin in self.ALLOWED_ORIGINS:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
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
                "arms": ["native_4b", "mapped_4b_to_32b_speculative", "native_32b"],
            },
        )

    def do_POST(self) -> None:
        if self.path != "/v1/compare":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            return
        try:
            content_type = self.headers.get("Content-Type", "").split(";", 1)[0].strip()
            if content_type != "application/json":
                raise ValueError("Content-Type must be application/json")
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > MAX_BODY_BYTES:
                raise ValueError("request body must be non-empty and at most 256 KiB")
            payload = validate_request(json.loads(self.rfile.read(length)))
            result = self.server.runtime.compare(payload)  # type: ignore[attr-defined]
            self._send_json(HTTPStatus.OK, result)
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except Exception as exc:  # noqa: BLE001 - surfaced to the caller
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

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
