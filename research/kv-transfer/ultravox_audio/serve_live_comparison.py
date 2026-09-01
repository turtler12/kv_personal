#!/usr/bin/env python3
"""Loopback-only live Ultravox 8B / 70B-to-8B / 70B audio comparison.

This is a live demo, not a benchmark runner. It keeps the campaign's NF4 70B
source on cuda:0 and BF16 8B target on cuda:1, so the native-70B arm is also
NF4. That makes all three real paths feasible on two H100s without model
swapping, but it is not the campaign's BF16 native-70B benchmark arm.

The API accepts JSON at POST /v1/compare:
  {"audio_b64": "...", "max_new_tokens": 128, "system_prompt": "..."}
It binds only to 127.0.0.1. Use an SSH local forward rather than changing the
bind address. Responses explicitly mark themselves as non-benchmark evidence.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import hashlib
import io
import json
import threading
import time
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Sequence

MAX_BODY_BYTES = 32 * 1024 * 1024
MAX_AUDIO_BYTES = 24 * 1024 * 1024
DEFAULT_MAPPER = Path.home() / (
    "ultravox_campaign/overnight-audio-20260831/selected-nf4-mapper.safetensors"
)
EXPECTED_MAPPER_SHA256 = "5686dfff0435e406e10b813dd38282aba5217235c5f44ef0abd0a4d66ca30b30"
DEFAULT_RESIDUAL = Path.home() / (
    "ultravox_campaign/overnight-audio-20260831/"
    "70b-8b-kl-anchor020-scale015/checkpoint.pt"
)
EXPECTED_RESIDUAL_SHA256 = "472f1b3bb2ba85f6792198cdda57b73c0ba46b654712274ca6872a320b007ef4"
DEFAULT_SYSTEM_PROMPT = "Listen carefully to the audio and respond helpfully and concisely."


def _bounded_int(payload: dict[str, Any], name: str, default: int, low: int, high: int) -> int:
    value = payload.get(name, default)
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ValueError(f"{name} must be an integer from {low} to {high}")
    return value


def validate_request(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("request body must be a JSON object")
    encoded = payload.get("audio_b64")
    if not isinstance(encoded, str) or not encoded:
        raise ValueError("audio_b64 must be a non-empty base64 string")
    if len(encoded) > ((MAX_AUDIO_BYTES + 2) // 3) * 4 + 4:
        raise ValueError("decoded audio must be at most 24 MiB")
    try:
        audio_bytes = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("audio_b64 is not valid base64") from exc
    if not audio_bytes or len(audio_bytes) > MAX_AUDIO_BYTES:
        raise ValueError("decoded audio must be non-empty and at most 24 MiB")
    prompt = payload.get("system_prompt", DEFAULT_SYSTEM_PROMPT)
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 4_000:
        raise ValueError("system_prompt must be a non-empty string of at most 4,000 characters")
    return {
        "audio_bytes": audio_bytes,
        "system_prompt": prompt.strip(),
        "max_new_tokens": _bounded_int(payload, "max_new_tokens", 128, 1, 512),
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()




class _StreamDecoder:
    """Incrementally decode token IDs into text deltas."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.ids = []
        self.decoded = ""

    def push(self, tokens):
        self.ids.extend(int(token) for token in tokens)
        text = self.tokenizer.decode(self.ids, skip_special_tokens=True)
        stable = text[:-1] if text.endswith("\ufffd") else text
        delta = stable[len(self.decoded):]
        self.decoded = stable
        return delta


def _stream_greedy(*, backend, state, tokenizer, max_new_tokens, eos, emit_delta):
    """Greedy decode that emits text deltas. Returns (token_ids, decode_seconds)."""
    import time as _time

    decoder = _StreamDecoder(tokenizer)
    produced = []
    started = _time.perf_counter()
    while len(produced) < max_new_tokens:
        token = state.next_token
        produced.append(int(token))
        delta = decoder.push([token])
        if delta and emit_delta is not None:
            emit_delta(delta)
        if (eos is not None and token == eos) or len(produced) >= max_new_tokens:
            break
        state = backend.advance(state, token)
    return produced, _time.perf_counter() - started, decoder.decoded

class LiveComparison:
    """Persistent two-GPU runtime. Requests are serialized by the HTTP server."""

    def __init__(self, args: argparse.Namespace) -> None:
        import torch
        from router.research.real_kv_transfer.mapper import load_mapper_artifact, pack_linear_mapper
        from router.research.real_kv_transfer.modeling import QwenRotaryAdapter
        from router.research.real_kv_transfer.qwen3_speculative_greedy_benchmark import HfGreedyBackend
        from router.research.real_kv_transfer.ultravox_70b_to_8b_benchmark import (
            ModelSpec,
            RotaryModuleAdapter,
            SOURCE_BACKBONE,
            SOURCE_BACKBONE_REVISION,
            SOURCE_MODEL,
            SOURCE_REVISION,
            TARGET_BACKBONE,
            TARGET_BACKBONE_REVISION,
            TARGET_MODEL,
            TARGET_REVISION,
            _load_wrapper,
            _validate_decoder_geometry,
            validate_mapper,
        )

        if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
            raise RuntimeError("two visible CUDA GPUs are required")
        actual_sha = _sha256(args.mapper)
        if actual_sha != args.mapper_sha256:
            raise RuntimeError(
                f"mapper checksum mismatch: expected {args.mapper_sha256}, got {actual_sha}"
            )
        residual_sha = _sha256(args.residual)
        if residual_sha != args.residual_sha256:
            raise RuntimeError(
                f"residual checksum mismatch: expected {args.residual_sha256}, got {residual_sha}"
            )
        source_spec = ModelSpec(
            args.source_model or SOURCE_MODEL,
            args.source_revision or SOURCE_REVISION,
            args.source_backbone or SOURCE_BACKBONE,
            args.source_backbone_revision or SOURCE_BACKBONE_REVISION,
            "cuda:0",
        )
        target_spec = ModelSpec(
            args.target_model or TARGET_MODEL,
            args.target_revision or TARGET_REVISION,
            args.target_backbone or TARGET_BACKBONE,
            args.target_backbone_revision or TARGET_BACKBONE_REVISION,
            "cuda:1",
        )
        load_args = argparse.Namespace(
            local_files_only=args.local_files_only,
            attn_implementation=args.attn_implementation,
        )
        mapper = load_mapper_artifact(args.mapper, device="cpu")
        selected = validate_mapper(
            mapper,
            argparse.Namespace(
                source_revision=source_spec.revision,
                target_revision=target_spec.revision,
            ),
        )
        self.torch = torch
        self.args = args
        self.mapper = mapper
        self.selected = selected
        self.packed = pack_linear_mapper(mapper, device="cuda:1", dtype=torch.bfloat16)
        from evaluate_prospective_voicebench import _load_residual

        self.residual, self.residual_metadata = _load_residual(
            args.residual,
            torch=torch,
            device="cuda:1",
            mapper_digest=mapper.digest(),
            campaign={
                "source": (source_spec.model, source_spec.revision),
                "target": (target_spec.model, target_spec.revision),
                "residual_geometry": (32, 8, 128),
            },
        )
        self.source = _load_wrapper(
            source_spec, torch=torch, source_quantization="nf4", args=load_args
        )
        self.target = _load_wrapper(
            target_spec, torch=torch, source_quantization=None, args=load_args
        )
        _validate_decoder_geometry(self.source, layers=80, expected_head_dim=128, label="source")
        _validate_decoder_geometry(self.target, layers=32, expected_head_dim=128, label="target")
        self.source_backend = HfGreedyBackend(
            self.source.model.language_model, torch=torch, device="cuda:0"
        )
        self.target_backend = HfGreedyBackend(
            self.target.model.language_model, torch=torch, device="cuda:1"
        )
        self.source_rope = RotaryModuleAdapter(
            self.source.model.language_model.model.rotary_emb,
            torch=torch,
            device="cuda:1",
        )
        self.target_rope = QwenRotaryAdapter(self.target.model.language_model)
        self.mapper_sha256 = actual_sha
        self.residual_sha256 = residual_sha
        self.lock = threading.Lock()

    def _sync(self, *devices: str) -> None:
        from router.research.real_kv_transfer.ultravox_speculative_greedy_benchmark import _sync

        _sync(self.torch, *devices)

    def _timed(self, devices: Sequence[str], call: Callable[[], Any]) -> tuple[Any, float]:
        self._sync(*devices)
        started = time.perf_counter()
        value = call()
        self._sync(*devices)
        return value, (time.perf_counter() - started) * 1000.0

    @staticmethod
    def _prompt(processor: Any, system_prompt: str) -> str:
        return processor.tokenizer.apply_chat_template(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": "<|audio|>"},
            ],
            add_generation_prompt=True,
            tokenize=False,
        )

    def _native(
        self,
        loaded: Any,
        backend: Any,
        *,
        audio: Any,
        sampling_rate: int,
        system_prompt: str,
        device: str,
        max_new_tokens: int,
        precision: str,
        emit_delta: Any | None = None,
    ) -> dict[str, Any]:
        from router.research.real_kv_transfer.qwen3_speculative_greedy_benchmark import DecodeState, run_native_greedy
        from router.research.real_kv_transfer.ultravox_70b_to_8b_benchmark import _source_prefix

        wall = time.perf_counter()
        prefix, boundary, _, phases = _source_prefix(
            loaded.model,
            loaded.processor,
            audio=audio,
            sampling_rate=sampling_rate,
            text=self._prompt(loaded.processor, system_prompt),
            torch=self.torch,
            device=device,
        )
        state, phases["boundary_decode"] = self._timed(
            (device,), lambda: backend.advance(DecodeState(prefix.cache, boundary, prefix.length), boundary)
        )
        ttft_ms = (time.perf_counter() - wall) * 1000.0
        eos = loaded.processor.tokenizer.eos_token_id
        self._sync(device)
        decode_wall = time.perf_counter()
        ids, _, _decoded = _stream_greedy(
            backend=backend,
            state=state,
            tokenizer=loaded.processor.tokenizer,
            max_new_tokens=max_new_tokens,
            eos=eos,
            emit_delta=emit_delta,
        )
        self._sync(device)
        decode_ms = (time.perf_counter() - decode_wall) * 1000.0
        total_ms = (time.perf_counter() - wall) * 1000.0
        return {
            "precision": precision,
            "output": loaded.processor.tokenizer.decode(ids, skip_special_tokens=True),
            "token_ids": list(ids),
            "generated_tokens": len(ids),
            "prefix_cache_tokens": prefix.length,
            "ttft_ms": ttft_ms,
            "decode_ms": decode_ms,
            "total_ms": total_ms,
            "decode_tokens_per_second": len(ids) / (decode_ms / 1000.0) if decode_ms else None,
            "phases_ms": phases,
        }

    def compare(self, request: dict[str, Any], emit: Any | None = None) -> dict[str, Any]:
        def _event(payload: dict[str, Any]) -> None:
            if emit is not None:
                emit(payload)

        import soundfile as sf
        from router.research.real_kv_transfer.cache_adapter import create_dynamic_cache
        from router.research.real_kv_transfer.qwen3_speculative_greedy_benchmark import DecodeState, run_native_greedy
        from router.research.real_kv_transfer.ultravox_70b_to_8b_benchmark import (
            _source_prefix,
            selected_cache_to_device,
        )
        from evaluate_prospective_voicebench import _apply_residual

        audio, sampling_rate = sf.read(
            io.BytesIO(request["audio_bytes"]), dtype="float32", always_2d=False
        )
        if getattr(audio, "ndim", 1) == 2:
            audio = audio.mean(axis=1)
        if len(audio) == 0 or sampling_rate <= 0:
            raise ValueError("audio file contains no decodable samples")
        max_new_tokens = request["max_new_tokens"]
        system_prompt = request["system_prompt"]
        with self.lock:
            request_started = time.perf_counter()
            _event({"event": "arm_start", "arm": "native_8b"})
            native8 = self._native(
                self.target,
                self.target_backend,
                audio=audio,
                sampling_rate=sampling_rate,
                system_prompt=system_prompt,
                device="cuda:1",
                max_new_tokens=max_new_tokens,
                precision="bfloat16",
                emit_delta=(lambda text: _event({"event": "delta", "arm": "native_8b", "text": text})) if emit else None,
            )
            _event({"event": "arm_done", "arm": "native_8b", "stats": native8})

            _event({"event": "arm_start", "arm": "transferred_70b_to_8b"})
            source_wall = time.perf_counter()
            source_prefix, boundary, _, source_phases = _source_prefix(
                self.source.model,
                self.source.processor,
                audio=audio,
                sampling_rate=sampling_rate,
                text=self._prompt(self.source.processor, system_prompt),
                torch=self.torch,
                device="cuda:0",
            )
            source_prefill_total_ms = (time.perf_counter() - source_wall) * 1000.0

            transfer_wall = time.perf_counter()
            transferred, cache_transfer_ms = self._timed(
                ("cuda:0", "cuda:1"),
                lambda: selected_cache_to_device(
                    source_prefix.cache,
                    self.selected,
                    device="cuda:1",
                    dtype=self.torch.bfloat16,
                ),
            )
            positions = self.torch.arange(
                source_prefix.length, device="cuda:1", dtype=self.torch.long
            )
            mapped, mapping_ms = self._timed(
                ("cuda:1",),
                lambda: self.packed.map(
                    transferred,
                    positions=positions,
                    source_rope=self.source_rope,
                    target_rope=self.target_rope,
                ),
            )
            mapped, residual_ms = self._timed(
                ("cuda:1",),
                lambda: _apply_residual(
                    mapped,
                    self.residual,
                    feature_mode=self.residual_metadata["feature_mode"],
                    transferred_source=transferred,
                    mapper=self.mapper,
                    positions=positions,
                    source_rope=self.source_rope,
                    target_rope=self.target_rope,
                ),
            )
            mapped_cache, materialize_ms = self._timed(
                ("cuda:1",),
                lambda: create_dynamic_cache(tuple((layer.keys, layer.values) for layer in mapped)),
            )
            transfer_state, transfer_boundary_ms = self._timed(
                ("cuda:1",),
                lambda: self.target_backend.advance(
                    DecodeState(mapped_cache, boundary, source_prefix.length), boundary
                ),
            )
            receiver_ms = (time.perf_counter() - transfer_wall) * 1000.0
            transfer_ttft_ms = source_prefill_total_ms + receiver_ms
            self._sync("cuda:1")
            transfer_decode_wall = time.perf_counter()
            transfer_ids, _, _ = _stream_greedy(
                backend=self.target_backend,
                state=transfer_state,
                tokenizer=self.target.processor.tokenizer,
                max_new_tokens=max_new_tokens,
                eos=self.target.processor.tokenizer.eos_token_id,
                emit_delta=(lambda text: _event({"event": "delta", "arm": "transferred_70b_to_8b", "text": text})) if emit else None,
            )
            self._sync("cuda:1")
            transfer_decode_ms = (time.perf_counter() - transfer_decode_wall) * 1000.0
            transferred_arm = {
                "precision": {
                    "source": "bitsandbytes-nf4-double-quant-bfloat16-compute",
                    "target": "bfloat16",
                },
                "transport": "in-memory selected layers cuda:0 to cuda:1",
                "output": self.target.processor.tokenizer.decode(
                    transfer_ids, skip_special_tokens=True
                ),
                "token_ids": list(transfer_ids),
                "generated_tokens": len(transfer_ids),
                "prefix_cache_tokens": source_prefix.length,
                "ttft_ms": transfer_ttft_ms,
                "decode_ms": transfer_decode_ms,
                "total_ms": transfer_ttft_ms + transfer_decode_ms,
                "decode_tokens_per_second": (
                    len(transfer_ids) / (transfer_decode_ms / 1000.0)
                    if transfer_decode_ms
                    else None
                ),
                "phases_ms": {
                    **source_phases,
                    "selected_cache_transfer": cache_transfer_ms,
                    "packed_centered_mapping": mapping_ms,
                    "task_aligned_residual": residual_ms,
                    "target_cache_materialization": materialize_ms,
                    "target_boundary_decode": transfer_boundary_ms,
                },
            }
            _event({"event": "arm_done", "arm": "transferred_70b_to_8b", "stats": transferred_arm})
            _event({"event": "arm_start", "arm": "native_70b"})
            native70_state, native70_boundary_ms = self._timed(
                ("cuda:0",),
                lambda: self.source_backend.advance(
                    DecodeState(source_prefix.cache, boundary, source_prefix.length), boundary
                ),
            )
            native70_ttft_ms = source_prefill_total_ms + native70_boundary_ms
            self._sync("cuda:0")
            native70_decode_wall = time.perf_counter()
            native70_ids, _, _ = _stream_greedy(
                backend=self.source_backend,
                state=native70_state,
                tokenizer=self.source.processor.tokenizer,
                max_new_tokens=max_new_tokens,
                eos=self.source.processor.tokenizer.eos_token_id,
                emit_delta=(lambda text: _event({"event": "delta", "arm": "native_70b", "text": text})) if emit else None,
            )
            self._sync("cuda:0")
            native70_decode_ms = (time.perf_counter() - native70_decode_wall) * 1000.0
            native70 = {
                "precision": "bitsandbytes-nf4-double-quant-bfloat16-compute",
                "output": self.source.processor.tokenizer.decode(
                    native70_ids, skip_special_tokens=True
                ),
                "token_ids": list(native70_ids),
                "generated_tokens": len(native70_ids),
                "prefix_cache_tokens": source_prefix.length,
                "ttft_ms": native70_ttft_ms,
                "decode_ms": native70_decode_ms,
                "total_ms": native70_ttft_ms + native70_decode_ms,
                "decode_tokens_per_second": (
                    len(native70_ids) / (native70_decode_ms / 1000.0)
                    if native70_decode_ms
                    else None
                ),
                "phases_ms": {**source_phases, "boundary_decode": native70_boundary_ms},
            }

            _event({"event": "arm_done", "arm": "native_70b", "stats": native70})
            return {
                "schema_version": "ultravox-live-comparison/v1",
                "evidence_scope": {
                    "live_demo_only": True,
                    "benchmark_evidence": False,
                    "reason": (
                        "User-supplied audio and request-style EOS stopping are outside the frozen "
                        "held-out benchmark protocol; native 70B is NF4 rather than benchmark BF16."
                    ),
                },
                "audio": {
                    "sha256": hashlib.sha256(request["audio_bytes"]).hexdigest(),
                    "sampling_rate": sampling_rate,
                    "duration_seconds": len(audio) / sampling_rate,
                },
                "request": {
                    "max_new_tokens": max_new_tokens,
                    "system_prompt": system_prompt,
                    "serialized_execution": True,
                    "source_prefill_shared_between_native_70b_and_transfer": True,
                },
                "arms": {
                    "native_8b": native8,
                    "transferred_70b_to_8b": transferred_arm,
                    "native_70b": native70,
                },
                "pins": {
                    "source": asdict(self.source.spec),
                    "target": asdict(self.target.spec),
                    "mapper_path": str(self.args.mapper),
                    "mapper_sha256": self.mapper_sha256,
                    "mapper_digest": self.mapper.digest(),
                    "selected_source_layers": list(self.selected),
                    "residual_path": str(self.args.residual),
                    "residual_sha256": self.residual_sha256,
                    "residual_metadata": self.residual_metadata,
                },
                "request_wall_ms": (time.perf_counter() - request_started) * 1000.0,
                "latency_note": (
                    "Per-arm GPU-synchronized warm-model timings exclude model loading and HTTP "
                    "upload. Native 70B and transfer each include the measured shared source prefill."
                ),
            }


class Handler(BaseHTTPRequestHandler):
    server_version = "UltravoxLiveComparison/1.0"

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
                "arms": ["native_8b", "transferred_70b_to_8b", "native_70b"],
            },
        )

    def _read_request(self) -> dict[str, Any]:
        content_type = self.headers.get("Content-Type", "").split(";", 1)[0].strip()
        if content_type != "application/json":
            raise ValueError("Content-Type must be application/json")
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > MAX_BODY_BYTES:
            raise ValueError("request body must be non-empty and at most 32 MiB")
        return validate_request(json.loads(self.rfile.read(length)))

    def do_POST(self) -> None:
        if self.path == "/v1/compare":
            try:
                payload = self._read_request()
                result = self.server.runtime.compare(payload)  # type: ignore[attr-defined]
                self._send_json(HTTPStatus.OK, result)
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:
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
            origin = self.headers.get("Origin")
            if origin in self.ALLOWED_ORIGINS:
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Vary", "Origin")
            self.end_headers()

            def emit(event: dict[str, Any]) -> None:
                self.wfile.write(json.dumps(event, separators=(",", ":")).encode() + b"\n")
                self.wfile.flush()

            try:
                result = self.server.runtime.compare(payload, emit)  # type: ignore[attr-defined]
                emit({"event": "done", "request_wall_ms": result.get("request_wall_ms")})
            except BrokenPipeError:
                pass
            except Exception as exc:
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
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--mapper", type=Path, default=DEFAULT_MAPPER)
    parser.add_argument("--mapper-sha256", default=EXPECTED_MAPPER_SHA256)
    parser.add_argument("--residual", type=Path, default=DEFAULT_RESIDUAL)
    parser.add_argument("--residual-sha256", default=EXPECTED_RESIDUAL_SHA256)
    parser.add_argument("--attn-implementation", choices=("sdpa", "eager"), default="sdpa")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--source-model")
    parser.add_argument("--source-revision")
    parser.add_argument("--source-backbone")
    parser.add_argument("--source-backbone-revision")
    parser.add_argument("--target-model")
    parser.add_argument("--target-revision")
    parser.add_argument("--target-backbone")
    parser.add_argument("--target-backbone-revision")
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("--port must be from 1 to 65535")
    return args


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    runtime = LiveComparison(args)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    server.runtime = runtime  # type: ignore[attr-defined]
    print(f"Ultravox live comparison ready at http://127.0.0.1:{args.port}", flush=True)
    print("Live demo only. It does not create benchmark evidence.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
