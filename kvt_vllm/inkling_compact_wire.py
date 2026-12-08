"""Bounded little-endian FP32 compact feature frame, no tensor serialization.

Transport authenticates the endpoint (dedicated SSH-forwarded loopback HTTP).
This format hashes the actual compact bytes and binds every field to the
requested source identity, positions and fresh nonce. It never carries full
cache rows, convolution histories, native head snapshots or target rank files.
"""
from __future__ import annotations

import hashlib
import json
import struct
import sys
import time

from kvt_vllm.inkling_compact_shared import FORMAT, slots
from kvt_vllm.inkling_transfer import atomic_write, digest
from kvt_vllm.inkling_worker import _require

WIRE_FORMAT = "inkling-pooled-fp32-wire-v1"
MAX_HEADER = 1024 * 1024
MAX_PAYLOAD = 16 * 1024 * 1024


def encoded_header(arena, nonce, deployment):
    _require(sys.byteorder == "little", "wire FP32 requires little-endian host")
    _require(len(nonce) == 32 and all(c in "0123456789abcdef" for c in nonce), "invalid wire nonce")
    receipts = [arena.ready("source", rank) for rank in range(arena.config["identity"]["world"])]
    _require(len({r["request_id"] for r in receipts}) == 1, "source TP request mismatch")
    value = dict(format=WIRE_FORMAT, nonce=nonce, deployment_sha256=deployment, arena=arena.config,
                 rank_receipts=receipts, embeddings_receipt=arena.ready("embeddings"),
                 payload_sha256=hashlib.sha256(arena.buffer).hexdigest())
    header = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    _require(len(header) <= MAX_HEADER and 0 < arena.config["bytes"] <= MAX_PAYLOAD, "compact payload exceeds wire bound")
    return struct.pack("!Q", len(header)) + header


def write_payload(arena, output):
    for start in range(0, arena.config["bytes"], 1024 * 1024):
        output.write(arena.buffer[start:start + 1024 * 1024])


def read_exact(stream, count):
    parts, remaining = [], count
    while remaining:
        value = stream.read(remaining)
        _require(bool(value), "compact wire ended early")
        parts.append(value)
        remaining -= len(value)
    return b"".join(parts)


def receive_frame(stream, arena, *, nonce, deployment, content_length):
    """Import into a fresh local mmap; publish original source proofs LAST.

    The source generation is preserved verbatim, including immutable ready
    receipts. No local fabricated capture receipt replaces the donor proof.
    A truncated/corrupted stream leaves no completion records and cannot map.
    """
    _require(sys.byteorder == "little" and type(content_length) is int
             and 8 < content_length <= 8 + MAX_HEADER + MAX_PAYLOAD, "invalid compact wire length")
    _require(not list(arena.directory.glob("*.ready.json")) and not list(arena.directory.glob("*.writing")),
             "wire destination must be fresh")
    started = time.perf_counter()
    header_bytes = struct.unpack("!Q", read_exact(stream, 8))[0]
    _require(0 < header_bytes <= MAX_HEADER, "invalid compact wire header size")
    header = json.loads(read_exact(stream, header_bytes))
    _require(header["format"] == WIRE_FORMAT and header["nonce"] == nonce
             and header["deployment_sha256"] == deployment, "wire nonce/deployment mismatch")
    remote = header["arena"]
    expected = arena.config
    _require(remote.get("format") == FORMAT and set(remote) == set(expected), "wire arena schema differs")
    _require(all(remote[k] == expected[k] for k in expected if k != "generation"), "wire source identity/positions/layout differ")
    generation = remote["generation"]
    _require(isinstance(generation, str) and len(generation) == 32
             and all(c in "0123456789abcdef" for c in generation), "invalid source generation")
    _, size = slots(remote)
    _require(size <= MAX_PAYLOAD and content_length == 8 + header_bytes + size, "wire payload extent differs")
    receipts = header["rank_receipts"]
    _require(len(receipts) == remote["identity"]["world"]
             and [r["rank"] for r in receipts] == list(range(len(receipts))), "wire TP ranks incomplete")
    # Validate proofs against the actual donor generation before accepting any
    # completion records; failure cannot expose a partially imported request.
    arena.config = remote
    for role, rank, receipt in [("source", r["rank"], r) for r in receipts] + [("embeddings", 0, header["embeddings_receipt"])]:
        entry = arena._entry(role, rank)
        _require(all(receipt.get(k) == v for k, v in entry.items()) and receipt.get("sha256") == digest(entry)
                 and isinstance(receipt.get("request_id"), str) and receipt["request_id"], "wire capture proof differs")
    _require(len({r["request_id"] for r in receipts}) == 1, "wire TP captured different requests")
    actual = hashlib.sha256()
    for start in range(0, size, 1024 * 1024):
        chunk = read_exact(stream, min(1024 * 1024, size - start))
        arena.buffer[start:start + len(chunk)] = chunk
        actual.update(chunk)
    _require(actual.hexdigest() == header["payload_sha256"], "compact payload SHA256 mismatch")
    # Content-Length is exact; a response with trailing bytes is not accepted.
    _require(not stream.read(1), "compact wire has trailing bytes")
    atomic_write(arena.directory / "arena.json", remote)
    for receipt in receipts:
        atomic_write(arena.directory / f"source.{receipt['rank']}.ready.json", receipt)
    atomic_write(arena.directory / "embeddings.0.ready.json", header["embeddings_receipt"])
    return dict(format=WIRE_FORMAT, received_body_bytes=content_length, pooled_tensor_bytes=size,
                frame_header_bytes=8 + header_bytes, payload_sha256=actual.hexdigest(),
                source_generation=generation, receive_and_verify_ms=(time.perf_counter() - started) * 1000,
                byte_scope="actual HTTP response body; excludes HTTP headers, SSH/TCP/IP overhead",
                tensor_serialization=False, full_source_cache_export=False)
