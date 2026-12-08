"""CPU-testable plans and verified per-rank files for Inkling's native gate.

No model/backend emulation: actual connector callbacks delegate their scheduling
and file bookkeeping here. A capture holds all scheduler groups until each TP
worker writes a complete rank file and reports completion. Loading is strict:
all rank receipts, bytes, hashes, model/runtime provenance, and prefix token hash
must match before the scheduler claims any externally computed tokens.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from numbers import Integral
from pathlib import Path

import torch

from kvt_vllm.inkling_worker import VERSION, _require


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def prefix_token_hash(tokens, length):
    """Hash a detached Python-int prefix, never a TokenBuffer's repr.

    Pinned vLLM Request stores TokenBuffer(array('i')); its whole-object JSON
    fallback differs from its list-valued slice. Reject coercible non-integers
    and short buffers, and exclude any appended decode/suffix IDs explicitly.
    """
    _require(isinstance(length, Integral) and not isinstance(length, bool) and length >= 0,
             "prefix length must be a nonnegative integer")
    length = int(length)
    _require(not isinstance(tokens, (str, bytes, bytearray, Mapping)) and tokens is not None,
             "prefix tokens must be an integer sequence")
    try:
        _require(len(tokens) >= length, "prefix token buffer is shorter than declared prefix")
        prefix = list(tokens[:length])
    except (TypeError, IndexError) as exc:
        raise ValueError("prefix tokens must be a sized, sliceable integer sequence") from exc
    _require(len(prefix) == length, "prefix token slice length mismatch")
    _require(all(isinstance(token, Integral) and not isinstance(token, bool) and token >= 0 for token in prefix),
             "prefix tokens must contain nonnegative integers")
    return digest([int(token) for token in prefix])


def file_digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def atomic_write(path, value, *, tensor=False):
    path = Path(path)
    temporary = path.with_name(path.name + f".{uuid.uuid4().hex}.tmp")
    try:
        if tensor:
            torch.save(value, temporary)
        else:
            temporary.write_text(json.dumps(value, sort_keys=True) + "\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def artifact_name(params):
    name = params["inkling_artifact"]
    _require(isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,100}", name) is not None,
             "invalid artifact name")
    return name


def rank_paths(root, artifact, rank):
    stem = Path(root) / f"{artifact}.rank{rank}"
    return Path(str(stem) + ".pt"), Path(str(stem) + ".json")


def save_rank(root, artifact, snapshot, identity, prefix_sha256):
    rank, world = snapshot["rank"], snapshot["world"]
    path, receipt_path = rank_paths(root, artifact, rank)
    _require(not path.exists() and not receipt_path.exists(), "capture artifact already exists; use a fresh gate directory")
    envelope = {"identity": identity, "prefix_sha256": prefix_sha256, "snapshot": snapshot}
    atomic_write(path, envelope, tensor=True)
    receipt = {"format": "inkling-rank-complete-v1", "identity": identity, "prefix_sha256": prefix_sha256,
               "prefix_length": snapshot["prefix_length"], "rank": rank, "world": world,
               "layout_sha256": digest(snapshot["signature"]), "bytes": path.stat().st_size, "sha256": file_digest(path)}
    atomic_write(receipt_path, receipt)
    return receipt


def verify_ranks(root, artifact, identity, length, token_hash, world):
    receipts = []
    for rank in range(world):
        path, manifest = rank_paths(root, artifact, rank)
        _require(path.is_file() and manifest.is_file(), f"missing completed TP rank {rank}")
        receipt = json.loads(manifest.read_text())
        expected = {"format": "inkling-rank-complete-v1", "identity": identity, "prefix_sha256": token_hash,
                    "prefix_length": length, "rank": rank, "world": world}
        mismatched = [key for key, value in expected.items() if receipt.get(key) != value]
        if mismatched:
            # Bounded metadata only: no prompt IDs, text, model paths, or identities.
            def safe_metadata(value, *, hashed=False):
                if hashed:
                    return value if isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) else "<invalid hash>"
                return str(int(value))[:24] if isinstance(value, Integral) and not isinstance(value, bool) else "<invalid integer>"
            diagnostic = {"rank": rank, "mismatched_fields": mismatched,
                          "expected_prefix_length": safe_metadata(length),
                          "observed_prefix_length": safe_metadata(receipt.get("prefix_length")),
                          "expected_prefix_sha256": safe_metadata(token_hash, hashed=True),
                          "observed_prefix_sha256": safe_metadata(receipt.get("prefix_sha256"), hashed=True),
                          "expected_world": safe_metadata(world), "observed_world": safe_metadata(receipt.get("world"))}
            raise ValueError("rank provenance/prefix/TP mismatch: " + json.dumps(diagnostic, sort_keys=True))
        _require(path.stat().st_size == receipt["bytes"] and file_digest(path) == receipt["sha256"],
                 "rank file is truncated or digest mismatched")
        receipts.append(receipt)
    _require(len({receipt["layout_sha256"] for receipt in receipts}) == 1,
             "TP ranks disagree on native visit/slot geometry")
    return receipts


def wait_capture_receipts(root, artifact, world, timeout=300):
    """The one-token response can arrive before the connector publishes its files."""
    deadline = time.monotonic() + timeout
    while not all(rank_paths(root, artifact, rank)[1].is_file() for rank in range(world)):
        _require(time.monotonic() < deadline, "timed out waiting for all TP capture receipts")
        time.sleep(0.1)


def load_rank(root, artifact, receipt):
    path, _ = rank_paths(root, artifact, receipt["rank"])
    _require(path.stat().st_size == receipt["bytes"] and file_digest(path) == receipt["sha256"],
             "rank file changed before load")
    envelope = torch.load(path, map_location="cpu", weights_only=True)
    snapshot = envelope["snapshot"]
    _require(envelope["identity"] == receipt["identity"] and envelope["prefix_sha256"] == receipt["prefix_sha256"]
             and snapshot["prefix_length"] == receipt["prefix_length"] and snapshot["rank"] == receipt["rank"]
             and snapshot["world"] == receipt["world"] and snapshot["runtime"] == VERSION
             and digest(snapshot["signature"]) == receipt["layout_sha256"],
             "rank envelope mismatch")
    return snapshot


@dataclass
class TransferPlan:
    request_id: str
    artifact: str
    prefix_length: int
    prefix_sha256: str
    block_ids: tuple[tuple[int, ...], ...]
    native_tokens: int = 0
    receipts: list[dict] = field(default_factory=list)
    prompt_length: int = 0
    native_start: int = 0
    native_stop: int = 0
    restore: bool = True


def load_prefix_length(request):
    params = request.kv_transfer_params or {}
    total = request.num_prompt_tokens
    _require(isinstance(total, Integral) and not isinstance(total, bool), "prompt length must be an integer")
    length = params.get("inkling_prefix_length", int(total) - 1)
    _require(isinstance(length, Integral) and not isinstance(length, bool) and 0 < length < total,
             "load prefix length must leave at least one native prompt token")
    return int(length)


def observe_native_suffix(plan, receipt, previous, observed_tokens, request_ids):
    """Account for a single native prefill chunk; decode never enters this path."""
    _require(plan.prefix_length <= plan.native_start < plan.native_stop <= plan.prompt_length
             and plan.native_stop - plan.native_start == plan.native_tokens,
             "invalid native suffix chunk extent")
    _require(observed_tokens == plan.native_tokens and list(request_ids) == [plan.request_id],
             "worker input batch must contain exactly this request's native suffix chunk")
    identity = {"request_id": plan.request_id, "artifact": plan.artifact,
                "prefix_length": plan.prefix_length, "prefix_sha256": plan.prefix_sha256,
                "rank_sha256": receipt["sha256"], "prompt_length": plan.prompt_length}
    if previous is None:
        _require(plan.restore and plan.native_start == plan.prefix_length, "first suffix chunk must restore the prefix")
        previous = {**identity, "native_prompt_stop": plan.prefix_length, "native_tokens_scheduled": 0,
                    "native_tokens_observed": 0, "native_prefill_chunks": []}
    else:
        _require(not plan.restore and all(previous.get(k) == v for k, v in identity.items()),
                 "suffix continuation changed identity or attempted a second restore")
    _require(previous["native_prompt_stop"] == plan.native_start, "native suffix chunks overlap or skip positions")
    return {**identity, "native_prompt_start": plan.prefix_length, "native_prompt_stop": plan.native_stop,
            "native_tokens_expected": plan.prompt_length - plan.prefix_length,
            "native_tokens_scheduled": previous["native_tokens_scheduled"] + plan.native_tokens,
            "native_tokens_observed": previous["native_tokens_observed"] + int(observed_tokens),
            "prefill_complete": plan.native_stop == plan.prompt_length,
            "native_prefill_chunks": [*previous["native_prefill_chunks"],
                                      {"start": plan.native_start, "stop": plan.native_stop,
                                       "scheduled": plan.native_tokens, "observed": int(observed_tokens),
                                       "restored_prefix": plan.restore}]}


class SchedulerPlans:
    def __init__(self, root, identity, world, *, allow_batched_loads=False):
        self.allow_batched_loads = allow_batched_loads
        self.root, self.identity, self.world = Path(root), identity, world
        self.loads, self.captures, self.completed_loads = {}, {}, {}
        self.requests = {}

    def matched(self, request, computed):
        params = request.kv_transfer_params or {}
        if params.get("inkling_action") != "load":
            return 0, False
        _require(computed == 0, "native gate requires prefix caching disabled and zero local hits")
        n = load_prefix_length(request)
        artifact = artifact_name(params)
        verify_ranks(self.root, artifact, self.identity, n, prefix_token_hash(request.prompt_token_ids, n), self.world)
        return n, False

    def allocated(self, request, blocks, external):
        if external == 0:
            return
        params = request.kv_transfer_params or {}
        _require(params.get("inkling_action") == "load", "external tokens require a load request")
        n = load_prefix_length(request)
        _require(external == n, "load must cover exactly N-1 prompt tokens or the explicit configured prefix")
        _require(request.request_id not in self.loads and request.request_id not in self.completed_loads,
                 "load request was reallocated/preempted; repeated prefix injection is unsupported")
        artifact = artifact_name(params)
        token_hash = prefix_token_hash(request.prompt_token_ids, external)
        receipts = verify_ranks(self.root, artifact, self.identity, external, token_hash, self.world)
        self.loads[request.request_id] = TransferPlan(request.request_id, artifact, external, token_hash,
                                                    tuple(tuple(b.block_id for b in group) for group in blocks.blocks),
                                                    receipts=receipts, prompt_length=int(request.num_prompt_tokens),
                                                    native_start=n, native_stop=n)
        self.requests[request.request_id] = request

    def finished(self, request, block_ids):
        params = request.kv_transfer_params or {}
        if params.get("inkling_action") == "capture":
            n = int(request.num_prompt_tokens)
            _require(n > 0 and request.num_computed_tokens == n and request.sampling_params.max_tokens == 1,
                     "capture requires prompt-only cache: max_tokens=1 and no decoded token yet")
            artifact = artifact_name(params)
            self.captures[request.request_id] = TransferPlan(request.request_id, artifact, n,
                                                           prefix_token_hash(request.prompt_token_ids, n),
                                                           tuple(tuple(group) for group in block_ids))
            return True, {"inkling_capture": artifact, "prefix_length": n}
        load = self.completed_loads.pop(request.request_id, None)
        self.requests.pop(request.request_id, None)
        if load:
            _require(load.native_tokens == load.prompt_length - load.prefix_length,
                     "request finished before its native suffix completed")
        return False, ({"inkling_loaded": load.artifact, "injected_tokens": load.prefix_length,
                        "native_prompt_tokens": load.native_tokens,
                        "internal_request_id": request.request_id} if load else None)

    def drain(self, scheduler_output):
        scheduled = scheduler_output.num_scheduled_tokens
        steps = {}
        active = {**self.completed_loads, **self.loads}
        for req_id, load in active.items():
            if req_id not in scheduled:
                _require(req_id not in self.loads, "new load must schedule a native suffix chunk")
                continue
            request = self.requests[req_id]
            start = int(request.num_computed_tokens)
            expected = load.prefix_length + load.native_tokens
            _require(start >= expected, "native suffix request was preempted or replayed")
            if expected == load.prompt_length:
                continue  # Only prompt tokens count; generated-token decoding stays native.
            count = int(scheduled[req_id])
            if load.prompt_length - load.prefix_length == 1:
                _require(count == 1, "load step must schedule exactly one native token")
            _require(start == expected and count > 0 and start + count <= load.prompt_length,
                     "native suffix skipped positions or scheduled decode tokens during prefill")
            _require(self.allow_batched_loads or len(scheduled) == 1, "native suffix requires a single request per worker step")
            stop = start + count
            steps[req_id] = replace(load, native_tokens=count, native_start=start, native_stop=stop,
                                    restore=start == load.prefix_length)
        # Mutate cumulative counters only after every scheduled chunk was validated.
        for req_id, step in steps.items():
            active[req_id].native_tokens += step.native_tokens
            active[req_id].native_stop = step.native_stop
        self.completed_loads = active
        captures = self.captures
        self.loads, self.captures = {}, {}
        return steps, captures
