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
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import torch

from kvt_vllm.inkling_worker import VERSION, _require


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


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
        _require(all(receipt.get(k) == v for k, v in expected.items()), "rank provenance/prefix/TP mismatch")
        _require(path.stat().st_size == receipt["bytes"] and file_digest(path) == receipt["sha256"],
                 "rank file is truncated or digest mismatched")
        receipts.append(receipt)
    _require(len({receipt["layout_sha256"] for receipt in receipts}) == 1,
             "TP ranks disagree on native visit/slot geometry")
    return receipts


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


class SchedulerPlans:
    def __init__(self, root, identity, world):
        self.root, self.identity, self.world = Path(root), identity, world
        self.loads, self.captures, self.completed_loads = {}, {}, {}

    def matched(self, request, computed):
        params = request.kv_transfer_params or {}
        if params.get("inkling_action") != "load":
            return 0, False
        _require(computed == 0, "native gate requires prefix caching disabled and zero local hits")
        n = request.num_prompt_tokens - 1
        _require(n > 0, "load must leave exactly one native prompt token")
        artifact = artifact_name(params)
        verify_ranks(self.root, artifact, self.identity, n, digest(request.prompt_token_ids[:n]), self.world)
        return n, False

    def allocated(self, request, blocks, external):
        if external == 0:
            return
        params = request.kv_transfer_params or {}
        _require(params.get("inkling_action") == "load" and external == request.num_prompt_tokens - 1,
                 "load must cover exactly N-1 prompt tokens")
        artifact = artifact_name(params)
        token_hash = digest(request.prompt_token_ids[:external])
        receipts = verify_ranks(self.root, artifact, self.identity, external, token_hash, self.world)
        self.loads[request.request_id] = TransferPlan(request.request_id, artifact, external, token_hash,
                                                    tuple(tuple(b.block_id for b in group) for group in blocks.blocks),
                                                    receipts=receipts)

    def finished(self, request, block_ids):
        params = request.kv_transfer_params or {}
        if params.get("inkling_action") == "capture":
            n = request.num_prompt_tokens
            _require(n > 0 and request.num_computed_tokens == n and request.sampling_params.max_tokens == 1,
                     "capture requires prompt-only cache: max_tokens=1 and no decoded token yet")
            artifact = artifact_name(params)
            self.captures[request.request_id] = TransferPlan(request.request_id, artifact, n,
                                                           digest(request.prompt_token_ids),
                                                           tuple(tuple(group) for group in block_ids))
            return True, {"inkling_capture": artifact, "prefix_length": n}
        load = self.completed_loads.pop(request.request_id, None)
        return False, ({"inkling_loaded": load.artifact, "injected_tokens": load.prefix_length,
                        "native_prompt_tokens": load.native_tokens} if load else None)

    def drain(self, scheduler_output):
        loads, captures = self.loads, self.captures
        for req_id, load in loads.items():
            _require(scheduler_output.num_scheduled_tokens.get(req_id) == 1,
                     "load step must schedule exactly one native token")
            load.native_tokens = 1
        self.completed_loads.update(loads)
        self.loads, self.captures = {}, {}
        return loads, captures
