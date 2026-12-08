"""Fresh native opening in shared memory, with same-forward bitwise audit.

The audit is deliberately charged inside cold TTFT. No head amortization,
extra native forward, serialized tensor snapshot or tensor hash is used.
"""
from __future__ import annotations

import time
from contextlib import contextmanager
from pathlib import Path

import torch

from kvt_vllm import inkling_compact_fast_timing as fast
from kvt_vllm import inkling_compact_timing as base
from kvt_vllm.inkling_live import Arena, capture_into
from kvt_vllm.inkling_training import STATES
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from kvt_vllm.inkling_worker import _require

SCOPE = "compact-wide-gpu-pooled-fresh-head-arena-audited-v1"


def implementation_sha():
    return digest({"fast": fast.implementation_sha(), **{name: file_digest(Path(__file__).with_name(name))
        for name in ("inkling_compact_head_timing.py", "inkling_compact_head_connector.py")}})


def capture_audited(bridge, tables, arena, request_id):
    """Capture and compare all retained tensors before native pages are freed."""
    began = time.perf_counter()
    capture_into(bridge, tables, arena, request_id)
    captured = time.perf_counter()
    reference = bridge.export_request(tables, arena.config["length"], request_id=request_id)
    shared = arena.snapshot("source", bridge.rank, request_id)
    for key in ("format", "runtime", "rank", "world", "request_id", "prefix_length", "signature"):
        _require(reference[key] == shared[key], "head snapshot metadata differs")
    checked, elements = 0, 0
    for expected, actual in zip(reference["states"], shared["states"], strict=True):
        _require((expected["kv_start"], expected["conv_start"]) == (actual["kv_start"], actual["conv_start"]),
                 "native head positions differ")
        for state in STATES:
            left, right = expected["groups"][state], actual["groups"][state]
            _require(left.dtype == right.dtype and left.shape == right.shape and torch.equal(left, right),
                     "native head state differs: " + state)
            checked += 1
            elements += left.numel()
    receipt = dict(rank=bridge.rank, generation=arena.config["generation"], request_id=request_id,
                   prefix_sha256=arena.config["prefix_sha256"], prefix_length=arena.config["length"],
                   all_states_bitwise_equal=True, checked_state_tensors=checked, checked_elements=elements,
                   capture_wall_ms=(captured - began) * 1000, reference_audit_wall_ms=(time.perf_counter() - captured) * 1000,
                   audit_charged_inside_client_ttft=True, extra_native_forwards=0, tensor_serialization=False)
    atomic_write(arena.directory / f"head-audit.rank{bridge.rank}.json", receipt)
    return receipt


class Service(fast.Service):
    scope = SCOPE

    def implementation_digest(self):
        return implementation_sha()

    def configure_settings(self, settings, role):
        super().configure_settings(settings, role)
        if role == "small":
            settings["kv_transfer_config"].update(kv_connector="FreshHeadConnector",
                kv_connector_module_path="kvt_vllm.inkling_compact_head_connector")

    def request(self, route, body, emit):
        if route != "/head-capture":
            return super().request(route, body, emit)
        ids, nonce = body["input_ids"], body["nonce"]
        _require(self.role == "small" and body["deployment_sha256"] == self.metadata["deployment_sha256"], "head deployment differs")
        _require(isinstance(nonce, str) and len(nonce) == 32 and all(c in "0123456789abcdef" for c in nonce), "invalid nonce")
        _require(isinstance(ids, list) and len(ids) == 12 and all(type(t) is int and t >= 0 for t in ids), "native head must be twelve real tokens")
        artifact = digest([nonce, "head-arena"])
        signature = base.signature(self.info)
        arena = Arena.create(self.root / artifact, source_identity=self.info["identity"], source_signature=signature,
                             target_identity=self.info["identity"], target_signature=signature, length=len(ids), prefix_sha256=digest(ids))
        try:
            began = time.perf_counter()
            base.pilot.native_generate(self.llm, ids, {}, capture=True,
                transfer={"inkling_action": "capture", "inkling_artifact": artifact})
            deadline = time.monotonic() + 120
            import json
            audits = []
            for rank in range(self.info["identity"]["world"]):
                path = arena.directory / f"head-audit.rank{rank}.json"
                while not path.exists():
                    _require(time.monotonic() < deadline, "head arena audit timeout")
                    time.sleep(0.01)
                audit = json.loads(path.read_text())
                ready = arena.ready("source", rank)
                _require(audit["rank"] == rank and audit["generation"] == arena.config["generation"]
                         and audit["request_id"] == ready["request_id"] and audit["all_states_bitwise_equal"]
                         and audit["prefix_sha256"] == digest(ids), "head audit identity differs")
                audits.append(audit)
            _require(len({r["request_id"] for r in audits}) == 1, "head ranks captured different native requests")
            return dict(artifact=artifact, native_head_tokens=12, reused=False, transport="shared-memory",
                        native_capture_and_audit_wall_ms=(time.perf_counter() - began) * 1000,
                        rank_receipts=[arena.ready("source", rank) for rank in range(len(audits))], audits=audits)
        finally:
            arena.close()


@contextmanager
def head_context(small, receipt, ids, directory):
    arena = Arena(directory / "small" / receipt["artifact"])
    envelopes = []
    try:
        _require(arena.config["source"]["identity"] == small.metadata["identity"]
                 and arena.config["length"] == len(ids) and arena.config["prefix_sha256"] == digest(ids), "head arena provenance differs")
        envelopes = arena.envelopes("source")
        _require(receipt["rank_receipts"] == [arena.ready("source", rank) for rank in range(len(envelopes))], "head arena receipt changed")
        yield envelopes
    finally:
        envelopes.clear()
        arena.close()


def measure_one(*args, **kwargs):
    return fast.measure_one(*args, **kwargs, scope=SCOPE, head_context=head_context)


def measure(args):
    _require(str(args.directory).startswith("/dev/shm/"), "head arena requires shared tmpfs")
    return base.measure(args, mapper_class=fast.ResidentPooled, measure_fn=measure_one,
                        scope=SCOPE, implementation=implementation_sha)


if __name__ == "__main__":
    base.main(service_class=Service, measure_fn=measure, description=__doc__)
