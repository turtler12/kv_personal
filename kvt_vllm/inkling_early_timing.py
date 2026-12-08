"""Batch-one cold timing for the real first-24-visit Mini feature path and full Small decoder."""

import json
from functools import partial
from pathlib import Path

import torch

from kvt_vllm import inkling_compact_fast_timing as fast
from kvt_vllm import inkling_compact_timing as base
from kvt_vllm.inkling_compact_shared_rpc import CompactSharedWorker
from kvt_vllm.inkling_early_donor import EarlyWorker
from kvt_vllm.inkling_transfer import digest, file_digest
from kvt_vllm.inkling_worker import _require

VISITS = [5, 11, 17, 23]
SCOPE = fast.SCOPE + "-first24-features"


def implementation_sha():
    return digest(
        [
            fast.implementation_sha(),
            file_digest(__file__),
            file_digest(Path(__file__).with_name("inkling_early_donor.py")),
        ]
    )


class EarlyFastWorker(EarlyWorker, CompactSharedWorker):
    pass


class Service(fast.Service):
    scope = SCOPE

    def configure_settings(self, settings, role):
        super().configure_settings(settings, role)
        if role == "mini":
            settings["worker_extension_cls"] = "kvt_vllm.inkling_early_timing.EarlyFastWorker"

    def implementation_digest(self):
        return implementation_sha()

    def request(self, route, body, emit):
        if route != "/capture":
            return super().request(route, body, emit)
        self.llm.collective_rpc("inkling_early_mode", args=(True,))

        result = super().request(route, body, emit)
        steps = self.llm.collective_rpc("inkling_early_steps")
        _require(
            steps and len({digest(row) for row in steps}) == 1
            and all(s["visits"] == 24 for s in steps[0])
            and sum(s["tokens"] for s in steps[0]) == len(body["input_ids"]),
            "unverified feature-only donor depth",
        )
        return dict(result, executed_donor_visits=24, donor_prefill_steps=steps[0])


class EarlyPooled(fast.ResidentPooled):
    def __init__(self, checkpoint, mini, small, device):
        super().__init__(checkpoint, mini, small, device)
        path = Path("/early24")
        idx = json.loads((path / "index.json").read_text())
        _require(
            idx["complete"] and idx["pinned_base_sha256"] == self.checkpoint_sha256 and idx["global_visits"] == VISITS,
            "different base or early projection",
        )
        for k, ref in idx["weights"].items():
            f = path / ref["path"]
            _require(file_digest(f) == ref["sha256"], "different early weights")
            v, s = k.split(".")
            self.weights[int(v), s] = (ref["source_visits"], torch.load(f, weights_only=True).to(self.device))
        _require(all(set(ns) <= set(VISITS) for ns, _ in self.weights.values()), "mapper needs uncomputed states")
        self.checkpoint_sha256 = digest([self.checkpoint_sha256, file_digest(path / "index.json")])
        self.adapter_id = digest([self.adapter_id, file_digest(path / "index.json")])
        self.resident_bytes = sum(w.numel() * w.element_size() for _, w in self.weights.values())

    def source_neighbors(self, visit):
        return [23, 17] if visit >= 29 else super().source_neighbors(visit)


def measure(a):
    fn = partial(
        fast.measure_one, scope=SCOPE, source_visits=VISITS, evidence_policy=dict(name="first24-wide", visits=VISITS)
    )
    return base.measure(a, mapper_class=EarlyPooled, measure_fn=fn, scope=SCOPE, implementation=implementation_sha)


if __name__ == "__main__":
    base.main(service_class=Service, measure_fn=measure, description=__doc__)
