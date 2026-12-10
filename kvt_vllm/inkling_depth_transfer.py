"""Selector-free CUDA IPC transfer with trained 6/12/24/48-visit donor contracts."""

import hashlib
import inspect
import json
from pathlib import Path

from kvt_vllm import inkling_fixed_tail_device as device
from kvt_vllm import inkling_fixed_tail_fast as fast
from kvt_vllm.inkling_early_donor import EndOfFeatures
from kvt_vllm.inkling_live import LiveMapper
from kvt_vllm.inkling_transfer import digest, file_digest
from kvt_vllm.inkling_worker import _require

DEPTHS = {6, 12, 24, 48}
SCOPE = "trained-depth-full-state-cuda-ipc-v1"
MODEL_SHA256 = "56ee5d67f7db0a585566eb508633756d2842fa6fb575ecc3c90c3b5acc040ae6"


def neighbors(source, target, visit, depth):
    _require(depth in DEPTHS and len(source) == len(target) == 48, "unsupported logical depth/layout")
    choices = [i for i, state in enumerate(source[:depth]) if state["type"] == target[visit]["type"]]
    _require(bool(choices), "no compatible donor attention type")
    ordered = sorted(choices, key=lambda i: (abs(i / 47 - visit / 47), i))[:2]
    return ordered if len(ordered) == 2 else ordered * 2


def implementation_digest():
    return digest([device.implementation_digest(), file_digest(Path(__file__))])


class DepthWorker(device.DeviceEmbeddingWorker):
    def inkling_depth_mode(self, depth):
        _require(type(depth) is int and depth in DEPTHS, "unsupported donor depth")
        model = self.model_runner.get_model()
        inner = model.model
        if not getattr(self, "depth_hook_installed", False):
            _require(
                type(inner).__name__ == "Inkling2LoopModel"
                and not inner.aux_hidden_state_layers
                and hashlib.sha256(Path(inspect.getfile(type(inner))).read_bytes()).hexdigest() == MODEL_SHA256,
                "unknown donor loop implementation",
            )
            native_forward, native_visit = inner.forward, inner._run_layer

            def visit(i, p, *args, **kwargs):
                logical = model.text_config.layer_visit_ids(i)[p]
                _require(logical == len(self.depth_current_visits), "donor visit order changed")
                result = native_visit(i, p, *args, **kwargs)
                self.depth_current_visits.append(logical)
                if self.active_depth < 48 and logical == self.active_depth - 1:
                    raise EndOfFeatures()
                return result

            def forward(positions, inputs_embeds):
                self.depth_current_visits = []
                try:
                    result = native_forward(positions, inputs_embeds)
                except EndOfFeatures:
                    # Only feature-capture requests may use the unused sampler output.
                    result = inputs_embeds
                _require(self.depth_current_visits == list(range(self.active_depth)), "donor executed wrong depth")
                self.depth_steps.append(dict(tokens=len(positions), visits=self.active_depth))
                return result

            inner._run_layer, inner.forward = visit, forward
            self.depth_hook_installed = True
        self.active_depth, self.depth_steps = depth, []

    def inkling_depth_steps(self):
        return self.depth_steps


def validate_steps(traces, world, tokens, depth):
    _require(
        len(traces) == world
        and all(trace and sum(step["tokens"] for step in trace) == tokens
                and all(step["visits"] == depth and step["tokens"] > 0 for step in trace) for trace in traces),
        "capture did not execute the declared visits for every original token",
    )
    return traces


class Service(device.Service):
    scope = SCOPE

    def configure_settings(self, settings, role):
        super().configure_settings(settings, role)
        settings["worker_extension_cls"] = "kvt_vllm.inkling_depth_transfer.DepthWorker"

    def implementation_digest(self):
        return implementation_digest()

    def request(self, route, body, emit):
        if self.role != "mini" or route not in {"/capture", "/native-mini"}:
            return super().request(route, body, emit)
        # A native Mini control must never inherit a feature-only early exit.
        depth = 48 if route == "/native-mini" else json.loads(
            (self.root / body["artifact"] / "arena.json").read_text()
        )["source_visit_limit"]
        _require(depth in DEPTHS, "unsupported capture depth")
        self.llm.collective_rpc("inkling_depth_mode", args=(depth,))
        result = fast.Service.request(self, route, body, emit)
        traces = self.llm.collective_rpc("inkling_depth_steps")
        result["donor_step_trace"] = validate_steps(traces, self.info["identity"]["world"], len(body["input_ids"]), depth)
        return result


class DepthMapper(device.DeviceMapper):
    def expected_neighbors(self, source, target, visit):
        return neighbors(source, target, visit, self.depth)

    def __init__(self, resident, arena, **kwargs):
        self.depth = arena.config.get("source_visit_limit", 48)
        trained = resident.index.get("source_visit_limit", resident.index["run"].get("source_visit_limit", 48))
        _require(self.depth == trained, "donor depth must match trained checkpoint; proxies are rejected")
        self.proxy = False
        LiveMapper.__init__(self, resident, arena, **kwargs)


create_arena = device.create_arena
resident_class = device.resident_class
FastMapper = DepthMapper
reference_check = device.reference_check


def measure(args):
    try:
        return fast.measure(args, create=create_arena, mapper_class=DepthMapper,
                            implementation=implementation_digest, scope=SCOPE, resident_class=resident_class)
    finally:
        device.POOL.clear()


if __name__ == "__main__":
    fast.main(service=Service, measurement=measure)
