"""Selector-free trained-depth transfer with fused, fully retained native states."""

import json
from pathlib import Path

from kvt_vllm import inkling_depth_transfer as depth
from kvt_vllm import inkling_fixed_tail_fast as fast
from kvt_vllm.inkling_cuda_arena import POOL
from kvt_vllm.inkling_transfer import digest, file_digest

SCOPE = "trained-depth-full-state-fused-cuda-ipc-v1"
create_arena = depth.create_arena
resident_class = depth.resident_class
FastMapper = depth.FastMapper
reference_check = depth.reference_check


def implementation_digest():
    return digest([depth.implementation_digest(), *[
        file_digest(Path(__file__).with_name(name)) for name in
        ("inkling_fused_transfer.py", "inkling_fused_connector.py", "inkling_fused_io.py",
         "inkling_fused_copy_kernels.py")]])


class Service(depth.Service):
    scope = SCOPE

    def implementation_digest(self):
        return implementation_digest()

    def configure_settings(self, settings, role):
        super().configure_settings(settings, role)
        settings["kv_transfer_config"].update(kv_connector="InklingFusedConnector",
                                            kv_connector_module_path="kvt_vllm.inkling_fused_connector")

    def request(self, route, body, emit):
        result = super().request(route, body, emit)
        if route in {"/capture", "/head-capture"}:
            result["capture_profiles"] = [json.loads(
                (self.root / body["artifact"] / f"source.{rank}.profile.json").read_text()
            ) for rank in range(self.info["identity"]["world"])]
        return result


def measure(args):
    try:
        return fast.measure(args, create=create_arena, mapper_class=FastMapper,
                            implementation=implementation_digest, scope=SCOPE, resident_class=resident_class)
    finally:
        POOL.clear()


if __name__ == "__main__":
    fast.main(service=Service, measurement=measure)
