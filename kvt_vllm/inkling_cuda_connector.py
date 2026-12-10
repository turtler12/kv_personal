"""Pinned Inkling connector using request-scoped accelerator memory handles."""

from kvt_vllm.inkling_cuda_arena import DeviceArena
from kvt_vllm.inkling_live import LivePlans
from kvt_vllm.inkling_live_connector import InklingLiveConnector
from kvt_vllm.inkling_transfer import artifact_name


class DevicePlans(LivePlans):
    def arena(self, artifact):
        artifact_name({"inkling_artifact": artifact})
        if artifact not in self.arenas:
            self.arenas[artifact] = DeviceArena(self.root / artifact)
        return self.arenas[artifact]

    def release_views(self):
        for arena in self.arenas.values():
            arena.close()
        self.arenas.clear()


class InklingDeviceConnector(InklingLiveConnector):
    transport_name = "cuda-ipc"

    def __init__(self, vllm_config, role, kv_cache_config):
        super().__init__(vllm_config, role, kv_cache_config)
        self.plans = DevicePlans(self.root, self.identity, self.world)

    def start_load_kv(self, forward_context, **kwargs):
        try:
            super().start_load_kv(forward_context, **kwargs)
        finally:
            self.plans.release_views()

    def wait_for_save(self):
        try:
            super().wait_for_save()
        finally:
            self.plans.release_views()
