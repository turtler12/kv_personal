"""Packed, byte-audited native head handoff before HMA page release."""

from vllm.utils.gpu_sync_debug import gpu_sync_allowed

from kvt_vllm.inkling_compact_parallel_timing import capture_packed_head
from kvt_vllm.inkling_live_connector import InklingLiveConnector
from kvt_vllm.inkling_worker import _require, tables_from_groups


class PackedHeadConnector(InklingLiveConnector):
    def wait_for_save(self):
        for plan in self.capture_now.values():
            arena = self.plans.arena(plan.artifact)
            _require(
                arena.config["source"]["identity"] == self.identity
                and arena.config["length"] == plan.prefix_length
                and arena.config["prefix_sha256"] == plan.prefix_sha256,
                "native head identity differs",
            )
            with gpu_sync_allowed():
                capture_packed_head(
                    self.bridge, tables_from_groups(self._kv_cache_config, plan.block_ids), arena, plan.request_id
                )
            self.saved.add(plan.request_id)
        self.capture_now = {}
