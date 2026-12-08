"""Native head page capture while the scheduler retains ownership."""
from vllm.utils.gpu_sync_debug import gpu_sync_allowed

from kvt_vllm.inkling_compact_head_timing import capture_audited
from kvt_vllm.inkling_live_connector import InklingLiveConnector
from kvt_vllm.inkling_worker import _require, tables_from_groups


class FreshHeadConnector(InklingLiveConnector):
    def wait_for_save(self):
        for plan in self.capture_now.values():
            arena = self.plans.arena(plan.artifact)
            _require(arena.config["source"]["identity"] == self.identity
                     and arena.config["length"] == plan.prefix_length
                     and arena.config["prefix_sha256"] == plan.prefix_sha256, "native head capture identity differs")
            with gpu_sync_allowed():
                capture_audited(self.bridge, tables_from_groups(self._kv_cache_config, plan.block_ids), arena, plan.request_id)
            self.saved.add(plan.request_id)
        self.capture_now = {}
