"""Pool before source pages are released; restore target shared compact views."""
from vllm.utils.gpu_sync_debug import gpu_sync_allowed

from kvt_vllm.inkling_compact_shared import PooledArena, pool_native_cache
from kvt_vllm.inkling_connector import InklingNativeConnector
from kvt_vllm.inkling_live_connector import InklingLiveConnector
from kvt_vllm.inkling_worker import _require, tables_from_groups


class CompactSourceConnector(InklingNativeConnector):
    bounded_source = False

    def wait_for_save(self):
        for plan in self.capture_now.values():
            arena = PooledArena(self.root / plan.artifact)
            _require(arena.config["identity"] == self.identity and arena.config["length"] == plan.prefix_length
                     and arena.config["prefix_sha256"] == plan.prefix_sha256, "pooled capture identity differs")
            with gpu_sync_allowed():
                pool_native_cache(self.bridge, tables_from_groups(self._kv_cache_config, plan.block_ids), arena, plan.request_id, bounded=self.bounded_source)
            arena.close()
            self.saved.add(plan.request_id)
        self.capture_now = {}


class BoundedSourceConnector(CompactSourceConnector):
    bounded_source = True


class CompactTargetConnector(InklingLiveConnector):
    # Small's 12-token native opening remains freshly computed and serialized.
    # Its final compact injection uses LivePlans + mmap restore, without .pt IO.
    wait_for_save = InklingNativeConnector.wait_for_save
