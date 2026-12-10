"""Opt-in same-node connector. Original native/staged connector stays unchanged."""

from vllm.utils.gpu_sync_debug import gpu_sync_allowed

from kvt_vllm.inkling_connector import InklingMetadata, InklingNativeConnector
from kvt_vllm.inkling_live import LivePlans, capture_into
from kvt_vllm.inkling_transfer import atomic_write, observe_native_suffix
from kvt_vllm.inkling_worker import _require, tables_from_groups


class InklingLiveConnector(InklingNativeConnector):
    transport_name = "shared-memory"

    def __init__(self, vllm_config, role, kv_cache_config):
        super().__init__(vllm_config, role, kv_cache_config)
        self.plans = LivePlans(self.root, self.identity, self.world)

    def start_load_kv(self, forward_context, **kwargs):
        metadata = self._get_connector_metadata()
        _require(isinstance(metadata, InklingMetadata) and self.bridge is not None, "live connector is not initialized")
        for plan in metadata.loads.values():
            arena = self.plans.arena(plan.artifact)
            _require(arena.config["target"]["identity"] == self.identity, "live receiver identity differs")
            receipt = arena.ready("target", self.bridge.rank)
            _require(receipt == plan.receipts[self.bridge.rank], "live completion changed since scheduling")
            trace = observe_native_suffix(plan, receipt, self.loaded_progress.get(plan.request_id),
                                          kwargs.get("num_tokens"), kwargs.get("request_ids", ()))
            if plan.restore:
                snapshot = arena.snapshot("target", self.bridge.rank, receipt["request_id"])
                tables = tables_from_groups(self._kv_cache_config, plan.block_ids)
                with gpu_sync_allowed():
                    self.bridge.restore_request(snapshot, tables)
            trace.update(identity=self.identity, rank=self.bridge.rank, transport=getattr(self, "transport_name", "shared-memory"),
                         generation=arena.config["generation"], rank_digest_scope=receipt["digest_scope"])
            atomic_write(self.root / f"{plan.artifact}.loaded.rank{self.bridge.rank}.json", trace)
            self.loaded_progress[plan.request_id] = trace
        self.capture_now = metadata.captures

    def wait_for_save(self):
        for plan in self.capture_now.values():
            arena = self.plans.arena(plan.artifact)
            _require(arena.config["source"]["identity"] == self.identity
                     and arena.config["length"] == plan.prefix_length
                     and arena.config["prefix_sha256"] == plan.prefix_sha256, "live source identity/prefix differs")
            tables = tables_from_groups(self._kv_cache_config, plan.block_ids)
            with gpu_sync_allowed():
                capture_into(self.bridge, tables, arena, plan.request_id)
            self.saved.add(plan.request_id)
        self.capture_now = {}
