"""CUDA IPC connector with bit-preserving grouped native-page copies."""

from vllm.utils.gpu_sync_debug import gpu_sync_allowed

from kvt_vllm.inkling_connector import InklingMetadata
from kvt_vllm.inkling_cuda_connector import InklingDeviceConnector
from kvt_vllm.inkling_fused_io import move
from kvt_vllm.inkling_transfer import atomic_write, observe_native_suffix
from kvt_vllm.inkling_worker import _require, tables_from_groups


class InklingFusedConnector(InklingDeviceConnector):
    transport_name = "cuda-ipc-fused-pages"

    def start_load_kv(self, forward_context, **kwargs):
        try:
            metadata = self._get_connector_metadata()
            _require(isinstance(metadata, InklingMetadata) and self.bridge is not None,
                     "fused connector is not initialized")
            for plan in metadata.loads.values():
                arena = self.plans.arena(plan.artifact)
                _require(arena.config["target"]["identity"] == self.identity, "receiver identity differs")
                receipt = arena.ready("target", self.bridge.rank)
                _require(receipt == plan.receipts[self.bridge.rank], "completion changed since scheduling")
                trace = observe_native_suffix(plan, receipt, self.loaded_progress.get(plan.request_id),
                                              kwargs.get("num_tokens"), kwargs.get("request_ids", ()))
                if plan.restore:
                    tables = tables_from_groups(self._kv_cache_config, plan.block_ids)
                    with gpu_sync_allowed():
                        trace["fused_restore"] = move(self.bridge, tables, arena, role="target", restore=True)
                trace.update(identity=self.identity, rank=self.bridge.rank, transport=self.transport_name,
                             generation=arena.config["generation"], rank_digest_scope=receipt["digest_scope"])
                atomic_write(self.root / f"{plan.artifact}.loaded.rank{self.bridge.rank}.json", trace)
                self.loaded_progress[plan.request_id] = trace
            self.capture_now = metadata.captures
        finally:
            self.plans.release_views()

    def wait_for_save(self):
        try:
            for plan in self.capture_now.values():
                arena = self.plans.arena(plan.artifact)
                _require(arena.config["source"]["identity"] == self.identity
                         and arena.config["length"] == plan.prefix_length
                         and arena.config["prefix_sha256"] == plan.prefix_sha256,
                         "source identity/prefix differs")
                tables = tables_from_groups(self._kv_cache_config, plan.block_ids)
                arena.claim("source", self.bridge.rank)
                with gpu_sync_allowed():
                    profile = move(self.bridge, tables, arena, role="source", restore=False)
                atomic_write(arena.directory / f"source.{self.bridge.rank}.profile.json", profile)
                arena.publish("source", self.bridge.rank, plan.request_id)
                self.saved.add(plan.request_id)
            self.capture_now = {}
        finally:
            self.plans.release_views()
