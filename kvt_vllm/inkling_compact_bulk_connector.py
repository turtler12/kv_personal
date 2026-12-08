"""Opt-in packed native head capture with target-only bulk restored pages."""

import json

from vllm.utils.gpu_sync_debug import gpu_sync_allowed

from kvt_vllm.inkling_compact_parallel_connector import PackedHeadConnector
from kvt_vllm.inkling_compact_target import TARGET_FORMAT, TargetArena, restore_packed
from kvt_vllm.inkling_connector import InklingMetadata
from kvt_vllm.inkling_live import Arena, LivePlans
from kvt_vllm.inkling_transfer import artifact_name, atomic_write, observe_native_suffix
from kvt_vllm.inkling_worker import _require, tables_from_groups


class TargetPlans(LivePlans):
    def arena(self, artifact):
        artifact_name({"inkling_artifact": artifact})
        if artifact not in self.arenas:
            directory = self.root / artifact
            fmt = json.loads((directory / "arena.json").read_text())["format"]
            self.arenas[artifact] = (TargetArena if fmt == TARGET_FORMAT else Arena)(directory)
        return self.arenas[artifact]


class BulkTargetConnector(PackedHeadConnector):
    def __init__(self, vllm_config, role, kv_cache_config):
        super().__init__(vllm_config, role, kv_cache_config)
        self.plans = TargetPlans(self.root, self.identity, self.world)

    def start_load_kv(self, forward_context, **kwargs):
        metadata = self._get_connector_metadata()
        _require(isinstance(metadata, InklingMetadata) and self.bridge is not None, "bulk connector uninitialized")
        for plan in metadata.loads.values():
            arena = self.plans.arena(plan.artifact)
            _require(
                isinstance(arena, TargetArena) and arena.config["target"]["identity"] == self.identity,
                "bulk target identity differs",
            )
            receipt = arena.ready("target", self.bridge.rank)
            _require(receipt == plan.receipts[self.bridge.rank], "target completion changed after scheduling")
            trace = observe_native_suffix(
                plan,
                receipt,
                self.loaded_progress.get(plan.request_id),
                kwargs.get("num_tokens"),
                kwargs.get("request_ids", ()),
            )
            if plan.restore:
                tables = tables_from_groups(self._kv_cache_config, plan.block_ids)
                with gpu_sync_allowed():
                    trace["bulk_restore"] = restore_packed(self.bridge, arena, tables, receipt["request_id"])
            elif plan.request_id in self.loaded_progress:
                trace["bulk_restore"] = self.loaded_progress[plan.request_id]["bulk_restore"]
            trace.update(
                identity=self.identity,
                rank=self.bridge.rank,
                transport="shared-memory",
                generation=arena.config["generation"],
                rank_digest_scope=receipt["digest_scope"],
            )
            atomic_write(self.root / f"{plan.artifact}.loaded.rank{self.bridge.rank}.json", trace)
            self.loaded_progress[plan.request_id] = trace
        self.capture_now = metadata.captures
