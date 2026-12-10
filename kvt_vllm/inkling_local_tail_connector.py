"""Feature-only original-position tail execution, with explicit unavailable states."""

from dataclasses import dataclass, field

from vllm.utils.gpu_sync_debug import gpu_sync_allowed

from kvt_vllm.inkling_connector import InklingMetadata
from kvt_vllm.inkling_fused_connector import InklingFusedConnector
from kvt_vllm.inkling_local_tail import TailPlans, export_local_features, zero_initial_history
from kvt_vllm.inkling_transfer import atomic_write, digest
from kvt_vllm.inkling_worker import _require, tables_from_groups


@dataclass
class TailMetadata(InklingMetadata):
    tail_steps: dict = field(default_factory=dict)


class InklingLocalTailConnector(InklingFusedConnector):
    def __init__(self, vllm_config, role, kv_cache_config):
        super().__init__(vllm_config, role, kv_cache_config)
        self.plans = TailPlans(self.root, self.identity, self.world)

    def build_connector_meta(self, scheduler_output):
        loads, captures, tails = self.plans.drain_tail(scheduler_output)
        return TailMetadata(loads=loads, captures=captures, tail_steps=tails)

    def start_load_kv(self, forward_context, **kwargs):
        metadata = self._get_connector_metadata()
        _require(isinstance(metadata, TailMetadata), 'local tail scheduler metadata differs')
        super().start_load_kv(forward_context, **kwargs)
        for step in metadata.tail_steps.values():
            _require(list(kwargs.get('request_ids', ())) == [step.request_id]
                     and kwargs.get('num_tokens') == step.native_stop-step.native_start,
                     'local tail worker schedule differs')
            if step.initialize:
                tables = tables_from_groups(self._kv_cache_config, step.block_ids)
                with gpu_sync_allowed():
                    zero_initial_history(self.bridge, tables, step.prefix_length)

    def wait_for_save(self):
        local, ordinary = {}, {}
        for rid, plan in self.capture_now.items():
            arena = self.plans.arena(plan.artifact)
            (local if 'local_tail' in arena.config else ordinary)[rid] = plan
        self.capture_now = ordinary
        super().wait_for_save()
        try:
            for plan in local.values():
                arena = self.plans.arena(plan.artifact)
                _require(arena.config['source']['identity'] == self.identity
                         and arena.config['length'] == plan.prefix_length
                         and arena.config['prefix_sha256'] == plan.prefix_sha256,
                         'local feature capture ownership differs')
                tables = tables_from_groups(self._kv_cache_config, plan.block_ids)
                arena.claim('source', self.bridge.rank)
                with gpu_sync_allowed():
                    export_local_features(self.bridge, tables, arena)
                atomic_write(arena.directory/f'source.{self.bridge.rank}.profile.json',
                             dict(rank=self.bridge.rank, local_tail=arena.config['local_tail'],
                                  feature_policy_sha256=digest(arena.config['local_tail']),
                                  full_global_cache_available=False))
                arena.publish('source', self.bridge.rank, plan.request_id)
                self.saved.add(plan.request_id)
        finally:
            self.plans.release_views()
