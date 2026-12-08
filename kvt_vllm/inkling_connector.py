"""Dedicated synchronous native Inkling self-handoff connector, pinned vLLM only.

Use ``python -m kvt_vllm.inkling_gate`` on a dedicated deployment. Never attach
this development gate to a live service. It deliberately blocks on file IO and
GPU copies and is not a latency implementation. Capture requests hold all HMA
groups until every TP rank acknowledges its atomic file; load requests restore
all groups before the native prompt suffix, including chunked prefill. Model weights/kernels are unchanged.
"""

from __future__ import annotations

import importlib.metadata
from dataclasses import dataclass, field
from pathlib import Path

from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    SupportsHMA,
)
from vllm.utils.gpu_sync_debug import gpu_sync_allowed

from kvt_vllm.inkling_transfer import SchedulerPlans, atomic_write, digest, load_rank, observe_native_suffix, save_rank
from kvt_vllm.inkling_worker import (
    VERSION,
    _require,
    from_registered_caches,
    tables_from_groups,
    verify_source,
)


@dataclass
class InklingMetadata(KVConnectorMetadata):
    loads: dict = field(default_factory=dict)
    captures: dict = field(default_factory=dict)


class InklingNativeConnector(KVConnectorBase_V1, SupportsHMA):
    def __init__(self, vllm_config, role, kv_cache_config):
        super().__init__(vllm_config, role, kv_cache_config)
        dist = importlib.metadata.distribution("vllm")
        verify_source(dist.locate_file("vllm"), dist.version)
        parallel = vllm_config.parallel_config
        _require(parallel.pipeline_parallel_size == parallel.decode_context_parallel_size ==
                 getattr(parallel, "prefill_context_parallel_size", 1) == 1, "gate supports TP only; no PP/DCP/PCP")
        _require(not vllm_config.cache_config.enable_prefix_caching, "gate requires prefix caching disabled")
        _require(vllm_config.speculative_config is None, "gate requires speculative decoding disabled")
        _require(not vllm_config.scheduler_config.async_scheduling, "gate requires synchronous scheduling")
        _require(vllm_config.model_config.enforce_eager, "gate requires eager execution")
        extra = vllm_config.kv_transfer_config.kv_connector_extra_config
        _require(isinstance(extra.get("model_revision"), str) and extra["model_revision"], "pinned model_revision required")
        self.root = Path(extra["directory"]).resolve()
        _require(self.root.is_dir(), "gate directory must already exist on all workers")
        self.world = parallel.tensor_parallel_size
        self.identity = {"runtime": VERSION, "model": str(vllm_config.model_config.model),
                         "model_revision": extra["model_revision"], "world": self.world,
                         "config_sha256": digest(vllm_config.model_config.hf_config.to_dict()),
                         "precision": str(vllm_config.model_config.dtype)}
        self.plans = SchedulerPlans(self.root, self.identity, self.world,
                                    allow_batched_loads=bool(extra.get("per_request_batch_proofs", False)))
        self.pending_saves, self.saved, self.known_finished = set(), set(), set()
        self.bridge = None
        self.capture_now = {}
        self.loaded_progress = {}

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        return self.plans.matched(request, num_computed_tokens)

    def get_loaded_kv_cache_group_ids(self, request):
        return self._kv_cache_config.transfer_group_ids

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        self.plans.allocated(request, blocks, num_external_tokens)

    def build_connector_meta(self, scheduler_output):
        loads, captures = self.plans.drain(scheduler_output)
        return InklingMetadata(loads=loads, captures=captures)

    def request_finished_all_groups(self, request, block_ids):
        delayed, reply = self.plans.finished(request, block_ids)
        if delayed:
            self.pending_saves.add(request.request_id)
        return delayed, reply

    def request_finished(self, request, block_ids):
        raise RuntimeError("Inkling requires all HMA cache groups")

    def has_pending_block_frees(self):
        return bool(self.pending_saves)

    def update_connector_output(self, connector_output):
        self.pending_saves.difference_update(connector_output.finished_sending or ())

    def get_finished_count(self):
        return self.world

    def register_kv_caches(self, kv_caches):
        self.bridge = from_registered_caches(self._vllm_config, kv_caches)
        for group in self._kv_cache_config.kv_cache_groups:
            for name in group.kv_cache_specs:
                _require(kv_caches[name].shape[2] == group.block_size, "physical page/group block size mismatch")

    def start_load_kv(self, forward_context, **kwargs):
        metadata = self._get_connector_metadata()
        _require(isinstance(metadata, InklingMetadata), "unexpected connector metadata")
        _require(self.bridge is not None, "worker caches are not registered")
        for plan in metadata.loads.values():
            _require(len(plan.receipts) == self.world, "incomplete TP/native-tail plan")
            receipt = plan.receipts[self.bridge.rank]
            batch_ids = list(kwargs.get("request_ids", ()))
            count = kwargs.get("num_tokens")
            if len(batch_ids) > 1:
                # Bind worker query offsets to this request's actual physical
                # cache pages. A scheduler token count alone cannot prove which
                # request was restored when several decoders share a batch.
                import torch
                from kvt_vllm.inkling_training import selected_slots
                visit = next(v for v in self.bridge.visits if v.window is None)
                meta = kwargs.get("attn_metadata", forward_context.attn_metadata)[visit.attention_name]
                with gpu_sync_allowed():
                    offsets = meta.query_start_loc[:len(batch_ids)+1].cpu().tolist()
                    _require(len(set(batch_ids)) == len(batch_ids) and offsets[0] == 0 and offsets[-1] == count,
                             "worker request order or token count differs")
                    i = batch_ids.index(plan.request_id)
                    a, b = offsets[i:i+2]
                    # The initial allocation contains only the first scheduled
                    # chunk; subsequent prefill steps may extend its block table.
                    initial = tables_from_groups(self._kv_cache_config, plan.block_ids)[visit.attention_name]
                    actual_table = meta.block_table[i].cpu().long()
                    allocated = initial[initial > 0].numel()
                    _require(allocated > 0 and torch.equal(actual_table[:allocated], initial[:allocated].long())
                             and int(meta.seq_lens[i]) == plan.native_stop,
                             "batched worker row disagrees with allocation or scheduled sequence end")
                    positions = torch.arange(plan.native_start, plan.native_stop, dtype=torch.int64)
                    blocks, slots = selected_slots(visit.kv, actual_table, positions)
                    _require(torch.equal(meta.slot_mapping[a:b].cpu(), (blocks * visit.kv.shape[2] + slots).cpu()),
                             "batched native suffix physical pages do not match this request")
                    count, batch_ids = b-a, [plan.request_id]
            trace = observe_native_suffix(plan, receipt, self.loaded_progress.get(plan.request_id), count, batch_ids)
            if plan.restore:
                snapshot = load_rank(self.root, plan.artifact, receipt)
                tables = tables_from_groups(self._kv_cache_config, plan.block_ids)
                with gpu_sync_allowed():
                    self.bridge.restore_request(snapshot, tables)
            trace.update(identity=self.identity, rank=self.bridge.rank)
            atomic_write(self.root / f"{plan.artifact}.loaded.rank{self.bridge.rank}.json", trace)
            self.loaded_progress[plan.request_id] = trace
        self.capture_now = metadata.captures

    def wait_for_layer_load(self, layer_name):
        return None

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
        return None

    def wait_for_save(self):
        for plan in self.capture_now.values():
            tables = tables_from_groups(self._kv_cache_config, plan.block_ids)
            with gpu_sync_allowed():
                snapshot = self.bridge.export_request(tables, plan.prefix_length, request_id=plan.request_id)
            save_rank(self.root, plan.artifact, snapshot, self.identity, plan.prefix_sha256)
            self.saved.add(plan.request_id)
        self.capture_now = {}

    def get_finished(self, finished_req_ids):
        for request_id in finished_req_ids:
            self.loaded_progress.pop(request_id, None)
        self.known_finished.update(finished_req_ids)
        done = self.saved & self.known_finished
        self.saved.difference_update(done)
        self.known_finished.difference_update(done)
        return done or None, None
