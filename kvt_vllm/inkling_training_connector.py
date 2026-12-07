"""Pinned-vLLM per-prefill-chunk training capture connector.

Use inkling_training_cli on a dedicated engine. Synchronous callbacks preserve
current chunk pages until wait_for_save completes; no external hits, delayed
request frees, model monkeypatching, or change to the packed expert forward.
"""

import importlib.metadata
from dataclasses import dataclass, field

import torch
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorMetadata
from vllm.utils.gpu_sync_debug import gpu_sync_allowed

from kvt_vllm.inkling_connector import InklingNativeConnector
from kvt_vllm.inkling_training import (
    MAX_CHUNK,
    ChunkScheduler,
    sample_chunk,
    selected_slots,
    verify_capture_source,
    write_chunk,
)
from kvt_vllm.inkling_worker import _require, tables_from_groups


@dataclass
class TrainingMetadata(KVConnectorMetadata):
    chunks: list = field(default_factory=list)


class InklingTrainingConnector(InklingNativeConnector):
    def __init__(self, vllm_config, role, kv_cache_config):
        super().__init__(vllm_config, role, kv_cache_config)
        dist = importlib.metadata.distribution("vllm")
        verify_capture_source(dist.locate_file("vllm"), dist.version)
        scheduler = vllm_config.scheduler_config
        _require(scheduler.max_num_seqs == 1 and 0 < scheduler.max_num_batched_tokens <= MAX_CHUNK,
                 "training capture requires one request, max_num_batched_tokens<=1024 (no sequence parallel)")
        _require(vllm_config.parallel_config.data_parallel_size == 1
                 and not vllm_config.parallel_config.enable_expert_parallel, "training capture supports TP only")
        extra = vllm_config.kv_transfer_config.kv_connector_extra_config
        role_name = extra.get("capture_role")
        config = vllm_config.model_config.hf_config.text_config
        _require(role_name in {"mini", "small"} and (config.loop_config is not None) == (role_name == "mini"),
                 "capture role disagrees with native loop/non-loop model")
        self.training = ChunkScheduler(extra.get("stride", 16))
        self.chunk_now = []

    def on_new_request(self, request):
        self.training.add(request)

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        _require(num_computed_tokens == 0, "training requires zero prefix hits")
        return 0, False

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        _require(num_external_tokens == 0, "training does not accept external cache hits")

    def build_connector_meta(self, scheduler_output):
        return TrainingMetadata(self.training.build(scheduler_output, self._kv_cache_manager))

    def request_finished_all_groups(self, request, block_ids):
        self.training.finish(request)
        return False, None

    def start_load_kv(self, forward_context, **kwargs):
        metadata = self._get_connector_metadata()
        _require(isinstance(metadata, TrainingMetadata) and self.bridge is not None, "capture metadata/cache missing")
        self.chunk_now = metadata.chunks
        if not self.chunk_now:
            return
        _require(len(self.chunk_now) == 1, "training supports one request per step")
        plan = self.chunk_now[0]
        _require(kwargs.get("num_tokens") == plan.stop - plan.start
                 and list(kwargs.get("request_ids", ())) == [plan.request_id], "worker input chunk does not match scheduler")
        # Confirm actual kernel slot mappings before accepting any sampled row.
        # This catches null/skip mappings even when an allocated block exists.
        tables = tables_from_groups(self._kv_cache_config, plan.block_ids)
        positions = plan.positions
        attn_metadata = kwargs.get("attn_metadata", forward_context.attn_metadata)
        _require(isinstance(attn_metadata, dict), "native attention metadata missing")
        with gpu_sync_allowed():
            for visit in self.bridge.visits:
                for name, cache in ((visit.attention_name, visit.kv), (visit.convolution_name, visit.conv)):
                    b, o = selected_slots(cache, tables[name], positions)
                    actual = attn_metadata[name].slot_mapping
                    actual = actual.index_select(0, (positions - plan.start).to(actual.device))
                    _require(torch.equal(actual.cpu(), (b * cache.shape[2] + o).cpu()),
                             "kernel sample slot mapping differs from allocated pages")

    def wait_for_save(self):
        for plan in self.chunk_now:
            tables = tables_from_groups(self._kv_cache_config, plan.block_ids)
            with gpu_sync_allowed():
                sampled = sample_chunk(self.bridge, tables, plan)
            write_chunk(self.root, plan, sampled, self.identity)
        self.chunk_now = []

    def get_finished(self, finished_req_ids):
        return None, None
