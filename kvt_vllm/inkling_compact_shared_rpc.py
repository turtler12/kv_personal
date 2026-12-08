"""Pinned named native embedding RPC, with GPU pooling before host transfer."""
from pathlib import Path

import torch

from kvt_vllm.inkling_compact_shared import PooledArena, pooled_embeddings
from kvt_vllm.inkling_compact_timing import CompactSalienceWorker
from kvt_vllm.inkling_transfer import artifact_name, digest
from kvt_vllm.inkling_worker import _require


class CompactSharedWorker(CompactSalienceWorker):
    embedding_pool = staticmethod(pooled_embeddings)

    @torch.inference_mode()
    def inkling_compact_embeddings(self, input_ids, directory, artifact):
        from vllm.distributed import get_tensor_model_parallel_rank
        from vllm.utils.gpu_sync_debug import gpu_sync_allowed
        artifact_name({"inkling_artifact": artifact})
        arena = PooledArena(Path(directory) / artifact)
        _require(arena.config["prefix_sha256"] == digest(input_ids)
                 and arena.config["length"] == len(input_ids), "pooled embedding prompt differs")
        rank = get_tensor_model_parallel_rank()
        model = self.model_runner.get_model().model
        with gpu_sync_allowed():
            values = self.embedding_pool(model.embed_input_ids, input_ids, arena.config["bins"], model.embed_tokens.weight.device)
            if rank == 0:
                arena.claim("embeddings")
                arena.tensor("embeddings").copy_(values)
                arena.publish("embeddings", 0, artifact)
        reply = dict(rank=rank, generation=arena.config["generation"], pooled_rows=len(values),
                     source_tokens=len(input_ids), full_tensor_host_export=False)
        arena.close()
        return reply
