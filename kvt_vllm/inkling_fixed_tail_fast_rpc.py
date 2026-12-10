"""Emit each native Mini embedding once, retaining the exact t/t-1 features."""

from pathlib import Path

import torch

from kvt_vllm.inkling_live import Arena
from kvt_vllm.inkling_live_rpc import InklingLiveRPCWorkerExtension
from kvt_vllm.inkling_transfer import artifact_name, prefix_token_hash
from kvt_vllm.inkling_worker import _require


class FastEmbeddingWorker(InklingLiveRPCWorkerExtension):
    arena_class = Arena

    @torch.no_grad()
    def inkling_live_embeddings(self, input_ids, directory, artifact):
        from vllm.distributed import get_tensor_model_parallel_rank
        from vllm.utils.gpu_sync_debug import gpu_sync_allowed

        artifact_name({"inkling_artifact": artifact})
        arena = self.arena_class(Path(directory) / artifact)
        _require(
            len(input_ids) == arena.config["length"]
            and prefix_token_hash(input_ids, len(input_ids)) == arena.config["prefix_sha256"],
            "embedding prefix differs",
        )
        rank = get_tensor_model_parallel_rank()
        model = self.model_runner.get_model().model
        destination = arena.tensor("embeddings") if rank == 0 else None
        if rank == 0:
            arena.claim("embeddings")
        ids = torch.tensor(input_ids, dtype=torch.long, device=model.embed_tokens.weight.device)
        previous = None
        with gpu_sync_allowed():
            for start in range(0, len(input_ids), 8192):
                value = model.embed_input_ids(ids[start : start + 8192])
                if rank == 0:
                    paired = torch.empty((len(value), 2, value.shape[-1]), dtype=value.dtype, device=value.device)
                    paired[:, 0].copy_(value)
                    paired[1:, 1].copy_(value[:-1])
                    if previous is None:
                        paired[0, 1].zero_()
                    else:
                        paired[0, 1].copy_(previous)
                    destination[start : start + len(value)].copy_(paired)
                    previous = value[-1].clone()
            if rank == 0:
                arena.publish("embeddings", 0, artifact)
        del destination
        reply = dict(rank=rank, generation=arena.config["generation"], prefix_length=len(input_ids))
        arena.close()
        return reply
