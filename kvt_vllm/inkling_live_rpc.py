"""Named RPC for actual native embeddings directly into shared BF16 views."""

import torch

from kvt_vllm.inkling_live import Arena
from kvt_vllm.inkling_rpc import InklingRPCWorkerExtension
from kvt_vllm.inkling_training import paired_embedding_ids
from kvt_vllm.inkling_transfer import artifact_name, prefix_token_hash
from kvt_vllm.inkling_worker import _require

WORKER_EXTENSION = "kvt_vllm.inkling_live_rpc.InklingLiveRPCWorkerExtension"


class InklingLiveRPCWorkerExtension(InklingRPCWorkerExtension):
    @torch.no_grad()
    def inkling_live_embeddings(self, input_ids, directory, artifact):
        from pathlib import Path

        from vllm.distributed import get_tensor_model_parallel_rank
        from vllm.utils.gpu_sync_debug import gpu_sync_allowed

        artifact_name({"inkling_artifact": artifact})
        arena = Arena(Path(directory) / artifact)
        _require(len(input_ids) == arena.config["length"]
                 and prefix_token_hash(input_ids, len(input_ids)) == arena.config["prefix_sha256"],
                 "live embedding prefix differs")
        rank = get_tensor_model_parallel_rank()
        model = self.model_runner.get_model().model
        paired = paired_embedding_ids(input_ids, 1)
        destination = arena.tensor("embeddings") if rank == 0 else None
        if rank == 0:
            arena.claim("embeddings")
        # Every rank participates in native vocabulary-parallel collectives.
        with gpu_sync_allowed():
            for start in range(0, len(paired), 512):
                value = model.embed_input_ids(paired[start:start + 512].flatten().to(model.embed_tokens.weight.device))
                if rank == 0:
                    destination[start:start + 512].copy_(value.reshape(-1, 2, value.shape[-1]))
            if rank == 0:
                destination[0, 1].zero_()
                arena.publish("embeddings", 0, artifact)
        del destination
        reply = {"rank": rank, "generation": arena.config["generation"], "prefix_length": len(input_ids)}
        arena.close()
        return reply
