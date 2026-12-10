"""Capture exact normalized embedding features during Mini's existing prefill."""

import hashlib
import inspect
from pathlib import Path

import torch

from kvt_vllm.inkling_cuda_arena import DeviceArena
from kvt_vllm.inkling_transfer import artifact_name, digest
from kvt_vllm.inkling_worker import _require

EMBEDDING_SOURCE_SHA256 = 'b4d2bc025ea9fc1177f374c73b145268bf84924209f29b80645b0d50fa778948'


def write_pairs(destination, value, start):
    _require(destination.ndim == 3 and destination.shape[1] == 2 and value.ndim == 2
             and value.shape[1] == destination.shape[2] and value.dtype == destination.dtype
             and value.device == destination.device and 0 <= start < start+len(value) <= len(destination),
             'normalized embedding extent/dtype differs')
    stop = start+len(value)
    destination[start:stop,0].copy_(value)
    destination[start+1:stop,1].copy_(value[:-1])
    if start:
        destination[start,1].copy_(destination[start-1,0])
    else:
        destination[0,1].zero_()


class CaptureEmbeddingMixin:
    def inkling_bind_embedding_capture(self, input_ids, directory, artifact):
        from vllm.distributed import get_tensor_model_parallel_rank

        artifact_name({'inkling_artifact': artifact})
        _require(getattr(self, 'embedding_capture', None) is None, 'embedding capture already bound')
        arena = DeviceArena(Path(directory)/artifact)
        _require(arena.config['length'] == len(input_ids) and arena.config['prefix_sha256'] == digest(input_ids),
                 'embedding capture prefix differs')
        rank = get_tensor_model_parallel_rank()
        state = dict(arena=arena, artifact=artifact, rank=rank, seen=0, chunks=[], input_sha256=digest(input_ids),
                     generation=arena.config['generation'], length=len(input_ids))
        self.embedding_capture = state
        if rank != 0:
            return dict(rank=rank, bound=True)
        model = self.model_runner.get_model().model
        method = model.embed_input_ids
        if getattr(self, 'embedding_capture_hook_installed', False):
            _require(method is self.embedding_capture_method, 'native embedding hook changed')
        else:
            _require(hashlib.sha256(Path(inspect.getfile(method)).read_bytes()).hexdigest() == EMBEDDING_SOURCE_SHA256,
                     'native normalized embedding implementation changed')
        state['destination'] = arena.tensor('embeddings')
        state['expected_ids'] = torch.tensor(input_ids, dtype=torch.long, device=state['destination'].device)
        arena.claim('embeddings')
        if not getattr(self, 'embedding_capture_hook_installed', False):
            native = method

            def embed(ids):
                value = native(ids)
                active = self.embedding_capture
                if active is not None:
                    from vllm.utils.gpu_sync_debug import gpu_sync_allowed

                    start, stop = active['seen'], active['seen']+len(ids)
                    with gpu_sync_allowed():
                        _require(stop <= active['length'] and torch.equal(ids, active['expected_ids'][start:stop]),
                                 'native embedding rows skipped, repeated, or changed original tokens')
                        write_pairs(active['destination'], value, start)
                    active['chunks'].append(dict(start=start, stop=stop))
                    active['seen'] = stop
                return value

            model.embed_input_ids = embed
            self.embedding_capture_method = embed
            self.embedding_capture_hook_installed = True
        return dict(rank=rank, bound=True)

    def inkling_live_embeddings(self, input_ids, directory, artifact):
        from vllm.utils.gpu_sync_debug import gpu_sync_allowed

        state = self.embedding_capture
        _require(state is not None and artifact == state['artifact'] and digest(input_ids) == state['input_sha256'],
                 'embedding completion does not match bound capture')
        if state['rank'] == 0:
            _require(state['seen'] == len(input_ids), 'native embedding capture omitted rows')
            with gpu_sync_allowed():
                torch.cuda.synchronize(state['destination'].device)
                state['arena'].publish('embeddings', 0, artifact)
        reply = dict(rank=state['rank'], generation=state['generation'], prefix_length=state['length'],
                     source='same native prefill embed_norm output', second_embedding_pass=False,
                     chunks=state['chunks'])
        self.inkling_abort_embedding_capture()
        return reply

    def inkling_abort_embedding_capture(self):
        state, self.embedding_capture = getattr(self, 'embedding_capture', None), None
        if state is not None:
            state.pop('destination', None)
            state.pop('expected_ids', None)
            state['arena'].close()

    def inkling_check_native_embeddings(self, input_ids, directory, artifact):
        from vllm.distributed import get_tensor_model_parallel_rank
        from vllm.utils.gpu_sync_debug import gpu_sync_allowed

        _require(getattr(self, 'embedding_capture', None) is None, 'reference must follow completed capture')
        arena = DeviceArena(Path(directory)/artifact)
        _require(arena.config['prefix_sha256'] == digest(input_ids), 'reference prefix differs')
        arena.ready('embeddings')
        rank = get_tensor_model_parallel_rank()
        destination = arena.tensor('embeddings') if rank == 0 else None
        model = self.model_runner.get_model().model
        ids = torch.tensor(input_ids, dtype=torch.long, device=model.embed_tokens.weight.device)
        previous = stored = None
        try:
            with gpu_sync_allowed():
                for start in range(0, len(ids), 8192):
                    value = model.embed_input_ids(ids[start:start+8192])
                    if rank == 0:
                        stored = destination[start:start+len(value)]
                        _require(torch.equal(stored[:,0], value)
                                 and torch.equal(stored[1:,1], value[:-1])
                                 and torch.equal(stored[0,1], torch.zeros_like(value[0]) if previous is None else previous),
                                 'captured embedding features differ from original second-pass reference')
                        previous = value[-1].clone()
            return dict(rank=rank, original_prefix_sha256=digest(input_ids), tokens=len(ids),
                        compared_on_rank_zero=rank == 0, second_pass_reference_only=True, all_equal=True)
        finally:
            destination = previous = stored = None
            arena.close()
