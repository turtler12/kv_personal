"""Client-only exact mapper variant: peer-write target states without central staging."""

import ctypes
import math
from pathlib import Path

import torch

from kvt_vllm import inkling_terminal_cache as transport
from kvt_vllm.inkling_cuda_arena import check, runtime
from kvt_vllm.inkling_fixed_tail_device import staged_view
from kvt_vllm.inkling_map import _start
from kvt_vllm.inkling_training import REPLICAS
from kvt_vllm.inkling_transfer import digest, file_digest
from kvt_vllm.inkling_worker import _require


def enable_peer_writes(device, destinations):
    lib = runtime()
    lib.cudaDeviceEnablePeerAccess.argtypes = [ctypes.c_int, ctypes.c_uint]
    lib.cudaDeviceEnablePeerAccess.restype = ctypes.c_int
    with torch.cuda.device(device):
        for other in sorted(set(destinations)):
            if other == device.index:
                continue
            _require(torch.cuda.can_device_access_peer(device.index, other), 'target GPU lacks direct peer access')
            status = lib.cudaDeviceEnablePeerAccess(other, 0)
            if status == 704:  # CUDA Runtime: cudaErrorPeerAccessAlreadyEnabled.
                lib.cudaGetLastError()
            else:
                check(status, 'cudaDeviceEnablePeerAccess')


def mapper_implementation_digest():
    return digest([file_digest(Path(__file__)), file_digest(Path(__file__).with_name('inkling_peer_scatter_kernel.py'))])


class FastMapper(transport.FastMapper):
    def __init__(self, resident, arena, **kwargs):
        super().__init__(resident, arena, **kwargs)
        device, world = resident.device, arena.config['target']['identity']['world']
        _require(device.type == 'cuda' and world == 8, 'peer scatter requires eight CUDA receiver ranks')
        enable_peer_writes(device, [arena.buffers[f'target/{rank}'].device.index for rank in range(world)])
        rows = []
        for visit, name, _, _, _, _ in self.plans:
            rows.append([arena.tensor(f'target/{rank}/{visit}/{name}').data_ptr() for rank in range(world)])
        self.peer_pointers = torch.tensor(rows, dtype=torch.int64, device=device)

    @torch.inference_mode()
    def run_head(self, request_id, heads, head_length):
        from kvt_vllm.inkling_peer_scatter_kernel import scatter

        arena, device = self.arena, self.resident.device
        length = arena.config['length']
        src, tgt = (arena.config[k]['identity']['world'] for k in ('source', 'target'))
        arena.ready('embeddings')
        for rank in range(src):
            arena.ready('source', rank)
        for rank in range(tgt):
            arena.claim('target', rank)
        source = {f'source/{rank}': arena.local_buffer(f'source/{rank}').to(device, non_blocking=True) for rank in range(src)}
        dtype = self.plans[0][3].dtype
        embedding = arena.tensor('embeddings').flatten(1).to(device, dtype=dtype, non_blocking=True)
        sources, features = arena.config['source']['signature'], {}
        finite = torch.ones((), device=device, dtype=torch.bool)
        for index, (visit, name, neighbors, weights, begin, width) in enumerate(self.plans):
            if begin < head_length:
                for rank in range(tgt):
                    state = heads[rank]['snapshot']['states'][visit]
                    offset = state['kv_start'] if name in {'cached_k','cached_v'} else state['conv_start']
                    destination = arena.tensor(f'target/{rank}/{visit}/{name}').flatten(1)
                    destination[:head_length-begin].copy_(state['groups'][name].flatten(1)[begin-offset:head_length-offset],
                                                         non_blocking=True)
            for visit_source in neighbors:
                if (visit_source,name) not in features:
                    parts = [staged_view(arena, source, f'source/{rank}/{visit_source}/{name}').flatten(1)
                             for rank in range(1 if name in REPLICAS else src)]
                    features[visit_source,name] = torch.cat(parts, dim=1).to(dtype=dtype)
            for lo in range(max(begin,head_length), length, self.batch_rows):
                hi = min(length,lo+self.batch_rows)
                xs = [features[v,name][lo-_start(sources[v],name,length):hi-_start(sources[v],name,length)]
                      for v in neighbors]
                x = torch.cat([*xs,embedding[lo:hi]], dim=1)
                y = (x.to(weights.device, non_blocking=True) @ weights).to(device=device, dtype=torch.bfloat16,
                                                                          non_blocking=True)
                finite.logical_and_(torch.isfinite(y).all())
                _require(y.is_contiguous() and tuple(y.shape) == (hi-lo,width*(1 if name in REPLICAS else tgt)),
                         'mapped peer-scatter geometry differs')
                with torch.cuda.device(device):
                    scatter[(math.ceil((hi-lo)*width/1024),tgt)](y,self.peer_pointers[index],rows=hi-lo,width=width,
                        world=tgt,row_offset=lo-begin,replica=name in REPLICAS,BLOCK=1024,num_warps=4)
        _require(bool(finite), 'nonfinite projected state')
        torch.cuda.synchronize(device)
        for placement in {arena.buffers[f'target/{rank}'].device for rank in range(tgt)}:
            torch.cuda.synchronize(placement)
        for rank in range(tgt):
            arena.publish('target',rank,request_id)
        return dict(scope='direct-peer-state-map-v1', donor_visits=self.depth, unfitted_early_proxy=False,
                    positions_preserved=True, native_head_tokens=head_length, mapped_context_tokens=length-head_length,
                    all_six_state_groups=True, tensor_transport='CUDA IPC + direct peer scatter',
                    weight_dtype=str(dtype), tensor_serialization=False, batch_rows=self.batch_rows,
                    central_target_staging_bytes=0, mapper_implementation_sha256=mapper_implementation_digest())


# Service digest intentionally describes the unchanged server. The independent
# mapper digest is recorded separately in deployments and every translation.
implementation_digest = transport.implementation_digest
create_arena = transport.create_arena
resident_class = transport.resident_class
reference_check = transport.reference_check
