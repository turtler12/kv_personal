"""Avoid GPU residency and work for base states replaced by native auxiliary.

The complete base checkpoint is still verified. Unused matrices stay on CPU;
retained matrices and GEMM shapes are unchanged. Publication belongs to the
composite caller and must follow the auxiliary overlay.
"""

import math

import torch

from kvt_vllm.inkling_map import _start
from kvt_vllm.inkling_peer_scatter import FastMapper
from kvt_vllm.inkling_training import REPLICAS, STATES
from kvt_vllm.inkling_worker import _require
from scripts.inkling_ridge_apply import ResidentRidge


def overwritten(visit, state, anchor, early):
    _require(type(visit) is int and 0 <= visit < 48 and state in STATES, 'invalid base state')
    _require(anchor in (5, 11, 17) and type(early) is bool, 'invalid auxiliary policy')
    return (early and visit < anchor) or (visit % 6 == 5 and state in STATES[:2])


def resident(checkpoint, provenance, *, device, anchor, early):
    def placement(spec):
        visit, state = spec['target_visit'], spec['state']
        if overwritten(visit, state, anchor, early):
            return torch.device('cpu')
        return torch.device(device) if state in STATES[:2] else torch.device('cuda', visit % 8)

    return ResidentRidge(checkpoint, provenance, device=device, dtype=torch.bfloat16, map_device=placement)


class AuxiliaryPeerMapper(FastMapper):
    def __init__(self, *args, anchor, early, **kwargs):
        super().__init__(*args, **kwargs)
        self.omitted = [p for p in self.plans if overwritten(p[0], p[1], anchor, early)]
        keep = [i for i, p in enumerate(self.plans) if not overwritten(p[0], p[1], anchor, early)]
        self.plans = [self.plans[i] for i in keep]
        self.peer_pointers = self.peer_pointers[keep].contiguous()
        self.anchor, self.early = anchor, early
        _require(self.plans and all(p[3].device.type == 'cuda' for p in self.plans),
                 'retained auxiliary base maps must reside on GPUs')

    @torch.inference_mode()
    def run_head(self, request_id, heads, head_length):
        _require(getattr(self.arena, 'auxiliary_overlay_pending', False),
                 'partial base map cannot publish before its auxiliary overlay')
        # Predicted global banks preserve the same exact native opening as the
        # full base map. Exact auxiliary banks and early states overwrite it.
        for visit, state, _, _, begin, _ in self.omitted:
            if begin >= head_length:
                continue
            for rank in range(self.arena.config['target']['identity']['world']):
                saved = heads[rank]['snapshot']['states'][visit]
                offset = saved['kv_start'] if state in STATES[:2] else saved['conv_start']
                self.arena.tensor(f'target/{rank}/{visit}/{state}').flatten(1)[:head_length-begin].copy_(
                    saved['groups'][state].flatten(1)[begin-offset:head_length-offset], non_blocking=True)
        from kvt_vllm.inkling_peer_scatter_kernel import scatter

        arena, device, length = self.arena, self.resident.device, self.arena.config['length']
        arena.ready('embeddings')
        world = arena.config['target']['identity']['world']
        for rank in range(world):
            arena.ready('source', rank)
            arena.claim('target', rank)
        first = min(p[4] for p in self.plans)
        embeddings = arena.tensor('embeddings').flatten(1)[first:].to(device)
        sources, features = arena.config['source']['signature'], {}
        finite = torch.ones((), device=device, dtype=torch.bool)
        for index, (visit, state, neighbors, weights, begin, width) in enumerate(self.plans):
            if begin < head_length:
                for rank in range(world):
                    saved = heads[rank]['snapshot']['states'][visit]
                    offset = saved['kv_start'] if state in STATES[:2] else saved['conv_start']
                    arena.tensor(f'target/{rank}/{visit}/{state}').flatten(1)[:head_length-begin].copy_(
                        saved['groups'][state].flatten(1)[begin-offset:head_length-offset], non_blocking=True)
            for source in neighbors:
                if (source, state) not in features:
                    features[source, state] = torch.cat([arena.tensor(f'source/{r}/{source}/{state}').flatten(1).to(device)
                        for r in range(1 if state in REPLICAS else world)], 1)
            for lo in range(max(begin, head_length), length, self.batch_rows):
                hi = min(length, lo+self.batch_rows)
                parts = [features[v, state][lo-_start(sources[v], state, length):hi-_start(sources[v], state, length)]
                         for v in neighbors]
                x = torch.cat([*parts, embeddings[lo-first:hi-first]], 1)
                y = (x.to(weights.device, non_blocking=True) @ weights).to(device=device, dtype=torch.bfloat16,
                                                                          non_blocking=True)
                finite.logical_and_(torch.isfinite(y).all())
                _require(y.is_contiguous() and tuple(y.shape) == (hi-lo, width*(1 if state in REPLICAS else world)),
                         'retained auxiliary base map geometry differs')
                with torch.cuda.device(device):
                    scatter[(math.ceil((hi-lo)*width/1024), world)](y, self.peer_pointers[index], rows=hi-lo,
                        width=width, world=world, row_offset=lo-begin, replica=state in REPLICAS,
                        BLOCK=1024, num_warps=4)
        _require(bool(finite), 'nonfinite retained auxiliary base state')
        torch.cuda.synchronize(device)
        for placement in {arena.buffers[f'target/{r}'].device for r in range(world)}:
            torch.cuda.synchronize(placement)
        for rank in range(world):
            arena.publish('target', rank, request_id)
        return dict(scope='auxiliary-retained-base-only', donor_visits=6, positions_preserved=True,
                    native_head_tokens=head_length, mapped_context_tokens=length-head_length,
                    omitted_base_maps=[dict(visit=p[0], state=p[1]) for p in self.omitted],
                    all_position_feature_staging=False, auxiliary_overlay_required_before_publish=True)
