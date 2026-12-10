"""Explicit bounded local feature contract; never a truncated global cache.

Five causal local blocks precede Mini's first global attention. A fixed suffix
with a conservative burn-in supplies their retained state and global5 raw K/V
convolution history. Global5 attention and its output-convolution states are
excluded from this contract and must not be consumed by a mapper.
"""

from dataclasses import dataclass
from pathlib import Path

import torch

from kvt_vllm.inkling_cuda_arena import DeviceArena
from kvt_vllm.inkling_live import LivePlans
from kvt_vllm.inkling_training import STATES
from kvt_vllm.inkling_transfer import TransferPlan, artifact_name, atomic_write, digest, prefix_token_hash
from kvt_vllm.inkling_worker import _require

POLICY = 'mini-five-local-blocks-fixed-tail-v1'
AVAILABLE = tuple((v, s) for v in range(5) for s in STATES) + ((5, 'conv_k'), (5, 'conv_v'))
UNAVAILABLE = tuple((5, s) for s in STATES if (5, s) not in AVAILABLE)
ACTION = 'local-tail-feature-capture'


def tail_plan(length, budget=8192, chunk=8192):
    # Per block: 1023 prior attention positions and three causal taps each
    # from KV, attention-output, and MLP-output convolutions. Retaining a
    # further complete 1024-row local window is deliberately conservative.
    receptive_history = 5 * (1023 + 3 * 3)
    minimum = receptive_history + 1024
    _require(type(length) is int and length > 0 and type(budget) is int and budget >= minimum
             and chunk == 8192,
             'fixed tail cannot establish the local receptive-field bound')
    # Preserve the original full-prefill GEMM/query shapes, including its last
    # partial chunk. A newly rebased 8192-row chunk could change rounding even
    # where the mathematical local receptive field is already satisfied.
    start = max(0, (length-budget)//chunk*chunk)
    return dict(policy=POLICY, length=length, start=start, stop=length, native_tokens=length-start,
                tail_budget=budget, native_chunk_tokens=chunk, maximum_native_tokens=budget+chunk-1,
                conservative_minimum=minimum, original_positions=True,
                available=[list(p) for p in AVAILABLE], unavailable=[list(p) for p in UNAVAILABLE],
                global_attention_executed=False)


class TailArena(DeviceArena):
    @classmethod
    def from_deployments(cls, directory, source, target, ids):
        arena = super().from_deployments(directory, source, target, ids)
        if source['role'] == 'mini':
            _require(arena.config['source_visit_limit'] == 6, 'fixed local tail requires six-visit source geometry')
            arena.config['local_tail'] = tail_plan(len(ids))
            atomic_write(Path(directory)/'arena.json', arena.config)
        return arena

    def _entry(self, role, rank):
        value = super()._entry(role, rank)
        if role == 'source' and 'local_tail' in self.config:
            value['feature_policy_sha256'] = digest(self.config['local_tail'])
        return value


@dataclass
class TailStep:
    request_id: str
    artifact: str
    block_ids: tuple
    prefix_length: int
    prompt_length: int
    prefix_sha256: str
    native_start: int
    native_stop: int
    initialize: bool


class TailPlans(LivePlans):
    """Reserve original prefix positions without claiming they were computed."""

    def __init__(self, *args):
        super().__init__(*args)
        self.tail_requests = {}

    def arena(self, artifact):
        artifact_name({'inkling_artifact': artifact})
        if artifact not in self.arenas:
            self.arenas[artifact] = TailArena(self.root/artifact)
        return self.arenas[artifact]

    def release_views(self):
        for arena in self.arenas.values():
            arena.close()
        self.arenas.clear()

    def matched(self, request, computed):
        params = request.kv_transfer_params or {}
        if params.get('inkling_action') != ACTION:
            return super().matched(request, computed)
        _require(computed == 0 and request.request_id not in self.tail_requests,
                 'local tail requires a fresh uncached request')
        n = int(request.num_prompt_tokens)
        plan = tail_plan(n)
        artifact = artifact_name(params)
        arena = self.arena(artifact)
        _require(arena.config['local_tail'] == plan and arena.config['source']['identity'] == self.identity
                 and arena.config['prefix_sha256'] == prefix_token_hash(request.prompt_token_ids, n),
                 'local tail source identity or original prefix differs')
        self.tail_requests[request.request_id] = dict(request=request, plan=plan, artifact=artifact, seen=0,
                                                    prefix_sha256=arena.config['prefix_sha256'], blocks=None)
        return plan['start'], False

    def allocated(self, request, blocks, external):
        if (request.kv_transfer_params or {}).get('inkling_action') != ACTION:
            return super().allocated(request, blocks, external)
        state = self.tail_requests[request.request_id]
        _require(external == state['plan']['start'] and state['blocks'] is None,
                 'local tail external prefix was changed or reallocated')
        state['blocks'] = tuple(tuple(b.block_id for b in group) for group in blocks.blocks)

    def drain_tail(self, scheduler_output):
        loads, captures = super().drain(scheduler_output)
        tails = {}
        for rid, state in self.tail_requests.items():
            if rid not in scheduler_output.num_scheduled_tokens:
                continue
            plan, request = state['plan'], state['request']
            start, count = int(request.num_computed_tokens), int(scheduler_output.num_scheduled_tokens[rid])
            _require(state['blocks'] is not None and len(scheduler_output.num_scheduled_tokens) == 1
                     and start == plan['start']+state['seen'] and count > 0 and start+count <= plan['stop'],
                     'local tail skipped/repeated original positions or mixed requests')
            tails[rid] = TailStep(rid, state['artifact'], state['blocks'], plan['start'], plan['length'],
                                  state['prefix_sha256'], start, start+count, state['seen'] == 0)
            state['seen'] += count
        return loads, captures, tails

    def finished(self, request, block_ids):
        if (request.kv_transfer_params or {}).get('inkling_action') != ACTION:
            return super().finished(request, block_ids)
        state = self.tail_requests.pop(request.request_id)
        plan, n = state['plan'], int(request.num_prompt_tokens)
        _require(state['seen'] == plan['native_tokens'] and request.num_computed_tokens == n
                 and request.sampling_params.max_tokens == 1, 'local tail did not finish its feature-only prefix')
        self.captures[request.request_id] = TransferPlan(request.request_id, state['artifact'], n,
            state['prefix_sha256'], tuple(tuple(group) for group in block_ids))
        return True, dict(inkling_capture=state['artifact'], prefix_length=n, local_tail=plan,
                          sampler_output_discarded=True)


@torch.inference_mode()
def zero_initial_history(bridge, tables, start):
    """Initialize only history preceding the fixed tail, at original positions."""
    if start == 0:
        return
    slots = bridge.request_slots()
    for v in bridge.visits[:6]:
        _require(v.logical_visit < 6 and v.kernel_size == 4
                 and v.window == (1024 if v.logical_visit < 5 else None), 'local feature geometry changed')
        if v.window is not None:
            begin = max(0, start-v.window+1)
            b, o = slots(v.kv, tables[v.attention_name], begin, start)
            v.kv[b, :, o, :] = 0
        begin = max(0, start-v.kernel_size+1)
        b, o = slots(v.conv, tables[v.convolution_name], begin, start)
        v.conv[b, :, o, :] = 0
    bridge._synchronize()


@torch.inference_mode()
def export_local_features(bridge, tables, arena):
    """Copy only proven features; zero excluded storage and label it unavailable."""
    spec = arena.config['local_tail']
    _require(spec == tail_plan(arena.config['length']) and arena.config['source_visit_limit'] == 6,
             'local feature declaration changed')
    _require(digest(bridge._signature()) == digest(arena.config['source']['signature']),
             'local feature native layout differs')
    slots = bridge.request_slots()
    for v in bridge.visits[:6]:
        visit = v.logical_visit
        ks, cs = bridge._ranges(v, spec['length'])
        for state in STATES:
            destination = arena.tensor(f'source/{bridge.rank}/{visit}/{state}')
            if (visit, state) not in AVAILABLE:
                destination.zero_()
                continue
            is_kv = state in STATES[:2]
            cache = v.kv if is_kv else v.conv
            owner = v.attention_name if is_kv else v.convolution_name
            begin = ks if is_kv else cs
            b, o = slots(cache, tables[owner], begin, spec['length'])
            offset, width = ((0 if state == 'cached_k' else v.head_dim), v.head_dim) if is_kv else \
                v.stream_ranges[STATES.index(state)-2]
            values = cache[b, :, o, offset:offset+width]
            _require(values.numel() == destination.numel(), 'local feature extent differs')
            destination.copy_(values.reshape_as(destination))
    bridge._synchronize()
