"""Validated native-page copies from packed BF16 arenas, grouped into three kernels."""

import math
import time

import torch

from kvt_vllm.inkling_live import _signature
from kvt_vllm.inkling_training import STATES
from kvt_vllm.inkling_worker import _require


def descriptors(bridge, tables, arena, role):
    entry = arena.config[role]
    _require(entry['identity']['world'] == bridge.world and _signature(entry['signature']) == bridge._signature(),
             'fused copy native geometry differs')
    depth = arena.config.get('source_visit_limit', len(bridge.visits)) if role == 'source' else len(bridge.visits)
    _require(0 < depth <= len(bridge.visits), 'invalid retained visit extent')
    length = arena.config['length']
    group = f'{role}/{bridge.rank}'
    # Import exactly this rank's IPC allocation, without constructing hundreds of views.
    arena.tensor(f'{group}/0/cached_k')
    packed = arena.local_buffer(group)
    _require(packed.dtype == torch.bfloat16 and packed.is_contiguous(), 'packed copy requires BF16 storage')
    base = arena.groups[group][0]
    groups = {'global': [], 'local': [], 'conv': []}
    checked, keepalive = {}, []
    covered = 0
    for visit in bridge.visits[:depth]:
        kv_start, conv_start = bridge._ranges(visit, length)
        for state in STATES:
            is_kv = state in STATES[:2]
            cache = visit.kv if is_kv else visit.conv
            _require(cache.device == packed.device and cache.dtype == torch.bfloat16, 'copy device/dtype differs')
            start = kv_start if is_kv else conv_start
            owner = visit.attention_name if is_kv else visit.convolution_name
            table = tables[owner]
            _require(table.device.type == 'cpu' and table.ndim == 1 and table.dtype in (torch.int32, torch.int64),
                     'expected CPU absolute block table')
            first, last = start // cache.shape[2], (length - 1) // cache.shape[2]
            _require(0 <= first <= last < len(table), 'absolute block table is too short')
            key = (id(table), first, last, cache.shape[0], cache.device)
            if key not in checked:
                values = table[first:last+1].tolist()
                _require(all(0 < x < cache.shape[0] for x in values), 'required physical history is unallocated')
                _require(len(values) == len(set(values)), 'physical request blocks alias')
                checked[key] = table[first:last+1].long().to(cache.device, non_blocking=True)
                keepalive.append(checked[key])
            native_table = checked[key]
            if is_kv:
                offset, width = (0 if state == 'cached_k' else visit.head_dim), visit.head_dim
            else:
                offset, width = visit.stream_ranges[STATES.index(state)-2]
            slot = arena.slots[f'{group}/{visit.logical_visit}/{state}']
            shape = [length-start, cache.shape[1], width] if is_kv else [length-start, cache.shape[1]*width]
            _require(slot['shape'] == shape and slot['count'] == math.prod(shape), 'packed state shape differs')
            relative = (slot['offset']-base)//2
            _require(relative == covered, 'packed state slots are incomplete or noncontiguous')
            covered += slot['count']
            row = [cache.data_ptr(), native_table.data_ptr(), relative, slot['count'], start, first,
                   cache.shape[2], cache.shape[1], width, offset, *cache.stride()]
            groups['global' if is_kv and visit.window is None else 'local' if is_kv else 'conv'].append(row)
    _require(covered == packed.numel(), 'packed buffer includes missing states or spare capacity')
    return packed, groups, keepalive


@torch.inference_mode()
def move(bridge, tables, arena, *, role, restore):
    _require((role, restore) in {('source', False), ('target', True)}, 'invalid copy direction')
    start = time.perf_counter()
    packed, groups, keepalive = descriptors(bridge, tables, arena, role)
    _require(packed.is_cuda, 'fused copies require CUDA')
    descriptor_done = time.perf_counter()
    # All ownership/geometry and finiteness checks finish before the first receiver write.
    if restore:
        _require(bool(torch.isfinite(packed).all()), 'nonfinite packed receiver state')
    else:
        bridge._synchronize()
    checks_done = time.perf_counter()
    from kvt_vllm.inkling_fused_copy_kernels import paged_copy

    launches = 0
    for rows in groups.values():
        if not rows:
            continue
        metadata = torch.tensor(rows, dtype=torch.int64, device=packed.device)
        keepalive.append(metadata)
        count = max(row[3] for row in rows)
        paged_copy[(math.ceil(count/4096), len(rows))](packed, metadata, RESTORE=restore, BLOCK=4096, num_warps=4)
        launches += 1
    bridge._synchronize()
    ended = time.perf_counter()
    return dict(format='fused-paged-state-copy-v1', direction='restore' if restore else 'capture',
                rank=bridge.rank, bytes=packed.numel()*2, states=sum(map(len, groups.values())),
                kernel_launches=launches, absolute_positions_preserved=True,
                descriptor_seconds=descriptor_done-start, checks_seconds=checks_done-descriptor_done,
                copy_seconds=ended-checks_done, total_seconds=ended-start)
