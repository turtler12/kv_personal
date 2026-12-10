"""GPU byte-parity gate for grouped copies, including strided caches and untouched pages."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from kvt_vllm.inkling_cuda_arena import layout
from kvt_vllm.inkling_fused_io import move
from kvt_vllm.inkling_live import _slots
from kvt_vllm.inkling_training import STATES
from kvt_vllm.inkling_transfer import atomic_write, digest
from kvt_vllm.inkling_worker import InklingWorkerState, VisitBuffers


def fixture(length, strided, device='cpu'):
    heads, dim, hidden = 2, 4, 16
    visits, tables = [], {}
    blocks = (length+3)//4+2
    order = torch.arange(1, blocks).flip(0)
    for i in range(6):
        kv = torch.full((blocks, heads, 4, 2*dim*(2 if strided else 1)), -99, dtype=torch.bfloat16, device=device)
        conv = torch.full((blocks, heads, 4, 32*(2 if strided else 1)), -99, dtype=torch.bfloat16, device=device)
        if strided:
            kv, conv = kv[..., ::2], conv[..., ::2]
        ranges = ((0, dim), (dim, dim), (2*dim, hidden//heads), (2*dim+hidden//heads, hidden//heads))
        v = VisitBuffers(i, i, 0, f'a{i}', f'c{i}', kv, conv, dim, hidden, None if i==5 else 5, 4, ranges)
        visits.append(v)
        tables[v.attention_name] = tables[v.convolution_name] = order
    return InklingWorkerState(visits, rank=0, world=1), tables


def arena_for(bridge, length, device='cuda:0'):
    entry = dict(identity=dict(world=1), signature=bridge._signature())
    config = dict(source=entry, target=entry, length=length, prefix_sha256=digest(list(range(length))))
    slots, _ = _slots(config)
    groups = layout(slots)
    buffers = {key: torch.full(((end-start)//2,), float('nan'), dtype=torch.bfloat16, device=device)
               for key, (start,end) in groups.items()}

    def tensor(key):
        role, rank, _, _ = key.split('/')
        group = f'{role}/{rank}'
        entry = slots[key]
        offset = (entry['offset']-groups[group][0])//2
        return buffers[group][offset:offset+entry['count']].view(entry['shape'])

    return SimpleNamespace(config=config, slots=slots, groups=groups, local_buffer=buffers.__getitem__, tensor=tensor)


def verify(length, strided):
    cpu, tables = fixture(length, strided)
    for v in cpu.visits:
        for pos in range(length):
            b, o = tables[v.attention_name][pos//4], pos%4
            v.kv[b,:,o,:] = torch.arange(v.kv.shape[-1])+pos+v.logical_visit
            v.conv[b,:,o,:] = torch.arange(v.conv.shape[-1])+pos+v.logical_visit
    source, _ = fixture(length, strided, 'cuda:0')
    for src, dst in zip(cpu.visits, source.visits, strict=True):
        dst.kv.copy_(src.kv)
        dst.conv.copy_(src.conv)
    arena = arena_for(source, length)
    gather = move(source, tables, arena, role='source', restore=False)
    snapshot = cpu.export_request(tables, length, request_id='reference')
    for visit, state in enumerate(snapshot['states']):
        for name in STATES:
            actual = arena.tensor(f'source/0/{visit}/{name}')
            torch.testing.assert_close(actual.cpu(), state['groups'][name], rtol=0, atol=0)
            arena.tensor(f'target/0/{visit}/{name}').copy_(actual)
    target, _ = fixture(length, strided, 'cuda:0')
    reference, _ = fixture(length, strided, 'cuda:0')
    reference.restore_request(snapshot, tables)
    restore = move(target, tables, arena, role='target', restore=True)
    for actual, expected in zip(target.visits, reference.visits, strict=True):
        torch.testing.assert_close(actual.kv, expected.kv, rtol=0, atol=0)
        torch.testing.assert_close(actual.conv, expected.conv, rtol=0, atol=0)
    # A nonfinite final element must fail before touching any native page.
    prior = [v.kv.clone() for v in target.visits]
    arena.local_buffer('target/0')[-1] = float('nan')
    try:
        move(target, tables, arena, role='target', restore=True)
    except ValueError as exc:
        assert 'nonfinite' in str(exc)
    else:
        raise AssertionError('nonfinite receiver state was accepted')
    for value,v in zip(prior,target.visits,strict=True):
        assert torch.equal(value,v.kv)
    return dict(length=length, strided=strided, status='ok', gather=gather, restore=restore,
                all_state_bytes_equal=True, all_native_pages_equal=True, nonfinite_rejected_before_writes=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for length in (1,4,9,1031):
        for strided in (False,True):
            rows.append(verify(length,strided))
            atomic_write(args.output/'summary.json',dict(complete=False,records=rows))
            print(json.dumps(rows[-1]),flush=True)
    atomic_write(args.output/'summary.json',dict(complete=True,records=rows))


if __name__=='__main__':
    main()
