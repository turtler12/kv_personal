from types import SimpleNamespace

import pytest
import torch

from kvt_vllm.inkling_local_tail import (
    ACTION,
    AVAILABLE,
    UNAVAILABLE,
    TailPlans,
    export_local_features,
    tail_plan,
    zero_initial_history,
)
from kvt_vllm.inkling_training import STATES
from kvt_vllm.inkling_transfer import digest
from kvt_vllm.inkling_worker import InklingWorkerState, VisitBuffers


@pytest.mark.parametrize('length,start', [(1, 0), (6184, 0), (8192, 0), (8193, 0), (65535, 49152)])
def test_tail_bounds_keep_original_positions_and_explicit_feature_holes(length, start):
    p = tail_plan(length)
    assert (p['start'], p['stop']) == (start, length)
    assert p['conservative_minimum'] == 6184
    assert len(AVAILABLE) == 32 and len(UNAVAILABLE) == 4
    assert set(AVAILABLE) | set(UNAVAILABLE) == {(v, s) for v in range(6) for s in STATES}
    assert not p['global_attention_executed']
    assert p['native_tokens'] <= p['maximum_native_tokens'] == 16383
    assert start % p['native_chunk_tokens'] == 0


def test_short_burn_in_cannot_claim_local_equivalence():
    with pytest.raises(ValueError, match='receptive-field'):
        tail_plan(65536, 4096)


def fixture(length):
    page = 128
    blocks = (length+page-1)//page
    table = torch.arange(blocks, 0, -1, dtype=torch.long)
    visits, tables = [], {}
    for i in range(6):
        kv = torch.full((blocks+1, 1, page, 4), i+1, dtype=torch.bfloat16)
        conv = torch.full((blocks+1, 1, page, 12), i+11, dtype=torch.bfloat16)
        visits.append(VisitBuffers(i, i, 0, f'a{i}', f'c{i}', kv, conv, 2, 4,
                                  1024 if i < 5 else None, 4, ((0, 2), (2, 2), (4, 4), (8, 4))))
        tables[f'a{i}'] = table
        tables[f'c{i}'] = table
    return InklingWorkerState(visits, rank=0, world=1), tables


def test_initialization_zeros_only_original_position_history():
    bridge, tables = fixture(20000)
    start = tail_plan(20000)['start']
    before = [(v.kv.clone(), v.conv.clone()) for v in bridge.visits]
    zero_initial_history(bridge, tables, start)
    for v, (kv, conv) in zip(bridge.visits, before, strict=True):
        if v.window:
            b, o = bridge._slots(kv, tables[v.attention_name], start-1023, start)
            kv[b, :, o, :] = 0
        b, o = bridge._slots(conv, tables[v.convolution_name], start-3, start)
        conv[b, :, o, :] = 0
        assert torch.equal(v.kv, kv) and torch.equal(v.conv, conv)


def test_export_never_presents_unavailable_global_memory_as_valid():
    bridge, tables = fixture(20000)
    bridge.visits[5].kv.fill_(float('nan'))
    bridge.visits[5].conv[..., 4:] = float('nan')
    output = {}
    for v in bridge.visits:
        ks, cs = bridge._ranges(v, 20000)
        for state in STATES:
            rows = 20000-(ks if state in STATES[:2] else cs)
            shape = (rows, 1, 2) if state in STATES[:2] else (rows, 2 if state in STATES[2:4] else 4)
            output[f'source/0/{v.logical_visit}/{state}'] = torch.empty(shape, dtype=torch.bfloat16)
    arena = SimpleNamespace(config=dict(local_tail=tail_plan(20000), length=20000, source_visit_limit=6,
                                       source={'signature': bridge._signature()}), tensor=output.__getitem__)
    export_local_features(bridge, tables, arena)
    for visit, state in AVAILABLE:
        assert torch.all(output[f'source/0/{visit}/{state}'] == visit+(1 if state in STATES[:2] else 11))
    for visit, state in UNAVAILABLE:
        assert torch.count_nonzero(output[f'source/0/{visit}/{state}']) == 0


def test_tail_scheduler_accounts_only_native_suffix_and_holds_original_capture(tmp_path):
    ids = list(range(20000))
    plan = tail_plan(len(ids))
    scheduler = TailPlans(tmp_path, {'model': 'mini'}, 8)
    scheduler.arenas['a'*64] = SimpleNamespace(config=dict(local_tail=plan, source={'identity': {'model': 'mini'}},
                                                           prefix_sha256=digest(ids)))
    request = SimpleNamespace(request_id='r', kv_transfer_params={'inkling_action': ACTION, 'inkling_artifact': 'a'*64},
        num_prompt_tokens=len(ids), prompt_token_ids=ids, num_computed_tokens=0,
        sampling_params=SimpleNamespace(max_tokens=1))
    assert scheduler.matched(request, 0) == (8192, False)
    blocks = SimpleNamespace(blocks=[[SimpleNamespace(block_id=3)]])
    scheduler.allocated(request, blocks, 8192)
    request.num_computed_tokens = 8192
    loads, captures, tails = scheduler.drain_tail(SimpleNamespace(num_scheduled_tokens={'r': 8192}))
    assert not loads and not captures
    assert (tails['r'].native_start, tails['r'].native_stop, tails['r'].initialize) == (8192, 16384, True)
    request.num_computed_tokens = 16384
    loads, captures, tails = scheduler.drain_tail(SimpleNamespace(num_scheduled_tokens={'r': 3616}))
    assert (tails['r'].native_start, tails['r'].native_stop, tails['r'].initialize) == (16384, 20000, False)
    request.num_computed_tokens = 20000
    delayed, result = scheduler.finished(request, [[3]])
    assert delayed and result['sampler_output_discarded']
    assert scheduler.captures['r'].prefix_length == 20000
    assert scheduler.captures['r'].prefix_sha256 == digest(ids)
