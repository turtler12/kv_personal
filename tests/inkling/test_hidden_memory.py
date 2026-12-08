from types import SimpleNamespace

import pytest
import torch

from kvt_vllm import inkling_hidden_memory as memory
from kvt_vllm.inkling_compact_memory import compact_job
from kvt_vllm.inkling_pilot import _job, freeze_plan
from kvt_vllm.inkling_training import STATES
from kvt_vllm.inkling_transfer import digest


class Tokenizer:
    def decode(self, ids, **kwargs):
        return ' '.join(map(str, ids))

    def encode(self, text, **kwargs):
        return SimpleNamespace(ids=[999])


def test_prepare_preserves_exact_wide_evidence_and_omitted_anchor_positions():
    ids = list(range(12 + 128 + 7))
    boundary = dict(input_ids=ids, input_ids_sha256=digest(ids), native_head_tokens=12,
                    mapped_context_tokens=128, native_suffix_tokens=7, prompt_sha256='canonical')
    original = _job('dev', boundary, {'max_tokens': 2048}, item_id='dev', messages=[])
    wide = compact_job(original, Tokenizer(), 32, 2048, short_fraction=0.9, sparse=True)
    plan = freeze_plan(dict(kind='quality', quality={}, items=[wide], policy={'slots': 32, 'sparse': True}))
    changed = memory.prepare(plan, Tokenizer())
    actual = changed['items'][0]
    assert actual['boundary']['input_ids'][actual['prefix_length']:] == wide['boundary']['input_ids'][wide['prefix_length']:]
    assert actual['replay']['compressed_input_ids'] == wide['replay']['compressed_input_ids']
    m = actual['memory']
    assert m['source_length'] == original['prefix_length']
    assert m['source_ids_sha256'] == digest(ids[:original['prefix_length']])
    assert m['source_future_lookahead'] is False
    assert m['bins'] == wide['memory']['bins']
    assert all(not any(a <= pos < b for a, b in m['native_evidence_spans']) for pos in m['source_anchor_positions'])
    assert all(0 <= pos < m['source_length'] for pos in m['source_anchor_positions'])
    assert len(m['source_anchor_positions']) <= 32
    assert actual['generation'] == original['generation']
    invalid = freeze_plan(dict(kind='quality', quality={}, items=[wide], policy={'slots': 32}))
    with pytest.raises(ValueError, match='existing genuine sparse'):
        memory.prepare(invalid, Tokenizer())


def test_eight_rank_snapshot_global_values_opening_and_zero_local_repair():
    world, head, length = 8, 2, 5
    signature = [dict(visit=i, window=None if i == 0 else 4, kernel_size=4, heads=1, head_dim=2, hidden_size=4)
                 for i in range(2)]
    heads = []
    for rank in range(world):
        states = []
        for _spec in signature:
            groups = {state: torch.full((head, 1, 2) if state in STATES[:2] else
                                        (head, 4 if state in STATES[4:] else 2), rank + 1, dtype=torch.bfloat16)
                      for state in STATES}
            states.append(dict(kv_start=0, conv_start=0, groups=groups))
        heads.append({'snapshot': {'prefix_length': head, 'states': states}})
    k = torch.arange(3 * 16).reshape(3, 16).bfloat16()
    predictions = {'0.cached_k': k, '0.cached_v': -k}
    snapshots = memory.snapshots(predictions, heads, signature, length, head, world, 'artifact')
    assert len(snapshots) == 8
    for rank, snapshot in enumerate(snapshots):
        assert snapshot['rank'] == rank and snapshot['prefix_length'] == length
        global_state, local = snapshot['states']
        assert torch.equal(global_state['groups']['cached_k'][head:].flatten(1), k[:, rank*2:(rank+1)*2])
        assert torch.equal(global_state['groups']['cached_v'][head:].flatten(1), -k[:, rank*2:(rank+1)*2])
        assert (global_state['groups']['cached_k'][:head] == rank+1).all()
        assert all(not value.any() for value in local['groups'].values())
        assert all(not global_state['groups'][key].any() for key in STATES[2:])
    with pytest.raises(ValueError, match='exactly GLOBAL'):
        memory.snapshots({**predictions, '1.cached_k': k}, heads, signature, length, head, world, 'artifact')
