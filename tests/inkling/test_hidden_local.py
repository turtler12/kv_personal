import pytest
import torch

from kvt_vllm.inkling_hidden_local import TARGETS, local_positions, overlay, prepare
from kvt_vllm.inkling_pilot import _job, freeze_plan
from kvt_vllm.inkling_training import STATES
from kvt_vllm.inkling_transfer import digest
from scripts.inkling_window_repair import window_plan


def test_local_plan_keeps_original_prompt_and_joint_window_tail_exact():
    ids = list(range(12+4096+20))
    boundary = dict(uid='dev', eval_id='task', input_ids=ids, input_ids_sha256=digest(ids), native_head_tokens=12,
                    mapped_context_tokens=4096, native_suffix_tokens=20)
    original = _job('dev', boundary, {'max_tokens': 2048}, item_id='dev', messages=[])
    native = freeze_plan(dict(kind='quality', quality={}, items=[original]))
    comparison = window_plan(native, window=1024, per_eval=1)
    changed = prepare(comparison)
    assert changed['items'] == comparison['items']
    assert changed['hidden_local']['adapted_target_visits'] == [0, 24, 46]
    assert local_positions(changed['items'][0]) == list(range(original['prefix_length']-1024-1023, original['prefix_length']-1024))
    assert len(local_positions(changed['items'][0])) == 1023
    with pytest.raises(ValueError, match='joint-window'):
        prepare(native)


@pytest.mark.parametrize('length', [20, 1040])
def test_overlay_changes_only_declared_local_kv_keeps_globals_convs_opening(length):
    head, world = 12, 8
    globals_ = set(range(5, 48, 6))
    signature = [dict(window=None if i in globals_ else 1024, heads=1, head_dim=2) for i in range(48)]
    original = []
    for rank in range(world):
        states = []
        for i, spec in enumerate(signature):
            start = 0 if spec['window'] is None else max(0, length-1023)
            groups = {key: torch.full((length-start, 1, 2) if key in STATES[:2] else (3, 2),
                                      i+rank+1, dtype=torch.bfloat16) for key in STATES}
            states.append(dict(kv_start=start, conv_start=length-3, groups=groups))
        original.append({'snapshot': dict(rank=rank, prefix_length=length, signature=signature, states=states)})
    positions = torch.arange(max(head, length-1023), length)
    rows = torch.arange(len(positions)*16).reshape(-1,16).bfloat16()
    predictions = {f'{v}.{state}': rows for v in TARGETS for state in STATES[:2]}
    result = overlay(original, predictions, positions, head)
    for rank, (old, new) in enumerate(zip(original, result, strict=True)):
        for visit in range(48):
            before, after = old['snapshot']['states'][visit], new['snapshot']['states'][visit]
            for state in STATES:
                if visit in TARGETS and state in STATES[:2]:
                    offset = int(positions[0])-before['kv_start']
                    assert torch.equal(after['groups'][state][offset:].flatten(1), rows[:,rank*2:(rank+1)*2])
                    assert torch.equal(after['groups'][state][:offset], before['groups'][state][:offset])
                    assert (before['groups'][state] == visit+rank+1).all()
                else:
                    assert after['groups'][state] is before['groups'][state]
    with pytest.raises(ValueError, match='positions mismatch'):
        overlay(original, predictions, positions+1, head)
