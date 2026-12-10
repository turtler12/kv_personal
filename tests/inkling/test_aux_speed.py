from types import SimpleNamespace

import pytest

from kvt_vllm.inkling_aux_base_map import overwritten
from kvt_vllm.inkling_aux_timing import execution_recipe, map_then_overlay, quality_result
from kvt_vllm.inkling_training import STATES
from kvt_vllm.inkling_transfer import digest


@pytest.mark.parametrize('anchor', [5, 11, 17])
@pytest.mark.parametrize('early', [False, True])
def test_omitted_maps_are_exactly_replaced(anchor, early):
    actual = {(v, s) for v in range(48) for s in STATES if overwritten(v, s, anchor, early)}
    exact = {(v, s) for v in range(anchor) for s in STATES} if early else set()
    globals_ = {(v, s) for v in range(5, 48, 6) for s in STATES[:2]}
    assert actual == exact | globals_
    assert all((v, s) not in actual for v in range(anchor, 48) for s in STATES[2:])


def mapper_fixture(ranks=None):
    ranks = range(8) if ranks is None else ranks
    events = []
    arena = SimpleNamespace(config={'target': {'identity': {'world': 8}}},
                            publish=lambda *args: events.append(('publish', *args)))

    def run(rid, heads, n):
        assert arena.auxiliary_overlay_pending
        for rank in ranks:
            arena.publish('target', rank, rid)
        assert not events
        return {'base': True}

    return SimpleNamespace(arena=arena, run_head=run), events


def test_composite_publication_follows_overlay():
    mapper, events = mapper_fixture()

    def overlay():
        assert not events
        events.append(('overlay',))
        return {'complete': True}

    result = map_then_overlay(mapper, 'request', [], 12, overlay)
    assert result['auxiliary']['complete']
    assert events[0] == ('overlay',)
    assert events[1:] == [('publish', 'target', r, 'request') for r in range(8)]
    assert not mapper.arena.auxiliary_overlay_pending


def test_failed_overlay_never_publishes():
    mapper, events = mapper_fixture()
    original = mapper.arena.publish

    def fail():
        raise RuntimeError('failed overlay')

    with pytest.raises(RuntimeError, match='failed overlay'):
        map_then_overlay(mapper, 'request', [], 12, fail)
    assert not events and mapper.arena.publish is original
    assert not mapper.arena.auxiliary_overlay_pending


@pytest.mark.parametrize('ranks', [range(7), [*range(8), 7]])
def test_incomplete_or_duplicate_ranks_do_not_publish(ranks):
    mapper, events = mapper_fixture(ranks)
    with pytest.raises(ValueError, match='missing or duplicated'):
        map_then_overlay(mapper, 'request', [], 12, lambda: {})
    assert not events


def test_quality_rejects_changed_generation_budget_before_scoring():
    job = dict(boundary={'input_ids': [1, 2]}, generation={'max_tokens': 2048})
    reply = dict(input_ids_sha256=digest([1, 2]), generation={'max_tokens': 32})
    with pytest.raises(ValueError, match='full generation budget'):
        quality_result({}, job, reply)


def test_quality_rejects_different_question_before_scoring():
    job = dict(boundary={'input_ids': [1, 2]}, generation={'max_tokens': 2048})
    reply = dict(input_ids_sha256=digest([1, 3]), generation=job['generation'])
    with pytest.raises(ValueError, match='quality prompt'):
        quality_result({}, job, reply)


def test_chunk_schedule_is_a_distinct_execution_candidate():
    fields = dict(max_num_batched_tokens=2048, max_model_len=65537, kv_cache_dtype='bfloat16',
                  enforce_eager=True, async_scheduling=False, enable_prefix_caching=False, tensor_parallel_size=8)
    native = dict(identity={'model': 'pinned'}, implementation_sha256='runtime', settings=fields)
    larger = dict(native, settings=dict(fields, max_num_batched_tokens=8192))
    recipe = {'recipe_digest': 'same-weights'}
    assert execution_recipe(recipe, native, native, False)['execution_candidate_digest'] != \
        execution_recipe(recipe, native, larger, False)['execution_candidate_digest']
