from types import SimpleNamespace

import torch

from kvt_vllm.inkling_opening_cache import OpeningCache


def fixture(tmp_path):
    captures, allocations = [], []
    client = SimpleNamespace(metadata=dict(identity={'model': 'pinned', 'world': 1}, implementation_sha256='runtime'),
                             call=lambda route, body: captures.append(body) or {'request_id': body['nonce']})

    def factory(path, source, target, ids):
        path.mkdir(parents=True)
        buffers = {'source/0': torch.arange(8, dtype=torch.bfloat16), 'target/0': torch.zeros(8, dtype=torch.bfloat16)}
        obj = SimpleNamespace(directory=path, ready=lambda *a: None, claim=lambda *a: None,
                              publish=lambda *a: None, local_buffer=buffers.__getitem__,
                              envelopes=lambda role: [buffers['source/0']], close=lambda: None)
        allocations.append(obj)
        return obj

    return client, captures, allocations, factory


def test_only_identical_actual_tokens_reuse_and_cold_fill_is_recorded(tmp_path):
    client, calls, allocations, factory = fixture(tmp_path)
    with OpeningCache(client, tmp_path, factory, namespace='mapped') as cache:
        first, receipt = cache.get(list(range(12)), 'a'*32)
        assert not receipt['warm_hit'] and receipt['cold_fill_charged_to_first_request']
        assert torch.equal(first['arena'].local_buffer('target/0'), first['arena'].local_buffer('source/0'))
        same, hit = cache.get(list(range(12)), 'b'*32)
        assert same is first and hit['warm_hit'] and hit['first_request_nonce'] == 'a'*32
        changed, miss = cache.get([*range(11), 99], 'c'*32)
        assert changed is not first and not miss['warm_hit'] and len(calls) == 2
    assert not any(a.directory.exists() for a in allocations)


def test_independent_native_and_mapped_caches_both_pay_their_first_fill(tmp_path):
    client, calls, _, factory = fixture(tmp_path)
    with OpeningCache(client, tmp_path, factory, namespace='native') as native, \
            OpeningCache(client, tmp_path, factory, namespace='mapped') as mapped:
        assert not native.get(list(range(12)), 'a'*32)[1]['warm_hit']
        assert not mapped.get(list(range(12)), 'b'*32)[1]['warm_hit']
        assert len(calls) == 2


def test_bounded_cache_evicts_old_template(tmp_path):
    client, _, _, factory = fixture(tmp_path)
    with OpeningCache(client, tmp_path, factory, namespace='mapped', capacity=1) as cache:
        old, _ = cache.get(list(range(12)), 'a'*32)
        cache.get([*range(11), 99], 'b'*32)
        assert not old['arena'].directory.exists() and len(cache.entries) == 1
