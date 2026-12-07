"""Offline Ollama protocol tests: no model server or inference invoked."""

import hashlib
import json
from types import SimpleNamespace

import pytest

from kvt.config.load import load_evals, to_dict
from scripts import inkling_native_pilot as n
from scripts.inkling_quality import freeze_manifest

MODEL = 'inkling-2-mini:26b-a5b-nvfp4'


class FakeClient:
    def __init__(self, count=20):
        self.calls = []
        self.count = count

    def json(self, route, payload=None):
        if route == '/api/version':
            return {'version': 'fixture-version'}
        if route == '/api/tags':
            return {'models': [{'name': MODEL, 'digest': 'a' * 64}]}
        assert route == '/api/show' and payload == {'model': MODEL}
        return {'model_info': {'inkling2.context_length': 131072}, 'template': 'fixture'}

    def chat(self, payload):
        self.calls.append(payload)
        yield {'message': {'content': 'bl'}, 'done': False}
        yield {'message': {'content': 'ue'}, 'done': True, 'done_reason': 'stop',
               'prompt_eval_count': self.count, 'prompt_eval_duration': 12345,
               'eval_count': 2, 'eval_duration': 123, 'load_duration': 12, 'total_duration': 12480}


def setup(tmp_path):
    tokenizer = tmp_path / 'tokenizer.json'
    tokenizer.write_bytes(b'fixture-tokenizer')
    spec = to_dict(load_evals().evals['ruler@off'])
    pools = {'ruler@off': [dict(id=str(i), doc=f'doc{i}', context='key=blue', question='Find key.',
             gold='["blue"]', options=[], history=[], meta={'task': 'niah_single_1', 'length': '4096'})
             for i in range(4)]}
    manifest = freeze_manifest(pools, 4, 42, {'evals': {'ruler@off': {'spec': spec, 'bench_version': 'v1'}},
        'tokenizer_context_count': {'path': str(tokenizer), 'sha256': hashlib.sha256(tokenizer.read_bytes()).hexdigest()}})
    path = tmp_path / 'manifest.json'
    path.write_text(json.dumps(manifest))
    args = SimpleNamespace(manifest=path, evals=['ruler@off'], uids=None, per_eval=2,
             url='http://127.0.0.1:11591', model=MODEL, seed=42, output=tmp_path / 'native.jsonl')
    return manifest, args


@pytest.mark.parametrize('url', ['https://example.com', 'http://127.0.0.1.evil.com', 'http://user@localhost:1234',
                                'http://localhost:1234/v1', 'file:///tmp/server'])
def test_remote_or_ambiguous_routes_refused(url):
    with pytest.raises(ValueError):
        n.local_url(url)


def test_no_cloud_or_implicit_model_pull():
    client = FakeClient()
    with pytest.raises(ValueError, match='cloud'):
        n.preflight(client, MODEL + '-cloud')
    with pytest.raises(ValueError, match='not already present locally'):
        n.preflight(client, 'inkling-2-mini:missing')
    assert n.preflight(client, MODEL)['digest'] == 'a' * 64


def test_exact_selection_and_no_extra_uids(tmp_path):
    manifest, _ = setup(tmp_path)
    selected = n.select_items(manifest, ['ruler@off'], per_eval=2)
    assert [r['uid'] for r in selected] == [r['uid'] for r in manifest['items'][:2]]
    assert n.select_items(manifest, uids=[selected[0]['uid']]) == selected[:1]
    with pytest.raises(ValueError, match='not in frozen'):
        n.select_items(manifest, uids=['made-up'])


def test_native_capture_scoring_resume_and_phase_counters(tmp_path):
    manifest, args = setup(tmp_path)
    client = FakeClient()
    n.run(args, client=client, count_tokens=lambda text: 10)
    n.run(args, client=client, count_tokens=lambda text: 10)
    rows = [json.loads(line) for line in args.output.read_text().splitlines()]
    assert len(client.calls) == len(rows) == 2
    assert {r['uid'] for r in rows} == {r['uid'] for r in manifest['items'][:2]}
    assert all(r['score'] == 1 and r['answer_raw'] == 'blue' for r in rows)
    assert all(r['ollama_counters']['prompt_eval_duration'] == 12345 for r in rows)
    assert all(r['prefix_cache_state'] == 'uncontrolled' for r in rows)
    assert all(call['think'] is False and call['stream'] is True for call in client.calls)
    assert all(call['options']['num_ctx'] >= 10 + call['options']['num_predict'] for call in client.calls)
    assert len(rows[0]['raw_response']) == 2


def test_possible_truncation_fails_but_keeps_answer(tmp_path):
    _, args = setup(tmp_path)
    n.run(args, client=FakeClient(count=0), count_tokens=lambda text: 100)
    row = json.loads(args.output.read_text().splitlines()[0])
    assert row['status'] == 'error' and 'truncation' in row['error']
    assert row['answer_raw'] == 'blue' and row['score'] is None


def test_context_overflow_refused_and_unexpected_reasoning_saved():
    with pytest.raises(ValueError, match='exceeds'):
        n.allocate_context(10000, 2, 2048, 4096)
    saved = []
    with pytest.raises(ValueError, match='reasoning despite'):
        n.collect(iter([{'message': {'content': 'A', 'thinking': 'hidden'},
                         'done': True, 'done_reason': 'stop'}]), saved)
    assert saved[0]['message']['thinking'] == 'hidden'
