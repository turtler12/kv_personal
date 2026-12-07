"""Offline protocol tests; fixtures are synthetic unit cases, never benchmark results."""

import json
from unittest.mock import patch

import pytest

from scripts import inkling_quality as q


def item(i):
    return dict(id=str(i), doc=f'doc-{i // 2}', context=f'Fact {i}: key=blue.', question='What is the key?',
                options=[], gold='["blue"]', history=[], meta={'task': 'niah_single_1', 'length': '4096'})


def manifest(n=2):
    from kvt.config.load import load_evals, to_dict
    spec = to_dict(load_evals().evals['ruler@off'])
    return q.freeze_manifest({'ruler@off': [item(i) for i in range(n)]}, n, 42,
                             {'evals': {'ruler@off': {'spec': spec, 'bench_version': 'v1'}}})


def config(kind='python'):
    common = dict(kind=kind, model='source', revision='source-sha', chat='qwen3', entrypoint='fake:generate')
    big = dict(common, model='target', revision='target-sha')
    return {'arms': {'small': common, 'big': big, 'mapped': dict(big, kind='python',
            source_revision='source-sha', mapper_digest='mapper-sha')}, 'generation': {'temperature': 0}}


def response(**kwargs):
    return dict(text='blue', finish='stop', transfer=dict(mapper_digest='mapper-sha',
                source_revision='source-sha', target_revision='target-sha', mapped_context_tokens=12,
                target_native_context_tokens=0), **kwargs)


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_selection_total_cap_balanced_deterministic():
    pools = {'a': [item(i) for i in range(100)], 'b': [item(i) for i in range(100)]}
    m = q.freeze_manifest(pools, 9, 7, {})
    assert m == q.freeze_manifest({k: list(reversed(v)) for k, v in pools.items()}, 9, 7, {})
    assert len(m['items']) == 9
    assert sum(r['eval_id'] == 'a' for r in m['items']) == 5
    assert m['items'][0]['context'].startswith('Fact ')
    q.validate_manifest(m)
    with pytest.raises(ValueError, match='TOTAL'):
        q.freeze_manifest(pools, 101, 7, {})


def test_selection_duplicate_and_changed_context_rejected():
    with pytest.raises(ValueError, match='duplicate'):
        q.freeze_manifest({'a': [item(0), item(0)]}, 1, 0, {})
    m = manifest()
    m['items'][0]['context'] += ' changed'
    with pytest.raises(ValueError, match='digest'):
        q.validate_manifest(m)


def test_run_pairs_scores_snapshots_and_resumes(tmp_path):
    output = tmp_path / 'answers.jsonl'
    with patch.object(q, 'generate', return_value=response()) as generate:
        q.run(manifest(), config(), output)
        q.run(manifest(), config(), output)
    assert generate.call_count == 6
    result = rows(output)
    assert len(result) == 6
    assert {r['arm'] for r in result} == set(q.ARMS)
    assert all(r['score'] == 1 and r['score_status'] == 'scored' for r in result)
    assert all(r['answer_raw'] == 'blue' and r['raw_response']['text'] == 'blue' for r in result)
    assert json.loads(output.with_suffix('.jsonl.manifest.json').read_text())['n'] == 2
    changed = config()
    changed['generation']['temperature'] = 1
    with pytest.raises(ValueError, match='different manifest/config'):
        q.run(manifest(), changed, output)


def test_transfer_failure_keeps_raw_and_can_retry(tmp_path):
    output = tmp_path / 'answers.jsonl'
    bad = response()
    bad['transfer']['target_native_context_tokens'] = 12
    with patch.object(q, 'generate', return_value=bad):
        q.run(manifest(1), config(), output)
    mapped = rows(output)[-1]
    assert mapped['status'] == 'error' and mapped['score'] is None
    assert mapped['answer_raw'] == 'blue' and mapped['raw_response']['transfer']
    with patch.object(q, 'generate', return_value=response()) as generate:
        q.run(manifest(1), config(), output, retry_errors=True)
    assert generate.call_count == 1
    assert rows(output)[-1]['status'] == 'ok'


@pytest.mark.parametrize('change', ['mapper_digest', 'source_revision', 'target_revision', 'mapped_context_tokens'])
def test_transfer_evidence_must_match(change):
    bad = response()
    bad['transfer'][change] = 0 if change == 'mapped_context_tokens' else 'wrong'
    with pytest.raises(ValueError, match='transfer evidence'):
        q.validate_transfer(bad, config()['arms']['mapped'])


def test_mapped_never_ordinary_chat():
    c = config()
    c['arms']['mapped']['kind'] = 'openai'
    with pytest.raises(ValueError, match='ordinary chat'):
        q.validate_config(c)
    c = config()
    c['arms']['mapped']['revision'] = 'another-target'
    with pytest.raises(ValueError, match='revisions'):
        q.validate_config(c)


def test_unproven_endpoint_receives_no_context(tmp_path):
    c = config()
    c['arms']['mapped'].update(kind='transfer_http', capabilities_url='https://test/capabilities')
    with patch.object(q, '_http', return_value={'protocol': q.PROTOCOL, 'kv_injection': False}) as http:
        with patch.object(q, 'generate', return_value=response()) as generate:
            q.run(manifest(1), c, tmp_path / 'answers.jsonl')
    assert http.call_count == 1
    assert len(http.call_args.args) == 2
    assert generate.call_count == 2
    assert rows(tmp_path / 'answers.jsonl')[-1]['status'] == 'error'


def test_mapped_payload_has_structured_input_no_gold():
    c = config()['arms']['mapped']
    c.update(kind='transfer_http', url='https://test/transfer')
    m = manifest(1)
    m['items'][0]['meta'].update(answer='SECRET', evidence='SPOILER', label=2, rendered='chat')
    with patch.object(q, '_http', return_value=response()) as http:
        q.generate(m['items'][0], m['provenance']['evals']['ruler@off']['spec'], c, {'max_tokens': 2})
    payload = http.call_args.args[2]
    assert 'context' in payload['item'] and 'history' in payload['item']
    assert 'gold' not in payload['item'] and 'messages' not in payload and 'prompt' not in payload
    assert payload['item']['meta'] == {'rendered': 'chat'}
    assert 'SECRET' not in json.dumps(payload) and 'SPOILER' not in json.dumps(payload)


def test_native_payload_uses_kvt_prompt_and_keeps_raw():
    m = manifest(1)
    b = dict(config()['arms']['small'], kind='openai', url='https://test/chat/completions')
    raw = {'choices': [{'message': {'content': 'blue', 'reasoning_content': 'reason'}, 'finish_reason': 'stop'}],
           'input_ids_sha256': 'observed-ids', 'prompt_sha256': 'observed-messages'}
    spec = m['provenance']['evals']['ruler@off']['spec']
    with patch.object(q, '_http', return_value=raw) as http:
        result = q.generate(m['items'][0], spec, b, {'max_tokens': 2})
    assert m['items'][0]['context'] in http.call_args.args[2]['messages'][0]['content']
    assert result['raw_response'] == raw and result['text'] == 'blue'
    assert (result['prompt_sha256'], result['input_ids_sha256']) == ('observed-messages', 'observed-ids')


def test_malformed_response_and_truncation_retained(tmp_path):
    output = tmp_path / 'answers.jsonl'
    responses = [q.ResponseError('malformed', {'bad': 'raw'}), {'text': None}, dict(response(), finish='length')]
    with patch.object(q, 'generate', side_effect=responses):
        q.run(manifest(1), config(), output)
    result = rows(output)
    assert result[0]['raw_response'] == {'bad': 'raw'} and result[0]['status'] == 'error'
    assert result[1]['raw_response'] == {'text': None} and result[1]['status'] == 'error'
    assert result[2]['answer_raw'] == 'blue' and result[2]['score'] == 0


def test_code_scorer_is_pending_without_repository_harness():
    from kvt.config.load import load_evals, to_dict
    m = manifest(1)
    specs = load_evals().evals
    bcb = next(s for s in specs.values() if s.scorer == 'bcb')
    m['provenance']['evals']['ruler@off']['spec'] = to_dict(bcb)
    with patch('kvt.scoring.base.scorer_fn') as scorer:
        score = q.score_response(m, m['items'][0], response(), config()['arms']['big'], {})
    assert score['score_status'] == 'pending_scorer' and score['score'] is None
    scorer.assert_not_called()


def test_rescore_does_not_regenerate(tmp_path):
    source, output = tmp_path / 'answers.jsonl', tmp_path / 'rescored.jsonl'
    m, c = manifest(1), config()
    with patch.object(q, 'generate', return_value=response()):
        q.run(m, c, source)
    with patch.object(q, 'generate') as generate:
        q.rescore(m, c, source, output)
    generate.assert_not_called()
    assert [r['score'] for r in rows(output)] == [1, 1, 1]


def test_native_then_mapped_append_same_run_key(tmp_path):
    output = tmp_path / 'answers.jsonl'
    m, c = manifest(1), config()
    with patch.object(q, 'generate', return_value=response()) as generate:
        q.run(m, c, output, arms=('small', 'big'))
        assert len(rows(output)) == 2
        q.run(m, c, output, arms=('mapped',))
    assert generate.call_count == 3
    assert len({r['run_key'] for r in rows(output)}) == 1
    assert all(r['prompt_tokens'] is None and r['context_tokens'] is None for r in rows(output))


def test_python_plugin_never_receives_gold_or_answer_metadata():
    from types import SimpleNamespace
    from unittest.mock import Mock
    m = manifest(1)
    m['items'][0]['meta'].update(answer='SECRET', evidence={'answer': 'SPOILER'})
    callback = Mock(return_value=response())
    with patch.object(q.importlib, 'import_module', return_value=SimpleNamespace(generate=callback)):
        # Build public inputs first: the patched import_module belongs only to callback dispatch.
        q.generate(m['items'][0], m['provenance']['evals']['ruler@off']['spec'],
                   config()['arms']['mapped'], {})
    public = callback.call_args.kwargs['item']
    assert public['meta'] == {} and 'gold' not in public
    assert 'SECRET' not in json.dumps(public) and 'SPOILER' not in json.dumps(public)


@pytest.mark.parametrize('served', [{'revision': 'wrong'}, {'thinking': True}])
def test_served_provenance_mismatch_is_recorded_as_error(tmp_path, served):
    output = tmp_path / 'answers.jsonl'
    with patch.object(q, 'generate', return_value=response(served=served)):
        q.run(manifest(1), config(), output, arms=('small',))
    assert rows(output)[0]['status'] == 'error'
    assert rows(output)[0]['answer_raw'] == 'blue'


def test_selector_uses_pinned_loader_offline(monkeypatch):
    import kvt.evals.benches
    from kvt.evals.base import BenchItem
    class Loader:
        version = 'fixture'
        def items(self, which, **kwargs):
            assert which == 'eval'
            return [BenchItem(**item(0))]
    monkeypatch.setattr(kvt.evals.benches, 'bench', lambda name: Loader())
    m = q.select(['ruler@off'], 1, 42)
    assert m['provenance']['offline'] is True
    assert m['provenance']['evals']['ruler@off']['bench_version'] == 'fixture'


def test_inkling_structured_final_answers_score_without_fake_chat_format():
    m = manifest(1)
    for arm in q.ARMS:
        b = dict(config()['arms'][arm], chat='inkling2', model='thinkingmachines/Inkling-2-Small',
                 response_format=q.FINAL_CONTENT)
        result = response(response_format=q.FINAL_CONTENT, reasoning='private reasoning: red')
        scored = q.score_response(m, m['items'][0], result, b, {})
        assert scored['score'] == 1
    # Identity cut retains marker-like content literally rather than applying Qwen rules.
    assert q.FinalContentReply(None, False).text(type('Row', (), {'text': '<think>blue</think>'})()) == '<think>blue</think>'
    from kvt.config.load import load_evals, to_dict
    m['provenance']['evals']['ruler@off']['spec'] = to_dict(load_evals().evals['arc_chat@off'])
    m['items'][0]['gold'] = 'A'
    result['text'] = 'Answer: A'
    assert q.score_response(m, m['items'][0], result, b, {})['score'] == 1


def test_structured_final_contract_is_explicit_and_validated():
    b = dict(config()['arms']['mapped'], chat='inkling2', response_format=q.FINAL_CONTENT)
    with pytest.raises(ValueError, match='explicit'):
        q.final_content_response(response(), b)
    with pytest.raises(ValueError, match='finish'):
        q.final_content_response(dict(response(), response_format=q.FINAL_CONTENT, finish='unknown'), b)
    with pytest.raises(ValueError, match='separate'):
        q.final_content_response(response(response_format=q.FINAL_CONTENT, reasoning={'text': 'not text'}), b)
    m = manifest(1)
    with pytest.raises(ValueError, match='raw scoring unsupported for inkling2'):
        q.score_response(m, m['items'][0], response(), dict(b, response_format='raw'), {})


def test_supplemental_builder_rejects_changed_source_pin(tmp_path):
    from scripts.inkling_extra_items import build
    (tmp_path / 'zebralogic.parquet').write_bytes(b'changed or wrong dataset')
    with pytest.raises(ValueError, match='different from inspected original project pin'):
        build(tmp_path)


def capped_native_raw(**updates):
    raw = {'choices': [{'message': {'role': 'assistant', 'content': None, 'reasoning': 'Answer: blue'},
                        'finish_reason': 'length'}],
           'usage': {'prompt_tokens': 7, 'completion_tokens': 1024}, 'model': 'source'}
    raw.update(updates)
    return raw


def test_vllm_reasoning_only_length_cap_is_zero_credit_not_transport_error(tmp_path):
    raw = capped_native_raw()
    c = config()
    c['arms']['small'] = dict(c['arms']['small'], kind='openai', url='http://unused')
    output = tmp_path / 'capped.jsonl'
    with patch.object(q, '_http', return_value=raw):
        q.run(manifest(1), c, output, arms=('small',))
    row = rows(output)[0]
    assert row['status'] == 'ok' and row['score'] == 0 and row['correct'] is False
    assert row['answer_raw'] == ''
    assert row['raw_response']['reasoning'] == 'Answer: blue'
    assert row['raw_response']['raw_response'] == raw
    assert row['raw_response']['empty_final'] and row['raw_response']['truncated']
    assert row['raw_response']['finish'] == 'length'
    assert row['score_detail']['detail']['outcome'] == 'truncated_without_final'


@pytest.mark.parametrize('mutation', ['stop', 'missing_content', 'bad_reasoning', 'no_usage', 'tool_call'])
def test_null_final_requires_legitimate_length_capped_structure(mutation):
    raw = capped_native_raw()
    message = raw['choices'][0]['message']
    if mutation == 'stop':
        raw['choices'][0]['finish_reason'] = 'stop'
    elif mutation == 'missing_content':
        message.pop('content')
    elif mutation == 'bad_reasoning':
        message['reasoning'] = {'not': 'text'}
    elif mutation == 'no_usage':
        raw.pop('usage')
    else:
        message['tool_calls'] = [{'function': {'name': 'something'}}]
    with pytest.raises(q.ResponseError):
        q.parse_openai_response(raw)


def test_native_reasoning_alias_preserves_final_and_rejects_conflicting_aliases():
    raw = capped_native_raw()
    raw['choices'][0]['message']['content'] = 'blue'
    parsed = q.parse_openai_response(raw)
    assert parsed['text'] == 'blue' and parsed['reasoning'] == 'Answer: blue'
    raw['choices'][0]['message']['reasoning_content'] = 'different reasoning'
    with pytest.raises(q.ResponseError):
        q.parse_openai_response(raw)


def native_reparse_fixture(tmp_path, raw=None):
    m, c = manifest(1), config()
    c['arms']['small'] = dict(c['arms']['small'], kind='openai', url='http://unused')
    item = m['items'][0]
    spec = m['provenance']['evals'][item['eval_id']]['spec']
    ids = list(range(7))
    boundary = dict(uid=item['uid'], input_ids=ids, input_ids_sha256=q.digest(ids), prompt_tokens=7,
                    native_head_tokens=1, mapped_context_tokens=5, native_suffix_tokens=1,
                    mapped_token_slice=[1, 6], rendered_prompt_sha256='rendered',
                    prompt_sha256=q.input_payload(item, spec)['prompt_sha256'])
    body = dict(format='inkling-quality-token-ledger-v1', manifest_sha256=m['manifest_sha256'],
                models={'mini': {'revision': 'source-sha'}, 'small': {'revision': 'target-sha'}}, items=[boundary])
    ledger = {**body, 'ledger_sha256': q.digest(body)}
    raw = capped_native_raw() if raw is None else raw
    source = tmp_path / 'original.jsonl'
    with patch.object(q, '_http', return_value=raw):
        q.run(m, c, source, arms=('small',), token_ledger=ledger)
    old = rows(source)[0]
    old.update(status='error', score=None, correct=None, score_status='not_scored', answer_raw=None,
               error='ValueError: backend response text must be a string (raw response retained)')
    old['raw_response'] = dict(text=None, finish=raw['choices'][0]['finish_reason'], think_closed=True,
                               looped=False, response_format=q.FINAL_CONTENT, reasoning=None,
                               gen_tokens=raw.get('usage', {}).get('completion_tokens'),
                               prompt_tokens=raw.get('usage', {}).get('prompt_tokens'),
                               context_tokens=None, served=raw.get('served', {}), raw_response=raw)
    source.write_text(json.dumps(old) + '\n')
    return m, c, ledger, source


def test_offline_reparse_recovers_length_cap_without_inference_and_archives_original(tmp_path):
    m, c, ledger, source = native_reparse_fixture(tmp_path)
    original = source.read_bytes()
    output = tmp_path / 'repaired.jsonl'
    with patch.object(q, 'generate') as generate, patch.object(q, '_http') as http:
        q.rescore(m, c, source, output, reparse_native_responses=True, token_ledger=ledger)
    generate.assert_not_called()
    http.assert_not_called()
    result = rows(output)[0]
    assert result['status'] == 'ok' and result['score'] == 0 and result['answer_raw'] == ''
    assert result['raw_response']['reasoning'] == 'Answer: blue'
    assert result['native_reparse']['original_status'] == 'error'
    assert result['run_key'] == rows(source)[0]['run_key']
    assert not result['revision_verified'] and not result['token_ids_verified']
    assert source.read_bytes() == original
    assert output.with_suffix('.jsonl.reparse-source.jsonl').read_bytes() == original
    from scripts.inkling_report import report
    paired, _ = report(m, output)
    assert 'small_truncated_or_looping' in paired[0]['flags']
    assert paired[0]['answers']['small']['score'] == 0


@pytest.mark.parametrize('invalid', ['revision', 'thinking', 'tokens', 'malformed'])
def test_offline_reparse_retains_real_validation_errors(tmp_path, invalid):
    raw = capped_native_raw()
    if invalid == 'revision':
        raw['served'] = {'revision': 'other-revision'}
    elif invalid == 'thinking':
        raw['served'] = {'thinking': True}
    elif invalid == 'tokens':
        raw['usage']['prompt_tokens'] = 8
    else:
        raw['choices'][0]['finish_reason'] = 'stop'
    m, c, ledger, source = native_reparse_fixture(tmp_path, raw)
    output = tmp_path / 'still-error.jsonl'
    q.rescore(m, c, source, output, reparse_native_responses=True, token_ledger=ledger)
    result = rows(output)[0]
    assert result['status'] == 'error' and result['score'] is None
    assert result['native_reparse']['status'] == 'rejected'
    assert result['raw_response'] == rows(source)[0]['raw_response']


def test_offline_reparse_preserves_transport_error_and_requires_original_ledger(tmp_path):
    m, c, ledger, source = native_reparse_fixture(tmp_path)
    old = rows(source)[0]
    old.update(raw_response='upstream unavailable', error='ResponseError: HTTP 503')
    source.write_text(json.dumps(old) + '\n')
    output = tmp_path / 'transport.jsonl'
    q.rescore(m, c, source, output, reparse_native_responses=True, token_ledger=ledger)
    result = rows(output)[0]
    assert result['status'] == 'error' and result['raw_response'] == 'upstream unavailable'
    assert result['error'] == 'ResponseError: HTTP 503' and 'native_reparse' not in result
    ledger['items'][0]['input_ids'][0] += 1
    with pytest.raises(ValueError, match='ledger digest mismatch'):
        q.rescore(m, c, source, tmp_path / 'invalid.jsonl', reparse_native_responses=True, token_ledger=ledger)


def test_empty_truncated_final_gets_zero_without_calling_external_scorer():
    from types import SimpleNamespace
    parsed = q.parse_openai_response(capped_native_raw())
    m = manifest(1)
    backend = dict(config()['arms']['small'], kind='openai')
    with patch('kvt.scoring.base.scorer_info', return_value=SimpleNamespace(version='v1', harness=True, endpoint=True)), \
            patch('kvt.scoring.base.scorer_fn') as scorer:
        score = q.score_response(m, m['items'][0], parsed, backend, {})
    scorer.assert_not_called()
    assert score['score'] == 0 and score['score_status'] == 'scored'
