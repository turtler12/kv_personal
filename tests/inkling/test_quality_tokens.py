"""Exact boundary units with a transparent tokenizer; no model/server inference."""

import copy
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from kvt.config.load import load_evals, to_dict
from scripts import inkling_quality as q
from scripts import inkling_quality_tokens as t

TEMPLATE = '{% for message in messages %}<{{message.role}}>{{message.content}}</{{message.role}}>{% endfor %}'


class CharacterTokenizer:
    def encode(self, text, **kwargs):
        return SimpleNamespace(ids=list(map(ord, text)), offsets=[(i, i + 1) for i in range(len(text))])

    def decode(self, ids, **kwargs):
        return ''.join(map(chr, ids))


def setup(name='ruler@off'):
    spec = to_dict(load_evals().evals[name])
    row = dict(id='1', doc='doc1', context='blue', question='What color?', options=[], history=[],
               gold='["blue"]', meta={'task': 'niah_single_1', 'length': '4096', 'answer': 'SECRET'})
    if name == 'arc_chat@off':
        row.update(context='', options=['one', 'two'], gold='A', meta={})
    if name == 'locomo@off':
        row.update(context='', history=[{'role': 'user', 'content': 'hello'},
                                       {'role': 'assistant', 'content': 'world'}])
    manifest = q.freeze_manifest({name: [row]}, 1, 42, {'evals': {name: {'spec': spec, 'bench_version': 'v1'}}})
    return manifest, manifest['items'][0], spec


@pytest.mark.parametrize('name', ['ruler@off', 'arc_chat@off', 'locomo@off'])
def test_partition_preserves_full_original_ids_and_safe_inputs(name):
    _, row, spec = setup(name)
    result = t.partition(row, spec, CharacterTokenizer(), TEMPLATE)
    first, end = result['mapped_token_slice']
    ids = result['input_ids']
    assert ids[:first] + ids[first:end] + ids[end:] == ids
    assert result['native_head_tokens'] + result['mapped_context_tokens'] + result['native_suffix_tokens'] == len(ids)
    text = CharacterTokenizer().decode(ids)
    assert 'SECRET' not in text
    if name == 'locomo@off':
        mapped = CharacterTokenizer().decode(ids[first:end])
        tail = CharacterTokenizer().decode(ids[end:])
        assert 'hello' in mapped and 'world' in mapped and 'What color?' not in mapped
        assert 'What color?' in tail and result['history_messages'] == 2
    elif name == 'arc_chat@off':
        assert 'What color?' in CharacterTokenizer().decode(ids[first:end])
        assert result['partition_policy'] == 'question_options_body'


def test_full_split_keeps_final_original_token_native():
    _, row, spec = setup('arc_chat@off')
    spec['split'] = 'full'
    result = t.partition(row, spec, CharacterTokenizer(), TEMPLATE)
    assert result['native_suffix_tokens'] == 1
    assert result['mapped_token_slice'][1] == len(result['input_ids']) - 1


def test_single_crossing_token_is_kept_native_without_reencoding():
    begin, end, crossing = t.token_window([(0, 3), (3, 7), (7, 10), (10, 12)], 3, 8)
    assert (begin, end, crossing) == (1, 2, [2])
    original = [41, 42, 43, 44]
    assert original[:begin] + original[begin:end] + original[end:] == original
    with pytest.raises(ValueError, match='more than one token'):
        t.token_window([(0, 3), (3, 7), (7, 10), (10, 12)], 2, 8)


def ledger(manifest, row, spec):
    entry = t.partition(row, spec, CharacterTokenizer(), TEMPLATE)
    body = dict(format='inkling-quality-token-ledger-v1', manifest_sha256=manifest['manifest_sha256'],
                models={'mini': {'revision': 's'}, 'small': {'revision': 'b'}}, items=[entry])
    return {**body, 'ledger_sha256': q.digest(body)}


def test_ledger_corruption_or_foreign_manifest_rejected():
    manifest, row, spec = setup()
    value = ledger(manifest, row, spec)
    assert t.validate_ledger(value, manifest)[row['uid']]['mapped_context_tokens'] > 1
    value['items'][0]['input_ids'][0] += 1
    with pytest.raises(ValueError, match='digest mismatch'):
        t.validate_ledger(value, manifest)
    value = ledger(manifest, row, spec)
    other = copy.deepcopy(manifest)
    other['manifest_sha256'] = 'foreign'
    with pytest.raises(ValueError, match='different quality manifest'):
        t.validate_ledger(value, other)


def test_quality_run_rejects_one_token_transfer_against_full_ledger(tmp_path):
    manifest, row, spec = setup()
    value = ledger(manifest, row, spec)
    expected = value['items'][0]
    common = dict(kind='python', model='small', revision='s', chat='qwen3', entrypoint='unused:unused')
    big = dict(common, model='big', revision='b')
    config = {'arms': {'small': common, 'big': big, 'mapped': dict(big, source_revision='s', mapper_digest='m')}}
    transfer = {k: expected[k] for k in ('mapped_context_tokens', 'native_head_tokens', 'native_suffix_tokens',
                                        'input_ids_sha256', 'prompt_sha256', 'rendered_prompt_sha256')}
    transfer.update(mapper_digest='m', source_revision='s', target_revision='b', target_native_context_tokens=0)
    transfer['mapped_context_tokens'] = 1
    response = dict(text='blue', finish='stop', transfer=transfer)
    output = tmp_path / 'answers.jsonl'
    with patch.object(q, 'generate', return_value=response) as generate:
        q.run(manifest, config, output, arms=('mapped',), token_ledger=value)
    import json
    saved = json.loads(output.read_text())
    assert saved['status'] == 'error' and 'mapped_context_tokens' in saved['error']
    assert saved['answer_raw'] == 'blue' and saved['score'] is None
    assert generate.call_args.kwargs['token_boundary']['input_ids'] == expected['input_ids']
    transfer['mapped_context_tokens'] = expected['mapped_context_tokens']
    with patch.object(q, 'generate', return_value=response):
        q.run(manifest, config, output, arms=('mapped',), token_ledger=value, retry_errors=True)
    assert json.loads(output.read_text().splitlines()[-1])['score'] == 1
