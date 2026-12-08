"""Offline evidence-import checks; no serving endpoints or model inference."""
import copy
import json
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from kvt.config.load import load_evals, to_dict
from scripts import inkling_quality as q
from scripts import inkling_quality_tokens as tokens
from scripts.inkling_report import report
from scripts.inkling_reuse_natives import merge, sidecar


def test_offline_prompt_validation_without_torch():
    subprocess.run([sys.executable, '-c',
                    "import sys; sys.modules['torch'] = None; "
                    "from kvt.evals.protocol import api_messages; assert callable(api_messages)"], check=True)


class CharacterTokenizer:
    def encode(self, text, **kwargs):
        return SimpleNamespace(ids=list(map(ord, text)), offsets=[(i, i + 1) for i in range(len(text))])

    def decode(self, ids, **kwargs):
        return ''.join(map(chr, ids))


def write(path, value):
    path.write_text(json.dumps(value))
    return path


@pytest.fixture
def case(tmp_path):
    spec = to_dict(load_evals().evals['ruler@off'])
    item = dict(id='one', doc='source', context='The key is blue.', question='What is the key?',
                options=[], history=[], gold='["blue"]', meta={'task': 'niah_single_1', 'length': '4096'})
    manifest = q.freeze_manifest({'ruler@off': [item]}, 1, 42,
                                  {'evals': {'ruler@off': {'spec': spec, 'bench_version': 'v1'}}})
    template = '{% for m in messages %}<{{m.role}}>{{m.content}}</{{m.role}}>{% endfor %}'
    boundary = tokens.partition(manifest['items'][0], spec, CharacterTokenizer(), template)
    body = dict(format='inkling-quality-token-ledger-v1', manifest_sha256=manifest['manifest_sha256'],
                models={'mini': {'revision': 'mini-rev'}, 'small': {'revision': 'small-rev'}}, items=[boundary])
    ledger = {**body, 'ledger_sha256': q.digest(body)}
    mini = dict(kind='python', entrypoint='unused:generate', model='mini', revision='mini-rev', chat='qwen3',
                url='http://same-endpoint/mini')
    small = dict(mini, model='small', revision='small-rev', url='http://same-endpoint/small')
    config = {'arms': {'small': mini, 'big': small,
                      'mapped': dict(small, source_revision='mini-rev', mapper_digest='pending')}}
    target = copy.deepcopy(config)
    target['arms']['mapped']['mapper_digest'] = 'frozen-mapper'
    native = tmp_path / 'native.jsonl'
    response = dict(text='blue', finish='stop', prompt_tokens=boundary['prompt_tokens'])
    with patch.object(q, 'generate', return_value=response):
        q.run(manifest, config, native, arms=('small', 'big'), token_ledger=ledger)
    source = {'raw': str(native), 'config': str(write(tmp_path / 'native-config.json', config))}
    return SimpleNamespace(manifest=manifest, ledger=ledger, config=config, target=target,
                           native=native, source=source, response=response, boundary=boundary,
                           output=tmp_path / 'combined.jsonl')


def import_case(c, **kwargs):
    return merge([c.source], c.manifest, c.target, c.ledger, c.output, **kwargs)


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_import_changes_only_identity_and_keeps_raw_evidence(case):
    before = case.native.read_bytes()
    imported = import_case(case)
    original = rows(case.native)
    assert case.native.read_bytes() == before
    assert sidecar(case.output, '.reuse-source-0.jsonl').read_bytes() == before
    assert {r['run_key'] for r in imported} == {q.digest([case.manifest['manifest_sha256'], case.target,
                                                       case.ledger['ledger_sha256']])}
    for old, new in zip(original, imported, strict=True):
        assert new['native_reuse']['original_run_key'] == old['run_key']
        assert new['native_reuse']['declared_deployment_verified'] is False
        assert not new['revision_verified'] and not new['prompt_verified'] and not new['token_ids_verified']
        assert {k: v for k, v in new.items() if k not in ('run_key', 'native_reuse')} == {
            k: v for k, v in old.items() if k != 'run_key'}
    with pytest.raises(ValueError, match='fresh output'):
        import_case(case)


def test_native_append_and_report_keep_existing_run_guards(case):
    import_case(case)
    transfer = {k: case.boundary[k] for k in ('mapped_context_tokens', 'native_head_tokens', 'native_suffix_tokens',
                                             'input_ids_sha256', 'prompt_sha256', 'rendered_prompt_sha256')}
    transfer.update(mapper_digest='frozen-mapper', source_revision='mini-rev', target_revision='small-rev',
                    target_native_context_tokens=0)
    with patch.object(q, 'generate', return_value={**case.response, 'transfer': transfer}) as generate:
        q.run(case.manifest, case.target, case.output, arms=('mapped',), token_ledger=case.ledger)
    assert generate.call_count == 1
    assert len(rows(case.output)) == 3
    assert report(case.manifest, case.output)[1]['raw_attempts'] == 3
    with pytest.raises(ValueError, match='different manifest/config'):
        q.run(case.manifest, case.config, case.output, arms=('small',), token_ledger=case.ledger)


@pytest.mark.parametrize('field', ['url', 'revision', 'model', 'deployment_id'])
def test_changed_native_backend_rejected(case, field):
    case.target['arms']['small'][field] = 'different'
    with pytest.raises(ValueError):
        import_case(case)
    assert not case.output.exists()


@pytest.mark.parametrize('field', ['prompt_sha256', 'context_sha256', 'question', 'expected_token_boundary', 'run_key'])
def test_corrupted_item_or_prompt_evidence_rejected(case, field):
    source = rows(case.native)
    source[0][field] = 'corrupt'
    case.native.write_text(''.join(json.dumps(r) + '\n' for r in source))
    with pytest.raises(ValueError, match='mismatch'):
        import_case(case)
    assert not case.output.exists()


def test_generation_and_token_ledger_change_rejected(case):
    case.target['generation'] = {'temperature': 0.5}
    with pytest.raises(ValueError, match='generation'):
        import_case(case)
    case.target.pop('generation')
    case.ledger['items'][0]['input_ids'][0] += 1
    with pytest.raises(ValueError, match='digest'):
        import_case(case)


def test_failed_attempts_and_partial_separate_sources_are_preserved(case, tmp_path):
    original = rows(case.native)
    failure = copy.deepcopy(original[0])
    failure.update(status='error', raw_response='transport body', answer_raw=None, error='network error',
                   score=None, score_status='not_scored')
    paths = []
    for i, records in enumerate(([failure, original[0]], [original[1]])):
        path = tmp_path / f'arm-{i}.jsonl'
        path.write_text(''.join(json.dumps(r) + '\n' for r in records))
        paths.append({**case.source, 'raw': str(path),
                      'manifest': str(sidecar(case.native, '.manifest.json')),
                      'token_ledger': str(sidecar(case.native, '.token-ledger.json'))})
    imported = merge(paths, case.manifest, case.target, case.ledger, case.output)
    assert [r['status'] for r in imported] == ['error', 'ok', 'ok']
    assert imported[0]['raw_response'] == 'transport body'


def test_conflicting_successful_duplicates_and_mapped_source_rejected(case):
    original = rows(case.native)
    conflict = copy.deepcopy(original[0])
    conflict['raw_response']['text'] = conflict['answer_raw'] = 'red'
    case.native.write_text(''.join(json.dumps(r) + '\n' for r in [*original, conflict]))
    with pytest.raises(ValueError, match='conflicting successful duplicate'):
        import_case(case)
    original[0]['arm'] = 'mapped'
    case.native.write_text(json.dumps(original[0]) + '\n')
    with pytest.raises(ValueError, match='forbidden import arm'):
        import_case(case)


def test_matching_deployment_receipts_without_new_backend_field(case, tmp_path):
    receipt = {arm: {'runtime_digest': 'image-sha', 'revision': case.config['arms'][arm]['revision'],
                     'launch_fingerprint': 'launch-sha'} for arm in ('small', 'big')}
    case.source['deployment_receipt'] = str(write(tmp_path / 'receipt.json', receipt))
    wrong = copy.deepcopy(receipt)
    wrong['small']['runtime_digest'] = 'other-image'
    with pytest.raises(ValueError, match='receipts differ'):
        import_case(case, target_receipt=wrong)
    imported = import_case(case, target_receipt=receipt)
    assert all(r['native_reuse']['declared_deployment_verified'] for r in imported)
    assert all(not r['revision_verified'] for r in imported)


def test_scoring_change_invalidates_scores_then_rescores_without_inference(case, tmp_path):
    case.target['scoring'] = {'unused_scorer': {'options': {}}}
    imported = import_case(case)
    assert all(r['score'] is None and r['score_status'] == 'pending_rescore' for r in imported)
    rescored = tmp_path / 'rescored.jsonl'
    with patch.object(q, 'generate') as generate:
        q.rescore(case.manifest, case.target, case.output, rescored)
    generate.assert_not_called()
    assert all(r['score'] == 1 and r['rescore_key'] == q.digest([r['run_key'], case.target['scoring']])
               for r in rows(rescored))


def test_existing_source_rescore_key_is_rebound_with_original_retained(case, tmp_path):
    rescored = tmp_path / 'source-rescored.jsonl'
    q.rescore(case.manifest, case.config, case.native, rescored)
    case.source.update(raw=str(rescored), manifest=str(sidecar(case.native, '.manifest.json')),
                       token_ledger=str(sidecar(case.native, '.token-ledger.json')))
    imported = import_case(case)
    for old, new in zip(rows(rescored), imported, strict=True):
        assert new['native_reuse']['original_rescore_key'] == old['rescore_key']
        assert new['rescore_key'] == q.digest([new['run_key'], new['scoring_config']])


def test_frozen_mapped_run_combines_without_regeneration(case, tmp_path):
    mapped = tmp_path / 'mapped-only.jsonl'
    transfer = {k: case.boundary[k] for k in ('mapped_context_tokens', 'native_head_tokens', 'native_suffix_tokens',
                                             'input_ids_sha256', 'prompt_sha256', 'rendered_prompt_sha256')}
    transfer.update(mapper_digest='frozen-mapper', source_revision='mini-rev', target_revision='small-rev',
                    target_native_context_tokens=0)
    with patch.object(q, 'generate', return_value={**case.response, 'transfer': transfer}):
        q.run(case.manifest, case.target, mapped, arms=('mapped',), token_ledger=case.ledger)
    original = mapped.read_bytes()
    with patch.object(q, 'generate') as generate:
        imported = import_case(case, target_raw=mapped)
    generate.assert_not_called()
    assert imported[-1] == rows(mapped)[0]
    assert mapped.read_bytes() == original
    assert sidecar(case.output, '.reuse-mapped-original.jsonl').read_bytes() == original
    assert report(case.manifest, case.output)[1]['raw_attempts'] == 3


def test_changed_frozen_manifest_rejected_even_with_valid_digest(case):
    case.manifest['provenance']['new_note'] = 'different frozen manifest'
    case.manifest['manifest_sha256'] = q.digest({k: v for k, v in case.manifest.items() if k != 'manifest_sha256'})
    case.ledger['manifest_sha256'] = case.manifest['manifest_sha256']
    case.ledger['ledger_sha256'] = q.digest({k: v for k, v in case.ledger.items() if k != 'ledger_sha256'})
    with pytest.raises(ValueError, match='source/target frozen manifest'):
        import_case(case)
    assert not case.output.exists()
