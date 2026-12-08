"""CPU selection/position invariants; no inference or benchmark claims."""
import copy
import json
from types import SimpleNamespace

import pytest

from kvt_vllm import inkling_evidence_replay as replay
from kvt_vllm import inkling_pilot as pilot
from kvt_vllm.inkling_transfer import digest


class Tokenizer:
    def encode(self, text, **kwargs):
        return SimpleNamespace(ids=list(map(ord, text)))

    def decode(self, ids, **kwargs):
        return ''.join(map(chr, ids))


def job():
    text = '<opening>' + ('irrelevant background. ' * 130) + ' The amber key is hidden in Neptune. ' + ('filler. ' * 250)
    head, end = len('<opening>'), len(text)
    ids = list(map(ord, text + '\nWhere is the amber key? <assistant>'))
    boundary = dict(uid='fresh1', eval_id='ruler@off', input_ids=ids, input_ids_sha256=digest(ids),
                    prompt_sha256='canonical-messages', rendered_prompt_sha256='canonical-text',
                    native_head_tokens=head, mapped_context_tokens=end-head, native_suffix_tokens=len(ids)-end,
                    mapped_token_slice=[head, end], prompt_tokens=len(ids), history_messages=0,
                    partition_policy='context_and_joiner')
    return pilot._job('fresh1', boundary, {'temperature': 0, 'seed': 42, 'max_tokens': 20},
                      item_id='fresh1', messages=[{'role': 'user', 'content': text}])


def test_retrieval_replays_verbatim_evidence_and_preserves_prefix_question():
    original = job()
    value = replay.replay_job(original, Tokenizer())
    ids, out = original['boundary']['input_ids'], value['boundary']['input_ids']
    end = original['prefix_length']
    assert out[:end] == ids[:end]
    assert value['source_artifact'] == original['source_artifact']
    qstart, qend = value['replay']['question_receiver_slice']
    assert out[qstart:qend] == ids[end:]
    selected = ''
    for segment in value['replay']['positions']:
        a, b = segment['original']
        c, d = segment['receiver']
        assert out[c:d] == ids[a:b] and c >= end
        selected += Tokenizer().decode(ids[a:b])
    assert 'amber key is hidden in Neptune' in selected
    assert 0 < value['replay']['recomputed_original_context_fraction'] <= 0.25
    assert value['replay']['selected_tokens'] <= 2048
    assert value['boundary']['native_suffix_tokens'] == len(out)-end


def test_no_cache_control_has_identical_evidence_and_question_but_no_prefix():
    original = job()
    value = replay.replay_job(original, Tokenizer())
    control = replay.generation_job(value, 'evidence_only')['boundary']['input_ids']
    h, n = original['boundary']['native_head_tokens'], original['prefix_length']
    assert control == original['boundary']['input_ids'][:h] + value['boundary']['input_ids'][n:]
    assert replay.generation_job(value, 'native')['boundary'] == original['boundary']
    assert replay.generation_job(value, 'mapped_replay')['boundary'] == value['boundary']
    assert len(control) < len(original['boundary']['input_ids'])


def test_selection_never_reads_gold_and_is_deterministic():
    first = job()
    changed = copy.deepcopy(first)
    changed.update(gold='Neptune', meta={'answer': 'irrelevant'})
    assert replay.replay_job(first, Tokenizer()) == replay.replay_job(changed, Tokenizer())


@pytest.mark.parametrize('update', [{'partition_policy': 'question_options_body'},
                                    {'partition_policy': 'all_after_head_except_final_token'},
                                    {'history_messages': 2}])
def test_no_silent_full_prompt_fallback(update):
    value = job()
    value['boundary'].update(update)
    with pytest.raises(ValueError, match='unsupported partition'):
        replay.replay_job(value, Tokenizer())


def test_plan_quota_and_exact_original_lineage():
    original = job()
    second = copy.deepcopy(original)
    second.update(uid='fresh2', item_id='fresh2')
    second['boundary']['uid'] = 'fresh2'
    native = pilot.freeze_plan({'kind': 'quality', 'quality': {}, 'items': [original, second]})
    result = replay.prepare(native, Tokenizer(), per_eval=1)
    pilot.check_plan(result)
    assert len(result['items']) == 1
    assert result['native_plan_sha256'] == native['plan_sha256']
    assert result['excluded'] == [{'uid': 'fresh2', 'reason': 'bounded per-evaluation development quota'}]
    assert result['items'][0]['replay']['original_boundary'] == original['boundary']


def test_no_query_match_stays_bounded_and_keeps_local_tail():
    ids = list(map(ord, '<head>' + 'x' * 5000 + '?'))
    result = replay.select_spans(ids, 6, 5006, Tokenizer())
    assert result['ranges'][-1][1] == 5006
    assert result['selected_tokens'] < result['budget_tokens'] <= 1250
    assert replay.merge_ranges([[2, 5], [0, 2], [8, 10], [4, 6]]) == [[0, 6], [8, 10]]


def test_actual_mapped_suffix_contract_and_failed_attempt_never_retried(tmp_path, monkeypatch):
    selected = replay.replay_job(job(), Tokenizer())
    plan = pilot.freeze_plan({'kind': 'quality', 'items': [selected]})
    entry = {'artifact': 'mapped-real-prefix'}
    (tmp_path/'mapping.json').write_text(json.dumps({'plan_sha256': plan['plan_sha256'], 'items': {'fresh1': entry}}))
    info = {'identity': {'world': 8}}
    monkeypatch.setattr(pilot, 'open_engine', lambda *args: (object(), info))
    seen = []

    def generate(llm, ids, generation, *, transfer):
        path = tmp_path/'replay-responses/mapped_replay'/f'{digest("fresh1")}.json'
        assert json.loads(path.read_text())['status'] == 'attempting'
        assert ids == selected['boundary']['input_ids']
        assert transfer == {'inkling_action': 'load', 'inkling_artifact': entry['artifact'],
                            'inkling_prefix_length': selected['prefix_length']}
        seen.append(transfer)
        raise RuntimeError('synthetic forward failure')

    monkeypatch.setattr(pilot, 'native_generate', generate)
    monkeypatch.setattr(replay, 'verify_ranks', lambda *args: list(range(8)))
    args = SimpleNamespace(arms=['mapped_replay'], revision='pinned-small', tp=8)
    replay.generate(args, plan, tmp_path)
    replay.generate(args, plan, tmp_path)
    assert len(seen) == 1
    record = json.loads(next((tmp_path/'replay-responses/mapped_replay').glob('*.json')).read_text())
    assert record['status'] == 'error' and 'synthetic forward failure' in record['error']
