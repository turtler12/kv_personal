import hashlib

import pytest

from scripts.inkling_native_latency import measure, select_inputs


class FakeClient:
    def __init__(self, count=3, cached=0, reasoning=False):
        self.count, self.cached, self.reasoning = count, cached, reasoning

    def json(self, route):
        assert route == '/api/ps'
        return {'models': [{'name': 'test-model'}]}

    def generate(self, payload):
        assert payload['raw'] is True
        assert payload['prompt'] == 'abc'
        assert payload['options']['num_predict'] == 1
        assert payload['options']['num_ctx'] == 1024
        yield {'response': '', 'done': False}
        yield {'thinking' if self.reasoning else 'response': 'x', 'done': False}
        terminal = {'done': True, 'done_reason': 'length', 'prompt_eval_count': self.count,
                    'prompt_eval_duration': 100000000, 'eval_count': 1, 'load_duration': 30,
                    'eval_duration': 20000000, 'total_duration': 120000030}
        if self.cached is not None:
            terminal['prompt_eval_cached_count'] = self.cached
        yield terminal


def item():
    return {'id': 'one', 'input_ids': [1, 2, 3], 'prompt': 'abc'}


@pytest.mark.parametrize('reasoning', [False, True])
def test_first_actual_content_includes_reasoning(reasoning):
    ticks = iter([0, 1, 1.2, 1.3])
    row = measure(FakeClient(reasoning=reasoning), item(), 'test-model', 4096, clock=lambda: next(ticks))
    assert row['status'] == 'ok'
    assert row['ttft_ms'] == pytest.approx(200)
    assert row['engine_prompt_eval_ms'] == row['cold_prefix_engine_prefill_ms'] == 100
    assert row['uncached_prompt_tokens'] == 3
    assert row['resident_state'] == 'listed'


def test_count_mismatch_is_error_even_runtime_added_bos():
    row = measure(FakeClient(count=4), item(), 'test-model', 4096)
    assert row['status'] == 'error'
    assert row['actual_prompt_tokens'] == 4
    assert 'mismatch' in row['error']
    assert row['engine_prompt_eval_ms'] == 100
    assert row['cold_prefix_engine_prefill_ms'] is None


def test_missing_cache_counter_preserves_uncertainty():
    row = measure(FakeClient(cached=None), item(), 'test-model', 4096)
    assert row['status'] == 'ok'
    assert row['prefix_cache_state'] == 'unverified'
    assert row['engine_prompt_eval_ms'] == 100
    assert row['cold_prefix_engine_prefill_ms'] is None


def test_reused_cache_is_not_cold_prefill():
    row = measure(FakeClient(cached=1), item(), 'test-model', 4096)
    assert row['status'] == 'error'
    assert row['prefix_cache_state'] == 'reused_reported'
    assert row['cold_prefix_engine_prefill_ms'] is None


def test_context_overflow_does_not_truncate():
    row = measure(FakeClient(), item(), 'test-model', 3)
    assert row['status'] == 'error'
    assert 'allocation' in row['error']
    assert row['raw_response'] == []


def test_preserves_stream_errors():
    class BrokenClient(FakeClient):
        def generate(self, payload):
            yield {'response': 'partial'}
            raise TimeoutError('stream ended early')
    row = measure(BrokenClient(), item(), 'test-model', 4096)
    assert row['status'] == 'error'
    assert row['text'] == 'partial'
    assert len(row['raw_response']) == 1
    assert row['ttft_ms'] is not None


def test_selection_requires_disjoint_documents_and_streams():
    rows, corpora = [], {}
    for stream, text in enumerate(('abcde', 'fghij', 'klmno')):
        corpus_id = str(stream)
        corpora[corpus_id] = {'stream': stream, 'text': text,
                              'documents': [{'sha256': f'doc{stream}', 'start_char': 0}]}
        for length in (2, 3, 4):
            prompt = text[:length]
            rows.append({'id': f'{stream}-{length}', 'corpus_id': corpus_id,
                         'input_ids': [ord(c) for c in prompt], 'prompt': prompt,
                         'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(),
                         'source_char_slice': [0, length]})
    chosen = select_inputs(rows, corpora, [2, 3, 4])
    assert [row['stream'] for row in chosen] == [0, 1, 2]
    corpora['2']['documents'][0]['sha256'] = 'doc0'
    with pytest.raises(ValueError, match='disjoint'):
        select_inputs(rows, corpora, [2, 3, 4])
