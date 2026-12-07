import io
from urllib.error import HTTPError

import pytest

from scripts.inkling_latency import sample, schedule, summarize, validate
from tests.inkling.test_latency import config, item, run


def thirty_inputs():
    return [dict(item(), id=str(i), input_ids=list(range(2 + i // 3))) for i in range(30)]


def test_shared_budget_accepts_64_plus_30_plus_six():
    validate(config(), thirty_inputs(), 1, 0, quality_items=64, extra_repeats=6)
    with pytest.raises(ValueError, match='exceeds 100'):
        validate(config(), thirty_inputs(), 2, 0, quality_items=64)
    with pytest.raises(ValueError, match='exceeds 100'):
        validate(config(), thirty_inputs(), 1, 1, quality_items=64)


def test_extra_repeats_have_distinct_paired_keys_and_no_warmups():
    jobs = schedule(thirty_inputs(), 1, 0, 6, 42)
    assert len(jobs) == len({(i['id'], rep) for i, rep, _ in jobs}) == 36
    assert sum(rep == 1 for _, rep, _ in jobs) == 6
    assert not any(warmup for _, _, warmup in jobs)
    assert jobs == schedule(thirty_inputs(), 1, 0, 6, 42)


def test_small_pilot_repeat_indices_remain_unique():
    jobs = schedule([item()], 1, 0, 6, 42)
    assert {rep for _, rep, _ in jobs} == set(range(7))


def test_lengths_ascend_and_warmups_precede_measurements_within_length():
    jobs = schedule(thirty_inputs(), 1, 1, 0, 42)
    lengths = [len(i['input_ids']) for i, _, _ in jobs]
    assert lengths == sorted(lengths)
    for length in set(lengths):
        group = [warmup for i, _, warmup in jobs if len(i['input_ids']) == length]
        assert group == [True, False, False, False]


def test_successful_arm_medians_survive_other_arm_oom_and_missing():
    small = dict(run(), arm='small_native', warmup=False, repetition=0, ttft_ms=400)
    mapped = dict(run(), arm='mini_to_small', warmup=False, repetition=0, ttft_ms=100)
    mini = dict(run(), arm='mini_native', warmup=False, repetition=0, status='error', failure_kind='oom')
    planned = [{'item_id': 'one', 'context_tokens': 3, 'repetition': rep, 'warmup': False} for rep in (0, 1)]
    result = summarize([small, mapped, mini], planned)['lengths'][0]
    assert result['planned_pairs'] == 2 and result['attempted_pairs'] == 1
    assert result['complete_pairs'] == 0 and result['small_mapped_complete_pairs'] == 1
    assert result['arms']['small_native']['ttft_ms_median'] == 400
    assert result['arms']['small_native']['ttft_ms_three_way_paired_median'] is None
    assert result['arms']['small_native']['missing'] == 1
    assert result['arms']['mini_native']['oom'] == 1
    assert result['ttft_ms_paired_speedup_median'] == 4
    assert result['ttft_ms_paired_savings_median'] == 300
    only_small = summarize([small, mini], planned)['lengths'][0]
    assert only_small['ttft_ms_paired_speedup_median'] is None
    assert only_small['ttft_ms_paired_savings_median'] is None
    assert only_small['arms']['small_native']['ttft_ms_n'] == 1


@pytest.mark.parametrize('http', [False, True])
def test_server_oom_is_classified_without_exposing_response_body(http):
    def opener(*args, **kwargs):
        if http:
            raise HTTPError('http://private.invalid', 500, 'failure', {}, io.BytesIO(b'CUDA out of memory'))
        return io.BytesIO(b'data: {"error":{"message":"CUDA out of memory"}}\n\n')
    row = sample('small_native', config()['arms']['small_native'], item(), 1, opener=opener)
    assert row['status'] == 'error' and row['failure_kind'] == 'oom'
    assert 'private.invalid' not in row['error']
