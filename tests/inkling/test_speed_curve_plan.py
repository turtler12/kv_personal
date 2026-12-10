import pytest

from kvt_vllm.inkling_official_recipe import digest
from scripts.inkling_speed_curve_plan import curve_plan


def inputs():
    return [dict(id=f'realtext-{i}-128', input_ids=[i]*128) for i in range(3)]


def test_tail_policies_share_exact_full_native_input():
    a = curve_plan(inputs(), 128, document_tail=0, count=3, model_limit=256)
    b = curve_plan(inputs(), 128, document_tail=64, count=3, model_limit=256)
    for x, y in zip(a['items'], b['items'], strict=True):
        assert x['boundary']['input_ids_sha256'] == y['boundary']['input_ids_sha256']
        assert x['prefix_length']-y['prefix_length'] == 64
        assert y['boundary']['native_suffix_tokens'] == 65
    assert b['plan_sha256'] == digest({k: v for k, v in b.items() if k != 'plan_sha256'})


def test_ceiling_reserves_the_first_output_token():
    plan = curve_plan(inputs(), 255, document_tail=64, count=1, model_limit=256)
    assert plan['items'][0]['latency_input_provenance']['repeated_real_text']
    assert len(plan['items'][0]['boundary']['input_ids'])+1 == 256
    with pytest.raises(ValueError, match='one generated token'):
        curve_plan(inputs(), 256, document_tail=64, count=1, model_limit=256)


def test_explicit_repeats_preserve_input_but_have_distinct_request_uids():
    plan = curve_plan(inputs(), 128, document_tail=64, count=3, model_limit=256, repeats=2)
    assert len({v['uid'] for v in plan['items']}) == 6
    assert len({v['boundary']['input_ids_sha256'] for v in plan['items']}) == 3
