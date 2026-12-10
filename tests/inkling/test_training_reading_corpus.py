from kvt_vllm.inkling_retrieval_probe import select_positions
from kvt_vllm.inkling_transfer import digest
from scripts.inkling_native_tail_control import shorten


def test_uniform_cache_supervision_without_an_answer_location():
    assert select_positions(11, None, 3).tolist() == [0, 5, 10]
    assert select_positions(3, None, 8).tolist() == [0, 1, 2]


def test_tail_control_keeps_exact_head_and_suffix_token_ids():
    ids = list(range(17))
    job = dict(
        prefix_length=11,
        boundary=dict(native_head_tokens=3, input_ids=ids, input_ids_sha256=digest(ids), prompt_sha256="original"),
    )
    short, kept = shorten(job)
    expected = ids[:3] + ids[11:]
    assert kept == [[0, 3], [11, 17]]
    assert short["boundary"]["input_ids"] == expected
    assert short["boundary"]["input_ids_sha256"] == digest(expected)
    assert job["boundary"]["input_ids"] == ids
