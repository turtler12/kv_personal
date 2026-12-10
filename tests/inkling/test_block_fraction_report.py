import pytest

from scripts.inkling_block_fraction_report import access


def job():
    return dict(
        prefix_length=4108, boundary=dict(native_head_tokens=12, input_ids=[7] * 4300, mapped_token_slice=[12, 4200])
    )


def recipe(modulus=4, residues=None):
    return dict(
        block_tokens=1024,
        preceding_overlap=128,
        right_aligned=True,
        original_positions=True,
        selector=False,
        modulus=modulus,
        kept_residues=residues or [0],
    )


def test_quarter_union_includes_overlap_and_tail_excludes_question():
    counts = access(job(), recipe())
    assert counts["context_tokens"] == 4188
    assert counts["unique_context_tokens"] == 1244
    assert counts["native_global_context_rows"] == 1116
    assert counts["unique_prompt_tokens"] == 1356
    assert counts["native_input_tokens_with_repeats"] == 1356
    assert counts["native_block_calls"] == 1


def test_all_counts_original_positions_not_token_values_or_repeats():
    counts = access(job(), recipe(1))
    assert counts["context_fraction"] == 1
    assert counts["unique_prompt_tokens"] == 4300
    assert counts["native_input_tokens_with_repeats"] == 4720
    assert counts["repeated_prompt_tokens"] == 420
    assert counts["native_block_calls"] == 4


def test_fraction_is_derived_not_nominal_and_question_does_not_change_it():
    first = access(job(), recipe())
    other = job()
    other["boundary"]["input_ids"] += [7] * 100
    second = access(other, recipe())
    assert first["context_fraction"] == second["context_fraction"]
    assert first["context_fraction"] != 0.25
    assert second["unique_prompt_tokens"] == first["unique_prompt_tokens"] + 100


def test_reject_selector():
    invalid = recipe()
    invalid["selector"] = True
    with pytest.raises(AssertionError):
        access(job(), invalid)
