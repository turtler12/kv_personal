import prepare_deepseek_copy_controls as controls
from prepare_deepseek_longbench_compression import prepare_row


def test_copy_control_is_deterministic_and_sparse_selection_retains_answer() -> None:
    source = controls.make_source(3, seed=17, paragraphs=12, words_per_paragraph=20)
    assert source == controls.make_source(3, seed=17, paragraphs=12, words_per_paragraph=20)
    row = prepare_row(
        source,
        budget_fraction=0.25,
        target_chars=300,
        keep_head=1,
        keep_tail=1,
    )
    assert source["answers"][0] in row["compressed_context"]
    assert row["compression"]["retained_fraction"] < 0.6
    assert row["dataset"] == "deterministic_copy_control"


def test_copy_control_rejects_tiny_documents() -> None:
    try:
        controls.make_source(0, seed=1, paragraphs=3, words_per_paragraph=20)
    except ValueError as error:
        assert "paragraphs" in str(error)
    else:
        raise AssertionError("expected ValueError")
