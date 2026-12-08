import pytest

from kvt_vllm.inkling_linked_dispatch import dispatch, from_cells


def test_repeated_phrase_across_cells_chooses_anchor_variant():
    result = from_cells(["Alice Cooper was here. ", "Alice Cooper went there. "], "Where did Alice Cooper go?")
    assert result["variant"] == "v2"
    assert result["matched_anchors"]


def test_single_location_and_singleton_repetition_preserve_graph():
    assert (
        from_cells(["Alice Cooper was here. ", "The linked detail is there."], "Where did Alice Cooper go?")["variant"]
        == "v1"
    )
    assert from_cells(["Alice was here. ", "Alice went there."], "Where did Alice go?")["variant"] == "v1"


def test_two_occurrences_in_one_cell_do_not_count_as_two_locations():
    assert from_cells(["Alice Cooper met Alice Cooper. ", "Nothing else."], "Where is Alice Cooper?")["variant"] == "v1"


def test_phrase_crossing_cell_boundary_is_not_double_counted():
    assert from_cells(["Alice ", "Cooper visited."], "Where is Alice Cooper?")["variant"] == "v1"


def test_dispatch_has_no_label_metadata_surface():
    class Tokenizer:
        def decode_batch(self, batches, **kwargs):
            assert batches == [[1] * 128, [1] * 128]
            return ["Alice Cooper one. ", "Alice Cooper two."]

        def decode(self, ids, **kwargs):
            assert ids == [2]
            return "Where is Alice Cooper?"

    assert dispatch([0] + [1] * 256 + [2], 1, 257, Tokenizer())["variant"] == "v2"
    with pytest.raises(ValueError):
        dispatch([1, 2], 2, 2, Tokenizer())


@pytest.mark.parametrize("changed", [None, "donor", "receiver", "control", "spans", "mapper"])
def test_saved_arm_join_requires_exact_executed_inputs(changed):
    import copy

    from scripts.inkling_confirmation_release import CHECKPOINT_SHA256
    from scripts.inkling_linked_dispatch_screen import exact_answer
    from scripts.inkling_quality import digest

    selection = dict(
        original_input_ids_sha256="original",
        donor_input_ids=[1, 2],
        small_native_evidence_spans=[[3, 5]],
        donor_original_spans=[[6, 8]],
        policy={"name": "frozen"},
    )
    job = dict(
        uid="fixture",
        selective=selection,
        boundary={"input_ids": [9, 10]},
        replay={"compressed_input_ids": [11, 12]},
        generation={"max_tokens": 128},
    )
    translation = dict(
        selective=copy.deepcopy(selection), mapper_sha256=digest([selection["policy"], CHECKPOINT_SHA256])
    )
    mapped = dict(
        runtime_attempt=dict(
            original_input_ids_sha256="original",
            actual_input_ids=[9, 10],
            generation=job["generation"],
            load_receipts=[dict(rank=i) for i in range(8)],
            mapping_receipt=dict(translation=translation, donor_capture={"input_ids": [1, 2]}),
        )
    )
    control = dict(actual_input_ids=[11, 12], generation=job["generation"])
    if changed == "donor":
        translation["selective"]["donor_input_ids"] = [2, 1]
    if changed == "receiver":
        mapped["runtime_attempt"]["actual_input_ids"] = [10, 9]
    if changed == "control":
        control["actual_input_ids"] = [12, 11]
    if changed == "spans":
        translation["selective"]["small_native_evidence_spans"] = [[4, 6]]
    if changed == "mapper":
        translation["mapper_sha256"] = "foreign"
    if changed:
        with pytest.raises(ValueError):
            exact_answer(job, mapped, control)
    else:
        assert exact_answer(job, mapped, control)["receiver"] == digest([9, 10])
