from test_compact_memory import make_job

from kvt_vllm.inkling_pilot import freeze_plan
from kvt_vllm.inkling_replay_batch import batches, completed_batch, fixed_batches
from scripts.inkling_window_repair import window_plan


def test_exact_prompt_keeps_the_tail_native_without_changing_generation():
    job = make_job(4097)
    job["boundary"]["eval_id"] = "ruler"
    initial = freeze_plan(dict(kind="quality", quality={}, items=[job]))
    plan = window_plan(initial)
    j = plan["items"][0]
    assert j["prefix_length"] == job["prefix_length"] - 1024
    assert j["boundary"]["input_ids"] == job["boundary"]["input_ids"]
    assert j["generation"] == job["generation"]
    assert j["source_artifact"] != job["source_artifact"]


def test_fixed_tail_uses_only_original_positions_and_preserves_a_full_transfer_control():
    job = make_job(80)
    job["boundary"]["eval_id"] = "ruler"
    initial = freeze_plan(dict(kind="quality", quality={}, items=[job]))
    for budget, native_document_tokens in [(0, 0), (16, 16), (1024, 40)]:
        updated = window_plan(initial, window=budget, fraction=0.5)["items"][0]
        assert updated["boundary"]["input_ids"] == job["boundary"]["input_ids"]
        assert updated["boundary"]["native_head_tokens"] == job["boundary"]["native_head_tokens"]
        assert updated["prefix_length"] == job["prefix_length"] - native_document_tokens
        assert updated["generation"] == job["generation"]
        assert updated["repair"]["native_recomputed_original_tokens"] == native_document_tokens
        assert (updated["source_artifact"] == job["source_artifact"]) == (budget == 0)


def test_concurrent_replays_never_overwrite_a_shared_artifact_receipt():
    rows = [dict(artifact=k, index=i) for i, k in enumerate(["same", None, "same", None, "a"])]
    groups = list(batches(rows, 4))
    assert len(groups) == 2 and sorted(j["index"] for g in groups for j in g) == list(range(5))
    for group in groups:
        keys = [j["artifact"] for j in group if j["artifact"]]
        assert len(set(keys)) == len(keys)


def test_fixed_groups_preserve_native_membership_and_expose_collisions():
    rows = [dict(artifact=k, job=dict(uid=str(i))) for i, k in enumerate(["a", "a", "b", "c", "d"])]
    groups = list(fixed_batches(rows, 4))
    assert [[r["job"]["uid"] for r in g] for g in groups] == [["0", "2", "3"], ["1"], ["4"]]
    assert groups[0][0]["native_batch_uids"] == ["0", "1", "2", "3"]
    assert groups[2][0]["native_batch_uids"] == ["4"]


def test_partial_frozen_batch_cannot_silently_regroup_on_resume(tmp_path):
    import pytest

    group = [dict(path=tmp_path / str(i)) for i in range(2)]
    assert not completed_batch(group)
    group[0]["path"].touch()
    with pytest.raises(ValueError, match="partial frozen batch"):
        completed_batch(group)
    group[1]["path"].touch()
    assert completed_batch(group)
