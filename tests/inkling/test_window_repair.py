from test_compact_memory import make_job

from kvt_vllm.inkling_pilot import freeze_plan
from kvt_vllm.inkling_replay_batch import batches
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


def test_concurrent_replays_never_overwrite_a_shared_artifact_receipt():
    rows = [dict(artifact=k, index=i) for i, k in enumerate(["same", None, "same", None, "a"])]
    groups = list(batches(rows, 4))
    assert len(groups) == 2 and sorted(j["index"] for g in groups for j in g) == list(range(5))
    for group in groups:
        keys = [j["artifact"] for j in group if j["artifact"]]
        assert len(set(keys)) == len(keys)
