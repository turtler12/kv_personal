import copy
import json

import pytest

from scripts.inkling_selection_tail_audit import audit, digest


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.fixture
def repair(tmp_path):
    identity = {"model": "fixture", "world": 8}
    engine = {"identity": identity, "signature": []}
    baseline = {"plan_sha256": "old", "mapper_digest": "ridge", "mini_engine": engine, "small_engine": engine, "rows": {}}
    jobs, entries, captures, records = [], {}, [], {}
    for i in range(6):
        uid, ids = f"heldout-{i}", list(range(70))
        case = {"id": uid, "family": str(i), "input_ids_sha256": digest(ids + [99]), "target_token_id": 99, "prefix_length": 6}
        generation = {"max_tokens": 1, "logprob_token_ids": [99]}
        job = {"uid": uid, "selection_case": case, "prefix_length": 6, "generation": generation,
               "boundary": {"input_ids": ids, "native_head_tokens": 0, "native_suffix_tokens": 64, "mapped_context_tokens": 6}}
        jobs.append(job)
        baseline["rows"][uid] = {"case": {**case, "prefix_length": 69}, "prompt_sha256": digest(ids), "generation": generation,
                                 "scores": {"big": 0.1, "mapped": 2.0}, "mapped_generation_and_receipts_wall_seconds": 1}
        captures.append({"uid": uid, "prefix_length": 6, "reused": False, "artifact": "mini-" + digest(ids[:6]), "capture_and_disk_wall_seconds": 2})
        entry = {"translation": {"mapper_sha256": "ridge", "prefix_length": 6, "source_input_ids_sha256": digest(ids[:6]),
                                 "target_input_ids_sha256": digest(ids[:6]), "embedding_positions": [0, 6], "maps": [None] * 288}, "map_stage_wall_seconds": 3}
        entries[uid] = entry
        receipts = [{"rank": r, "prefix_length": 6, "prefix_sha256": digest(ids[:6]), "native_prompt_start": 6, "native_prompt_stop": 70,
                     "native_tokens_expected": 64, "native_tokens_scheduled": 64, "native_tokens_observed": 64, "prefill_complete": True,
                     "native_prefill_chunks": [{"start": 6, "stop": 70, "scheduled": 64, "observed": 64, "restored_prefix": True}]} for r in range(8)]
        records[uid] = {"status": "ok", "uid": uid, "generation": generation, "identity": identity, "mapping_receipt": entry,
                        "selection": {**case, "nll": 0.2}, "raw_generation": {"logprobs": [{"99": -0.2}]}, "load_receipts": receipts,
                        "native_generation_and_receipts_wall_seconds": 4}
    plan = {"kind": "selection", "items": jobs}
    plan["plan_sha256"] = digest(plan)
    write(tmp_path / "tail64.json", plan)
    stage = tmp_path / "selection"
    write(stage / "plan.json", plan)
    for role in ("mini", "small"):
        write(stage / role / "engine.json", engine)
    write(stage / "mapping.json", {"plan_sha256": plan["plan_sha256"], "mapper_digest": "ridge", "items": entries})
    write(stage / "mini/capture.json", {"plan_sha256": plan["plan_sha256"], "records": captures})
    for uid, record in records.items():
        record["plan_sha256"] = plan["plan_sha256"]
        write(stage / "responses/mapped" / (digest(uid) + ".json"), record)
    for name in ("capture-mini", "capture-small", "map-", "generate-small"):
        write(tmp_path / (name + ".json"), {"returncode": 0, "elapsed": 5})
    return tmp_path, baseline


def test_all_six_same_gold_with_earlier_prefix(repair):
    root, baseline = repair
    result = audit(root, baseline)
    assert result["verified"] and len(result["rows"]) == 6
    assert result["means"]["tail64_nll"] == pytest.approx(0.2)
    assert all(r["prefix_length"] == 6 and r["native_suffix_tokens"] == 64 for r in result["rows"])


@pytest.mark.parametrize("mutation", ["gold", "tokens", "model", "cached", "suffix", "logprob"])
def test_wrong_provenance_or_suffix_rejected(repair, mutation):
    root, original = repair
    baseline = copy.deepcopy(original)
    if mutation == "gold":
        baseline["rows"]["heldout-0"]["case"]["target_token_id"] = 98
    elif mutation == "tokens":
        baseline["rows"]["heldout-0"]["prompt_sha256"] = "bad"
    elif mutation == "model":
        baseline["small_engine"]["identity"]["model"] = "wrong"
    elif mutation == "cached":
        path = root / "selection/mini/capture.json"
        value = json.loads(path.read_text())
        value["records"][0]["reused"] = True
        write(path, value)
    else:
        path = root / "selection/responses/mapped" / (digest("heldout-0") + ".json")
        value = json.loads(path.read_text())
        if mutation == "suffix":
            value["load_receipts"][0]["native_tokens_observed"] = 1
        else:
            value["raw_generation"]["logprobs"][0]["99"] = -9
        write(path, value)
    with pytest.raises(ValueError):
        audit(root, baseline)
