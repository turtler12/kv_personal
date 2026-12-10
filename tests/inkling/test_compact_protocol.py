import copy

import pytest

from kvt_vllm.inkling_compact_protocol import policy, positions, validate
from kvt_vllm.inkling_pilot import freeze_plan
from kvt_vllm.inkling_replay_batch import validate_route_policy
from kvt_vllm.inkling_transfer import digest


def plans(uncapped=True, documents=(1073, 2000), learned=True):
    source_items, physical_items, original_ledger, physical_ledger, mapped = [], [], [], [], {}
    for number, doc in enumerate(documents):
        uid, h, suffix = f"q{number}", 12, 3
        ids = list(range(h + doc + suffix))
        old = dict(
            uid=uid,
            input_ids=ids,
            input_ids_sha256=digest(ids),
            native_head_tokens=h,
            mapped_context_tokens=doc,
            native_suffix_tokens=suffix,
        )
        tail = min(1024, doc if uncapped else doc // 2)
        older, n = doc - tail, h + doc - tail
        before = dict(old, mapped_context_tokens=older, native_suffix_tokens=suffix + tail)
        original = dict(
            uid=uid,
            prefix_length=n,
            boundary=before,
            generation={"max_tokens": 2048},
            messages=[{"content": "original question"}],
        )
        source_items.append(original)
        original_ledger.append(old)
        trial = copy.deepcopy(original)
        if uncapped and older <= 56:
            trial["boundary"] = copy.deepcopy(old)
            mapped[uid] = dict(route="native_small", original_input_ids_sha256=digest(ids))
        else:
            pos = positions(n, h)
            short = [ids[i] for i in pos] + ids[n:]
            trial.update(
                original_input_ids_sha256=digest(ids),
                original_prefix_length=n,
                original_positions=pos,
                prefix_length=len(pos),
            )
            trial["boundary"].update(
                input_ids=short, input_ids_sha256=digest(short), mapped_context_tokens=len(pos) - h
            )
            mapped[uid] = dict(
                artifact=f"compact-{number}",
                translation=dict(
                    original_source_input_ids_sha256=digest(ids),
                    original_prefix_sha256=digest(ids[:n]),
                    compact_prefix_sha256=digest(short[: len(pos)]),
                    native_grid_tokens=len(pos),
                    original_prefix_tokens=n,
                    mini_projected_tokens=n if learned else 0,
                ),
            )
        physical_items.append(trial)
        physical_ledger.append(trial["boundary"])
    source = freeze_plan(
        dict(items=source_items, quality={"manifest": {"gold": "unchanged"}, "ledger": {"items": original_ledger}})
    )
    physical = freeze_plan(
        dict(
            items=physical_items,
            parent_plan_sha256=source["plan_sha256"],
            quality={"manifest": {"gold": "unchanged"}, "ledger": {"items": physical_ledger}},
        )
    )
    mapping = dict(plan_sha256=physical["plan_sha256"], items=mapped)
    return source, physical, mapping


def refreeze(plan, mapping=None):
    plan.pop("plan_sha256")
    updated = freeze_plan(plan)
    plan.update(updated)
    if mapping is not None:
        mapping["plan_sha256"] = plan["plan_sha256"]


def test_compact_keeps_original_and_physical_inputs_separate_and_explicit_native_fallback():
    source, physical, mapping = plans()
    audit = validate(source, physical, mapping, policy(True))
    assert audit["q0"]["route"] == "native_small" and audit["q0"]["original_older_document_tokens"] == 49
    assert audit["q1"]["route"] == "compact_transfer"
    assert audit["q1"]["receiver_prompt_tokens"] < audit["q1"]["original_prompt_tokens"]
    assert audit["q0"]["receiver_input_ids_sha256"] == audit["q0"]["original_input_ids_sha256"]
    assert validate_route_policy(physical, mapping, policy(True), source) == {"q0"}
    with pytest.raises(ValueError, match="original full source"):
        validate_route_policy(physical, mapping, policy(True))
    mapping["items"]["q0"]["artifact"] = "unexpected-injection"
    with pytest.raises(ValueError, match="bypass injection"):
        validate(source, physical, mapping, policy(True))


def test_compact_rejects_changed_suffix_positions_gold_and_capture_identity():
    source, physical, mapping = plans(False, (500, 2000))
    good = copy.deepcopy(physical)
    physical["items"][0]["boundary"]["input_ids"][-1] += 1
    physical["items"][0]["boundary"]["input_ids_sha256"] = digest(physical["items"][0]["boundary"]["input_ids"])
    refreeze(physical, mapping)
    with pytest.raises(ValueError, match="untouched suffix"):
        validate(source, physical, mapping, policy())
    physical = copy.deepcopy(good)
    physical["items"][0]["original_positions"][-1] += 1
    refreeze(physical, mapping)
    with pytest.raises(ValueError, match="original-position"):
        validate(source, physical, mapping, policy())
    physical = copy.deepcopy(good)
    physical["quality"]["manifest"]["gold"] = "different"
    refreeze(physical, mapping)
    with pytest.raises(ValueError, match="benchmark/gold"):
        validate(source, physical, mapping, policy())
    physical = good
    mapping["plan_sha256"] = physical["plan_sha256"]
    mapping["items"]["q0"]["translation"]["original_prefix_sha256"] = "foreign"
    with pytest.raises(ValueError, match="capture provenance"):
        validate(source, physical, mapping, policy())


def test_compact_native_control_is_not_claimed_as_mini_transfer_and_empty_grid_is_rejected():
    source, physical, mapping = plans(False, (500,), False)
    assert validate(source, physical, mapping, policy())["q0"]["route"] == "compact_native_control"
    source, physical, mapping = plans(False, (100,))
    with pytest.raises(ValueError, match="no document slot"):
        validate(source, physical, mapping, policy())
