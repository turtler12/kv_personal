import copy
from collections import Counter

import pytest
from test_selective_donor import Tokenizer, original

from kvt_vllm import inkling_selective_development as d
from kvt_vllm import inkling_selective_donor as s
from kvt_vllm.inkling_pilot import freeze_plan
from kvt_vllm.inkling_transfer import digest


def native():
    jobs = []
    for task in range(8):
        for index in range(8):
            job = original(1500 if task < 4 else 120, uid=f"{task}-{index}")
            job["boundary"]["eval_id"] = f"task{task}"
            jobs.append(job)
    return freeze_plan(dict(kind="quality", quality={}, items=jobs))


def test_remaining28_disjoint_and_policies_are_length_only_before_donor():
    plan = native()
    previous = s.prepare(plan, Tokenizer())
    remaining, policies = d.prepare(plan, previous, Tokenizer())
    old = {j["uid"] for j in previous["items"]}
    new = {j["uid"] for j in remaining["items"]}
    long = {j["uid"] for j in plan["items"] if j["boundary"]["mapped_context_tokens"] >= 1024}
    assert len(old) == 4 and len(new) == 28 and not old & new and old | new == long
    assert Counter(j["boundary"]["eval_id"] for j in remaining["items"]) == {f"task{i}": 7 for i in range(4)}
    originals = {j["uid"]: j for j in plan["items"]}
    for job in remaining["items"]:
        assert job == s.selective_job(originals[job["uid"]], Tokenizer())
    service = policies["bounded_selective_service64"]
    transfer = policies["short_interior_selective_transfer64"]
    assert Counter(r["route"] for r in service["by_uid"].values()) == dict(
        native_small_reference=32, selective_transfer=32
    )
    assert Counter(r["route"] for r in transfer["by_uid"].values()) == dict(
        short_interior_transfer=32, selective_transfer=32
    )
    assert sum(r["new_donor_requests"] for r in service["by_uid"].values()) == 28
    assert service["routing_before_donor"] and not transfer["fallback_full_prompt_allowed"]
    assert service["policy_sha256"] == digest({k: v for k, v in service.items() if k != "policy_sha256"})
    changed = copy.deepcopy(plan)
    changed["items"][0]["messages"] = ["answer or gold must not affect selection"]
    changed = freeze_plan({k: v for k, v in changed.items() if k not in {"format", "plan_sha256"}})
    changed_previous = s.prepare(changed, Tokenizer())
    _, other = d.prepare(changed, changed_previous, Tokenizer())
    assert other["bounded_selective_service64"]["by_uid"] == service["by_uid"]


def test_prior_policy_or_case_change_rejected():
    plan = native()
    previous = s.prepare(plan, Tokenizer())
    previous["items"][0]["selective"]["donor_input_ids"][0] += 1
    previous = freeze_plan({k: v for k, v in previous.items() if k not in {"format", "plan_sha256"}})
    with pytest.raises(ValueError, match="initial four"):
        d.prepare(plan, previous, Tokenizer())
