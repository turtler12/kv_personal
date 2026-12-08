import copy

import pytest
import torch

from kvt_vllm import inkling_pilot as pilot
from kvt_vllm import inkling_short_interior as interior
from kvt_vllm.inkling_training import STATES


class Tokenizer:
    def decode(self, ids, **kwargs):
        return {17: " 1234", 18: " Widget", 19: " !="}.get(ids[0], " the")


def job(length=100):
    ids = list(range(length + 16))
    boundary = dict(input_ids=ids, input_ids_sha256=pilot.digest(ids), native_head_tokens=12,
                    mapped_context_tokens=length, native_suffix_tokens=4, prompt_tokens=len(ids))
    return pilot._job("sample", boundary, dict(temperature=0, seed=42, max_tokens=2048))


def proof(result):
    a, b = result["interior"]["translated"]
    ids = result["boundary"]["input_ids"]
    identity = dict(world=2, model_revision="test")
    def ranks(n):
        return [dict(rank=r, world=2, identity=identity, prefix_length=n,
                     prefix_sha256=pilot.digest(ids[:n]), bytes=100, sha256="a"*64) for r in range(2)]
    mapped = ranks(b)
    return dict(translation=dict(target_identity=identity, native_head_tokens=a, translated_context_tokens=b-a),
                rank_receipts=mapped, interior=dict(coverage=result["interior"], native_head_rank_receipts=ranks(a),
                    translated_rank_receipts=mapped, bitwise_native_rows_per_rank=[10, 10]))


@pytest.mark.parametrize("length", [4, 40, 100, 1023])
def test_exact_interior_and_conservation(length):
    original = job(length)
    result = interior.interior_job(original, Tokenizer())
    a, b = result["interior"]["translated"]
    assert 12 < a < b < 12 + length
    assert b-a == length-int(0.85*length)
    assert result["boundary"]["input_ids"] == original["boundary"]["input_ids"]
    assert result["generation"] == original["generation"]
    assert result["prefix_length"] == b
    assert result["head_artifact"] == "head-" + pilot.digest(list(range(a)))
    assert result["source_artifact"] == "mini-" + pilot.digest(list(range(b)))
    assert pilot.recomputed_context_tokens(result["boundary"], original["boundary"], mapping_entry=proof(result)) == length-(b-a)
    assert result["interior"]["target_native_prompt_tokens"] + b-a == len(original["boundary"]["input_ids"])
    if length >= 40:
        assert not any(a <= literal < b for literal in [17, 18, 19])


def test_unchanged_hash_cannot_hide_changed_actual_ids():
    old = job()["boundary"]
    new = copy.deepcopy(interior.interior_job(job(), Tokenizer())["boundary"])
    new["input_ids"][20] += 1000
    with pytest.raises(ValueError, match="exact frozen"):
        pilot.recomputed_context_tokens(new, old)
    for changes in [dict(native_head_tokens=11, mapped_context_tokens=101),
                    dict(native_suffix_tokens=3, mapped_context_tokens=101),
                    dict(native_head_tokens=20, mapped_context_tokens=92, native_suffix_tokens=5)]:
        with pytest.raises(ValueError):
            pilot.recomputed_context_tokens(dict(old, **changes), old)


@pytest.mark.parametrize("fault", ["missing", "rank", "hash", "coverage", "retained", "other_artifact"])
def test_expanded_head_requires_matching_physical_audit(fault):
    original = job()
    result = interior.interior_job(original, Tokenizer())
    entry = proof(result)
    if fault == "missing":
        entry = None
    elif fault == "rank":
        entry["interior"]["native_head_rank_receipts"].pop()
    elif fault == "hash":
        entry["interior"]["native_head_rank_receipts"][0]["prefix_sha256"] = "wrong"
    elif fault == "coverage":
        entry["interior"]["coverage"] = dict(result["interior"], native_head=[0, 12])
    elif fault == "retained":
        entry["interior"]["bitwise_native_rows_per_rank"][0] = 0
    else:
        entry["rank_receipts"] = copy.deepcopy(entry["rank_receipts"])
        entry["rank_receipts"][0]["sha256"] = "b"*64
    with pytest.raises(ValueError, match="interior"):
        pilot.recomputed_context_tokens(result["boundary"], original["boundary"], mapping_entry=entry)


def test_prepare_selects_all_short_without_scores(tmp_path):
    short, long = job(), dict(job(1024), uid="long")
    quality = {"ledger": {"items": [dict(j["boundary"], uid=j["uid"]) for j in [short, long]]}}
    # Actual ledgers include UID in each boundary.
    for j in [short, long]:
        j["boundary"]["uid"] = j["uid"]
    plan = pilot.freeze_plan(dict(kind="quality", items=[short, long], quality=quality))
    result = interior.prepare(plan, Tokenizer(), tmp_path, expected_cases=1)
    assert [j["uid"] for j in result["items"]] == ["sample"]
    assert result["source_plan_sha256"] == plan["plan_sha256"]
    with pytest.raises(ValueError, match="population"):
        interior.prepare(plan, Tokenizer(), tmp_path, expected_cases=2)


def snapshots():
    def make(length):
        states = []
        for visit in range(2):
            kv = 0 if visit else max(0, length-4)
            conv = max(0, length-3)
            groups = {key: torch.arange(kv if key in STATES[:2] else conv, length).bfloat16()[:, None]
                      for key in STATES}
            states.append(dict(kv_start=kv, conv_start=conv, groups=groups))
        return dict(signature=["local", "global"], rank=0, prefix_length=length, states=states)
    return make(8), make(6)


def test_all_retained_native_state_rows_checked_at_original_positions():
    target, head = snapshots()
    assert interior.verify_native_rows(target, head, 6) == 24
    for state in STATES:
        corrupted = copy.deepcopy(target)
        corrupted["states"][1]["groups"][state][0] += 1
        with pytest.raises(ValueError, match="native head row"):
            interior.verify_native_rows(corrupted, head, 6)
    # Translated positions are deliberately different and are not overwritten by audit.
    target["states"][1]["groups"]["cached_k"][6:] += 10
    assert interior.verify_native_rows(target, head, 6) == 24
