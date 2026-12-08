import copy

import pytest

from scripts import inkling_stitch_quality_score as s
from scripts.inkling_quality import digest


def fixture():
    ids = [1, 2, 3, 4]
    prefix = 2
    identity = dict(model_revision=s.SMALL_REVISION, world=8)
    original = dict(boundary=dict(input_ids=ids), prefix_length=prefix, generation=dict(max_tokens=128))
    job = dict(original, uid="u")
    source = dict(
        uid="u",
        actual_input_ids=ids[:prefix],
        input_ids_sha256=digest(ids[:prefix]),
        source_request_id="mini",
        rank_receipts=[dict(rank=0, identity=dict(model_revision=s.MINI_REVISION, world=1))],
        hidden=dict(sha256="a" * 64),
        embeddings=dict(sha256="b" * 64),
    )
    ranks = [dict(rank=i, identity=identity, sha256=str(i) * 64) for i in range(8)]
    loads = [
        dict(
            rank=i,
            identity=identity,
            rank_sha256=str(i) * 64,
            request_id="internal",
            prefix_length=2,
            prefix_sha256=digest(ids[:2]),
            prompt_length=4,
            native_prompt_start=2,
            native_prompt_stop=4,
            native_tokens_expected=2,
            native_tokens_scheduled=2,
            native_tokens_observed=2,
            prefill_complete=True,
            native_prefill_chunks=[dict(start=2, stop=4, scheduled=2, observed=2, restored_prefix=True)],
        )
        for i in range(8)
    ]
    mapping = dict(
        uid="u",
        adapter_sha256="adapter",
        ridge_index_sha256=s.CHECKPOINT_SHA256,
        mapped_prefix_ids=ids[:2],
        mapped_prefix_sha256=digest(ids[:2]),
        original_input_ids_sha256=digest(ids),
        original_positions_preserved=True,
        teacher_features_at_inference=False,
        source=source,
        lower36_identical_state_tensors_per_rank=[216] * 8,
        whole_ridge=dict(rank_receipts=ranks),
        upper_rank_receipts=ranks,
        upper_traversal=[
            dict(
                rank=i, tokens=2, lower_prefill_layers_skipped=36, native_upper_layers=12, native_target_features=False
            )
            for i in range(8)
        ],
        predicted_workers=[dict(rank=i, adapter_sha256="adapter") for i in range(8)],
    )
    record = dict(
        uid="u",
        arm=s.ARMS[1],
        status="ok",
        plan_sha256=s.PLAN,
        qa_plan_sha256=s.PLAN,
        source_plan_sha256=s.ORIGINAL,
        actual_input_ids=ids,
        generation=original["generation"],
        original_input_ids_sha256=digest(ids),
        actual_prefix_tokens=2,
        actual_native_suffix_tokens=2,
        identity=identity,
        native_upper_prefix_recomputed=True,
        actual_upper_prefix_tokens=2,
        actual_upper_prefix_visits=12,
        client_ttft_ms=None,
        teacher_features_at_inference=False,
        all_continuations_full_depth=True,
        staged_shared_construction_cost_not_serving_ttft=True,
        mapping_receipt=mapping,
        load_receipts=loads,
        rank_receipts=ranks,
        response=dict(
            input_ids_sha256=digest(ids),
            prompt_tokens=4,
            gen_tokens=1,
            raw_output_ids=[7],
            served=dict(revision=s.SMALL_REVISION, thinking=False),
        ),
    )
    return record, job, original


def test_paired_layer_cost_and_physical_proof():
    r, j, o = fixture()
    cost = s.verify_attempt(r, j, o, "adapter")
    assert cost["native_upper_prefix_visits"] == 12 and cost["source_prefix_tokens"] == 2
    r.update(
        arm=s.ARMS[0], native_upper_prefix_recomputed=False, actual_upper_prefix_tokens=0, actual_upper_prefix_visits=0
    )
    assert s.verify_attempt(r, j, o, "adapter")["native_upper_prefix_tokens"] == 0


@pytest.mark.parametrize(
    "mutation",
    [
        lambda r: r["mapping_receipt"]["lower36_identical_state_tensors_per_rank"].__setitem__(3, 215),
        lambda r: r["load_receipts"][4].__setitem__("native_tokens_observed", 1),
        lambda r: r["mapping_receipt"]["upper_traversal"][2].__setitem__("native_target_features", True),
        lambda r: r["mapping_receipt"]["source"].__setitem__("actual_input_ids", [99, 2]),
        lambda r: r.__setitem__("actual_upper_prefix_tokens", 0),
        lambda r: r["response"].__setitem__("raw_output_ids", []),
    ],
)
def test_reject_false_cache_or_generation_evidence(mutation):
    r, j, o = fixture()
    mutation(r)
    with pytest.raises(ValueError):
        s.verify_attempt(r, j, o, "adapter")


def test_reject_partial_declared_diagnostic_before_scoring(monkeypatch):
    plan = dict(items=[])
    plan["plan_sha256"] = s.plan_digest(plan)
    monkeypatch.setattr(s, "PLAN", plan["plan_sha256"])
    native = copy.deepcopy(plan)
    monkeypatch.setattr(s, "ORIGINAL", native["plan_sha256"])
    with pytest.raises(ValueError, match="incomplete"):
        s.score(plan, native, dict(complete=False), {}, {}, {})


def test_genuine_native_export_uses_pinned_token_hash_and_packed_receipt():
    original = dict(uid="u", boundary=dict(input_ids=[1, 2, 3]), generation=dict(max_tokens=2048))
    receipt = dict(
        uid="u",
        arm="big",
        status="ok",
        plan_sha256=s.ORIGINAL,
        generation=original["generation"],
        identity=dict(model_revision=s.SMALL_REVISION),
    )
    reference = dict(
        score_status="scored",
        status="ok",
        manifest_sha256="manifest",
        generation=original["generation"],
        token_ids_verified=True,
        prompt_verified=True,
        revision_verified=True,
        expected_token_boundary=dict(input_ids_sha256=digest([1, 2, 3])),
        raw_response=dict(
            packed_pilot_receipt=receipt,
            input_ids_sha256=digest([1, 2, 3]),
            prompt_tokens=3,
            served=dict(revision=s.SMALL_REVISION),
        ),
    )
    s.verify_native_reference(reference, original, "manifest", "big")
    reference["raw_response"]["input_ids_sha256"] = digest([9, 2, 3])
    with pytest.raises(ValueError, match="native reference differs"):
        s.verify_native_reference(reference, original, "manifest", "big")
