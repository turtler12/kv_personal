"""CPU-only official grading of the frozen paired layer36 diagnostic."""

from __future__ import annotations

import copy

from scripts import inkling_quality as quality
from scripts.inkling_score_candidate import plan_digest

CHECKPOINT_SHA256 = "485065f8099b4abf9582553f2a25f38e1f4af20c69e90f548d2d57f596ff4b80"
MINI_REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
SMALL_REVISION = "885d78bfca61a7e9a498e33cfa7ad35850533b8c"

PLAN = "a409b3d84e47e57f1d44905e7187f03337f6fcab56cb3dffd40d0b588f81b3f0"
ORIGINAL = "2837f7b788336c5244f3113b097747cf2c71b2e71f6d9478e879561689875d93"
ARMS = ("whole-ridge", "learned-upper-ridge-lower")
UIDS = {
    "locomo@off:conv-30-29",
    "longbench2_chat@off:66ebee0a5a08c7b9b35e1d05",
    "quality_chat@off:32665_BFH6JK2Z_3",
    "ruler@off:niah_multikey_1-8192-00001",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def ranks(values, count):
    require(len(values) == count and sorted(r["rank"] for r in values) == list(range(count)), "incomplete worker ranks")
    return sorted(values, key=lambda r: r["rank"])


def verify_attempt(record, job, original, adapter):
    ids, prefix = original["boundary"]["input_ids"], job["prefix_length"]
    learned = record["arm"] == ARMS[1]
    require(record["arm"] in ARMS and record["status"] == "ok" and record["uid"] == job["uid"], "foreign/failed answer")
    require(
        record["plan_sha256"] == record["qa_plan_sha256"] == PLAN and record["source_plan_sha256"] == ORIGINAL,
        "foreign runtime plan",
    )
    require(
        record["actual_input_ids"] == ids == job["boundary"]["input_ids"]
        and record["generation"] == original["generation"] == job["generation"]
        and record["original_input_ids_sha256"] == quality.digest(ids),
        "original prompt or generation changed",
    )
    require(
        prefix == min(2048, original["prefix_length"])
        and record["actual_prefix_tokens"] == prefix
        and record["actual_native_suffix_tokens"] == len(ids) - prefix,
        "incorrect original-position partition",
    )
    require(
        record["identity"]["model_revision"] == SMALL_REVISION and record["identity"]["world"] == 8,
        "foreign target model",
    )
    require(
        record["native_upper_prefix_recomputed"] == learned
        and record["actual_upper_prefix_tokens"] == (prefix if learned else 0)
        and record["actual_upper_prefix_visits"] == (12 if learned else 0)
        and record["client_ttft_ms"] is None
        and record["teacher_features_at_inference"] is False
        and record["all_continuations_full_depth"] is True
        and record["staged_shared_construction_cost_not_serving_ttft"] is True,
        "upper layer/cost claim differs",
    )
    mapping = record["mapping_receipt"]
    require(
        mapping["adapter_sha256"] == adapter
        and mapping["ridge_index_sha256"] == CHECKPOINT_SHA256
        and mapping["uid"] == job["uid"]
        and mapping["mapped_prefix_ids"] == ids[:prefix]
        and mapping["mapped_prefix_sha256"] == quality.digest(ids[:prefix])
        and mapping["original_input_ids_sha256"] == quality.digest(ids)
        and mapping["original_positions_preserved"] is True
        and mapping["teacher_features_at_inference"] is False,
        "mapping belongs to another adapter or prompt",
    )
    source = mapping["source"]
    require(
        source["actual_input_ids"] == ids[:prefix]
        and source["input_ids_sha256"] == quality.digest(ids[:prefix])
        and source["uid"] == job["uid"]
        and bool(source["source_request_id"]),
        "missing genuine Mini prefix",
    )
    for rank in ranks(source["rank_receipts"], 1):
        require(
            rank["identity"]["model_revision"] == MINI_REVISION and rank["identity"]["world"] == 1,
            "foreign Mini source",
        )
    for key in ("hidden", "embeddings"):
        require(len(source[key]["sha256"]) == 64, "missing captured hidden/embedding digest")
    require(mapping["lower36_identical_state_tensors_per_rank"] == [216] * 8, "lower36 tensors differ between arms")
    ranks(mapping["whole_ridge"]["rank_receipts"], 8)
    ranks(mapping["upper_rank_receipts"], 8)
    for proof in ranks(mapping["upper_traversal"], 8):
        require(
            proof["tokens"] == prefix
            and proof["lower_prefill_layers_skipped"] == 36
            and proof["native_upper_layers"] == 12
            and proof["native_target_features"] is False,
            "incomplete genuine upper12 traversal",
        )
    for proof in ranks(mapping["predicted_workers"], 8):
        require(proof["adapter_sha256"] == adapter, "worker loaded another learned bank")
    loaded, payloads = ranks(record["load_receipts"], 8), ranks(record["rank_receipts"], 8)
    request_ids = {p["request_id"] for p in loaded}
    require(len(request_ids) == 1, "ranks refer to different receiver requests")
    for load, payload in zip(loaded, payloads, strict=True):
        expected = dict(
            identity=record["identity"],
            rank_sha256=payload["sha256"],
            prefix_length=prefix,
            prefix_sha256=quality.digest(ids[:prefix]),
            prompt_length=len(ids),
            native_prompt_start=prefix,
            native_prompt_stop=len(ids),
            native_tokens_expected=len(ids) - prefix,
            native_tokens_scheduled=len(ids) - prefix,
            native_tokens_observed=len(ids) - prefix,
            prefill_complete=True,
        )
        require(
            payload["identity"] == record["identity"] and all(load.get(k) == v for k, v in expected.items()),
            "incomplete physical load or native suffix",
        )
        position = prefix
        for i, chunk in enumerate(load["native_prefill_chunks"]):
            require(
                chunk["start"] == position
                and chunk["stop"] > position
                and chunk["scheduled"] == chunk["observed"] == chunk["stop"] - position
                and chunk["restored_prefix"] == (i == 0),
                "native suffix gap or repeated restoration",
            )
            position = chunk["stop"]
        require(position == len(ids), "unfinished native suffix")
    response = record["response"]
    require(
        response["input_ids_sha256"] == quality.digest(ids)
        and response["prompt_tokens"] == len(ids)
        and response["gen_tokens"] == len(response["raw_output_ids"])
        and response["served"]["revision"] == SMALL_REVISION
        and response["served"]["thinking"] is False,
        "parsed response IDs, tokens or model differ",
    )
    return dict(
        source_prefix_tokens=prefix,
        source_prefix_visits=48,
        native_upper_prefix_tokens=prefix if learned else 0,
        native_upper_prefix_visits=12 if learned else 0,
        native_suffix_tokens=len(ids) - prefix,
        shared_construction_not_serving_ttft=True,
    )


def verify_native_reference(reference, original, manifest_sha256, arm):
    ids = original["boundary"]["input_ids"]
    expected_sha = quality.digest(ids)
    receipt = reference["raw_response"]["packed_pilot_receipt"]
    revision = MINI_REVISION if arm == "small" else SMALL_REVISION
    require(
        reference["score_status"] == "scored"
        and reference["status"] == "ok"
        and reference["manifest_sha256"] == manifest_sha256
        and reference["generation"] == original["generation"]
        and reference["token_ids_verified"] is True
        and reference["prompt_verified"] is True
        and reference["revision_verified"] is True
        and reference["expected_token_boundary"]["input_ids_sha256"] == expected_sha
        and reference["raw_response"]["input_ids_sha256"] == expected_sha
        and reference["raw_response"]["prompt_tokens"] == len(ids)
        and receipt["uid"] == original["uid"]
        and receipt["arm"] == arm
        and receipt["status"] == "ok"
        and receipt["plan_sha256"] == ORIGINAL
        and receipt["generation"] == original["generation"]
        and receipt["identity"]["model_revision"] == revision
        and reference["raw_response"]["served"]["revision"] == revision,
        "native reference differs",
    )


def score(plan, native, completion, records, references, scoring):
    require(
        plan["plan_sha256"] == PLAN == plan_digest({k: v for k, v in plan.items() if k != "plan_sha256"}),
        "plan SHA differs",
    )
    require(
        native["plan_sha256"] == ORIGINAL == plan_digest({k: v for k, v in native.items() if k != "plan_sha256"}),
        "native plan SHA differs",
    )
    require(
        completion["complete"]
        and completion["n"] == 4
        and completion["answers"] == 8
        and completion["plan_sha256"] == PLAN
        and completion["original_plan_sha256"] == ORIGINAL
        and completion["arms"] == list(ARMS)
        and completion["original_prompts_unchanged"] is True
        and completion["mini_prefix_requests"] == completion["small_upper_prefix_requests"] == 4,
        "incomplete paired diagnostic",
    )
    jobs = {j["uid"]: j for j in plan["items"]}
    originals = {j["uid"]: j for j in native["items"]}
    manifest = native["quality"]["manifest"]
    quality.validate_manifest(manifest)
    items = {i["uid"]: i for i in manifest["items"]}
    require(set(jobs) == UIDS and set(records) == {(u, a) for u in UIDS for a in ARMS}, "wrong declared four-case arms")
    paired = []
    for uid in sorted(UIDS):
        answers = {arm: copy.deepcopy(references[arm][uid]) for arm in ("small", "big")}
        for arm, reference in answers.items():
            verify_native_reference(reference, originals[uid], manifest["manifest_sha256"], arm)
        for arm in ARMS:
            record = records[uid, arm]
            costs = verify_attempt(record, jobs[uid], originals[uid], completion["adapter_sha256"])
            backend = dict(answers["big"]["backend"], kind="python", response_format=quality.FINAL_CONTENT)
            quality.final_content_response(record["response"], backend)
            row = copy.deepcopy(answers["big"])
            row.update(
                arm="mapped",
                variant=arm,
                candidate_kind="learned_upper12_ridge_lower36" if arm == ARMS[1] else "whole_ridge_cache_transfer",
                run_key=quality.digest([PLAN, arm]),
                source_plan_sha256=PLAN,
                answer_raw=record["response"]["text"],
                raw_response=record["response"],
                runtime_attempt=record,
                backend=backend,
                source_and_target_work=costs,
                gen_tokens=record["response"]["gen_tokens"],
                client_ttft_ms=None,
                changed_prompt=False,
                injected_prefix_tokens=jobs[uid]["prefix_length"],
                native_input_tokens=costs["native_suffix_tokens"],
                native_recomputed_original_context_tokens=(
                    originals[uid]["boundary"]["mapped_context_tokens"]
                    - max(0, jobs[uid]["prefix_length"] - originals[uid]["boundary"]["native_head_tokens"])
                ),
                native_recomputed_original_context_fraction=(
                    1
                    - max(0, jobs[uid]["prefix_length"] - originals[uid]["boundary"]["native_head_tokens"])
                    / originals[uid]["boundary"]["mapped_context_tokens"]
                ),
                native_context_accounting_scope="Full-depth native suffix only; learned upper12 prefix is counted separately in source_and_target_work.",
            )
            row.update(quality.score_response(manifest, items[uid], record["response"], backend, scoring))
            require(row["score_status"] == "scored", "official scorer incomplete")
            answers[arm] = row
        require(
            records[uid, ARMS[0]]["mapping_receipt"] == records[uid, ARMS[1]]["mapping_receipt"],
            "paired arms use different construction",
        )
        delta = answers[ARMS[1]]["score"] - answers[ARMS[0]]["score"]
        flags = []
        if delta:
            flags.append("learned_improves_ridge" if delta > 0 else "learned_hurts_ridge")
        if answers["big"]["score"] == 1 and answers[ARMS[1]]["score"] < 1:
            flags.append("learned_loses_native_full_credit")
        if any(a["raw_response"]["finish"] == "length" for a in answers.values()):
            flags.append("generation_cap_reached")
        paired.append(
            dict(
                uid=uid,
                question=items[uid]["question"],
                gold=items[uid]["gold"],
                answers=answers,
                flags=flags,
                learned_minus_ridge=delta,
            )
        )
    summary = dict(
        complete=True,
        n=4,
        diagnostic_only=True,
        mean_score={a: sum(r["answers"][a]["score"] for r in paired) / 4 for a in paired[0]["answers"]},
        learned_minus_ridge_pp=25 * sum(r["learned_minus_ridge"] for r in paired),
        wins=sum(r["learned_minus_ridge"] > 0 for r in paired),
        losses=sum(r["learned_minus_ridge"] < 0 for r in paired),
        ties=sum(r["learned_minus_ridge"] == 0 for r in paired),
        plan_sha256=PLAN,
        adapter_sha256=completion["adapter_sha256"],
        no_latency_claim=True,
        confirmation_release_authority=False,
        new_model_queries=0,
        interval_limitation="One original per task: no within-task document uncertainty estimate.",
    )
    return paired, summary
