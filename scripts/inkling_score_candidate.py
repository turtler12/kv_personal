"""Export/score saved native or candidate attempts without issuing model requests.

Changed prompts and evidence-only controls retain their actual token IDs and
cost provenance; they are never relabelled as exact-original-prompt transfers.
A diagnostic subset is a separate declared evaluation set, not a partial score
for the complete development panel. Executable BCB scoring remains pending for
the pinned isolated CPU harness.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from scripts import inkling_quality as quality


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def plan_digest(value):
    # Match inkling_transfer.digest exactly without importing CUDA/torch on CPU scorers.
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def export_records(plan, records, variant, *, selection=None, scoring=None):
    if plan_digest({k: v for k, v in plan.items() if k != "plan_sha256"}) != plan["plan_sha256"]:
        raise ValueError("candidate plan hash mismatch")
    manifest = plan["quality"]["manifest"]
    quality.validate_manifest(manifest)
    jobs = {job["uid"]: job for job in plan["items"]}
    selected = list(selection) if selection is not None else list(jobs)
    if len(selected) != len(set(selected)) or not 1 <= len(selected) <= 100 or set(selected) - set(jobs):
        raise ValueError("invalid declared evaluation subset")
    if set(records) != set(selected):
        raise ValueError("require every declared evaluation response, no partial scoring")
    items = {item["uid"]: item for item in manifest["items"]}
    originals = {row["uid"]: row for row in plan["quality"]["ledger"]["items"]}
    arm = variant if variant in ("small", "big") else "mapped"
    role = "mini" if arm == "small" else "small"
    backend = dict(plan["quality"]["config"]["arms"]["small" if role == "mini" else "big"])
    backend.update(kind="python", response_format=quality.FINAL_CONTENT)
    evaluation_set = quality.digest({"manifest_sha256": manifest["manifest_sha256"], "uids": selected})
    exported = []
    for uid in selected:
        job, item, record = jobs[uid], items[uid], records[uid]
        if (
            record["uid"] != uid
            or record["plan_sha256"] != plan["plan_sha256"]
            or record["generation"] != job["generation"]
            or record["status"] != "ok"
        ):
            raise ValueError(f"{uid}: unfinished, failed, or mismatched attempt")
        spec = manifest["provenance"]["evals"][item["eval_id"]]["spec"]
        expected_generation = dict(temperature=0, seed=manifest["seed"], max_tokens=spec["budget_first"])
        expected_generation.update(plan["quality"]["config"].get("generation", {}))
        if job["generation"] != expected_generation:
            raise ValueError("candidate changed frozen generation settings")
        if record["identity"]["model_revision"] != backend["revision"]:
            raise ValueError("actual worker model revision mismatch")
        response = record["response"]
        quality.final_content_response(response, backend)
        if (
            response.get("served", {}).get("revision") != backend["revision"]
            or response["served"].get("thinking") is not False
        ):
            raise ValueError("missing actual served revision/thinking proof")
        actual = record.get("actual_input_ids", job["boundary"]["input_ids"])
        actual_digest = quality.digest(actual)
        expected_digest = record.get("actual_input_ids_sha256", job["boundary"]["input_ids_sha256"])
        if actual_digest != expected_digest or response.get("input_ids_sha256") != actual_digest:
            raise ValueError("actual input token-ID evidence mismatch")
        if response["prompt_tokens"] != len(actual):
            raise ValueError("actual prompt-token count mismatch")
        if response["gen_tokens"] != len(record["raw_generation"]["token_ids"]):
            raise ValueError("generated output-token count mismatch")
        if variant in ("mapped", "mapped_replay") and not record.get("load_receipts"):
            raise ValueError("mapped candidate lacks successful worker-load receipts")
        original = originals[uid]
        suffix = original["native_suffix_tokens"]
        if actual[-suffix:] != original["input_ids"][-suffix:]:
            raise ValueError("candidate changed the original native question suffix")
        changed = actual_digest != original["input_ids_sha256"]
        original_context = original.get("mapped_context_tokens")
        native_context = response.get("transfer", {}).get("target_native_context_tokens")
        memory = job.get("memory", {})
        selective = job.get("selective")
        if selective is not None:
            donor_ids = selective["donor_input_ids"]
            if (
                not 0 < len(donor_ids) <= 2048
                or quality.digest(donor_ids) != selective["donor_input_ids_sha256"]
                or memory["source_ids_sha256"] != selective["donor_input_ids_sha256"]
                or memory["source_length"] != len(donor_ids)
                or selective["original_input_ids_sha256"] != original["input_ids_sha256"]
            ):
                raise ValueError("selective donor input identity or bounded token count mismatch")
        if "native_evidence_tokens" in memory:
            native_context = memory["native_evidence_tokens"]
            if native_context != sum(end - start for start, end in memory["native_evidence_spans"]):
                raise ValueError("native evidence token accounting mismatch")
        elif variant in ("small", "big"):
            native_context = original_context
        grounding = job.get("grounding")
        if grounding is not None:
            covered = endpoint = 0
            for start, end in sorted([*memory["native_evidence_spans"], *grounding["additional_spans"]]):
                if not 0 <= start < end:
                    raise ValueError("invalid grounding evidence span")
                covered += max(0, end - max(start, endpoint))
                endpoint = max(endpoint, end)
            if covered != grounding["unique_evidence_tokens"] or grounding["proposal_given_to_receiver"]:
                raise ValueError("grounding evidence accounting or proposal policy mismatch")
            native_context = covered
        if native_context is not None and original_context is not None:
            if not 0 <= native_context <= original_context:
                raise ValueError("native context count outside original context")
        native_patch = record.get("mapping_receipt", {}).get("translation", {}).get("native_patch")
        if native_patch is not None:
            patched = native_patch["patched_document_tokens"]
            additional = native_patch["additional_small_prefill_tokens"]
            if (
                patched != sum(end - start for start, end in native_patch["spans"])
                or additional != sum(c["receiver_prefill_tokens"] for c in native_patch["native_chunk_receipts"])
                or not 0 <= patched <= additional
            ):
                raise ValueError("native patch token accounting mismatch")
        row = dict(
            format="inkling-quality-v1",
            run_key=quality.digest([plan["plan_sha256"], variant, evaluation_set]),
            manifest_sha256=manifest["manifest_sha256"],
            evaluation_set_sha256=evaluation_set,
            evaluation_n=len(selected),
            uid=uid,
            id=item["id"],
            doc=item["doc"],
            benchmark=item["eval_id"],
            arm=arm,
            variant=variant,
            candidate_kind="evidence_only_control"
            if variant == "evidence_only"
            else "native_full_prompt"
            if variant in ("small", "big")
            else "cache_transfer",
            question=item["question"],
            gold=item["gold"],
            context_sha256=item["context_sha256"],
            context_ref=f"manifest:{manifest['manifest_sha256']}#{uid}",
            backend=backend,
            generation=job["generation"],
            scoring_config=scoring or {},
            requested_thinking=False,
            status="ok",
            score=None,
            correct=None,
            score_status="not_scored",
            answer_raw=response["text"],
            raw_response=response,
            original_input_ids_sha256=original["input_ids_sha256"],
            input_ids_sha256=actual_digest,
            actual_input_ids=actual,
            prompt_sha256=response["prompt_sha256"],
            original_prompt_sha256=original["prompt_sha256"],
            changed_prompt=changed,
            revision_verified=True,
            thinking_verified=True,
            token_ids_verified=not changed,
            prompt_verified=not changed,
            actual_token_ids_verified=True,
            injected_prefix_tokens=job["prefix_length"] if variant in ("mapped", "mapped_replay") else 0,
            native_input_tokens=(
                len(actual) - job["prefix_length"] if variant in ("mapped", "mapped_replay") else len(actual)
            ),
            original_context_tokens=original_context,
            native_recomputed_original_context_tokens=native_context,
            native_recomputed_original_context_fraction=(
                native_context / original_context if native_context is not None and original_context else None
            ),
            prompt_tokens=len(actual),
            gen_tokens=response["gen_tokens"],
            context_tokens=response.get("context_tokens"),
            runtime_attempt=record,
            transformation=job.get("memory", job.get("replay")),
            selective_donor=selective,
            selective_donor_input_tokens=len(selective["donor_input_ids"]) if selective else None,
            donor_draft=job.get("donor_draft"),
            donor_decode_tokens_used=job.get("donor_draft", {}).get("tokens_used", 0),
            donor_decode_steps=job.get("donor_draft", grounding or {}).get("donor_decode_steps"),
            grounding=grounding,
            grounding_additional_prefill_tokens=grounding["additional_prefill_tokens"] if grounding else 0,
            native_patch=native_patch,
            patched_document_tokens=native_patch["patched_document_tokens"] if native_patch else 0,
            additional_small_prefill_tokens=native_patch["additional_small_prefill_tokens"] if native_patch else 0,
            patch_prefill_overhead_tokens=(
                native_patch["additional_small_prefill_tokens"] - native_patch["patched_document_tokens"]
                if native_patch
                else 0
            ),
            source_plan_sha256=plan["plan_sha256"],
        )
        row.update(quality.score_response(manifest, item, response, backend, scoring or {}))
        exported.append(row)
    return exported


def export_partitions(parts, variant, *, scoring=None):
    """Combine disjoint execution partitions without changing either source plan."""
    if len(parts) != 2:
        raise ValueError("require two execution partitions")
    first = parts[0][0]
    manifest = first["quality"]["manifest"]
    expected = [item["uid"] for item in manifest["items"]]
    policy = first.get("policy")
    required_policy = {"protect_literals", "evidence_fraction", "slots", "budget", "short_fraction", "salience_policy"}
    if not isinstance(policy, dict) or set(policy) != required_policy:
        raise ValueError("missing complete semantic memory policy")
    if any("donor_draft" in j for plan, _, _ in parts for j in plan["items"]):
        raise ValueError("this partition combination requires the declared no-draft memory policy")
    mapper = parts[0][2]["mapper_digest"]
    rows = []
    seen = set()
    for plan, records, mapping in parts:
        if (
            plan["quality"] != first["quality"]
            or plan.get("policy") != policy
            or plan.get("source_plan_sha256") != first.get("source_plan_sha256")
            or not plan.get("source_plan_sha256")
        ):
            raise ValueError("partition semantic policy or frozen source differs")
        if mapping["plan_sha256"] != plan["plan_sha256"] or mapping["mapper_digest"] != mapper:
            raise ValueError("partition mapper or mapping plan differs")
        uids = {job["uid"] for job in plan["items"]}
        if len(uids) != len(plan["items"]) or seen & uids:
            raise ValueError("duplicate UID across execution partitions")
        if set(mapping["items"]) != uids:
            raise ValueError("incomplete partition mapping")
        originals = {row["uid"]: row for row in plan["quality"]["ledger"]["items"]}
        for job in plan["items"]:
            if job["replay"]["original_boundary"] != originals[job["uid"]]:
                raise ValueError("partition original prompt differs")
            entry = mapping["items"][job["uid"]]
            if entry["translation"]["mapper_sha256"] != mapper or entry["translation"]["memory"] != job["memory"]:
                raise ValueError("partition mapping receipt differs from semantic job")
            if variant == "mapped_replay" and records[job["uid"]].get("mapping_receipt") != entry:
                raise ValueError("actual loaded mapping differs from partition mapping")
        seen.update(uids)
        rows.extend(export_records(plan, records, variant, scoring=scoring))
    if seen != set(expected):
        raise ValueError("partitions must cover exactly the complete frozen panel")
    combined = quality.digest({"manifest_sha256": manifest["manifest_sha256"], "uids": expected})
    for row in rows:
        row["partition_evaluation_set_sha256"] = row["evaluation_set_sha256"]
        row["partition_evaluation_n"] = row["evaluation_n"]
        row["evaluation_set_sha256"] = combined
        row["evaluation_n"] = len(expected)
        row["combined_source_plan_sha256"] = [plan["plan_sha256"] for plan, _, _ in parts]
    indexed = {row["uid"]: row for row in rows}
    return [indexed[uid] for uid in expected]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidate-root", type=Path, required=True)
    p.add_argument("--arm", choices=["small", "big", "mapped", "mapped_replay", "evidence_only"], required=True)
    p.add_argument("--select-plan", type=Path)
    p.add_argument("--scoring-config", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    root = a.candidate_root
    plan = json.loads((root / "plan.json").read_text())
    selection = None
    if a.select_plan:
        subset = json.loads(a.select_plan.read_text())
        selection = [j["uid"] for j in subset["items"]]
        if subset["quality"]["manifest"]["manifest_sha256"] != plan["quality"]["manifest"]["manifest_sha256"]:
            raise ValueError("subset belongs to another frozen panel")
    directory = root / ("replay-responses" if a.arm in ("mapped_replay", "evidence_only") else "responses") / a.arm
    ids = selection if selection is not None else [j["uid"] for j in plan["items"]]
    records = {uid: json.loads((directory / (quality.digest(uid) + ".json")).read_text()) for uid in ids}
    scoring = json.loads(a.scoring_config.read_text()).get("scoring", {}) if a.scoring_config else {}
    rows = export_records(plan, records, a.arm, selection=selection, scoring=scoring)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("x") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            {
                "n": len(rows),
                "score_counts": {
                    s: sum(r["score_status"] == s for r in rows) for s in {r["score_status"] for r in rows}
                },
                "output_sha256": file_sha(a.output),
            }
        )
    )


if __name__ == "__main__":
    main()
