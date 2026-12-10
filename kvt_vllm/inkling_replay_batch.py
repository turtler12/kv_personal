"""Batch actual compact/mapped quality requests, retaining per-request physical suffix proofs."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from kvt_vllm import inkling_pilot as pilot
from kvt_vllm.inkling_evidence_replay import generation_job
from kvt_vllm.inkling_transfer import atomic_write, digest, verify_ranks
from kvt_vllm.inkling_worker import _require


def batches(items, width):
    remaining = list(items)
    while remaining:
        group = []
        deferred = []
        active = set()
        for item in remaining:
            key = item["artifact"]
            if len(group) < width and (key is None or key not in active):
                group.append(item)
                active.add(key)
            else:
                deferred.append(item)
        yield group
        remaining = deferred


def fixed_batches(items, width):
    """Preserve native groups; split shared-artifact collisions within a group."""
    for start in range(0, len(items), width):
        native = items[start : start + width]
        uids = [item["job"]["uid"] for item in native]
        for group in batches(native, width):
            for item in group:
                item["native_batch_uids"] = uids
            yield group


def completed_batch(group):
    existing = [item["path"].exists() for item in group]
    _require(not any(existing) or all(existing), "partial frozen batch needs audit; no automatic regrouping")
    return all(existing)


def validate_route_policy(plan, mapping, policy, compact_source_plan=None):
    """An explicit second-candidate policy; never alter the capped primary."""
    if policy is None:
        return set()
    if policy.get("format") == "inkling-compact-grid-v1":
        from kvt_vllm.inkling_compact_protocol import validate
        _require(compact_source_plan is not None, "compact route requires the original full source plan")
        audit = validate(compact_source_plan, plan, mapping, policy)
        return {uid for uid, row in audit.items() if row["route"] == "native_small"}
    _require(policy == {"format": "uncapped-final-document-tail-v1", "document_tail": 1024},
             "unsupported declared native-route policy")
    originals = {row["uid"]: row for row in plan["quality"]["ledger"]["items"]}
    native = set()
    for job in plan["items"]:
        uid = job["uid"]
        original, boundary = originals[uid], job["boundary"]
        _require(boundary["input_ids_sha256"] == original["input_ids_sha256"], "native routing changed original input")
        entry = mapping["items"][uid]
        if original["mapped_context_tokens"] <= policy["document_tail"]:
            _require(entry.get("route") == "native_small" and not entry.get("artifact")
                     and entry.get("original_input_ids_sha256") == original["input_ids_sha256"],
                     "native-only route must explicitly prohibit cache injection")
            native.add(uid)
        else:
            _require(entry.get("route", "translated") == "translated" and bool(entry.get("artifact")),
                     "long document must retain an actual translated cache")
            _require(boundary["native_head_tokens"] == original["native_head_tokens"]
                     and boundary["mapped_context_tokens"] == original["mapped_context_tokens"] - 1024
                     and boundary["native_suffix_tokens"] == original["native_suffix_tokens"] + 1024,
                     "translated route is not the declared uncapped fixed tail")
    return native


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "directory", "engine-config"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--arms", nargs="+", choices=["mapped", "mapped_replay", "evidence_only"], required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--tp", type=int, default=8)
    p.add_argument("--batch-tokens", type=int, default=1024)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.96)
    p.add_argument("--quality-batch", type=int, default=8)
    p.add_argument("--preserve-batches", action="store_true")
    p.add_argument("--max-model-len", type=int)
    run(p.parse_args())


def run(args, engine=None, receiver_root=None, route_policy=None, compact_source_plan=None):
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    args.arm = "big"
    _require(1 <= args.quality_batch <= 8, "invalid development batch size")
    plan = json.loads(args.plan.read_text())
    root = pilot.bind_root(args.directory, plan)
    mapping = json.loads((root / "mapping.json").read_text())
    _require(mapping["plan_sha256"] == plan["plan_sha256"], "foreign mapped artifacts")
    native_only = validate_route_policy(plan, mapping, route_policy, compact_source_plan)
    compact = {}
    if route_policy and route_policy.get("format") == "inkling-compact-grid-v1":
        from kvt_vllm.inkling_compact_protocol import validate
        compact = validate(compact_source_plan, plan, mapping, route_policy)

    def execution_route(uid):
        return compact[uid]["route"] if compact else "native_small" if uid in native_only else "translated"
    _require(route_policy is None or args.arms == ["mapped"], "native routing is an explicit candidate-only path")
    receiver_root = root / "small" if receiver_root is None else receiver_root
    llm, info = engine or pilot.open_engine(args, receiver_root, plan)
    originals = {b["uid"]: b for b in plan["quality"]["ledger"]["items"]}
    for arm in args.arms:
        jobs = []
        for job in plan["items"]:
            path = (
                root / ("responses" if arm == "mapped" else "replay-responses") / arm / (digest(job["uid"]) + ".json")
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                old = json.loads(path.read_text())
                _require(
                    old["plan_sha256"] == plan["plan_sha256"] and old["status"] == "ok",
                    "incomplete/foreign existing attempt",
                )
                if route_policy is not None:
                    _require(old.get("route_policy") == route_policy
                             and old.get("execution_route") == execution_route(job["uid"]),
                             "existing answer belongs to another route policy")
                if not getattr(args, "preserve_batches", False):
                    continue
            current = job if arm == "mapped" else generation_job(job, arm)
            ids = current["boundary"]["input_ids"]
            entry = mapping["items"][job["uid"]] if arm in ("mapped", "mapped_replay") else None
            artifact = entry.get("artifact") if entry else None
            _require(not entry or artifact or job["uid"] in native_only, "mapped artifact is missing")
            transfer = None
            ranks = None
            if artifact:
                ranks = verify_ranks(
                    receiver_root,
                    artifact,
                    info["identity"],
                    job["prefix_length"],
                    digest(ids[: job["prefix_length"]]),
                    args.tp,
                )
                transfer = dict(
                    inkling_action="load", inkling_artifact=artifact, inkling_prefix_length=job["prefix_length"]
                )
            settings = dict(job["generation"])
            _require(
                settings.pop("chat_template_kwargs", None) in (None, {"reasoning_effort": "none"})
                and settings.pop("reasoning_effort", None) in (None, "none")
                and set(settings) <= {"temperature", "seed", "max_tokens"},
                "unsupported frozen generation configuration",
            )
            params = SamplingParams(
                **settings,
                skip_special_tokens=False,
                spaces_between_special_tokens=False,
                extra_args={"kv_transfer_params": transfer} if transfer else None,
            )
            jobs.append(
                dict(
                    job=job,
                    current=current,
                    ids=ids,
                    path=path,
                    entry=entry,
                    ranks=ranks,
                    params=params,
                    artifact=artifact,
                )
            )
        width = getattr(args, "mapped_batch", args.quality_batch) if arm != "evidence_only" else args.quality_batch
        grouping = fixed_batches if getattr(args, "preserve_batches", False) else batches
        for group in grouping(jobs, width):
            if getattr(args, "preserve_batches", False) and completed_batch(group):
                continue
            started = time.perf_counter()
            started_ns = time.time_ns()
            for trial in group:
                job, ids = trial["job"], trial["ids"]
                trial["record"] = dict(
                    format="inkling-packed-pilot-attempt-v1"
                    if arm == "mapped"
                    else "inkling-evidence-replay-attempt-v1",
                    uid=job["uid"],
                    arm=arm,
                    plan_sha256=plan["plan_sha256"],
                    identity=info["identity"],
                    generation=job["generation"],
                    actual_input_ids=ids,
                    original_input_ids_sha256=originals[job["uid"]]["input_ids_sha256"],
                    actual_input_ids_sha256=digest(ids),
                    status="attempting",
                    scope="batched quality, throughput only",
                    batch_size=len(group),
                    batch_uids=[item["job"]["uid"] for item in group],
                    native_batch_uids=trial.get("native_batch_uids"),
                    batching_exception=(
                        "shared artifact receipt collision"
                        if trial.get("native_batch_uids") and len(trial["native_batch_uids"]) != len(group)
                        else None
                    ),
                )
                if route_policy is not None:
                    trial["record"].update(
                        route_policy=route_policy,
                        route_policy_sha256=digest(route_policy),
                        execution_route=execution_route(job["uid"]),
                        actual_translated_document_tokens=0 if job["uid"] in native_only
                        else job["boundary"]["mapped_context_tokens"],
                        cache_injection_requested=trial["artifact"] is not None,
                    )
                    if compact:
                        audit = compact[job["uid"]]
                        trial["record"].update(compact_input_audit=audit,
                                               original_input_ids_sha256=audit["original_input_ids_sha256"],
                                               actual_translated_document_tokens=audit["original_older_document_tokens"]
                                               if audit["route"] == "compact_transfer" else 0)
                with trial["path"].open("x") as stream:
                    json.dump(trial["record"], stream)
            results = llm.generate(
                [TokensPrompt(prompt_token_ids=t["ids"]) for t in group], [t["params"] for t in group], use_tqdm=False
            )
            for t, result in zip(group, results, strict=True):
                rec = t["record"]
                job = t["job"]
                output = result.outputs[0]
                _require(result.finished and list(result.prompt_token_ids) == t["ids"], "wrong returned prompt")
                rec["raw_generation"] = dict(
                    token_ids=list(output.token_ids),
                    text=output.text,
                    finish_reason=output.finish_reason,
                    stop_reason=output.stop_reason,
                    request_id=result.request_id,
                )
                atomic_write(t["path"], rec)
                try:
                    rec["response"] = pilot.parsed_quality(llm, t["current"], output, args.revision)
                    if t["artifact"]:
                        internal = pilot.loaded_request_id(result, t["artifact"], job["prefix_length"], len(t["ids"]))
                        rec["load_receipts"] = pilot.verify_loaded(
                            receiver_root, t["artifact"], t["ranks"], job, internal, started_ns
                        )
                        rec["mapping_receipt"] = t["entry"]
                        if arm == "mapped":
                            boundary = job["boundary"]
                            rec["response"]["transfer"] = dict(
                                mapper_digest=mapping["mapper_digest"],
                                source_revision=t["entry"]["translation"]["source_identity"]["model_revision"],
                                target_revision=args.revision,
                                target_native_context_tokens=pilot.recomputed_context_tokens(
                                    boundary, originals[job["uid"]], mapping_entry=t["entry"]
                                ),
                                **{
                                    k: boundary[k]
                                    for k in (
                                        "mapped_context_tokens",
                                        "native_head_tokens",
                                        "native_suffix_tokens",
                                        "input_ids_sha256",
                                        "prompt_sha256",
                                        "rendered_prompt_sha256",
                                    )
                                },
                            )
                    rec["status"] = "ok"
                except Exception as err:
                    rec.update(status="error", error=repr(err))
                rec["batch_wall_seconds"] = time.perf_counter() - started
                atomic_write(t["path"], rec)
                print(rec["uid"], rec["status"], rec.get("error", ""), flush=True)


if __name__ == "__main__":
    main()
