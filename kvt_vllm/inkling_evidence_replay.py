"""Developer-only mapped prefix + question-selected verbatim evidence replay.

The source prefix and fitted maps are unchanged. Selected original token spans
are appended at NEW positions before the original question suffix. A no-cache
same-evidence control measures what the transferred prefix contributes. This
is a disk-staged experiment: its cost report includes donor, mapping and receiver
work; it is not a live serving TTFT benchmark.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
import time
from collections import Counter
from pathlib import Path

from kvt_vllm import inkling_pilot as pilot
from kvt_vllm.inkling_transfer import atomic_write, digest, verify_ranks, wait_capture_receipts
from kvt_vllm.inkling_worker import _require

POLICY = "question-bm25-256-tail512-budget2048-quarter-v1"
ALLOWED_PARTITIONS = {"context_and_joiner"}
STOP = set("a an and are as at be by for from has have how i in is it its of on or that the this to was were what when where which who why with you your assistant user relevant excerpts preceding context verbatim".split())


def terms(text):
    return [t for t in re.findall(r"[\w]+", text.casefold()) if len(t) > 1 and t not in STOP]


def merge_ranges(ranges):
    merged = []
    for a, b in sorted(ranges):
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(b, merged[-1][1])
        else:
            merged.append([a, b])
    return merged


def select_spans(ids, head, end, tokenizer, *, budget=2048, chunk=256, tail=512):
    """Read only model-visible IDs. Never receive gold, answers or metadata."""
    _require(0 <= head < end < len(ids) and budget > 0 and chunk > 0 and tail >= 0, "invalid evidence bounds")
    limit = min(budget, (end - head) // 4)
    _require(limit >= chunk, "context too short for bounded evidence replay")
    query = Counter(terms(tokenizer.decode(ids[end:], skip_special_tokens=False)))
    chunks = [(a, min(a + chunk, end)) for a in range(head, end, chunk)]
    counts = [Counter(terms(tokenizer.decode(ids[a:b], skip_special_tokens=False))) for a, b in chunks]
    df = Counter(term for row in counts for term in row)
    average = sum(sum(row.values()) for row in counts) / max(1, len(counts))
    scored = []
    for (a, b), row in zip(chunks, counts, strict=True):
        length = sum(row.values())
        score = sum(math.log(1 + (len(counts) - df[t] + 0.5) / (df[t] + 0.5))
                    * row[t] * 2.2 / (row[t] + 1.2 * (0.25 + 0.75 * length / max(1, average)))
                    for t in query if row[t])
        scored.append((score, a, b))
    tail_count = min(tail, limit // 4)
    chosen = [[end - tail_count, end]] if tail_count else []
    for score, a, b in sorted(scored, key=lambda row: (-row[0], row[1])):
        if score <= 0:
            continue
        proposed = merge_ranges([*chosen, [a, b]])
        if sum(stop - start for start, stop in proposed) <= limit:
            chosen = proposed
    # Always retain a small exact opening for document-wide instructions.
    opening = min(128, max(0, limit - sum(b - a for a, b in chosen)))
    if opening:
        chosen = merge_ranges([*chosen, [head, head + opening]])
    return {"policy": POLICY, "ranges": chosen, "budget_tokens": limit,
            "selected_tokens": sum(b - a for a, b in chosen),
            "query_sha256": digest(ids[end:]), "ranking": [{"range": [a, b], "score": s} for s, a, b in scored]}


def replay_job(job, tokenizer):
    """Keep exact prefix; append evidence at explicitly recorded new positions."""
    boundary = job["boundary"]
    _require(boundary["partition_policy"] in ALLOWED_PARTITIONS and not boundary.get("history_messages"),
             "unsupported partition; never silently fall back to native full prompt")
    ids = boundary["input_ids"]
    head, end = boundary["native_head_tokens"], job["prefix_length"]
    selection = select_spans(ids, head, end, tokenizer)
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids
    appendix = encode("\n\nRelevant excerpts from the preceding context (verbatim):\n")
    positions = []
    for start, stop in selection["ranges"]:
        appendix += encode("\n---\n")
        target_start = end + len(appendix)
        appendix += ids[start:stop]
        positions.append({"original": [start, stop], "receiver": [target_start, end + len(appendix)]})
    appendix += encode("\n\n")
    candidate_ids = ids[:end] + appendix + ids[end:]
    changed = copy.deepcopy(boundary)
    changed.update(input_ids=candidate_ids, input_ids_sha256=digest(candidate_ids),
                   rendered_prompt_sha256=hashlib.sha256(tokenizer.decode(candidate_ids, skip_special_tokens=False).encode()).hexdigest(),
                   prompt_sha256=digest({"original": boundary["prompt_sha256"], "appendix": appendix}),
                   prompt_tokens=len(candidate_ids), native_suffix_tokens=len(candidate_ids) - end)
    result = pilot._job(job["uid"], changed, job["generation"], item_id=job["item_id"], messages=job["messages"])
    compressed = ids[:head] + appendix + ids[end:]
    result["replay"] = {**selection, "positions": positions, "appendix_ids": appendix,
                        "original_boundary": copy.deepcopy(boundary),
                        "question_receiver_slice": [end + len(appendix), len(candidate_ids)],
                        "compressed_input_ids": compressed,
                        "compressed_rendered_prompt_sha256": hashlib.sha256(
                            tokenizer.decode(compressed, skip_special_tokens=False).encode()).hexdigest(),
                        "recomputed_original_context_fraction": selection["selected_tokens"] / (end - head),
                        "receiver_prompt_work_fraction": (head + len(candidate_ids) - end) / len(ids),
                        "changed_prompt": True, "source_prefix_unchanged": True}
    _require(result["source_artifact"] == job["source_artifact"], "replay changed donor prefix")
    return result


def prepare(native_plan, tokenizer, per_eval=2):
    pilot.check_plan(native_plan)
    _require(native_plan["kind"] == "quality" and per_eval > 0, "quality development plan required")
    items, excluded, counts = [], [], Counter()
    for job in native_plan["items"]:
        boundary = job["boundary"]
        reason = None
        if boundary["partition_policy"] not in ALLOWED_PARTITIONS or boundary.get("history_messages"):
            reason = "unsupported canonical partition"
        elif boundary["mapped_context_tokens"] < 1024:
            reason = "context shorter than 1024 tokens"
        elif counts[boundary["eval_id"]] >= per_eval:
            reason = "bounded per-evaluation development quota"
        if reason:
            excluded.append({"uid": job["uid"], "reason": reason})
            continue
        items.append(replay_job(job, tokenizer))
        counts[boundary["eval_id"]] += 1
    return pilot.freeze_plan({"kind": "quality", "quality": native_plan["quality"], "items": items,
                              "replay_policy": POLICY, "native_plan_sha256": native_plan["plan_sha256"],
                              "excluded": excluded, "scope": "development only; changed prompt evidence replay"})


def generation_job(job, arm):
    value = copy.deepcopy(job)
    original = job.get("replay", {}).get("original_boundary", job["boundary"])
    if arm == "native":
        value["boundary"] = copy.deepcopy(original)
    elif arm == "evidence_only":
        ids = job["replay"]["compressed_input_ids"]
        value["boundary"].update(input_ids=ids, input_ids_sha256=digest(ids), prompt_tokens=len(ids),
                                 rendered_prompt_sha256=job["replay"]["compressed_rendered_prompt_sha256"],
                                 prompt_sha256=digest({"original": original["prompt_sha256"], "control_ids": ids}))
    elif arm != "mapped_replay":
        raise ValueError("unknown replay experiment arm")
    return value


def generate(args, plan, root):
    args.arm = "big"  # Native Small pin validation, including mapped receiver.
    llm, info = pilot.open_engine(args, root / "small", plan)
    if getattr(args, "capture_heads", False):
        records = []
        for job in plan["items"]:
            head = job["boundary"]["native_head_tokens"]
            ids, artifact = job["boundary"]["input_ids"][:head], job["head_artifact"]
            began = time.perf_counter()
            reused = (root / "small" / f"{artifact}.rank0.json").exists()
            if not reused:
                intent = root / "small" / f"{artifact}.attempt.json"
                _require(not intent.exists(), "previous opening capture attempt incomplete; no automatic retry")
                atomic_write(intent, {"artifact": artifact, "prefix_length": head, "status": "attempting"})
                pilot.native_generate(llm, ids, {}, capture=True,
                    transfer={"inkling_action": "capture", "inkling_artifact": artifact})
                wait_capture_receipts(root / "small", artifact, args.tp)
            receipts = verify_ranks(root / "small", artifact, info["identity"], head, digest(ids), args.tp)
            records.append({"uid": job["uid"], "artifact": artifact, "prefix_length": head,
                            "reused": reused, "rank_receipts": receipts,
                            "capture_and_disk_wall_seconds": time.perf_counter() - began})
            atomic_write(root / "small" / "capture.json", {"plan_sha256": plan["plan_sha256"], "records": records})
    mapping = json.loads((root / "mapping.json").read_text()) if "mapped_replay" in args.arms else None
    if mapping:
        _require(mapping["plan_sha256"] == plan["plan_sha256"], "foreign mapping plan")
    for job in plan["items"]:
        for arm in args.arms:
            path = root / "replay-responses" / arm / (digest(job["uid"]) + ".json")
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                prior = json.loads(path.read_text())
                _require(prior["plan_sha256"] == plan["plan_sha256"], "foreign response")
                continue  # Includes incomplete/error attempts: no automatic model retries.
            current = generation_job(job, arm)
            ids = current["boundary"]["input_ids"]
            record = {"format": "inkling-evidence-replay-attempt-v1", "uid": job["uid"], "arm": arm,
                      "plan_sha256": plan["plan_sha256"], "identity": info["identity"],
                      "generation": job["generation"], "actual_input_ids": ids,
                      "original_input_ids_sha256": job.get("replay", {}).get(
                          "original_boundary", job["boundary"])["input_ids_sha256"],
                      "actual_input_ids_sha256": digest(ids), "status": "attempting",
                      "scope": "staged experiment; full receiver generation wall includes decode"}
            atomic_write(path, record)  # Durable before any model request.
            started, started_ns = time.perf_counter(), time.time_ns()
            try:
                transfer, ranks = None, None
                if arm == "mapped_replay":
                    entry = mapping["items"][job["uid"]]
                    artifact = entry["artifact"]
                    ranks = verify_ranks(root / "small", artifact, info["identity"], job["prefix_length"],
                                         digest(ids[:job["prefix_length"]]), args.tp)
                    transfer = {"inkling_action": "load", "inkling_artifact": artifact,
                                "inkling_prefix_length": job["prefix_length"]}
                result = pilot.native_generate(llm, ids, job["generation"], transfer=transfer)
                finished = time.perf_counter()
                record["generation_wall_seconds"] = finished - started
                output = result.outputs[0]
                record["raw_generation"] = {"token_ids": list(output.token_ids), "text": output.text,
                                             "finish_reason": output.finish_reason, "stop_reason": output.stop_reason,
                                             "request_id": result.request_id}
                metrics = getattr(result, "metrics", None)
                record["vllm_metrics"] = {key: getattr(metrics, key, None) for key in
                    ("arrival_time", "first_scheduled_time", "first_token_time", "last_token_time", "finished_time")}
                record["response"] = pilot.parsed_quality(llm, current, output, args.revision)
                if transfer:
                    internal = pilot.loaded_request_id(result, artifact, job["prefix_length"], len(ids))
                    record["load_receipts"] = pilot.verify_loaded(root / "small", artifact, ranks, job, internal, started_ns)
                    record["mapping_receipt"] = entry
                record["status"] = "ok"
            except Exception as exc:
                record.update(status="error", error=f"{type(exc).__name__}: {exc}")
            record["generation_and_validation_wall_seconds"] = time.perf_counter() - started
            atomic_write(path, record)
            print(json.dumps({"uid": job["uid"], "arm": arm, "status": record["status"],
                              "error": record.get("error")}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--native-plan", type=Path, required=True)
    prep.add_argument("--tokenizer", type=Path, required=True)
    prep.add_argument("--output", type=Path, required=True)
    prep.add_argument("--per-eval", type=int, default=2)
    run = sub.add_parser("generate")
    run.add_argument("--plan", type=Path, required=True)
    run.add_argument("--directory", type=Path, required=True)
    run.add_argument("--arms", nargs="+", choices=["native", "evidence_only", "mapped_replay"], required=True)
    run.add_argument("--model", required=True)
    run.add_argument("--revision", required=True)
    run.add_argument("--tp", type=int, default=8)
    run.add_argument("--max-model-len", type=int)
    run.add_argument("--batch-tokens", type=int, default=1024)
    run.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    run.add_argument("--engine-config", type=Path)
    run.add_argument("--capture-heads", action="store_true")
    args = parser.parse_args()
    if args.command == "prepare":
        from tokenizers import Tokenizer
        _require(not args.output.exists(), "frozen replay plan already exists")
        tokenizer = Tokenizer.from_file(str(args.tokenizer))
        tokenizer.no_padding()
        tokenizer.no_truncation()
        atomic_write(args.output, prepare(json.loads(args.native_plan.read_text()), tokenizer, args.per_eval))
    else:
        plan = json.loads(args.plan.read_text())
        generate(args, plan, pilot.bind_root(args.directory, plan))


if __name__ == "__main__":
    main()
