"""Lexically select a bounded genuine Mini input before any model forward.

Only four long first-per-task development cases are new requests. Their donor
states are causal states of a changed, ordered selective input, never claimed
as states from the full original context. The four short cases remain named
historical references. No salience, teacher query, or full-donor artifact enters
planning, capture, or mapping.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import shutil
import time
from pathlib import Path

import torch

from kvt_vllm import inkling_map as mapping
from kvt_vllm import inkling_pilot as pilot
from kvt_vllm.inkling_compact_memory import pool
from kvt_vllm.inkling_evidence_replay import merge_ranges, select_spans
from kvt_vllm.inkling_hidden_memory import snapshots
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest, verify_ranks, wait_capture_receipts
from kvt_vllm.inkling_worker import _require
from scripts.inkling_ridge_apply import _check_index, _load_map
from scripts.inkling_ridge_capture import source_visits

POLICY = dict(
    name="lexical-wide-selective-complement-v1",
    donor_total_budget=2048,
    slots=32,
    evidence_fraction=0.5,
    evidence_budget=8192,
    source_chunk=64,
    stratified_fraction=0.5,
    source_attention_used=False,
    original_positions_preserved=False,
    full_donor_used=False,
)


def complement(start, end, spans):
    result, cursor = [], start
    for a, b in merge_ranges(spans):
        _require(start <= a < b <= end, "range outside original context")
        if a > cursor:
            result.append([cursor, a])
        cursor = b
    if cursor < end:
        result.append([cursor, end])
    return result


def lexical_evidence(ids, head, end, tokenizer):
    # Reuse the frozen BM25 query/ranking; widen its native evidence allocation
    # without any model-derived attention, answers, or inaccessible state.
    selected = select_spans(ids, head, end, tokenizer, budget=8192)
    budget = min(8192, (end - head) // 2)
    spans = selected["ranges"]
    for row in sorted(selected["ranking"], key=lambda r: (-r["score"], r["range"][0])):
        candidate = merge_ranges([*spans, row["range"]])
        if sum(b - a for a, b in candidate) <= budget:
            spans = candidate
    return dict(selected, ranges=spans, budget_tokens=budget, selected_tokens=sum(b - a for a, b in spans))


def representative_spans(ranges, ranking, budget):
    """Half stratified coverage, then lexical relevance, always original order."""
    _require(budget >= 32 and ranges, "question/head leave insufficient bounded donor context")
    chunks = [[p, min(b, p + 64)] for a, b in ranges for p in range(a, b, 64)]
    budget = min(budget, sum(b - a for a, b in chunks))
    quota = max(1, budget // 128)
    order = []
    for i in range(quota):
        index = min(len(chunks) - 1, (2 * i + 1) * len(chunks) // (2 * quota))
        if index not in order:
            order.append(index)

    # Both the source chunks and BM25 cells are in original position order.
    # Sum exactly the same overlaps, skipping cells whose intersection is empty.
    scores = []
    cell = 0
    for a, b in chunks:
        while cell < len(ranking) and ranking[cell]["range"][1] <= a:
            cell += 1
        j, value = cell, 0.0
        while j < len(ranking) and ranking[j]["range"][0] < b:
            lo, hi = ranking[j]["range"]
            value += ranking[j]["score"] * (min(b, hi) - max(a, lo)) / (b - a)
            j += 1
        scores.append(value)
    stratified = set(order)
    order.extend(i for i in sorted(range(len(chunks)), key=lambda i: (-scores[i], chunks[i][0])) if i not in stratified)
    chosen, left = [], budget
    for i in order:
        if not left:
            break
        a, b = chunks[i]
        stop = min(b, a + left)
        chosen.append([a, stop])
        left -= stop - a
    _require(left == 0, "donor selection did not fill its bounded allocation")
    return merge_ranges(chosen)


def selective_job(job, tokenizer):
    original = job["boundary"]
    ids, head, end = original["input_ids"], original["native_head_tokens"], job["prefix_length"]
    _require(
        end - head >= 1024 and end < len(ids), "selective architecture requires long original context and question"
    )
    selection = lexical_evidence(ids, head, end, tokenizer)
    return selected_job(job, tokenizer, selection)


def selected_job(job, tokenizer, selection, *, policy=POLICY):
    """Build the unchanged bounded-source geometry from an explicit selector."""
    original = job["boundary"]
    ids, head, end = original["input_ids"], original["native_head_tokens"], job["prefix_length"]
    _require(end - head >= 1024 and end < len(ids), "selected source requires long original context")
    evidence = selection["ranges"]
    available = complement(head, end, evidence)
    donor_budget = policy["donor_total_budget"]
    _require(0 < donor_budget <= 2048, "invalid bounded donor token budget")
    source_spans = representative_spans(available, selection["ranking"], donor_budget - head - (len(ids) - end))
    source_context = [t for a, b in source_spans for t in ids[a:b]]
    donor_ids = ids[:head] + source_context + ids[end:]
    context_end = head + len(source_context)
    _require(len(donor_ids) <= 2048 and len(source_context) >= 32, "bounded donor geometry changed")
    edges = [head + len(source_context) * i // 32 for i in range(33)]
    bins = list(map(list, zip(edges[:-1], edges[1:], strict=True)))
    positions, offset = [], head
    for a, b in source_spans:
        positions.append(dict(original=[a, b], donor=[offset, offset + b - a]))
        offset += b - a
    appendix = []
    separator = tokenizer.encode("\n...\n", add_special_tokens=False).ids
    evidence_positions = []
    for i, (a, b) in enumerate(evidence):
        if i:
            appendix += separator
        begin = len(appendix)
        appendix += ids[a:b]
        evidence_positions.append(
            dict(
                original=[a, b],
                receiver=[head + 32 + begin, head + 32 + len(appendix)],
                control=[head + begin, head + len(appendix)],
            )
        )
    placeholders = [donor_ids[b - 1] for a, b in bins]
    suffix = appendix + ids[end:]
    actual_ids, control = ids[:head] + placeholders + suffix, ids[:head] + suffix

    def text_hash(tokens):
        return hashlib.sha256(tokenizer.decode(tokens, skip_special_tokens=False).encode()).hexdigest()

    boundary = dict(
        original,
        input_ids=actual_ids,
        input_ids_sha256=digest(actual_ids),
        prompt_tokens=len(actual_ids),
        mapped_context_tokens=32,
        native_suffix_tokens=len(suffix),
        prompt_sha256=digest([original["prompt_sha256"], policy, actual_ids]),
        rendered_prompt_sha256=text_hash(actual_ids),
    )
    actual = pilot._job(
        job["uid"], boundary, copy.deepcopy(job["generation"]), item_id=job["item_id"], messages=job["messages"]
    )
    actual["replay"] = dict(
        # Token IDs are native Python integers. Preserve a detached list without
        # dispatching deepcopy once per token on million-token requests.
        original_boundary=copy.deepcopy(original, {id(ids): ids.copy()}),
        compressed_input_ids=control,
        compressed_rendered_prompt_sha256=text_hash(control),
    )
    actual["memory"] = dict(
        bins=bins,
        source_artifact="selective-" + digest(donor_ids),
        source_length=len(donor_ids),
        source_ids_sha256=digest(donor_ids),
        native_evidence_spans=evidence,
        native_evidence_tokens=sum(b - a for a, b in evidence),
        original_context_tokens=end - head,
        virtual_slot_ids=placeholders,
        native_suffix_tokens=len(suffix),
        pooling="32 arithmetic means over actual selective-donor positions; excludes source question rows",
    )
    actual["selective"] = dict(
        policy=policy,
        donor_input_ids=donor_ids,
        donor_input_ids_sha256=digest(donor_ids),
        original_input_ids_sha256=digest(ids),
        original_context=[head, end],
        original_question=[end, len(ids)],
        native_head=[0, head],
        donor_context=[head, context_end],
        donor_question=[context_end, len(donor_ids)],
        donor_original_spans=source_spans,
        source_position_ledger=positions,
        donor_dropped_original_spans=complement(head, end, source_spans),
        dropped_by_both_models=complement(head, end, merge_ranges([*evidence, *source_spans])),
        small_native_evidence_spans=evidence,
        evidence_position_ledger=evidence_positions,
        evidence_separator_ids=separator,
        evidence_ranking=selection["ranking"],
        donor_context_fraction=len(source_context) / (end - head),
        donor_total_fraction=len(donor_ids) / len(ids),
        source_transitions_changed=True,
        source_future_lookahead=False,
        source_state_scope="causal changed selective input, not native full-context states",
        no_full_donor_or_attention_artifacts=not policy["source_attention_used"],
    )
    validate_job(actual)
    return actual


def validate_job(job):
    s, m, original = job["selective"], job["memory"], job["replay"]["original_boundary"]
    ids, donor = original["input_ids"], s["donor_input_ids"]
    h, end = s["original_context"]
    spans, evidence = s["donor_original_spans"], s["small_native_evidence_spans"]
    _require(
        h == original["native_head_tokens"]
        and end == h + original["mapped_context_tokens"]
        and m["source_artifact"] == "selective-" + digest(donor)
        and m["native_evidence_spans"] == evidence,
        "selective original partition or artifact changed",
    )
    _require(
        s["original_input_ids_sha256"] == digest(ids) == original["input_ids_sha256"]
        and digest(donor) == s["donor_input_ids_sha256"] == m["source_ids_sha256"]
        and len(donor) == m["source_length"] <= 2048,
        "selective source identity/budget mismatch",
    )
    _require(
        spans == merge_ranges(spans)
        and evidence == merge_ranges(evidence)
        and not any(max(a, c) < min(b, d) for a, b in spans for c, d in evidence),
        "donor/evidence overlap or order changed",
    )
    _require(
        donor == ids[:h] + [t for a, b in spans for t in ids[a:b]] + ids[end:]
        and s["donor_dropped_original_spans"] == complement(h, end, spans)
        and s["dropped_by_both_models"] == complement(h, end, merge_ranges([*spans, *evidence])),
        "incomplete exact dropped/selected ledger",
    )
    slots = s["policy"]["slots"]
    _require(type(slots) is int and slots in (4, 32), "unsupported frozen virtual-slot count")
    _require(
        job["boundary"]["mapped_context_tokens"] == slots and job["prefix_length"] == h + slots,
        "virtual prefix partition differs",
    )
    context_end = len(donor) - (len(ids) - end)
    expected_positions, offset = [], h
    for a, b in spans:
        expected_positions.append(dict(original=[a, b], donor=[offset, offset + b - a]))
        offset += b - a
    _require(
        s["source_position_ledger"] == expected_positions
        and s["donor_context"] == [h, context_end]
        and s["donor_question"] == [context_end, len(donor)],
        "selective source positions changed",
    )
    _require(
        len(m["bins"]) == slots
        and m["bins"][0][0] == h
        and m["bins"][-1][1] == context_end
        and all(a < b for a, b in m["bins"])
        and all(a[1] == b[0] for a, b in zip(m["bins"][:-1], m["bins"][1:], strict=True)),
        "source bins include question or omit context",
    )
    _require(
        job["boundary"]["input_ids"][job["prefix_length"] :] == job["replay"]["compressed_input_ids"][h:]
        and job["boundary"]["input_ids"][-(len(ids) - end) :] == ids[end:],
        "receiver/control/question mismatch",
    )
    appendix, ledger = [], []
    for i, (a, b) in enumerate(evidence):
        if i:
            appendix += s["evidence_separator_ids"]
        begin = len(appendix)
        appendix += ids[a:b]
        ledger.append(
            dict(
                original=[a, b],
                receiver=[h + slots + begin, h + slots + len(appendix)],
                control=[h + begin, h + len(appendix)],
            )
        )
    _require(
        s["evidence_position_ledger"] == ledger
        and job["replay"]["compressed_input_ids"] == ids[:h] + appendix + ids[end:]
        and job["boundary"]["input_ids"] == ids[:h] + [donor[b - 1] for a, b in m["bins"]] + appendix + ids[end:],
        "selective verbatim evidence reconstruction changed",
    )


def prepare(native, tokenizer):
    pilot.check_plan(native)
    seen, selected, references = set(), [], []
    for job in native["items"]:
        task = job["boundary"]["eval_id"]
        if task in seen:
            continue
        seen.add(task)
        if job["boundary"]["mapped_context_tokens"] >= 1024:
            selected.append(selective_job(job, tokenizer))
        else:
            references.append(
                dict(
                    uid=job["uid"],
                    source="wide-salience-dev8",
                    scope="historical short reference; no new donor or receiver request",
                )
            )
    _require(len(selected) == 4 and len(references) == 4, "require declared four long/four short dev8 split")
    return pilot.freeze_plan(
        dict(
            kind="quality",
            quality=native["quality"],
            items=selected,
            source_plan_sha256=native["plan_sha256"],
            selective_policy=POLICY,
            historical_short_references=references,
            scope="four long development cases only; no sealed data or latency claim",
        )
    )


def capture(args, plan, root):
    for job in plan["items"]:
        validate_job(job)
        _require(
            not (root / "mini" / (job["memory"]["source_artifact"] + ".intent.json")).exists(),
            "selective donor previously attempted; no automatic retry",
        )
    _require(
        len({j["memory"]["source_artifact"] for j in plan["items"]}) == len(plan["items"]),
        "selective case inputs must be distinct",
    )
    args.role = "mini"
    llm, info = pilot.open_engine(args, root / "mini", plan)
    records = {}
    for job in plan["items"]:
        validate_job(job)
        ids, artifact = job["selective"]["donor_input_ids"], job["memory"]["source_artifact"]
        intent = root / "mini" / (artifact + ".intent.json")
        _require(not intent.exists(), "selective donor previously attempted; no automatic retry")
        atomic_write(
            intent, dict(uid=job["uid"], input_ids=ids, input_ids_sha256=digest(ids), plan_sha256=plan["plan_sha256"])
        )
        started = time.perf_counter()
        result = pilot.native_generate(
            llm, ids, {}, capture=True, transfer=dict(inkling_action="capture", inkling_artifact=artifact)
        )
        wait_capture_receipts(root / "mini", artifact, args.tp)
        ranks = verify_ranks(root / "mini", artifact, info["identity"], len(ids), digest(ids), args.tp)
        replies = llm.collective_rpc("inkling_embeddings", args=(ids, 1, str(root / "mini"), artifact))
        _require(len(replies) == args.tp, "embedding rank count mismatch")
        records[job["uid"]] = dict(
            artifact=artifact,
            input_ids=ids,
            input_ids_sha256=digest(ids),
            input_tokens=len(ids),
            rank_receipts=ranks,
            request_id=result.request_id,
            capture_and_disk_wall_seconds=time.perf_counter() - started,
            discarded_sampler_tokens=list(result.outputs[0].token_ids),
        )
        atomic_write(
            root / "mini/capture.json",
            dict(plan_sha256=plan["plan_sha256"], records=records, complete=len(records) == len(plan["items"])),
        )


@torch.inference_mode()
def map_memory(args, plan, root, *, policy=POLICY, reuse_completed=False):
    capture_index = json.loads((root / "mini/capture.json").read_text())
    _require(
        capture_index["complete"] and capture_index["plan_sha256"] == plan["plan_sha256"],
        "incomplete selective captures",
    )
    mini = json.loads((root / "mini/engine.json").read_text())
    small = json.loads((root / "small/engine.json").read_text())
    target = [{**s, "streams": [tuple(x) for x in s["streams"]]} for s in small["signature"]]
    raw = json.loads((args.checkpoint / "index.json").read_text())
    provenance = raw["run"]["provenance"]
    index = _check_index(args.checkpoint, provenance)
    adapter_id = digest([policy, file_digest(args.checkpoint / "index.json")])
    learned = None
    if getattr(args, "replay_aware_pool", None):
        from kvt_vllm.inkling_distilled_pool import DistilledPool, pool_rows

        learned = DistilledPool(
            args.replay_aware_pool,
            args.checkpoint / "index.json",
            [i for i, spec in enumerate(target) if spec["window"] is None],
            expected_format="inkling-replay-aware-pooling-v1",
        )
        adapter_id = digest([adapter_id, learned.digest])
    report = dict(plan_sha256=plan["plan_sha256"], mapper_digest=adapter_id, items={})
    if reuse_completed and (root / "mapping.json").exists():
        report = json.loads((root / "mapping.json").read_text())
        _require(
            report["plan_sha256"] == plan["plan_sha256"]
            and report["mapper_digest"] == adapter_id
            and set(report["items"]) <= {job["uid"] for job in plan["items"]},
            "resume mapping lineage changed",
        )
    for job in plan["items"]:
        validate_job(job)
        if reuse_completed:
            artifact = "mapped-" + digest([adapter_id, job["memory"], small["identity"]])
            if job["uid"] in report["items"]:
                entry = report["items"][job["uid"]]
                _require(
                    entry["artifact"] == artifact
                    and entry["translation"]["mapper_sha256"] == adapter_id
                    and entry["translation"]["memory"] == job["memory"]
                    and entry["translation"]["source_input_ids_sha256"] == digest(job["selective"]["donor_input_ids"]),
                    "completed map differs from frozen source",
                )
                ranks = verify_ranks(
                    root / "small",
                    artifact,
                    small["identity"],
                    job["prefix_length"],
                    digest(job["boundary"]["input_ids"][: job["prefix_length"]]),
                    small["identity"]["world"],
                )
                _require(ranks == entry["rank_receipts"], "completed map receipts changed")
                continue
            partial = list((root / "small").glob(artifact + ".rank*"))
            if partial:
                archive = root / "incomplete-map-recovery" / artifact
                archive.mkdir(parents=True, exist_ok=False)
                for path in partial:
                    path.rename(archive / path.name)
        started = time.perf_counter()
        m = job["memory"]
        ids = job["selective"]["donor_input_ids"]
        source = mapping.read_envelopes(root / "mini", m["source_artifact"], mini["identity"], ids)
        _, sig, source = mapping._checked(source, ids)
        mapping._provenance(
            provenance, mini["identity"], small["identity"], mapping._layout(sig), mapping._layout(target)
        )
        emb = torch.load(
            root / "mini" / (m["source_artifact"] + ".embeddings.pt"), weights_only=True, map_location="cpu", mmap=True
        )
        _require(
            emb["info"]["token_hash"] == digest(ids)
            and emb["info"]["stride"] == 1
            and len(emb["embeddings"]) == len(ids)
            and mapping._tensor_digest(emb["embeddings"]) == emb["info"]["sha256"],
            "selective embedding mismatch",
        )
        e = pool(emb["embeddings"].flatten(1), m["bins"])
        predictions = {}
        for key, ref in index["maps"].items():
            visit, state = key.split(".")
            visit = int(visit)
            if target[visit]["window"] is not None or state not in {"cached_k", "cached_v"}:
                continue
            value = _load_map(args.checkpoint, index, key, ref)
            neighbors = value["metadata"]["map"]["source_visits"]
            _require(
                neighbors == source_visits(mapping._layout(sig), mapping._layout(target), visit),
                "wrong selective source visits",
            )
            if learned:
                scores = learned.scores(source, neighbors[0], visit)
                embedding = pool_rows(emb["embeddings"].flatten(1), m["bins"], scores)
            else:
                embedding = e
            rows = []
            for v in neighbors:
                _require(
                    sig[v]["window"] is None and all(s["snapshot"]["states"][v]["kv_start"] == 0 for s in source),
                    "selective source global history absent",
                )
                native_rows = torch.cat([s["snapshot"]["states"][v]["groups"][state].flatten(1) for s in source], dim=1)
                rows.append(pool_rows(native_rows, m["bins"], scores) if learned else pool(native_rows, m["bins"]))
            pred = torch.cat([*rows, embedding], dim=1) @ value["W"]
            if learned:
                pred = learned.calibrate(pred, state, visit)
            pred = pred.bfloat16()
            _require(bool(pred.isfinite().all()), "nonfinite selective projection")
            predictions[key] = pred
        prefix = job["boundary"]["input_ids"][: job["prefix_length"]]
        h = job["boundary"]["native_head_tokens"]
        heads = mapping.read_envelopes(root / "small", job["head_artifact"], small["identity"], prefix[:h])
        _, headsig, heads = mapping._checked(heads, prefix[:h], expected_identity=small["identity"])
        _require(headsig == target, "selective native opening geometry mismatch")
        artifact = "mapped-" + digest([adapter_id, m, small["identity"]])
        states = snapshots(predictions, heads, target, len(prefix), h, small["identity"]["world"], artifact)
        receipt = dict(
            format="inkling-selective-global-memory-v1",
            mapper_sha256=adapter_id,
            source_identity=mini["identity"],
            target_identity=small["identity"],
            memory=m,
            selective=job["selective"],
            source_input_ids_sha256=digest(ids),
            target_input_ids_sha256=digest(prefix),
            source_rank_sha256=[s["rank_receipt"]["sha256"] for s in source],
            source_context_forward_tokens=len(ids),
            source_total_forward_tokens=len(ids),
            source_selected_context_tokens=job["selective"]["donor_context"][1] - job["selective"]["donor_context"][0],
            source_question_tokens=job["selective"]["donor_question"][1] - job["selective"]["donor_question"][0],
            source_full_original_context_forwarded=False,
            source_future_lookahead=False,
            active_projections=len(predictions),
            local_conv_initialization="zero_then_native_suffix_repair",
            native_head_capture_reused=True,
        )
        if "skim" in capture_index["records"][job["uid"]]:
            from kvt_vllm.inkling_skim_donor import source_cost_receipt

            receipt.update(source_cost_receipt(job, capture_index["records"][job["uid"]], policy))
        if learned:
            receipt["replay_aware_pool_sha256"] = learned.digest
        envelopes = []
        for state in states:
            state["translation"] = receipt
            envelopes.append(dict(snapshot=state, identity=small["identity"], prefix_sha256=digest(prefix)))
        saved = mapping.save_translated(root / "small", artifact, envelopes)
        report["items"][job["uid"]] = dict(
            artifact=artifact,
            translation=receipt,
            **saved,
            donor_capture=capture_index["records"][job["uid"]],
            map_stage_wall_seconds=time.perf_counter() - started,
        )
        atomic_write(root / "mapping.json", report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["prepare", "capture", "map"])
    for key in ["plan", "directory", "tokenizer", "opening", "checkpoint", "engine-config"]:
        p.add_argument("--" + key, type=Path)
    p.add_argument("--model")
    p.add_argument("--revision")
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--batch-tokens", type=int, default=1024)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    p.add_argument("--max-model-len", type=int)
    p.add_argument("--replay-aware-pool", type=Path)
    a = p.parse_args()
    native = json.loads(a.plan.read_text())
    if a.command == "prepare":
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(a.tokenizer))
        tokenizer.no_padding()
        tokenizer.no_truncation()
        plan = prepare(native, tokenizer)
        root = pilot.bind_root(a.directory, plan)
        (root / "small").mkdir(exist_ok=True)
        names = {"engine.json"}
        for j in plan["items"]:
            for r in range(8):
                names.update(j["head_artifact"] + f".rank{r}" + s for s in [".json", ".pt"])
        for name in names:
            shutil.copy2(a.opening / name, root / "small" / name)
    else:
        root = pilot.bind_root(a.directory, native)
        (capture if a.command == "capture" else map_memory)(a, native, root)


if __name__ == "__main__":
    main()
