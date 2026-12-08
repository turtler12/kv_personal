"""One frozen actual-Mini query-likelihood selector; no target answers or labels."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

from kvt_vllm import inkling_pilot as pilot
from kvt_vllm.inkling_evidence_replay import merge_ranges, select_spans
from kvt_vllm.inkling_linked_evidence import POLICY as BASE
from kvt_vllm.inkling_natural_quality_runtime import validate_bundle
from kvt_vllm.inkling_selective_donor import selected_job
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from scripts.inkling_long_quality_inputs import MODEL_PINS

POLICY = dict(
    BASE,
    name="mini-query-likelihood-32x256-top12-v1",
    chunk_tokens=256,
    evidence_budget=3072,
    shortlist=32,
    lexical_shortlist=16,
    uniform_shortlist=16,
    evidence_cells=12,
    score="mean original question-suffix token log probability",
    seed=42,
    rerank_max_tokens=1,
    rerank_batch_size=32,
    donor_total_budget=1024,
)
SCOPE = "natural-six-mini-query-likelihood-v1"


def shortlist(job, tokenizer):
    if any(key in job for key in ("gold", "answers", "references")):
        raise ValueError("selector must not receive evaluator labels")
    ids = job["boundary"]["input_ids"]
    head = job["boundary"]["native_head_tokens"]
    end = job["prefix_length"]
    started = time.perf_counter()
    lexical = select_spans(ids, head, end, tokenizer, budget=3072, chunk=256, tail=0)
    cells = lexical["ranking"]
    n = len(cells)
    if n < 32 or not 0 < len(ids[end:]) <= 1000:
        raise ValueError("frozen natural shortlist geometry invalid")
    ranked = sorted(range(n), key=lambda i: (-cells[i]["score"], cells[i]["range"][0]))
    chosen = ranked[:16]
    provenance = {i: "bm25" for i in chosen}
    uniform = []
    for k in range(16):
        desired = (2 * k + 1) * n // 32
        # Resolve collisions by nearest original cell; ties prefer the earlier span.
        index = min((i for i in range(n) if i not in chosen and i not in uniform), key=lambda i: (abs(i - desired), i))
        uniform.append(index)
        provenance[index] = "uniform"
    chosen += uniform
    candidates = []
    for i in chosen:
        a, b = cells[i]["range"]
        prompt = ids[:head] + ids[a:b] + ids[end:]
        query_start = head + b - a
        if len(prompt) + 1 > 2049:
            raise ValueError("query-likelihood prompt exceeds bounded Mini capacity")
        candidates.append(
            dict(
                range=[a, b],
                kind=provenance[i],
                prompt_ids=prompt,
                prompt_ids_sha256=digest(prompt),
                query_start=query_start,
                query_ids=ids[end:],
            )
        )
    return dict(
        uid=job["uid"],
        original_input_ids_sha256=digest(ids),
        policy=POLICY,
        candidates=candidates,
        lexical_ranking=cells,
        shortlist_cpu_ms=1000 * (time.perf_counter() - started),
    )


def score_output(candidate, output):
    ids = candidate["prompt_ids"]
    start = candidate["query_start"]
    if (
        list(output.prompt_token_ids) != ids
        or not output.finished
        or len(output.outputs) != 1
        or len(output.outputs[0].token_ids) != 1
    ):
        raise ValueError("actual Mini rerank prompt/output proof differs")
    logprobs = output.prompt_logprobs
    if len(logprobs) != len(ids):
        raise ValueError("missing prompt logprob rows")
    values = []
    for pos in range(start, len(ids)):
        row = logprobs[pos]
        if row is None or ids[pos] not in row:
            raise ValueError("actual question token probability absent")
        value = float(row[ids[pos]].logprob)
        if not math.isfinite(value) or value > 1e-5:
            raise ValueError("invalid actual question log probability")
        values.append(value)
    if ids[start:] != candidate["query_ids"] or not values:
        raise ValueError("question suffix changed")
    return dict(
        range=candidate["range"],
        kind=candidate["kind"],
        actual_prompt_ids=ids,
        actual_prompt_ids_sha256=digest(ids),
        query_start=start,
        query_ids=candidate["query_ids"],
        query_token_logprobs=values,
        mean_query_logprob=sum(values) / len(values),
        request_id=str(output.request_id),
        discarded_next_token_ids=list(output.outputs[0].token_ids),
        discarded_next_token_used_for_selection=False,
    )


def selection(job, tokenizer, prepared, receipt):
    if (
        prepared["uid"] != job["uid"]
        or receipt["uid"] != job["uid"]
        or prepared["policy"] != POLICY
        or receipt["policy"] != POLICY
    ):
        raise ValueError("foreign reranker policy or original UID")
    if prepared["original_input_ids_sha256"] != job["boundary"]["input_ids_sha256"] or receipt[
        "prepared_sha256"
    ] != digest(prepared):
        raise ValueError("reranker did not consume frozen shortlist")
    if receipt["identity"]["model_revision"] != MODEL_PINS["mini"] or receipt["identity"]["world"] != 1:
        raise ValueError("reranker is not the pinned native Mini TP1")
    rows = receipt["rows"]
    if len(rows) != 32 or len({tuple(r["range"]) for r in rows}) != 32 or len({r["request_id"] for r in rows}) != 32:
        raise ValueError("incomplete actual reranker batch")
    for candidate, row in zip(prepared["candidates"], rows, strict=True):
        if (
            row["actual_prompt_ids"] != candidate["prompt_ids"]
            or row["query_ids"] != candidate["query_ids"]
            or row["range"] != candidate["range"]
        ):
            raise ValueError("reranking prompt changed")
        values = row["query_token_logprobs"]
        if (
            len(values) != len(candidate["query_ids"])
            or not all(math.isfinite(v) and v <= 1e-5 for v in values)
            or row["mean_query_logprob"] != sum(values) / len(values)
        ):
            raise ValueError("reranking score lacks actual question probability proof")
    chosen = sorted(rows, key=lambda r: (-r["mean_query_logprob"], r["range"][0]))[:12]
    spans = merge_ranges(r["range"] for r in chosen)
    if sum(b - a for a, b in spans) > 3072:
        raise ValueError("native evidence budget exceeded")
    actual = selected_job(job, tokenizer, dict(ranges=spans, ranking=prepared["lexical_ranking"]), policy=POLICY)
    actual["query_likelihood"] = dict(
        receipt_sha256=digest(receipt),
        prepared_sha256=digest(prepared),
        selected_ranges=[r["range"] for r in chosen],
        source_rerank_forward_tokens=sum(len(r["actual_prompt_ids"]) for r in rows),
        source_bounded_forward_tokens=len(actual["selective"]["donor_input_ids"]),
        rerank_wall_ms=receipt["rerank_wall_ms"],
        shortlist_cpu_ms=prepared["shortlist_cpu_ms"],
        scope="offline selector work charged separately; not serving TTFT",
    )
    return actual


def rank(args):
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    bundle = json.loads(args.inputs.read_text())
    prepared = json.loads(args.shortlists.read_text())
    jobs = []
    for w in (65536, 131072, 262144):
        jobs.extend(validate_bundle(bundle, w)[0])
    if set(prepared) != {j["uid"] for j in jobs}:
        raise ValueError("rerank population differs")
    raw = [
        dict(id=j["uid"] + ":" + str(i), input_ids=c["prompt_ids"])
        for j in jobs
        for i, c in enumerate(prepared[j["uid"]]["candidates"])
    ]
    plan = pilot.prepare_raw(raw, kind="latency")
    engine = SimpleNamespace(
        model=args.model,
        revision=MODEL_PINS["mini"],
        tp=1,
        batch_tokens=1024,
        max_model_len=2049,
        quality_batch=32,
        gpu_memory_utilization=0.8,
        engine_config=None,
        role="mini",
    )
    args.output.mkdir(parents=True, exist_ok=False)
    llm, info = pilot.open_engine(engine, args.output / "engine", plan)
    all_rows = []
    for job in jobs:
        p = prepared[job["uid"]]
        key = digest(job["uid"])
        with (args.output / (key + ".intent.json")).open("x") as f:
            json.dump(dict(uid=job["uid"], prepared_sha256=digest(p), requests=32), f)
        params = [
            SamplingParams(
                temperature=0,
                seed=42,
                max_tokens=1,
                prompt_logprobs=0,
                prompt_logprob_start=c["query_start"] - 1,
                detokenize=False,
                skip_reading_prefix_cache=True,
            )
            for c in p["candidates"]
        ]
        started = time.perf_counter()
        outputs = llm.generate(
            [TokensPrompt(prompt_token_ids=c["prompt_ids"]) for c in p["candidates"]], params, use_tqdm=False
        )
        elapsed = 1000 * (time.perf_counter() - started)
        if len(outputs) != 32:
            raise ValueError("actual Mini batch incomplete")
        atomic_write(
            args.output / (key + ".raw.json"),
            dict(
                uid=job["uid"],
                outputs=[
                    dict(
                        request_id=str(o.request_id),
                        actual_prompt_ids=list(o.prompt_token_ids),
                        finished=o.finished,
                        next_token_ids=[list(x.token_ids) for x in o.outputs],
                        prompt_logprobs=[
                            None if row is None else {str(t): float(v.logprob) for t, v in row.items()}
                            for row in o.prompt_logprobs
                        ],
                    )
                    for o in outputs
                ],
                rerank_wall_ms=elapsed,
            ),
        )
        rows = [score_output(c, o) for c, o in zip(p["candidates"], outputs, strict=True)]
        receipt = dict(
            uid=job["uid"],
            policy=POLICY,
            prepared_sha256=digest(p),
            rows=rows,
            identity=info["identity"],
            rerank_wall_ms=elapsed,
            actual_batch_size=32,
            actual_mini_forward_tokens=sum(len(r["actual_prompt_ids"]) for r in rows),
            generated_tokens_discarded=32,
            no_answer_or_gold_used=True,
            source_sha256=file_digest(Path(__file__)),
        )
        atomic_write(args.output / (key + ".json"), receipt)
        all_rows.append(dict(uid=job["uid"], file=key + ".json", sha256=file_digest(args.output / (key + ".json"))))
    atomic_write(
        args.output / "complete.json",
        dict(complete=True, n=6, actual_rerank_requests=192, rows=all_rows, model_revision=MODEL_PINS["mini"]),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--shortlists", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    rank(p.parse_args())
