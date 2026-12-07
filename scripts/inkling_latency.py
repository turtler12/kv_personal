"""Measured, paired Inkling TTFT pilot; standard library only.

Input JSONL: {"id": "p1", "input_ids": [1, 2, 3], "tokenizer": "repo@revision"}.
Use real shared tokenizer IDs, including the desired chat template. No synthetic
token counts or padding estimates. Default budget is 64 quality requests plus
30 timing requests per arm, with at most six optional extra timing repeats.
Warmups also count against the 100-request per-arm cap. Defaults: one repetition,
zero warmup inference requests; check that model weights are already resident
before measuring (each successful response must also attest residency). Lengths
run in ascending order, with prompt and arm order randomized within each length.
The default --window daytime runs lengths through 262,144 tokens. Use
--window overnight for longer lengths, with the same full manifest, seed and
budget arguments in both runs and separate output directories. Use --window all
for the entire sweep. The full schedule is budgeted before selection, so repeats
and warmups are partitioned across the two windows.
Other arms and larger lengths remain scheduled after an individual arm fails. The
3,600-second socket timeout accommodates the million-token sweep and is not a
predicted latency or an end-to-end request deadline.

Config JSON: {"tokenizer": "repo@revision", "arms": {
  "mini_native": {"url": "http://.../v1/completions", "model": "mini", "revision": "commit1"},
  "small_native": {"url": "http://.../v1/completions", "model": "small", "revision": "commit2"},
  "mini_to_small": {"url": "http://.../transfer/stream", "model": "small",
                    "mapped": true, "capabilities_url": "http://.../capabilities",
                    "mapper_digest": "sha256:...", "source_revision": "commit1",
                    "revision": "commit2", "body": {"use_transfer": true}}}}

All arms must accept token-ID prompts, stream SSE and return usage.prompt_tokens.
Configure native prefix-cache disabling on the server and mapped document-cache
bypass in body. Every response must provide a top-level kvt_metrics object with
cache_hit_tokens=0 and weights_resident=true. The mapped arm must additionally
return transfer metadata matching the configured mapper and model revisions, with
mapped_context_tokens equal to the declared exact translated span, matching native
head/suffix counts, and target_native_context_tokens=0 (no recomputation of that
translated span). Hold the last real token back for a native receiver forward pass;
KV state alone does not supply next-token logits. The mapped request sends separate
head_input_ids, context_input_ids and suffix_input_ids, never a full native prompt.
Its capability endpoint
must confirm protocol=inkling-kv-transfer-v1, kv_injection=true, input_ids=true and
stream=true. This is an explicit
instrumentation contract, NOT an existing Inkling/vLLM feature. Ordinary chat
servers cannot establish a measured translated-cache result through this runner.

Optional kvt_metrics timings (milliseconds) are copied as reported, never inferred:
prefill_ms, source_prefill_ms, mapping_ms, transfer_ms, target_repair_ms.
prefill_ms must mean complete server prefill (for mapped: source + mapping + data
movement + repair, on its actual critical path), excluding queue/network/decode.
The measured client TTFT includes all of these plus queue/network/first decode.
SSE text/reasoning arrival is a client-observed token proxy: transport may batch
tokens. Server-level first-token instrumentation is necessary for finer precision.
API keys are read from each arm's optional api_key_env; never stored in outputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import statistics
import time
import urllib.error
import urllib.request
from pathlib import Path

ARMS = ("mini_native", "small_native", "mini_to_small")
PHASES = ("prefill_ms", "source_prefill_ms", "mapping_ms", "transfer_ms", "target_repair_ms")
DAYTIME_MAX_TOKENS = 262144


def validate(config: dict, items: list[dict], repetitions: int, warmups: int,
             quality_items: int = 0, extra_repeats: int = 0) -> None:
    if repetitions < 1 or not 1 <= len(items) * repetitions <= 100:
        raise ValueError("Require 1..100 measured prompt/repetition pairs total")
    if not 0 <= warmups <= 10:
        raise ValueError("Require 0..10 warmups per arm and length")
    if not 0 <= quality_items <= 100 or not 0 <= extra_repeats <= 6:
        raise ValueError("Require 0..100 quality requests and 0..6 extra repeats")
    distinct_lengths = len({len(i.get('input_ids', [])) for i in items})
    if quality_items + len(items) * repetitions + warmups * distinct_lengths + extra_repeats > 100:
        raise ValueError("Per-arm request budget exceeds 100 including quality, repeats and warmups")
    if set(config.get("arms", {})) != set(ARMS):
        raise ValueError(f"Exactly these arms are required: {ARMS}")
    if not config.get("tokenizer"):
        raise ValueError("Config requires shared tokenizer identity and pinned revision")
    seen = set()
    for item in items:
        if not isinstance(item.get("id"), str) or item["id"] in seen:
            raise ValueError("Prompt IDs must be unique strings")
        seen.add(item["id"])
        ids = item.get("input_ids")
        if not isinstance(ids, list) or not ids or any(type(x) is not int or x < 0 for x in ids):
            raise ValueError("Every prompt requires nonempty actual tokenizer input_ids")
        if item.get("tokenizer") != config["tokenizer"]:
            raise ValueError("Every prompt must declare the configured shared tokenizer")
        head, mapped, suffix = boundaries(item)
        if head + mapped + suffix != len(ids):
            raise ValueError("Declared spans must partition the exact input IDs")
    for name, arm in config["arms"].items():
        if not arm.get("url") or not arm.get("model") or not arm.get("revision"):
            raise ValueError(f"{name}: url, model and revision are required")
        if name == "mini_to_small" and arm.get("mapped") is not True:
            raise ValueError("mini_to_small requires explicit mapped=true plus response evidence")
        if name == "mini_to_small" and any(not arm.get(k) for k in
                ("capabilities_url", "mapper_digest", "source_revision", "revision")):
            raise ValueError("Mapped arm requires capabilities_url, mapper_digest, source_revision, revision")
        forbidden = {"prompt", "messages", "model", "stream", "stream_options", "n", "max_tokens", "temperature",
                     "protocol", "mapper_digest", "head_input_ids", "context_input_ids", "suffix_input_ids"}
        if forbidden.intersection(arm.get("body", {})):
            raise ValueError(f"{name}: body cannot override controlled request fields")
    arms = config["arms"]
    if (arms["mini_to_small"]["revision"] != arms["small_native"]["revision"]
            or arms["mini_to_small"]["source_revision"] != arms["mini_native"]["revision"]):
        raise ValueError("Mapped model revisions must match both native baselines")


def boundaries(item: dict) -> tuple[int, int, int]:
    head = item.get("native_head_tokens", 0)
    suffix = item.get("native_suffix_tokens", 1)
    mapped = item.get("mapped_context_tokens", len(item["input_ids"]) - head - suffix)
    if any(type(n) is not int for n in (head, mapped, suffix)) or head < 0 or mapped < 1 or suffix < 1:
        raise ValueError("Require exact nonnegative head, positive mapped span and positive native suffix")
    return head, mapped, suffix


def preflight(arm: dict, timeout: float, opener=urllib.request.urlopen) -> dict:
    headers = {}
    if arm.get("api_key_env"):
        headers["Authorization"] = "Bearer " + os.environ[arm["api_key_env"]]
    request = urllib.request.Request(arm["capabilities_url"], headers=headers)
    with opener(request, timeout=timeout) as response:
        capabilities = json.load(response)
    if (capabilities.get("protocol") != "inkling-kv-transfer-v1"
            or any(capabilities.get(key) is not True for key in ("kv_injection", "input_ids", "stream"))):
        raise ValueError("Mapped endpoint must prove KV injection and token-ID streaming capabilities")
    return capabilities


def sse_events(response):
    """Yield JSON SSE events; role/usage frames are intentionally retained."""
    data = []
    for raw in response:
        line = raw.decode("utf-8").rstrip("\r\n")
        if not line:
            if data:
                value = "\n".join(data)
                data = []
                if value == "[DONE]":
                    return
                yield json.loads(value)
        elif line.startswith("data:"):
            data.append(line[5:].lstrip())
    if data and "\n".join(data) != "[DONE]":
        yield json.loads("\n".join(data))


def sample(arm_name: str, arm: dict, item: dict, timeout: float, opener=urllib.request.urlopen,
           clock=time.perf_counter, *, require_prefill: bool = False) -> dict:
    """One serial batch=1 request. Validation failures preserve observed timings."""
    result = {"arm": arm_name, "item_id": item["id"], "context_tokens": len(item["input_ids"]),
              "prompt_sha256": hashlib.sha256(json.dumps(item["input_ids"]).encode()).hexdigest(),
              "ttft_ms": None, "request_ms": None, "status": "error", "error": None, "failure_kind": None,
              "text": "", "reasoning": "", "usage": {}, "server_metrics": {}, "transfer": {},
              **dict.fromkeys(PHASES)}
    body = {**arm.get("body", {}), "model": arm["model"], "prompt": item["input_ids"],
            "stream": True, "stream_options": {"include_usage": True},
            "max_tokens": 1, "temperature": 0, "n": 1}
    if arm_name == "mini_to_small":
        head, mapped, suffix = boundaries(item)
        body.pop("prompt")
        body.update(head_input_ids=item["input_ids"][:head],
                    context_input_ids=item["input_ids"][head:head + mapped],
                    suffix_input_ids=item["input_ids"][head + mapped:])
        body.update(protocol="inkling-kv-transfer-v1", mapper_digest=arm["mapper_digest"])
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    start = clock()
    finished = False
    try:
        if arm.get("api_key_env"):
            headers["Authorization"] = "Bearer " + os.environ[arm["api_key_env"]]
        request = urllib.request.Request(arm["url"], data=json.dumps(body).encode(), headers=headers)
        with opener(request, timeout=timeout) as response:
            for event in sse_events(response):
                if event.get("error"):
                    if is_oom(event['error']):
                        raise MemoryError('Server reported out of memory')
                    raise ValueError("Server returned an error event")
                if event.get("usage"):
                    result["usage"].update(event["usage"])
                if event.get("kvt_metrics"):
                    result["server_metrics"].update(event["kvt_metrics"])
                if event.get("transfer"):
                    result["transfer"].update(event["transfer"])
                for choice in event.get("choices", []):
                    delta = choice.get("delta") or {}
                    content = choice.get("text") or delta.get("content") or ""
                    reasoning = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    if content or reasoning:
                        if result["ttft_ms"] is None:
                            result["ttft_ms"] = (clock() - start) * 1000
                        result["text"] += content
                        result["reasoning"] += reasoning
                    finished = finished or choice.get("finish_reason") is not None
        result["request_ms"] = (clock() - start) * 1000
        metrics = result["server_metrics"]
        for field in PHASES:
            value = metrics.get(field)
            if value is not None:
                if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                    raise ValueError(f"Invalid server timing: {field}")
                result[field] = value
        if require_prefill and result["prefill_ms"] is None:
            raise ValueError("Server did not return measured prefill_ms")
        if result["ttft_ms"] is None or not finished:
            raise ValueError("Missing emitted content/reasoning or finish event")
        if result["usage"].get("prompt_tokens") != len(item["input_ids"]):
            raise ValueError("Server prompt-token count does not match exact input IDs")
        if metrics.get("cache_hit_tokens") != 0 or type(metrics.get("cache_hit_tokens")) is not int:
            raise ValueError("Missing cold-document-cache evidence: cache_hit_tokens must be 0")
        if metrics.get("weights_resident") is not True:
            raise ValueError("Missing warm-resident-weight evidence")
        if arm_name == "mini_to_small":
            transfer = result["transfer"]
            translated = transfer.get("mapped_context_tokens")
            if (type(translated) is not int
                    or translated != mapped
                    or type(transfer.get("native_head_tokens")) is not int
                    or transfer["native_head_tokens"] != head
                    or type(transfer.get("native_suffix_tokens")) is not int
                    or transfer["native_suffix_tokens"] != suffix
                    or type(transfer.get("target_native_context_tokens")) is not int
                    or transfer["target_native_context_tokens"] != 0
                    or transfer.get("mapper_digest") != arm["mapper_digest"]
                    or transfer.get("source_revision") != arm["source_revision"]
                    or transfer.get("target_revision") != arm["revision"]):
                raise ValueError("Missing valid mapped-cache evidence or matching mapper/model revisions")
        elif metrics.get("translated") is True or result["transfer"].get("mapped_context_tokens", 0) > 0:
            raise ValueError("Native arm unexpectedly used translated cache")
        result["status"] = "ok"
    except Exception as exc:
        result["request_ms"] = (clock() - start) * 1000
        # Do not copy server error bodies/URLs, which may contain credentials.
        result["error"] = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
        result['failure_kind'] = 'oom' if isinstance(exc, MemoryError) else type(exc).__name__
        if isinstance(exc, urllib.error.HTTPError):
            result['http_status'] = exc.code
            try:
                if is_oom(exc.read(65536).decode('utf-8', errors='replace')):
                    result['failure_kind'] = 'oom'
            except Exception:
                pass
    return result


def is_oom(error) -> bool:
    message = json.dumps(error).lower()
    return any(marker in message for marker in ('out of memory', 'outofmemory', 'out_of_memory', '"oom"'))


def summarize(records: list[dict], planned: list[dict] | None = None) -> dict:
    measured = [r for r in records if not r["warmup"]]
    slots = [r for r in (planned if planned is not None else measured) if not r['warmup']]
    output = {"timing_basis": "client first nonempty content/reasoning SSE arrival",
              "max_new_tokens": 1, "lengths": []}
    for length in sorted({r["context_tokens"] for r in slots + measured}):
        rows = [r for r in measured if r["context_tokens"] == length]
        expected = [r for r in slots if r['context_tokens'] == length]
        groups = {(r['item_id'], r['repetition']): {} for r in expected}
        for row in rows:
            groups.setdefault((row["item_id"], row["repetition"]), {})[row["arm"]] = row
        paired = [g for g in groups.values() if set(g) == set(ARMS)
                  and all(r["status"] == "ok" for r in g.values())]
        target_paired = [g for g in groups.values() if all(g.get(a, {}).get('status') == 'ok'
                         for a in ('small_native', 'mini_to_small'))]
        entry = {"context_tokens": length, "planned_pairs": len(groups),
                 "attempted_pairs": sum(bool(g) for g in groups.values()), "complete_pairs": len(paired),
                 "small_mapped_complete_pairs": len(target_paired),
                 "distinct_prompts": len({r["item_id"] for r in expected + rows}), "arms": {}}
        for arm in ARMS:
            arm_rows = [r for r in rows if r['arm'] == arm]
            successful = [r for r in arm_rows if r['status'] == 'ok']
            failures = [r for r in arm_rows if r['status'] != 'ok']
            entry["arms"][arm] = {"attempted": len(arm_rows), "successful": len(successful),
                                  "missing": len(groups) - len(arm_rows), "errors": len(failures),
                                  "oom": sum(r.get('failure_kind') == 'oom' for r in failures),
                                  "status_counts": {s: sum(r['status'] == s for r in arm_rows)
                                                    for s in sorted({r['status'] for r in arm_rows})}}
            for metric in ("ttft_ms", *PHASES):
                values = [r[metric] for r in successful if r[metric] is not None]
                entry["arms"][arm][metric + "_median"] = statistics.median(values) if values else None
                entry["arms"][arm][metric + "_n"] = len(values)
                full = [g[arm][metric] for g in paired if g[arm][metric] is not None]
                entry['arms'][arm][metric + '_three_way_paired_median'] = statistics.median(full) if full else None
        for metric in ("ttft_ms", "prefill_ms"):
            timings = [(g["small_native"][metric], g["mini_to_small"][metric]) for g in target_paired
                       if g["small_native"][metric] is not None and g["mini_to_small"][metric] is not None]
            ratios = [native / mapped for native, mapped in timings if mapped > 0]
            savings = [native - mapped for native, mapped in timings]
            entry[metric + "_paired_speedup_median"] = statistics.median(ratios) if ratios else None
            entry[metric + "_paired_speedup_n"] = len(ratios)
            entry[metric + "_paired_savings_median"] = statistics.median(savings) if savings else None
            entry[metric + "_paired_savings_n"] = len(savings)
        output["lengths"].append(entry)
    return output


def schedule(items: list[dict], repetitions: int, warmups: int, extra_repeats: int, seed: int):
    rng = random.Random(seed)
    warm_items = {len(i['input_ids']): i for i in items}
    warm_jobs = [(i, rep, True) for i in warm_items.values() for rep in range(warmups)]
    measured_jobs = [(i, rep, False) for i in items for rep in range(repetitions)]
    repeat_items = list(items)
    rng.shuffle(repeat_items)
    measured_jobs.extend((repeat_items[n % len(items)], repetitions + n // len(items), False)
                         for n in range(extra_repeats))
    rng.shuffle(warm_jobs)
    rng.shuffle(measured_jobs)
    return sorted(warm_jobs + measured_jobs, key=lambda job: (len(job[0]['input_ids']), not job[2]))


def select_window(jobs: list, window: str) -> list:
    if window == "all":
        return jobs
    return [job for job in jobs
            if (len(job[0]['input_ids']) <= DAYTIME_MAX_TOKENS) == (window == "daytime")]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--window", choices=("all", "daytime", "overnight"), default="daytime",
                        help="default daytime <=262144 tokens; overnight for longer lengths; all for the full sweep")
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--warmups", type=int, default=0)
    parser.add_argument("--quality-items", type=int, default=64,
                        help="quality requests reserved per arm in the shared <=100 budget")
    parser.add_argument("--extra-repeats", type=int, default=0,
                        help="0..6 additional paired timing requests, included in the shared budget")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timeout", type=float, default=3600)
    parser.add_argument("--require-prefill", action="store_true",
                        help="require native and mapped engine prefill measurements on every trial")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    items = [json.loads(line) for line in args.items.read_text().splitlines() if line.strip()]
    validate(config, items, args.repetitions, args.warmups, args.quality_items, args.extra_repeats)
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("timeout must be finite and positive")
    full_jobs = schedule(items, args.repetitions, args.warmups, args.extra_repeats, args.seed)
    jobs = select_window(full_jobs, args.window)
    if not jobs:
        parser.error(f"No prompts selected for --window {args.window}; use the full timing manifest")
    selected_ids = {i['id'] for i, _, _ in jobs}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = args.output_dir / "latency.jsonl"
    if raw_path.exists():
        parser.error(f"Refusing to overwrite {raw_path}; use a fresh output directory")
    capabilities = preflight(config["arms"]["mini_to_small"], args.timeout)
    planned = [{'item_id': i['id'], 'context_tokens': len(i['input_ids']), 'repetition': rep, 'warmup': warmup}
               for i, rep, warmup in jobs]
    # Persist inputs and reproducibility data before any inference. Strip secret-bearing URLs/config.
    (args.output_dir / "prompts.jsonl").write_text("".join(json.dumps(i) + "\n" for i in items))
    (args.output_dir / "run.json").write_text(json.dumps({"tokenizer": config["tokenizer"],
        "models": {a: {"model": config["arms"][a]["model"], "revision": config["arms"][a]["revision"]}
                   for a in ARMS}, "seed": args.seed,
        "repetitions": args.repetitions, "warmups_per_length_per_arm": args.warmups,
        "quality_requests_reserved_per_arm": args.quality_items, "extra_repeats": args.extra_repeats,
        "planned_requests_per_arm": args.quality_items + len(full_jobs),
        "selected_timing_requests_per_arm": len(jobs), "window": args.window,
        "daytime_max_tokens": DAYTIME_MAX_TOKENS, "planned_trials": planned,
        "length_order": "ascending; prompt and arm order randomized within length",
        "socket_timeout_seconds": args.timeout,
        "batch_size": 1, "max_new_tokens": 1, "require_prefill": args.require_prefill,
        "deployment": config.get("deployment"),
        "mapped_capabilities": capabilities,
        "items_sha256": hashlib.sha256(args.items.read_bytes()).hexdigest(),
        "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest()}, indent=2) + "\n")
    rng = random.Random(args.seed)
    records = []
    try:
        with raw_path.open("x") as handle:
            for item, rep, warmup in full_jobs:
                arms = list(ARMS)
                rng.shuffle(arms)
                if item['id'] not in selected_ids:
                    continue
                for arm in arms:
                    row = sample(arm, config["arms"][arm], item, args.timeout, require_prefill=args.require_prefill)
                    row.update(repetition=rep, warmup=warmup, order=len(records))
                    records.append(row)
                    handle.write(json.dumps(row, allow_nan=False) + "\n")
                    handle.flush()
                    print(f"{arm} tokens={row['context_tokens']} warmup={warmup} status={row['status']}", flush=True)
    finally:
        summary = summarize(records, planned)
        (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return 0 if all(r["status"] == "ok" for r in records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
