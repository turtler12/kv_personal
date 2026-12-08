"""Preliminary native Mini/Small timing on the isolated day-one endpoint.

Exactly 24 daytime or six overnight token-ID requests, one output token each,
no warmup inference or retries. Run on the endpoint host; client TTFT includes
local HTTP upload/queue/prefill/first token. Server prefill is a separate metric,
never added to TTFT. It is available only when isolated Prometheus deltas prove
one completed uncached request with the exact prompt and output token counts.
Raw metric snapshots, SSE frames, original IDs, deployment and hashes are saved.
No matched speedup ratio is computed. Does not start/stop containers or models.

--diagnostic-tp 4 or 8 selects one identical frozen ID at 32K/128K/256K per Mini
layout: six extra requests across both runs. Those later coordinated
deployments use ports 18484/18485 and container names
inkling-day1-mini-tp4/tp8. No extra warmup requests; prior 64 quality proof comes
from the original control file, not this fresh server's metric counter. These
single samples are diagnostics and do not establish co-resident performance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import statistics
import subprocess
import time
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

MODEL = "thinkingmachines/Inkling-2-Mini"
REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
TOKENIZER = MODEL + "@" + REVISION
IMAGE = "sha256:05721c25041d22cfdd62be17e7691569eb2b0b246f06699ff7f04e186a10ae34"
URL = "http://127.0.0.1:18481"
PROFILE = "mini"
CONTAINER = "inkling-day1-mini"
TP = 1
MOUNT = "/models/Mini"
DIAGNOSTIC_TP = None
LENGTHS = (1024, 4096, 8192, 16384, 32768, 65536, 131072, 262144)
OVERNIGHT_LENGTHS = (524288, 1048575)
WINDOW = "daytime"
ACTIVE_LENGTHS = LENGTHS
MAX_MODEL_LEN = 262145


def configure_profile(profile, diagnostic_tp=None, *, window="daytime", tp=None, context_tokens=None):
    global MODEL, REVISION, URL, PROFILE, CONTAINER, TP, MOUNT, DIAGNOSTIC_TP, WINDOW, ACTIVE_LENGTHS, MAX_MODEL_LEN
    require(profile in {"mini", "small"}, "unknown native profile")
    require(window in {"daytime", "overnight"}, "unknown timing window")
    require(diagnostic_tp is None or (profile == "mini" and diagnostic_tp in {4, 8}),
            "diagnostic layout must be Mini TP4 or TP8")
    require((window == "overnight" and diagnostic_tp is None) or (tp is None and context_tokens is None),
            "overnight layout/length overrides cannot change daytime diagnostics")
    require(window != "overnight" or diagnostic_tp is None, "overnight cannot select daytime diagnostic mode")
    require(context_tokens is None or context_tokens in OVERNIGHT_LENGTHS, "unsupported overnight prompt length")
    require(tp is None or tp in ({1, 4, 8} if profile == "mini" else {8}), "unsupported native TP")
    DIAGNOSTIC_TP = diagnostic_tp
    WINDOW = window
    ACTIVE_LENGTHS = ((context_tokens,) if context_tokens else OVERNIGHT_LENGTHS) if window == "overnight" else LENGTHS
    MAX_MODEL_LEN = max(ACTIVE_LENGTHS) + 1
    PROFILE = profile
    MODEL = "thinkingmachines/Inkling-2-" + profile.title()
    REVISION = ("fcd43a4241eb71e9f56f5f4d4bb125438cc613d9" if profile == "mini"
                else "885d78bfca61a7e9a498e33cfa7ad35850533b8c")
    URL = "http://127.0.0.1:" + ("18481" if profile == "mini" else "18482")
    CONTAINER, TP, MOUNT = "inkling-day1-" + profile, 1 if profile == "mini" else 8, "/models/" + profile.title()
    if diagnostic_tp is not None:
        TP, CONTAINER = diagnostic_tp, f"inkling-day1-mini-tp{diagnostic_tp}"
        URL = "http://127.0.0.1:" + ("18484" if diagnostic_tp == 4 else "18485")
        ACTIVE_LENGTHS = (32768, 131072, 262144)
    if window == "overnight":
        TP = tp or 8
        CONTAINER = f"inkling-night-{profile}-tp{TP}-{max(ACTIVE_LENGTHS)}"
        URL = "http://127.0.0.1:" + ("18486" if profile == "mini" else "18487")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def fetch(route):
    with urllib.request.urlopen(URL + route, timeout=30) as response:
        return response.read().decode()


def metrics(text):
    result = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        match = re.fullmatch(r'([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{(.*)\})?\s+(\S+)(?:\s+\S+)?', line)
        require(match is not None, "invalid Prometheus metric line")
        name, raw_labels, value = match.groups()
        labels = tuple(sorted((k, json.loads('"' + v + '"')) for k, v in
                              re.findall(r'(\w+)="((?:[^"\\]|\\.)*)"', raw_labels or "")))
        require((name, labels) not in result, "duplicate metric series")
        result[name, labels] = float(value)
    return result


def series(values, name, **labels):
    return {key: value for key, value in values.items()
            if key[0] == name and all(dict(key[1]).get(k) == v for k, v in labels.items())}


def single(values, name, **labels):
    found = series(values, name, **labels)
    require(len(found) == 1, f"expected exactly one {name} series")
    value = next(iter(found.values()))
    require(math.isfinite(value), f"nonfinite metric {name}")
    return value


def native(values):
    labels = {"model_name": MODEL, "engine": "0"}
    for name in ("vllm:num_requests_running", "vllm:num_requests_waiting"):
        require(single(values, name, **labels) == 0, "endpoint is not idle")
    for state, expected in (("awake", 1), ("weights_offloaded", 0), ("discard_all", 0)):
        require(single(values, "vllm:engine_sleep_state", **labels, sleep_state=state) == expected,
                "weights are not awake/resident")
    cache = series(values, "vllm:cache_config_info", engine="0", enable_prefix_caching="False")
    require(len(cache) == 1 and next(iter(cache.values())) == 1, "prefix caching is not proven disabled")


def metric_evidence(before, after, tokens):
    evidence = {"engine_prefill_ms": None, "server_ttft_ms": None, "verified": False, "error": None,
                "deltas": {}}
    try:
        native(before)
        native(after)
        require(single(before, "process_start_time_seconds") == single(after, "process_start_time_seconds"),
                "server process changed")

        def delta(name, **labels):
            labels = {"model_name": MODEL, "engine": "0", **labels}
            left, right = series(before, name, **labels), series(after, name, **labels)
            require(len(left) == len(right) == 1 and left.keys() == right.keys(), f"metric series changed: {name}")
            value = single(after, name, **labels) - single(before, name, **labels)
            require(value >= 0, f"metric counter reset: {name}")
            suffix = labels.get("source", labels.get("finished_reason", ""))
            evidence["deltas"][name + (":" + suffix if suffix else "")] = value
            return value

        successes = []
        for reason in ("stop", "length", "abort", "error", "repetition"):
            value = delta("vllm:request_success_total", finished_reason=reason)
            evidence["deltas"]["request_success:" + reason] = value
            successes.append(value)
        require(sum(successes[:2]) == 1 and sum(successes[2:]) == 0, "not exactly one successful request")
        expected = {"vllm:request_prefill_time_seconds_count": 1,
                    "vllm:time_to_first_token_seconds_count": 1,
                    "vllm:request_prompt_tokens_count": 1,
                    "vllm:request_prompt_tokens_sum": tokens,
                    "vllm:request_prefill_kv_computed_tokens_count": 1,
                    "vllm:request_prefill_kv_computed_tokens_sum": tokens,
                    "vllm:prompt_tokens_total": tokens, "vllm:prompt_tokens_cached_total": 0,
                    "vllm:prefix_cache_hits_total": 0, "vllm:num_preemptions_total": 0,
                    "vllm:generation_tokens_total": 1}
        for name, want in expected.items():
            require(delta(name) == want, f"unexpected delta: {name}")
        for source, want in (("local_compute", tokens), ("local_cache_hit", 0), ("external_kv_transfer", 0)):
            require(delta("vllm:prompt_tokens_by_source_total", source=source) == want,
                    f"unexpected prompt source: {source}")
        prefill = delta("vllm:request_prefill_time_seconds_sum") * 1000
        ttft = delta("vllm:time_to_first_token_seconds_sum") * 1000
        require(prefill > 0 and ttft > 0, "nonpositive engine timings")
        evidence.update(engine_prefill_ms=prefill, server_ttft_ms=ttft, verified=True)
    except (ValueError, KeyError) as exc:
        evidence["error"] = str(exc)
    return evidence


def select_inputs(rows, *, window="daytime", context_tokens=None):
    require(window in {"daytime", "overnight"}, "unknown timing window")
    require(context_tokens is None or (window == "overnight" and context_tokens in OVERNIGHT_LENGTHS),
            "invalid selected overnight length")
    lengths = ((context_tokens,) if context_tokens else OVERNIGHT_LENGTHS) if window == "overnight" else LENGTHS
    selected = [r for r in rows if (len(r["input_ids"]) <= LENGTHS[-1] if window == "daytime"
                                    else len(r["input_ids"]) in lengths)]
    require(Counter(len(r["input_ids"]) for r in selected) == Counter(dict.fromkeys(lengths, 3)),
            f"require exactly {len(lengths) * 3} {window} inputs, three at each configured length")
    require(len({r["id"] for r in selected}) == len(lengths) * 3, "duplicate input IDs")
    for row in selected:
        require(row["tokenizer"] == TOKENIZER, "input tokenizer pin mismatch")
        require(all(type(t) is int and t >= 0 for t in row["input_ids"]), "invalid token IDs")
        require(row["context_tokens"] == len(row["input_ids"]), "input token count mismatch")
        require(sha(row["prompt"].encode()) == row["prompt_sha256"], "prompt text digest mismatch")
    rng = random.Random(42)
    ordered = []
    for length in OVERNIGHT_LENGTHS if window == "overnight" else LENGTHS:
        order = [0, 1, 2]
        rng.shuffle(order)
        if length not in lengths:
            continue
        group = sorted((r for r in selected if len(r["input_ids"]) == length), key=lambda r: r["id"])
        ordered.extend(group[i] for i in order)
    return ordered


def diagnostic_inputs(rows):
    ordered = select_inputs(rows)
    return [next(row for row in ordered if len(row["input_ids"]) == length)
            for length in (32768, 131072, 262144)]


def stream_request(item, *, opener=urllib.request.urlopen, clock=time.perf_counter, return_token_ids=False, request_id=None):
    payload = {"model": MODEL, "prompt": item["input_ids"], "stream": True,
               "stream_options": {"include_usage": True}, "max_tokens": 1, "temperature": 0,
               "seed": 42, "n": 1, "ignore_eos": True}
    row = {"item_id": item["id"], "context_tokens": len(item["input_ids"]), "ttft_ms": None,
           "request_ms": None, "usage": {}, "frames": [], "status": "error", "error": None,
           "input_ids_sha256": sha(canonical(item["input_ids"])), "prompt_sha256": item["prompt_sha256"],
           "utc_started": datetime.now(timezone.utc).isoformat()}  # noqa: UP017 - endpoint host runs Python 3.10
    if return_token_ids:
        payload["return_token_ids"] = True
    if request_id is not None:
        require(isinstance(request_id, str) and bool(request_id), "invalid explicit request ID")
        payload["request_id"] = request_id
        row["client_request_id"] = request_id
    body = json.dumps(payload).encode()
    started = clock()
    finished = done = False
    try:
        request = urllib.request.Request(URL + "/v1/completions", data=body,
                                         headers={"Content-Type": "application/json", "Accept": "text/event-stream"})
        with opener(request, timeout=1800) as response:
            for raw in response:
                line = raw.decode().strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    done = True
                    break
                frame = json.loads(data)
                row["frames"].append(frame)
                require(not frame.get("error"), f"stream error: {frame.get('error')}")
                if frame.get("usage"):
                    row["usage"] = frame["usage"]
                for choice in frame.get("choices", []):
                    if (choice.get("token_ids") if return_token_ids else choice.get("text")) and row["ttft_ms"] is None:
                        row["ttft_ms"] = (clock() - started) * 1000
                    finished |= choice.get("finish_reason") in {"stop", "length"}
        require(done and finished and row["ttft_ms"] is not None, "missing emitted text/terminal SSE event")
        if request_id is not None:
            require(bool(row["frames"]) and all(f.get("id") == "cmpl-" + request_id for f in row["frames"]),
                    "stream response ID differs from explicit request ID")
        require(row["usage"].get("prompt_tokens") == len(item["input_ids"]), "exact prompt-token mismatch")
        require(row["usage"].get("completion_tokens") == 1, "expected exactly one output token")
        row["status"] = "ok"
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    row["request_ms"] = (clock() - started) * 1000
    return row


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def deployment():
    template = '{"image":{{json .Image}},"command":{{json .Config.Cmd}},"devices":{{json .HostConfig.DeviceRequests}},"mounts":{{json .Mounts}},"started":{{json .State.StartedAt}},"running":{{json .State.Running}}}'
    observed = json.loads(command("sudo", "-n", "docker", "inspect", CONTAINER, "--format", template))
    require(observed["running"] and len(observed["devices"]) == 1, "endpoint container is not running/dedicated")
    devices = observed["devices"][0]
    if TP == 1:
        require(devices["DeviceIDs"] == ["0"], "Mini endpoint must own GPU0")
    else:
        require((TP == 8 and devices["Count"] == -1) or devices["DeviceIDs"] == [str(i) for i in range(TP)],
                "endpoint GPU allocation differs from required TP layout")
    require(observed["image"] == IMAGE, "runtime image differs from pinned deployment")
    for flag, expected in (("--tensor-parallel-size", str(TP)), ("--max-model-len", str(MAX_MODEL_LEN)), ("--max-num-seqs", "1")):
        require(flag in observed["command"] and observed["command"][observed["command"].index(flag) + 1] == expected,
                f"unexpected deployment setting {flag}")
    require("--no-enable-prefix-caching" in observed["command"], "prefix caching launch flag missing")
    if WINDOW == "overnight":
        require("--max-num-batched-tokens" in observed["command"]
                and observed["command"][observed["command"].index("--max-num-batched-tokens") + 1] == "4096",
                "overnight requires explicit 4096 prefill chunk")
    mounted = next(m for m in observed["mounts"] if m["Destination"] == MOUNT)
    require(mounted["RW"] is False, "model mount must be read-only")
    model = Path(mounted["Source"])
    observed["download_metadata"] = {}
    index = model / "model.safetensors.index.json"
    weights = (sorted(set(json.loads(index.read_text())["weight_map"].values())) if index.exists()
               else ["model-00001-of-00001.safetensors"])
    files = ["config.json", "tokenizer.json", *weights]
    if index.exists():
        files.append(index.name)
    for file in files:
        text = (model / ".cache/huggingface/download" / (file + ".metadata")).read_text()
        require(text.splitlines()[0] == REVISION, "mounted model download revision mismatch")
        observed["download_metadata"][file] = text
    observed["model_config"] = json.loads((model / "config.json").read_text())
    observed["model_config_sha256"] = sha((model / "config.json").read_bytes())
    observed["runtime_version"] = command("sudo", "-n", "docker", "exec", CONTAINER, "python3", "-c",
                                          "import vllm; print(vllm.__version__)")
    observed["gpu"] = command("nvidia-smi", "-i", ",".join(str(i) for i in range(TP)),
                              "--query-gpu=index,uuid,name,driver_version,memory.used,memory.total",
                              "--format=csv,noheader")
    observed["model"], observed["revision"] = MODEL, REVISION
    observed["hostname"] = command("hostname")
    observed["gpu_topology"] = command("nvidia-smi", "topo", "-m")
    if DIAGNOSTIC_TP or WINDOW == "overnight":
        require(len(observed["gpu"].splitlines()) == TP
                and all("NVIDIA H100 80GB HBM3" in line for line in observed["gpu"].splitlines()),
                "diagnostic must use the same H100 80GB HBM3 SKU as the primary controls")
    return observed


def summarize(rows):
    groups = []
    for length in ACTIVE_LENGTHS:
        subset = [r for r in rows if r["context_tokens"] == length]
        client = [r["ttft_ms"] for r in subset if r["status"] == "ok"]
        engine = [r["metrics"]["engine_prefill_ms"] for r in subset if r["metrics"]["verified"]]
        groups.append({"context_tokens": length, "attempts": len(subset), "ttft_count": len(client),
                       "ttft_median_ms": statistics.median(client) if client else None,
                       "engine_prefill_count": len(engine),
                       "engine_prefill_median_ms": statistics.median(engine) if engine else None})
    claim = (f"Single-sample standalone Mini TP{DIAGNOSTIC_TP} diagnostic; no co-residency or matched speedup claim."
             if DIAGNOSTIC_TP else f"Preliminary standalone native {PROFILE.title()}; no matched ratio or mapped result.")
    if WINDOW == "overnight":
        claim = f"Overnight native {PROFILE.title()} TP{TP}; separate launch/settings from daytime; no mapped speedup claim."
    return {"claim": claim,
            "counts": {"attempts": len(rows), "ok": sum(r["status"] == "ok" for r in rows),
                       "verified_prefill": sum(r["metrics"]["verified"] for r in rows)}, "lengths": groups}


def quality_evidence(path):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    manifest_path = path.with_suffix(path.suffix + ".manifest.json")
    manifest = json.loads(manifest_path.read_text())
    expected = {item["uid"] for item in manifest["items"]}
    require(len(rows) == len(expected) == 64 and {r["uid"] for r in rows} == expected,
            "require all64 exact quality IDs before timing")
    require(all(r["status"] == "ok" and r["arm"] == ("small" if PROFILE == "mini" else "big")
                and r["backend"]["model"] == MODEL and r["backend"]["revision"] == REVISION
                and r["manifest_sha256"] == manifest["manifest_sha256"] for r in rows),
            "quality controls incomplete, wrong model, or changed manifest")
    return {"path": str(path), "sha256": sha(path.read_bytes()), "manifest_sha256": manifest["manifest_sha256"],
            "rows": len(rows), "ids": [r["uid"] for r in rows]}


def run(args):
    configure_profile(getattr(args, "profile", "mini"), getattr(args, "diagnostic_tp", None),
                      window=getattr(args, "window", "daytime"), tp=getattr(args, "tp", None),
                      context_tokens=getattr(args, "context_tokens", None))
    quality = quality_evidence(args.quality_output) if getattr(args, "quality_output", None) else None
    require(PROFILE != "small" or quality is not None, "Small timing requires --quality-output with all64 controls")
    require(DIAGNOSTIC_TP is None or quality is not None, "diagnostic needs original64 Mini quality proof")
    require(WINDOW != "overnight" or quality is not None, "overnight needs existing64 quality proof; do not rerun quality")
    with args.items.open() as stream:
        source_rows = [json.loads(line) for line in stream if line.strip()]
    rows = diagnostic_inputs(source_rows) if DIAGNOSTIC_TP else select_inputs(
        source_rows, window=WINDOW, context_tokens=getattr(args, "context_tokens", None))
    prior_requests = getattr(args, "prior_requests", 94)
    if WINDOW == "overnight":
        require(type(prior_requests) is int and 94 <= prior_requests and prior_requests + len(rows) <= 100,
                "overnight would exceed100 requests including reserved native diagnostics")
    args.output.mkdir(parents=True, exist_ok=False)
    if getattr(args, "dry_run", False):
        report = {"dry_run": True, "inference_requests": 0, "capacity_verified": False,
                  "profile": PROFILE, "window": WINDOW, "tensor_parallel_size": TP,
                  "configured_model_limit": MAX_MODEL_LEN, "planned_requests": len(rows),
                  "source_inputs_sha256": sha(args.items.read_bytes()),
                  "schedule_ids": [r["id"] for r in rows], "quality_controls": quality,
                  "reserved_requests_before_run": prior_requests if WINDOW == "overnight" else None,
                  "total_reserved_requests": prior_requests + len(rows) if WINDOW == "overnight" else None}
        (args.output / "dry-run.json").write_text(json.dumps(report, indent=2) + "\n")
        return report
    deployed = deployment()
    models = json.loads(fetch("/v1/models"))
    require(len(models["data"]) == 1 and models["data"][0]["id"] == MODEL
            and models["data"][0]["max_model_len"] >= max(len(r["input_ids"]) for r in rows) + 1,
            "served model/context mismatch")
    initial = fetch("/metrics")
    native(metrics(initial))
    if DIAGNOSTIC_TP is None and WINDOW == "daytime":
        require(single(metrics(initial), "vllm:request_prefill_time_seconds_count", model_name=MODEL, engine="0") >= 64,
                "prior completed warm-weight controls missing")
    (args.output / "initial.metrics.txt").write_text(initial)
    (args.output / "inputs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    config = {"format": "inkling-vllm-native-timing-v1", "url": URL, "deployment": deployed, "models": models,
              "profile": PROFILE, "quality_controls": quality, "shared_input_tokenizer": TOKENIZER,
              "window": WINDOW, "configured_model_limit": MAX_MODEL_LEN,
              "reserved_requests_before_run": prior_requests if WINDOW == "overnight" else None,
              "diagnostic_tp": DIAGNOSTIC_TP, "planned_requests": len(rows),
              "quality_controls_same_server_lifetime": DIAGNOSTIC_TP is None and WINDOW == "daytime",
              "source_inputs_sha256": sha(args.items.read_bytes()), "collector_sha256": sha(Path(__file__).read_bytes()),
              "schedule_ids": [r["id"] for r in rows], "warmup_requests": 0, "max_tokens": 1,
              "temperature": 0, "seed": 42, "ignore_eos": True, "client_placement": "same-host loopback",
              "ttft_definition": "SSE first nonempty text arrival; includes HTTP upload, queue, prefill and first token",
              "server_prefill_definition": "vLLM request_prefill_time_seconds sum delta, count delta exactly one"}
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    records = []
    with (args.output / "attempts.jsonl").open("x") as out:
        for item in rows:
            before_text = fetch("/metrics")
            before = metrics(before_text)
            native(before)
            (args.output / (item["id"] + ".before.metrics.txt")).write_text(before_text)
            row = stream_request(item)
            deadline = time.monotonic() + 20
            while True:
                after_text = fetch("/metrics")
                after = metrics(after_text)
                count = single(after, "vllm:request_prefill_time_seconds_count", model_name=MODEL, engine="0")
                previous = single(before, "vllm:request_prefill_time_seconds_count", model_name=MODEL, engine="0")
                if count > previous or time.monotonic() >= deadline:
                    break
                time.sleep(0.25)
            (args.output / (item["id"] + ".after.metrics.txt")).write_text(after_text)
            row["metrics"] = metric_evidence(before, after, len(item["input_ids"]))
            row["input_ref"] = "inputs.jsonl#" + item["id"]
            out.write(json.dumps(row, allow_nan=False) + "\n")
            out.flush()
            records.append(row)
            (args.output / "summary.json").write_text(json.dumps(summarize(records), indent=2) + "\n")
            print(json.dumps({k: row[k] for k in ("item_id", "status", "context_tokens", "ttft_ms", "request_ms", "metrics")}),
                  flush=True)
    final = fetch("/metrics")
    native(metrics(final))
    (args.output / "final.metrics.txt").write_text(final)
    (args.output / "deployment-after.json").write_text(json.dumps(deployment(), indent=2) + "\n")
    checksums = {p.name: sha(p.read_bytes()) for p in sorted(args.output.iterdir()) if p.is_file()}
    (args.output / "checksums.json").write_text(json.dumps(checksums, indent=2) + "\n")
    return summarize(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", choices=("mini", "small"), default="mini")
    parser.add_argument("--quality-output", type=Path, help="completed exact64 quality file; required for Small")
    parser.add_argument("--diagnostic-tp", type=int, choices=(4, 8),
                        help="Mini-only: three frozen diagnostic IDs; requires coordinated dedicated endpoint")
    parser.add_argument("--window", choices=("daytime", "overnight"), default="daytime")
    parser.add_argument("--tp", type=int, choices=(1, 4, 8), help="overnight native layout; record daytime discontinuity")
    parser.add_argument("--context-tokens", type=int, choices=OVERNIGHT_LENGTHS,
                        help="overnight: exactly three prompts at this fixed length")
    parser.add_argument("--prior-requests", type=int, default=94, help="overnight prior/reserved per-arm request budget")
    parser.add_argument("--dry-run", action="store_true", help="validate local inputs/quality only; no HTTP, Docker or GPU access")
    print(json.dumps(run(parser.parse_args()), indent=2))
